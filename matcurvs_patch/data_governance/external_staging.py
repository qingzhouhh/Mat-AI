"""Phase 9.2.2 organization of manually supplied external raw data.

The phase leaves ``data/external/raw`` untouched, catalogues every raw file,
and derives an isolated Starrydata2 BatteryMaterials subset from the reviewed
``data-20261224`` release after verifying it against the official manifest.
No network download, training, Holdout mutation or production change is done.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
import gzip
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, TextIO

from matcurvs_patch.data_governance.asset_registry import (
    EXTERNAL_DATASET_REGISTRY_SCHEMA,
)
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.data_governance.external_source_review import (
    validate_external_source_reviews,
    verify_protected_baselines,
)


RAW_ASSET_CATALOG_SCHEMA = "mat-ai/stage9.2.2-raw-asset-catalog/v1"
STARRY_STAGING_MANIFEST_SCHEMA = "mat-ai/stage9.2.2-starrydata-staging-manifest/v1"
STARRY_QUALITY_SCHEMA = "mat-ai/stage9.2.2-starrydata-quality-report/v1"
STARRY_IDENTITY_SCHEMA = "mat-ai/stage9.2.2-starrydata-identity-report/v1"
EXTERNAL_REGISTRY_UPDATE_SCHEMA = "mat-ai/stage9.2.2-registry-update-record/v1"
STAGE9_2_2_ACCEPTANCE_SCHEMA = "mat-ai/stage9.2.2-acceptance/v1"
STAGE9_2_2_ARTIFACT_CHECKSUMS_SCHEMA = "mat-ai/stage9.2.2-artifact-checksums/v1"

REVIEWED_VERSION = "data-20261224"
REVIEWED_RELEASE_DIR = "starrydata2/20261224"
REVIEWED_MANIFEST_REL = "starrydata2/20261219/manifest.json"
STAGING_REL = Path("data/external/staging/stage9_2_2")
REPORT_REL = Path("data/reports/stage9_2_2")
REGISTRY_SNAPSHOT_REL = Path(
    "data/external/registry/stage9_2_2_external_dataset_registry.json"
)

REVIEWED_SOURCE_FILES = {
    "papers": "all_papers.csv.gz",
    "samples": "all_samples.csv.gz",
    "curves": "all_curves.csv.gz",
}
DERIVED_FILES = {
    "papers": "BatteryMaterials_papers.csv.gz",
    "samples": "BatteryMaterials_samples.csv.gz",
    "curves": "BatteryMaterials_curves.csv.gz",
}
REQUIRED_COLUMNS = {
    "papers": ("SID", "DOI", "title", "project_names"),
    "samples": ("SID", "sample_id", "composition", "DOI", "sample_info"),
    "curves": (
        "SID",
        "DOI",
        "sample_id",
        "figure_id",
        "prop_x",
        "prop_y",
        "unit_x",
        "unit_y",
        "x",
        "y",
        "project_names",
    ),
}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _text(value: Any) -> str:
    return str(value or "").strip()


def _project_path(root: Path, path: Path) -> str:
    """Return a stable project-relative path, or an absolute path when external."""
    resolved = path.expanduser().resolve()
    return (
        resolved.relative_to(root).as_posix()
        if resolved.is_relative_to(root)
        else resolved.as_posix()
    )


def _resolve_project_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def classify_raw_asset(raw_relative_path: str) -> dict[str, Any]:
    """Assign a conservative governance decision to a raw-relative path."""
    path = raw_relative_path.replace("\\", "/")
    if path.startswith("materials_project/"):
        if any(token in path for token in (".tmp", ".interrupted", ".backup")):
            return {
                "classification": "incomplete_or_backup",
                "eligible_for_stage9_2_2": False,
                "used_in_stage9_2_2": False,
                "reason": "Incomplete, interrupted or backup file; never treated as a dataset.",
            }
        return {
            "classification": "blocked_pending_materials_project_terms",
            "eligible_for_stage9_2_2": False,
            "used_in_stage9_2_2": False,
            "reason": "Phase 9.2.1 did not resolve Materials Project training, commercial-use or redistribution terms.",
        }
    if path.startswith("jarvis/"):
        if path.endswith("energy_20261225/jdft_3d-12-12-2022.json.zip"):
            return {
                "classification": "reviewed_jarvis_dft3d_not_selected",
                "eligible_for_stage9_2_2": True,
                "used_in_stage9_2_2": False,
                "reason": "Matches the reviewed JARVIS-DFT 3D dataset version, but stage 9.2.2 stages only the authorized Starrydata2 pilot.",
            }
        if path.endswith("energy_20261225/6815699.zip"):
            return {
                "classification": "jarvis_doi_archive_not_selected",
                "eligible_for_stage9_2_2": False,
                "used_in_stage9_2_2": False,
                "reason": "Container includes multiple historical JARVIS versions; not selected without a version-level access decision.",
            }
        return {
            "classification": "unapproved_jarvis_asset",
            "eligible_for_stage9_2_2": False,
            "used_in_stage9_2_2": False,
            "reason": "Not selected by the stage 9.2.1 JARVIS-DFT 3D review or the stage 9.2.2 pilot.",
        }
    if path.startswith("starrydata2/"):
        if path == REVIEWED_MANIFEST_REL:
            return {
                "classification": "official_manifest_for_reviewed_release",
                "eligible_for_stage9_2_2": True,
                "used_in_stage9_2_2": True,
                "reason": "Declares the reviewed 2026-12-24 snapshot and expected hashes for the full CSVs.",
            }
        if path.startswith(f"{REVIEWED_RELEASE_DIR}/") and path.rsplit("/", 1)[-1] in set(
            REVIEWED_SOURCE_FILES.values()
        ):
            return {
                "classification": "reviewed_source_snapshot_used",
                "eligible_for_stage9_2_2": True,
                "used_in_stage9_2_2": True,
                "reason": "Official Starrydata2 data-20261224 compressed CSV verified against the official manifest.",
            }
        if path.startswith(f"{REVIEWED_RELEASE_DIR}/") and path.endswith(".csv"):
            return {
                "classification": "expanded_duplicate_view_not_used",
                "eligible_for_stage9_2_2": False,
                "used_in_stage9_2_2": False,
                "reason": "Local uncompressed view; the compressed file verified against the official manifest is the source of record.",
            }
        if path == f"{REVIEWED_RELEASE_DIR}/readme":
            return {
                "classification": "local_note_not_source",
                "eligible_for_stage9_2_2": False,
                "used_in_stage9_2_2": False,
                "reason": "Local annotation about file roles; not an official data or license source.",
            }
        if path.startswith("starrydata2/20261225/"):
            return {
                "classification": "newer_snapshot_pending_version_review",
                "eligible_for_stage9_2_2": False,
                "used_in_stage9_2_2": False,
                "reason": "Newer 2026-12-25 snapshot has not completed the stage 9.2.1 version and license review.",
            }
    return {
        "classification": "unclassified_raw_asset",
        "eligible_for_stage9_2_2": False,
        "used_in_stage9_2_2": False,
        "reason": "No approved stage 9.2.2 rule covers this path.",
    }


def scan_raw_asset_catalog(
    project_root: str | Path,
    raw_root: str | Path | None = None,
) -> dict[str, Any]:
    """Hash and classify every file below the raw-data directory."""
    root = Path(project_root).expanduser().resolve()
    raw = (
        Path(raw_root).expanduser().resolve()
        if raw_root is not None
        else root / "data" / "external" / "raw"
    )
    if not raw.is_dir():
        raise FileNotFoundError(f"raw data directory not found: {raw}")

    entries: list[dict[str, Any]] = []
    sha_groups: defaultdict[str, list[str]] = defaultdict(list)
    for path in sorted(raw.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file() or path.is_symlink():
            continue
        raw_relative = path.relative_to(raw).as_posix()
        project_relative = _project_path(root, path)
        stat = path.stat()
        digest = sha256_file(path)
        decision = classify_raw_asset(raw_relative)
        entries.append({
            "raw_relative_path": raw_relative,
            "project_path": project_relative,
            "bytes": stat.st_size,
            "sha256": digest,
            "modified_at": datetime.fromtimestamp(
                stat.st_mtime, timezone.utc
            ).isoformat(),
            "modified_at_unix_ns": stat.st_mtime_ns,
            **decision,
        })
        sha_groups[digest].append(project_relative)

    duplicate_groups = [
        {"sha256": digest, "paths": sorted(paths)}
        for digest, paths in sorted(sha_groups.items())
        if len(paths) > 1
    ]
    classification_counts = Counter(item["classification"] for item in entries)
    return {
        "schema_version": RAW_ASSET_CATALOG_SCHEMA,
        "generated_at": _now(),
        "phase": "9.2.2",
        "raw_root": _project_path(root, raw),
        "file_count": len(entries),
        "total_bytes": sum(item["bytes"] for item in entries),
        "classification_counts": dict(sorted(classification_counts.items())),
        "used_file_count": sum(item["used_in_stage9_2_2"] for item in entries),
        "exact_duplicate_groups": duplicate_groups,
        "entries": entries,
    }


@contextmanager
def _gzip_csv_writer(path: Path, fieldnames: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_handle = path.open("wb")
    gzip_handle = gzip.GzipFile(
        filename="",
        mode="wb",
        fileobj=raw_handle,
        compresslevel=6,
        mtime=0,
    )
    text_handle = io.TextIOWrapper(gzip_handle, encoding="utf-8", newline="")
    writer = csv.DictWriter(
        text_handle,
        fieldnames=list(fieldnames),
        lineterminator="\n",
    )
    writer.writeheader()
    try:
        yield writer
    finally:
        text_handle.flush()
        text_handle.close()
        if not raw_handle.closed:
            raw_handle.close()


def _open_gzip_csv(path: Path) -> tuple[TextIO, csv.DictReader]:
    handle = gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return handle, csv.DictReader(handle)


def _json_array(value: Any) -> Any:
    return json.loads(_text(value))


def _finite_numeric(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _count_gzip_csv_rows(path: Path) -> tuple[int, list[str]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        count = sum(1 for _ in reader)
        return count, list(reader.fieldnames or [])


def extract_starrydata2_battery_subset(
    project_root: str | Path,
    raw_root: str | Path,
    work_dir: str | Path,
    *,
    official_manifest_path: str | Path | None = None,
    installed_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify the reviewed full Starrydata2 release and derive BatteryMaterials CSVs."""
    root = Path(project_root).expanduser().resolve()
    raw = Path(raw_root).expanduser().resolve()
    work = Path(work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    manifest_path = (
        Path(official_manifest_path).expanduser().resolve()
        if official_manifest_path is not None
        else raw / REVIEWED_MANIFEST_REL
    )
    official_manifest = read_json(manifest_path)
    all_data = official_manifest.get("all_data")
    projects = official_manifest.get("projects")
    battery = projects.get("BatteryMaterials") if isinstance(projects, Mapping) else None
    if not isinstance(all_data, Mapping) or not isinstance(battery, Mapping):
        raise ValueError("official manifest is missing all_data or BatteryMaterials")

    source_paths = {
        kind: raw / REVIEWED_RELEASE_DIR / filename
        for kind, filename in REVIEWED_SOURCE_FILES.items()
    }
    source_checks: dict[str, dict[str, Any]] = {}
    for kind, path in source_paths.items():
        expected = all_data.get(kind)
        if not isinstance(expected, Mapping):
            raise ValueError(f"official manifest is missing all_data.{kind}")
        if not path.is_file():
            raise FileNotFoundError(f"reviewed Starrydata2 source is missing: {path}")
        actual_bytes = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_bytes != expected.get("bytes") or actual_sha != expected.get("sha256"):
            raise ValueError(f"Starrydata2 {kind} raw file does not match the official manifest")
        source_checks[kind] = {
            "path": path.relative_to(root).as_posix(),
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "expected_rows": int(expected.get("rows") or 0),
        }

    derived_paths = {kind: work / filename for kind, filename in DERIVED_FILES.items()}
    full_rows: Counter[str] = Counter()
    derived_rows: Counter[str] = Counter()
    source_columns: dict[str, list[str]] = {}
    hard_errors: list[str] = []
    warnings: list[str] = []

    curve_metrics = {
        "full_project_name_json_errors": 0,
        "subset_invalid_curve_arrays": 0,
        "subset_x_y_length_mismatches": 0,
        "subset_non_numeric_values": 0,
        "subset_curves_with_fewer_than_two_points": 0,
        "subset_missing_required_identifiers": 0,
        "subset_missing_properties": 0,
        "subset_missing_units": 0,
        "subset_missing_doi": 0,
        "duplicate_extended_curve_identities": 0,
    }
    battery_sids: set[str] = set()
    battery_sample_keys: set[tuple[str, str]] = set()
    figure_ids: set[str] = set()
    extended_curve_keys: set[tuple[str, ...]] = set()

    curves_handle, curves_reader = _open_gzip_csv(source_paths["curves"])
    try:
        fields = list(curves_reader.fieldnames or [])
        source_columns["curves"] = fields
        missing = [name for name in REQUIRED_COLUMNS["curves"] if name not in fields]
        if missing:
            hard_errors.append(f"curves missing columns: {', '.join(missing)}")
        with _gzip_csv_writer(derived_paths["curves"], fields) as writer:
            for row in curves_reader:
                full_rows["curves"] += 1
                try:
                    project_names = _json_array(row.get("project_names"))
                    if not isinstance(project_names, list):
                        raise TypeError
                except (TypeError, ValueError, json.JSONDecodeError):
                    curve_metrics["full_project_name_json_errors"] += 1
                    continue
                if "BatteryMaterials" not in project_names:
                    continue
                writer.writerow(row)
                derived_rows["curves"] += 1
                sid = _text(row.get("SID"))
                sample_id = _text(row.get("sample_id"))
                figure_id = _text(row.get("figure_id"))
                if not sid or not sample_id or not figure_id:
                    curve_metrics["subset_missing_required_identifiers"] += 1
                battery_sids.add(sid)
                battery_sample_keys.add((sid, sample_id))
                figure_ids.add(figure_id)
                extended = tuple(
                    _text(row.get(name))
                    for name in (
                        "SID",
                        "sample_id",
                        "figure_id",
                        "figure_name",
                        "prop_x",
                        "prop_y",
                        "unit_x",
                        "unit_y",
                    )
                )
                if extended in extended_curve_keys:
                    curve_metrics["duplicate_extended_curve_identities"] += 1
                else:
                    extended_curve_keys.add(extended)
                if not _text(row.get("prop_x")) or not _text(row.get("prop_y")):
                    curve_metrics["subset_missing_properties"] += 1
                if not _text(row.get("unit_x")) or not _text(row.get("unit_y")):
                    curve_metrics["subset_missing_units"] += 1
                if not _text(row.get("DOI")):
                    curve_metrics["subset_missing_doi"] += 1
                try:
                    xs = _json_array(row.get("x"))
                    ys = _json_array(row.get("y"))
                    if not isinstance(xs, list) or not isinstance(ys, list):
                        raise TypeError
                except (TypeError, ValueError, json.JSONDecodeError):
                    curve_metrics["subset_invalid_curve_arrays"] += 1
                    continue
                if len(xs) != len(ys):
                    curve_metrics["subset_x_y_length_mismatches"] += 1
                if len(xs) < 2:
                    curve_metrics["subset_curves_with_fewer_than_two_points"] += 1
                if not all(_finite_numeric(value) for value in [*xs, *ys]):
                    curve_metrics["subset_non_numeric_values"] += 1
    finally:
        curves_handle.close()

    paper_sids: set[str] = set()
    paper_duplicate_sids = 0
    paper_missing_doi = 0
    papers_handle, papers_reader = _open_gzip_csv(source_paths["papers"])
    try:
        fields = list(papers_reader.fieldnames or [])
        source_columns["papers"] = fields
        missing = [name for name in REQUIRED_COLUMNS["papers"] if name not in fields]
        if missing:
            hard_errors.append(f"papers missing columns: {', '.join(missing)}")
        with _gzip_csv_writer(derived_paths["papers"], fields) as writer:
            for row in papers_reader:
                full_rows["papers"] += 1
                sid = _text(row.get("SID"))
                if sid not in battery_sids:
                    continue
                writer.writerow(row)
                derived_rows["papers"] += 1
                if sid in paper_sids:
                    paper_duplicate_sids += 1
                paper_sids.add(sid)
                if not _text(row.get("DOI")):
                    paper_missing_doi += 1
    finally:
        papers_handle.close()

    sample_keys: set[tuple[str, str]] = set()
    duplicate_sample_keys = 0
    sample_info_errors = 0
    sample_missing_doi = 0
    sample_id_to_sids: defaultdict[str, set[str]] = defaultdict(set)
    samples_handle, samples_reader = _open_gzip_csv(source_paths["samples"])
    try:
        fields = list(samples_reader.fieldnames or [])
        source_columns["samples"] = fields
        missing = [name for name in REQUIRED_COLUMNS["samples"] if name not in fields]
        if missing:
            hard_errors.append(f"samples missing columns: {', '.join(missing)}")
        with _gzip_csv_writer(derived_paths["samples"], fields) as writer:
            for row in samples_reader:
                full_rows["samples"] += 1
                sid = _text(row.get("SID"))
                sample_id = _text(row.get("sample_id"))
                sample_id_to_sids[sample_id].add(sid)
                key = (sid, sample_id)
                if key not in battery_sample_keys:
                    continue
                writer.writerow(row)
                derived_rows["samples"] += 1
                if key in sample_keys:
                    duplicate_sample_keys += 1
                sample_keys.add(key)
                if not _text(row.get("DOI")):
                    sample_missing_doi += 1
                try:
                    parsed = _json_array(row.get("sample_info") or "{}")
                    if not isinstance(parsed, dict):
                        raise TypeError
                except (TypeError, ValueError, json.JSONDecodeError):
                    sample_info_errors += 1
    finally:
        samples_handle.close()

    for kind in ("papers", "samples", "curves"):
        expected_rows = int(source_checks[kind]["expected_rows"])
        if full_rows[kind] != expected_rows:
            hard_errors.append(
                f"full {kind} row count {full_rows[kind]} != manifest {expected_rows}"
            )
        expected_project = battery.get(kind)
        if not isinstance(expected_project, Mapping):
            hard_errors.append(f"project manifest missing BatteryMaterials.{kind}")
            continue
        expected_subset = int(expected_project.get("rows") or 0)
        if derived_rows[kind] != expected_subset:
            hard_errors.append(
                f"BatteryMaterials {kind} row count {derived_rows[kind]} != "
                f"official project count {expected_subset}"
            )

    missing_paper_sids = sorted(battery_sids - paper_sids)
    missing_sample_keys = sorted(battery_sample_keys - sample_keys)
    if missing_paper_sids:
        hard_errors.append(
            f"{len(missing_paper_sids)} curve SIDs are absent from BatteryMaterials papers"
        )
    if missing_sample_keys:
        hard_errors.append(
            f"{len(missing_sample_keys)} curve sample keys are absent from BatteryMaterials samples"
        )
    if curve_metrics["full_project_name_json_errors"]:
        warnings.append(
            f"{curve_metrics['full_project_name_json_errors']} full curve rows had invalid project_names JSON"
        )
    if curve_metrics["subset_invalid_curve_arrays"]:
        hard_errors.append(
            f"{curve_metrics['subset_invalid_curve_arrays']} BatteryMaterials curves have invalid x/y arrays"
        )
    if curve_metrics["subset_x_y_length_mismatches"]:
        hard_errors.append(
            f"{curve_metrics['subset_x_y_length_mismatches']} BatteryMaterials curves have unequal x/y lengths"
        )
    if curve_metrics["subset_non_numeric_values"]:
        hard_errors.append(
            f"{curve_metrics['subset_non_numeric_values']} BatteryMaterials curves contain non-numeric values"
        )
    if curve_metrics["subset_missing_required_identifiers"]:
        hard_errors.append(
            f"{curve_metrics['subset_missing_required_identifiers']} BatteryMaterials curves miss SID/sample_id/figure_id"
        )
    if paper_duplicate_sids or duplicate_sample_keys:
        hard_errors.append(
            "duplicate paper SID or composite sample key in BatteryMaterials subset"
        )
    if curve_metrics["duplicate_extended_curve_identities"]:
        hard_errors.append(
            f"{curve_metrics['duplicate_extended_curve_identities']} "
            "BatteryMaterials curves share the extended curve identity"
        )
    if curve_metrics["subset_curves_with_fewer_than_two_points"]:
        warnings.append(
            f"{curve_metrics['subset_curves_with_fewer_than_two_points']} BatteryMaterials curves have fewer than 2 points and remain review-required"
        )
    if curve_metrics["subset_missing_units"] or curve_metrics["subset_missing_properties"]:
        warnings.append(
            "Some BatteryMaterials curves lack property or unit strings; values are preserved without inference"
        )
    if sample_info_errors or paper_missing_doi or sample_missing_doi or curve_metrics["subset_missing_doi"]:
        warnings.append(
            "Some rows have missing DOI or malformed sample_info JSON; no values were fabricated"
        )
    if hard_errors:
        raise ValueError("; ".join(hard_errors))

    derived_records: dict[str, dict[str, Any]] = {}
    final_installed_dir = (
        Path(installed_dir).expanduser().resolve()
        if installed_dir is not None
        else root
        / STAGING_REL
        / "starrydata2"
        / REVIEWED_VERSION
        / "BatteryMaterials"
    )
    for kind in ("papers", "samples", "curves"):
        path = derived_paths[kind]
        readback_rows, readback_fields = _count_gzip_csv_rows(path)
        if readback_rows != derived_rows[kind] or readback_fields != source_columns[kind]:
            raise ValueError(f"derived {kind} readback does not match written rows/columns")
        final_path = final_installed_dir / DERIVED_FILES[kind]
        derived_records[kind] = {
            "path": _project_path(root, final_path),
            "rows": readback_rows,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "columns": readback_fields,
        }

    source_manifest_sha = sha256_file(manifest_path)
    now = _now()
    sample_id_collision_count = sum(
        len(sids) > 1 for sids in sample_id_to_sids.values()
    )
    manifest = {
        "schema_version": STARRY_STAGING_MANIFEST_SCHEMA,
        "generated_at": now,
        "phase": "9.2.2",
        "dataset_id": "starrydata2",
        "dataset_name": "Starrydata2 BatteryMaterials",
        "source_release": REVIEWED_VERSION,
        "source_snapshot": official_manifest.get("db_snapshot"),
        "license": {
            "spdx": "CC-BY-4.0",
            "url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution_required": True,
            "modification_note_required": True,
        },
        "citations": {
            "dataset_paper_doi": "10.1080/27660400.2025.2506976",
            "source_publication_doi_field": "DOI",
            "staging_modification": "Filtered to BatteryMaterials and recompressed as deterministic gzip CSV; source row values were preserved.",
        },
        "upstream_manifest": {
            "path": manifest_path.relative_to(root).as_posix(),
            "sha256": source_manifest_sha,
            "note": "The official manifest is stored under the 20261219 raw directory but declares the reviewed 2026-12-24 release. Raw files were not moved.",
        },
        "source_files": source_checks,
        "derived_files": derived_records,
        "row_counts": {
            "full": dict(full_rows),
            "battery_materials": dict(derived_rows),
        },
        "filter_contract": {
            "curves": "project_names JSON array contains BatteryMaterials",
            "papers": "SID appears in the selected BatteryMaterials curves",
            "samples": "Composite key (SID, sample_id) appears in selected curves",
            "sample_join_key": ["SID", "sample_id"],
        },
        "exclusions": [
            "raw paper images",
            "standalone manual annotations",
            "other Starrydata2 projects",
            "Materials Project raw files",
            "JARVIS raw files",
        ],
        "coordinate_note": "x/y arrays and source-declared prop/unit strings are preserved verbatim; no unit conversion or physical calibration is performed.",
        "governance": {
            "staging_only": True,
            "downloads_performed_by_pipeline": False,
            "training_started": False,
            "included_in_existing_training": False,
            "holdout_modified": False,
            "merged_into_existing_splits": False,
            "images_included": False,
            "standalone_annotations_included": False,
        },
        "staging_status": "verified",
    }

    quality = {
        "schema_version": STARRY_QUALITY_SCHEMA,
        "generated_at": now,
        "phase": "9.2.2",
        "dataset_id": "starrydata2",
        "status": "verified_with_warnings" if warnings else "verified",
        "hard_errors": [],
        "warnings": warnings,
        "source": {
            "release": REVIEWED_VERSION,
            "manifest_sha256": source_manifest_sha,
            "files": source_checks,
        },
        "counts": {
            "full": dict(full_rows),
            "battery_materials": dict(derived_rows),
            "battery_materials_unique_papers": len(battery_sids),
            "battery_materials_unique_figures": len(figure_ids),
            "battery_materials_unique_sample_keys": len(battery_sample_keys),
            "battery_materials_sample_rows": derived_rows["samples"],
            "battery_materials_curve_rows": derived_rows["curves"],
        },
        "curve_validation": curve_metrics,
        "other_checks": {
            "duplicate_paper_sids": paper_duplicate_sids,
            "duplicate_sample_keys": duplicate_sample_keys,
            "sample_info_json_errors": sample_info_errors,
            "paper_rows_missing_doi": paper_missing_doi,
            "sample_rows_missing_doi": sample_missing_doi,
            "sample_id_values_with_multiple_sids_in_full_table": sample_id_collision_count,
        },
        "schema_columns": source_columns,
        "unit_validation": "Not performed automatically; original property and unit strings are retained for downstream review.",
    }
    identity = {
        "schema_version": STARRY_IDENTITY_SCHEMA,
        "generated_at": now,
        "phase": "9.2.2",
        "composite_sample_key": ["SID", "sample_id"],
        "curve_extended_identity": [
            "SID",
            "sample_id",
            "figure_id",
            "figure_name",
            "prop_x",
            "prop_y",
            "unit_x",
            "unit_y",
        ],
        "metrics": {
            "curve_rows": derived_rows["curves"],
            "unique_extended_curve_identities": len(extended_curve_keys),
            "duplicate_extended_curve_identities": curve_metrics[
                "duplicate_extended_curve_identities"
            ],
            "unique_battery_sids": len(battery_sids),
            "unique_composite_sample_keys": len(battery_sample_keys),
            "sample_rows": derived_rows["samples"],
            "paper_rows": derived_rows["papers"],
            "missing_curve_paper_joins": len(missing_paper_sids),
            "missing_curve_sample_joins": len(missing_sample_keys),
            "sample_id_values_with_multiple_sids": sample_id_collision_count,
        },
        "join_coverage": {
            "curve_to_paper": 1.0 if not missing_paper_sids else round(
                1.0 - len(missing_paper_sids) / max(len(battery_sids), 1), 6
            ),
            "curve_to_sample": 1.0 if not missing_sample_keys else round(
                1.0 - len(missing_sample_keys) / max(len(battery_sample_keys), 1), 6
            ),
        },
        "rules": [
            "Never join samples using sample_id alone; retain (SID, sample_id).",
            "Keep SID and DOI provenance on every derived row.",
            "Do not infer physical equivalence from composition strings alone.",
        ],
    }
    return {
        "manifest": manifest,
        "quality_report": quality,
        "identity_report": identity,
        "artifact_paths": derived_paths,
        "installed_dir": final_installed_dir,
        "official_manifest": official_manifest,
        "source_paths": source_paths,
        "manifest_path": manifest_path,
    }


def _stage_file_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def install_starry_staging(
    project_root: str | Path,
    extraction: Mapping[str, Any],
) -> dict[str, Any]:
    """Install prepared files into the dedicated stage 9.2.2 staging path."""
    root = Path(project_root).expanduser().resolve()
    installed_dir = Path(extraction["installed_dir"]).resolve()
    installed_dir.mkdir(parents=True, exist_ok=True)
    paths = extraction["artifact_paths"]
    for kind, source in paths.items():
        _stage_file_atomic(
            Path(source).resolve(),
            installed_dir / DERIVED_FILES[kind],
        )
    source_manifest_destination = installed_dir / "source_manifest.json"
    write_json(source_manifest_destination, extraction["official_manifest"])
    staging_manifest_destination = installed_dir / "staging_manifest.json"
    write_json(staging_manifest_destination, extraction["manifest"])
    quality_destination = installed_dir / "quality_report.json"
    write_json(quality_destination, extraction["quality_report"])
    return {
        "installed_dir": _project_path(root, installed_dir),
        "files": [
            _project_path(root, staging_manifest_destination),
            _project_path(root, source_manifest_destination),
            _project_path(root, quality_destination),
            *(
                _project_path(root, installed_dir / DERIVED_FILES[kind])
                for kind in ("papers", "samples", "curves")
            ),
        ],
    }


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_artifact_checksums(
    root: Path,
    output_dir: Path,
    paths: Sequence[Path],
    *,
    inputs: Sequence[Path],
) -> Path:
    def entries(items: Sequence[Path]) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for path in sorted(set(items), key=lambda item: item.as_posix()):
            if not path.is_file():
                raise FileNotFoundError(f"checksum input is missing: {path}")
            output.append({
                "path": _project_path(root, path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
        return output

    payload = {
        "schema_version": STAGE9_2_2_ARTIFACT_CHECKSUMS_SCHEMA,
        "generated_at": _now(),
        "inputs": entries(inputs),
        "artifacts": entries(paths),
    }
    destination = output_dir / "artifact_checksums.json"
    write_json(destination, payload)
    return destination


def verify_stage9_2_1_artifacts(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    checksum_path = root / "data" / "reports" / "stage9_2_1" / "artifact_checksums.json"
    payload = read_json(checksum_path)
    entries = [
        *(payload.get("artifacts") or []),
        *(payload.get("input_review_evidence") or []),
    ]
    failures: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        relative = _text(item.get("path"))
        path = root / relative
        expected_sha = _text(item.get("sha256"))
        expected_bytes = item.get("bytes")
        actual: dict[str, Any] = {
            "path": relative,
            "expected_sha256": expected_sha,
            "expected_bytes": expected_bytes,
        }
        if not path.is_file():
            failures.append({**actual, "error": "missing"})
            continue
        actual_sha = sha256_file(path)
        actual_bytes = path.stat().st_size
        if actual_sha != expected_sha or actual_bytes != expected_bytes:
            failures.append({
                **actual,
                "actual_sha256": actual_sha,
                "actual_bytes": actual_bytes,
                "error": "digest_or_size_mismatch",
            })
    return {
        "ok": not failures,
        "checked_count": len(entries),
        "failures": failures,
        "checksum_manifest": checksum_path.relative_to(root).as_posix(),
    }


def _registry_digest(registry: Mapping[str, Any]) -> str:
    return stable_sha256({
        key: value for key, value in registry.items() if key != "registry_digest"
    })


def build_registry_snapshot(
    base_registry: Mapping[str, Any],
    staging_manifest: Mapping[str, Any],
    *,
    staging_manifest_path: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a new Registry snapshot without rewriting the prior phase snapshot."""
    if base_registry.get("schema_version") != EXTERNAL_DATASET_REGISTRY_SCHEMA:
        raise ValueError("base registry does not use the existing Registry schema")
    updated = deepcopy(dict(base_registry))
    records = [dict(item) for item in (updated.get("records") or []) if isinstance(item, Mapping)]
    target = next((item for item in records if item.get("dataset_id") == "starrydata2"), None)
    if target is None:
        raise ValueError("base registry does not contain starrydata2")
    target.update({
        "ingestion_status": "staged_isolated_subset",
        "registry_status": "staged_isolated_subset",
        "staging_status": "verified",
        "local_raw_files_present": True,
        "local_staging_manifest_path": staging_manifest_path,
        "local_staging_files": deepcopy(staging_manifest.get("derived_files") or {}),
        "local_staging_row_counts": deepcopy(
            (staging_manifest.get("row_counts") or {}).get("battery_materials") or {}
        ),
        "training_started": False,
        "download_executed": False,
        "isolated_from_existing_splits": True,
    })
    updated["generated_at"] = _now()
    updated["ok"] = True
    updated["download_enabled"] = False
    updated["record_count"] = len(records)
    updated["records"] = records
    updated.pop("registry_digest", None)
    updated["registry_digest"] = _registry_digest(updated)

    updated_by_id = {item["dataset_id"]: item for item in records}
    base_by_id = {
        item["dataset_id"]: item
        for item in (base_registry.get("records") or [])
        if isinstance(item, Mapping)
    }
    non_target = sorted(set(base_by_id) - {"starrydata2"})
    preserved = sum(base_by_id[source] == updated_by_id.get(source) for source in non_target)
    record = {
        "schema_version": EXTERNAL_REGISTRY_UPDATE_SCHEMA,
        "generated_at": updated["generated_at"],
        "phase": "9.2.2",
        "registry_schema_version": updated["schema_version"],
        "reused_existing_registry_schema": True,
        "prior_shared_registry_modified": False,
        "prior_shared_registry_preservation_reason": "Stage 9.2.1 checksums include the shared registry; stage 9.2.2 writes a new snapshot instead.",
        "base_registry_digest": base_registry.get("registry_digest"),
        "updated_registry_digest": updated.get("registry_digest"),
        "record_count_before": len(base_by_id),
        "record_count_after": len(updated_by_id),
        "updated_dataset_ids": ["starrydata2"],
        "non_target_record_count": len(non_target),
        "non_target_records_preserved": preserved,
        "non_target_records_mutated": len(non_target) - preserved,
        "staging_only": True,
        "training_started": False,
    }
    return updated, record


def _excluded_sources_report(raw_catalog: Mapping[str, Any]) -> dict[str, Any]:
    excluded = [
        entry
        for entry in raw_catalog.get("entries") or []
        if isinstance(entry, Mapping) and not entry.get("used_in_stage9_2_2")
    ]
    return {
        "schema_version": "mat-ai/stage9.2.2-excluded-and-deferred-assets/v1",
        "generated_at": _now(),
        "phase": "9.2.2",
        "excluded_count": len(excluded),
        "entries": excluded,
        "policy": "Files remain in data/external/raw untouched. Excluded files are not staged, merged, trained-on or deleted.",
    }


def verify_raw_files_unchanged(
    project_root: Path,
    raw_catalog: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the read-only raw inventory by size and modification timestamp."""
    failures: list[dict[str, Any]] = []
    for entry in raw_catalog.get("entries") or []:
        if not isinstance(entry, Mapping):
            continue
        path = _resolve_project_path(project_root, _text(entry.get("project_path")))
        actual = {
            "path": entry.get("project_path"),
            "expected_bytes": entry.get("bytes"),
            "expected_modified_at_unix_ns": entry.get("modified_at_unix_ns"),
        }
        if not path.is_file():
            failures.append({**actual, "error": "missing"})
            continue
        stat = path.stat()
        if stat.st_size != entry.get("bytes"):
            failures.append({
                **actual,
                "actual_bytes": stat.st_size,
                "error": "size_changed",
            })
            continue
        expected_mtime_ns = entry.get("modified_at_unix_ns")
        if expected_mtime_ns is not None and stat.st_mtime_ns != expected_mtime_ns:
            failures.append({
                **actual,
                "actual_modified_at_unix_ns": stat.st_mtime_ns,
                "error": "mtime_changed",
            })
    return {
        "ok": not failures,
        "verification_mode": "size_and_mtime_ns",
        "checked_count": len(raw_catalog.get("entries") or []),
        "failures": failures,
    }


def verify_staged_files(
    project_root: str | Path,
    extraction: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the installed staging files against the extraction manifest."""
    root = Path(project_root).expanduser().resolve()
    manifest = extraction["manifest"]
    checks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for kind, record in (manifest.get("derived_files") or {}).items():
        if not isinstance(record, Mapping):
            continue
        relative = _text(record.get("path"))
        path = _resolve_project_path(root, relative)
        actual = {
            "kind": kind,
            "path": relative,
            "expected_bytes": record.get("bytes"),
            "expected_sha256": record.get("sha256"),
        }
        if not path.is_file():
            failures.append({**actual, "error": "missing"})
            continue
        actual_bytes = path.stat().st_size
        actual_sha = sha256_file(path)
        checks.append({
            "kind": kind,
            "path": relative,
            "bytes": actual_bytes,
            "sha256": actual_sha,
        })
        if actual_bytes != record.get("bytes") or actual_sha != record.get("sha256"):
            failures.append({
                **actual,
                "actual_bytes": actual_bytes,
                "actual_sha256": actual_sha,
                "error": "digest_or_size_mismatch",
            })

    installed_dir = Path(extraction["installed_dir"]).resolve()
    metadata_expectations = {
        "staging_manifest.json": manifest,
        "source_manifest.json": extraction["official_manifest"],
        "quality_report.json": extraction["quality_report"],
    }
    metadata_checks: dict[str, bool] = {}
    for filename, expected in metadata_expectations.items():
        path = installed_dir / filename
        present = path.is_file()
        matches = present and read_json(path) == expected
        metadata_checks[filename] = matches
        if not matches:
            failures.append({
                "path": _project_path(root, path),
                "error": "missing" if not present else "content_mismatch",
            })

    return {
        "ok": not failures,
        "checked_count": len(checks) + len(metadata_expectations),
        "files": checks,
        "metadata_checks": metadata_checks,
        "failures": failures,
    }


def build_stage9_2_2_acceptance(
    project_root: str | Path,
    reviews: Mapping[str, Any],
    raw_catalog: Mapping[str, Any],
    extraction: Mapping[str, Any],
    registry_record: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    validation = validate_external_source_reviews(reviews)
    protected = verify_protected_baselines(root, reviews)
    prior = verify_stage9_2_1_artifacts(root)
    stage8 = read_json(root / "data" / "reports" / "stage8" / "stage8_acceptance.json")
    raw_unchanged = verify_raw_files_unchanged(root, raw_catalog)
    staged_files = verify_staged_files(root, extraction)
    manifest = extraction["manifest"]
    quality = extraction["quality_report"]
    identity = extraction["identity_report"]
    counts = manifest["row_counts"]
    expected_project = extraction["official_manifest"]["projects"]["BatteryMaterials"]
    expected_counts = {
        kind: int(expected_project[kind]["rows"]) for kind in ("papers", "samples", "curves")
    }
    battery_counts = counts["battery_materials"]
    rows = identity["metrics"]
    checks = {
        "stage9_2_1_review_contract_valid": bool(validation.get("ok")),
        "protected_stage_baselines_unchanged": bool(protected.get("ok")),
        "stage9_2_1_artifacts_unchanged": bool(prior.get("ok")),
        "stage8_remains_unclosed": (
            stage8.get("release_ready") is False and stage8.get("status") == "needs_review"
        ),
        "raw_catalog_complete": bool(raw_catalog.get("file_count")),
        "raw_files_unchanged_during_phase": bool(raw_unchanged.get("ok")),
        "reviewed_starry_release_hash_verified": all(
            item.get("sha256") for item in manifest["source_files"].values()
        ),
        "battery_materials_counts_match_official_manifest": all(
            battery_counts.get(kind) == expected_counts[kind]
            for kind in ("papers", "samples", "curves")
        ),
        "derived_files_have_sha256": all(
            len(_text(item.get("sha256"))) == 64
            for item in manifest["derived_files"].values()
        ),
        "composite_sample_key_unique": rows["unique_composite_sample_keys"] == rows["sample_rows"],
        "curve_to_paper_join_complete": rows["missing_curve_paper_joins"] == 0,
        "curve_to_sample_join_complete": rows["missing_curve_sample_joins"] == 0,
        "staged_files_match_manifest": bool(staged_files.get("ok")),
        "curve_arrays_valid": (
            quality["curve_validation"]["subset_invalid_curve_arrays"] == 0
            and quality["curve_validation"]["subset_x_y_length_mismatches"] == 0
            and quality["curve_validation"]["subset_non_numeric_values"] == 0
        ),
        "no_images_or_standalone_annotations_staged": (
            manifest["governance"]["images_included"] is False
            and manifest["governance"]["standalone_annotations_included"] is False
        ),
        "only_starrydata2_staged": registry_record.get("updated_dataset_ids") == ["starrydata2"],
        "registry_schema_reused": registry_record.get("reused_existing_registry_schema") is True,
        "registry_non_target_records_preserved": registry_record.get("non_target_records_mutated") == 0,
        "no_network_download_executed": (
            manifest["governance"].get("downloads_performed_by_pipeline") is False
        ),
        "no_training_started": manifest["governance"]["training_started"] is False,
        "no_holdout_or_existing_split_mutation": (
            manifest["governance"]["holdout_modified"] is False
            and manifest["governance"]["merged_into_existing_splits"] is False
        ),
        "prior_registry_not_modified": registry_record.get("prior_shared_registry_modified") is False,
    }
    failed = [name for name, passed in checks.items() if not passed]
    warnings = list(quality.get("warnings") or [])
    return {
        "schema_version": STAGE9_2_2_ACCEPTANCE_SCHEMA,
        "generated_at": _now(),
        "phase": "9.2.2",
        "status": "verified" if not failed else "needs_review",
        "ok": not failed,
        "phase_completed_pending_user_review": not failed,
        "user_review_required": True,
        "next_phase_started": False,
        "release_ready": False,
        "release_manifest": False,
        "downloads_performed_by_pipeline": False,
        "manual_raw_files_processed": True,
        "training_started": False,
        "holdout_modified": False,
        "production_models_or_services_modified": False,
        "checks": checks,
        "failed_checks": failed,
        "warnings": warnings,
        "protected_stage_verification": protected,
        "prior_stage9_2_1_verification": prior,
        "raw_unchanged_verification": raw_unchanged,
        "staged_file_verification": staged_files,
        "summary": {
            "raw_file_count": raw_catalog.get("file_count"),
            "raw_total_bytes": raw_catalog.get("total_bytes"),
            "raw_used_for_stage": raw_catalog.get("used_file_count"),
            "staged_dataset": "starrydata2/BatteryMaterials",
            "staged_counts": battery_counts,
            "other_sources_staged": [],
            "review_warnings": len(warnings),
        },
    }


def render_stage9_2_2_report(
    raw_catalog: Mapping[str, Any],
    extraction: Mapping[str, Any],
    excluded: Mapping[str, Any],
    registry_record: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    *,
    staged_dir: str | None = None,
) -> str:
    manifest = extraction["manifest"]
    quality = extraction["quality_report"]
    identity = extraction["identity_report"]
    counts = manifest["row_counts"]["battery_materials"]
    full_counts = manifest["row_counts"]["full"]
    lines = [
        "# 阶段 9.2.2 手动原始数据整理与隔离接入报告",
        "",
        "阶段 9.2.2 已完成并暂停，等待审核。原始文件未被移动、删除或改写；本轮没有网络下载、模型训练或 Holdout 修改。",
        "",
        "## 1. 原始目录整理结果",
        "",
        f"- 原始文件总数：{raw_catalog.get('file_count')}，合计 {raw_catalog.get('total_bytes')} 字节。",
        f"- 本阶段实际用于提取的来源文件：{raw_catalog.get('used_file_count')} 个。",
        f"- 其余 {excluded.get('excluded_count')} 个文件仅登记分类，保留在 `data/external/raw` 原位。",
        "- 原始目录当前同时存在 Materials Project、JARVIS、Starrydata2 多个版本以及未完成文件，不能把目录中的所有文件默认视为可用训练数据。",
        "- 完整分类与 SHA-256 见 `raw_asset_catalog.json`；排除项见 `excluded_and_deferred_assets.json`。",
        "",
        "## 2. 本阶段接入的数据",
        "",
        "仅处理已审查且与官方 manifest 哈希一致的 Starrydata2 `data-20261224` 完整 CSV 三表：",
        "",
        f"- 全量行数：papers={full_counts.get('papers')}，samples={full_counts.get('samples')}，curves={full_counts.get('curves')}。",
        f"- BatteryMaterials 子集：papers={counts.get('papers')}，samples={counts.get('samples')}，curves={counts.get('curves')}。",
        f"- 唯一论文 SID：{identity['metrics']['unique_battery_sids']}；唯一图：{quality['counts']['battery_materials_unique_figures']}；唯一 `(SID, sample_id)`：{identity['metrics']['unique_composite_sample_keys']}。",
        "- 曲线到论文、曲线到样品的关联覆盖率均为 100%。",
        f"- 派生文件位于 `{staged_dir or (STAGING_REL / 'starrydata2' / REVIEWED_VERSION / 'BatteryMaterials').as_posix()}`。",
        "",
        "派生规则：",
        "",
        "1. curves：保留 `project_names` 包含 `BatteryMaterials` 的行。",
        "2. papers：保留出现在上述曲线中的 SID。",
        "3. samples：按复合键 `(SID, sample_id)` 保留上述曲线引用的样品。",
        "4. 保留原字段值，不推断单位、不换算坐标、不补写缺失值。",
        "",
        "## 3. 质量检查",
        "",
        f"- 质量状态：`{quality.get('status')}`。",
        f"- x/y 数组解析、长度一致性和数值有效性检查通过。",
        f"- {quality['curve_validation']['subset_curves_with_fewer_than_two_points']} 条曲线点数少于 2，已保留并标记为后续训练/评测前必须复核。",
        "- 属性名与单位字符串原样保留；本阶段未做单位换算、物相归属或物理有效性判断。",
        "- 未纳入原始论文图片或独立人工标注；CC BY 4.0 的 CSV 许可没有扩展到这些资产。",
        "",
        "## 4. 其他原始数据与 Registry",
        "",
        "- Materials Project：受阶段 9.2.1 条款未决影响，只登记原始文件，不进入 staging。",
        "- JARVIS：`jdft_3d-12-12-2022.json.zip` 版本已登记，但本阶段只接入 Starrydata2；其余历史版本、2D/其他数据库文件和临时文件均不使用。",
        "- Starrydata2 `20261225`：属于更新快照，尚未完成版本与许可审查，不使用。",
        "- 新 Registry 继续使用 `mat-ai/external-dataset-registry/v1`，共 17 条记录，仅更新 `starrydata2` 的 staging 状态；本阶段输出新快照，不覆盖阶段 9.2.1 校验过的共享 Registry。",
        "",
        "## 5. 验收与后续",
        "",
        f"- 阶段 9.2.2 验收结果：`{acceptance.get('status')}`，失败检查 {len(acceptance.get('failed_checks') or [])} 项。",
        f"- 待人工审核：`{str(acceptance.get('user_review_required')).lower()}`；是否进入下一阶段：`{str(acceptance.get('next_phase_started')).lower()}`。",
        "- 本阶段数据处于隔离 staging，不属于现有 Train、Validation 或锁定 Holdout。",
        "- 下一步应先人工审阅短曲线、单位和属性语义，再决定是否构建独立评测集；训练不会自动启动。",
        "",
        "## 6. 主要产物",
        "",
        "- `raw_asset_catalog.json`",
        "- `excluded_and_deferred_assets.json`",
        "- `starrydata2_battery_quality_report.json`",
        "- `starrydata2_battery_identity_report.json`",
        "- `registry_update_record.json`",
        "- `stage9_2_2_acceptance.json`",
        "- `stage9_2_2_implementation_report.md`",
        "- `artifact_checksums.json`",
        "",
    ]
    return "\n".join(lines)


def run_stage9_2_2(
    project_root: str | Path,
    *,
    raw_root: str | Path | None = None,
    staging_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    registry_snapshot_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute the local stage 9.2.2 organization and isolated staging pipeline."""
    root = Path(project_root).expanduser().resolve()
    raw = (
        Path(raw_root).expanduser().resolve()
        if raw_root is not None
        else root / "data" / "external" / "raw"
    )
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_REL
    )
    registry_out = (
        Path(registry_snapshot_path).expanduser().resolve()
        if registry_snapshot_path is not None
        else root / REGISTRY_SNAPSHOT_REL
    )
    stage_dir = (
        Path(staging_root).expanduser().resolve()
        if staging_root is not None
        else root / STAGING_REL
    )
    installed_dir = stage_dir / "starrydata2" / REVIEWED_VERSION / "BatteryMaterials"
    completion_markers = [
        output / "stage9_2_2_acceptance.json",
        registry_out,
        installed_dir / "staging_manifest.json",
    ]
    existing_markers = [path for path in completion_markers if path.exists()]
    if existing_markers and not overwrite:
        rendered = ", ".join(_project_path(root, path) for path in existing_markers)
        raise FileExistsError(
            "stage 9.2.2 outputs already exist; pass overwrite=True to replace "
            f"this phase's isolated outputs only: {rendered}"
        )
    output.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    reviews = read_json(root / "configs" / "data_governance" / "external_source_reviews.v1.json")
    raw_catalog = scan_raw_asset_catalog(root, raw)
    work_parent = stage_dir / "starrydata2" / REVIEWED_VERSION
    work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage9_2_2-", dir=work_parent) as temp_dir:
        extraction = extract_starrydata2_battery_subset(
            root,
            raw,
            Path(temp_dir) / "BatteryMaterials",
            installed_dir=installed_dir,
        )
        staging_manifest = extraction["manifest"]
        base_registry = read_json(root / "data" / "external" / "registry" / "external_dataset_registry.json")
        install_info = install_starry_staging(root, extraction)
        # Registry points to the stable relative manifest path; the file hash is recorded in checksums.
        updated_registry, registry_record = build_registry_snapshot(
            base_registry,
            staging_manifest,
            staging_manifest_path=_project_path(
                root,
                installed_dir / "staging_manifest.json",
            ),
        )
        acceptance = build_stage9_2_2_acceptance(
            root,
            reviews,
            raw_catalog,
            extraction,
            registry_record,
        )
        if not acceptance.get("ok"):
            raise ValueError(
                "stage 9.2.2 acceptance failed: "
                + ", ".join(acceptance.get("failed_checks") or [])
            )

        excluded_rel = output / "excluded_and_deferred_assets.json"
        quality_rel = output / "starrydata2_battery_quality_report.json"
        identity_rel = output / "starrydata2_battery_identity_report.json"
        raw_catalog_rel = output / "raw_asset_catalog.json"
        registry_record_rel = output / "registry_update_record.json"
        acceptance_rel = output / "stage9_2_2_acceptance.json"
        implementation_rel = output / "stage9_2_2_implementation_report.md"

        excluded_report = _excluded_sources_report(raw_catalog)
        write_json(raw_catalog_rel, raw_catalog)
        write_json(excluded_rel, excluded_report)
        write_json(quality_rel, extraction["quality_report"])
        write_json(identity_rel, extraction["identity_report"])
        write_json(registry_record_rel, registry_record)
        write_json(registry_out, updated_registry)
        write_json(acceptance_rel, acceptance)
        _write_text_atomic(
            implementation_rel,
            render_stage9_2_2_report(
                raw_catalog,
                extraction,
                excluded_report,
                registry_record,
                acceptance,
                staged_dir=_project_path(root, installed_dir),
            ),
        )

        artifact_paths = [
            raw_catalog_rel,
            excluded_rel,
            quality_rel,
            identity_rel,
            registry_record_rel,
            registry_out,
            acceptance_rel,
            implementation_rel,
            *(_resolve_project_path(root, relative) for relative in install_info["files"]),
        ]
        input_paths = [
            extraction["manifest_path"],
            *extraction["source_paths"].values(),
            root / "configs" / "data_governance" / "external_source_reviews.v1.json",
        ]
        checksum_path = _write_artifact_checksums(
            root,
            output,
            artifact_paths,
            inputs=input_paths,
        )
        return {
            "ok": True,
            "phase": "9.2.2",
            "status": acceptance["status"],
            "downloads_performed": False,
            "training_started": False,
            "holdout_modified": False,
            "next_phase_started": False,
            "raw_file_count": raw_catalog["file_count"],
            "staged_row_counts": staging_manifest["row_counts"]["battery_materials"],
            "staged_dir": _project_path(root, installed_dir),
            "report_dir": _project_path(root, output),
            "registry_snapshot": _project_path(root, registry_out),
            "artifact_checksums": _project_path(root, checksum_path),
            "written_files": {
                "raw_asset_catalog": _project_path(root, raw_catalog_rel),
                "excluded_and_deferred_assets": _project_path(root, excluded_rel),
                "quality_report": _project_path(root, quality_rel),
                "identity_report": _project_path(root, identity_rel),
                "registry_update_record": _project_path(root, registry_record_rel),
                "registry_snapshot": _project_path(root, registry_out),
                "acceptance": _project_path(root, acceptance_rel),
                "implementation_report": _project_path(root, implementation_rel),
                "artifact_checksums": _project_path(root, checksum_path),
            },
        }


__all__ = [
    "EXTERNAL_REGISTRY_UPDATE_SCHEMA",
    "RAW_ASSET_CATALOG_SCHEMA",
    "STAGE9_2_2_ACCEPTANCE_SCHEMA",
    "STARRY_IDENTITY_SCHEMA",
    "STARRY_QUALITY_SCHEMA",
    "STARRY_STAGING_MANIFEST_SCHEMA",
    "build_registry_snapshot",
    "build_stage9_2_2_acceptance",
    "classify_raw_asset",
    "extract_starrydata2_battery_subset",
    "install_starry_staging",
    "run_stage9_2_2",
    "scan_raw_asset_catalog",
    "verify_stage9_2_1_artifacts",
    "verify_staged_files",
    "verify_raw_files_unchanged",
]
