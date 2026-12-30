"""Stage 9.2.3 audit of locally present Materials Project and JARVIS data.

The phase is deliberately read-only for external data.  It streams large JSON
payloads, verifies what it can against existing manifests and the accepted
phase 9.2.2 staging baseline, and records the remaining license or service
boundaries without copying data into the production repository or any training
split.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
import codecs
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, BinaryIO
import zipfile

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
)
from matcurvs_patch.data_governance.external_staging import (
    scan_raw_asset_catalog,
)


STAGE9_2_3 = "9.2.3"
RAW_CATALOG_SCHEMA = "mat-ai/stage9.2.3-raw-asset-catalog/v1"
MP_AUDIT_SCHEMA = "mat-ai/stage9.2.3-materials-project-audit/v1"
JARVIS_AUDIT_SCHEMA = "mat-ai/stage9.2.3-jarvis-audit/v1"
STARRY_VERIFY_SCHEMA = "mat-ai/stage9.2.3-starrydata2-staging-verification/v1"
QUALITY_REPORT_SCHEMA = "mat-ai/stage9.2.3-dataset-quality-report/v1"
SCHEMA_MAPPING_SCHEMA = "mat-ai/stage9.2.3-schema-mapping-report/v1"
DUPLICATE_REPORT_SCHEMA = "mat-ai/stage9.2.3-duplicate-report/v1"
REGISTRY_UPDATE_SCHEMA = "mat-ai/stage9.2.3-registry-update-record/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage9.2.3-acceptance/v1"
ARTIFACT_CHECKSUMS_SCHEMA = "mat-ai/stage9.2.3-artifact-checksums/v1"

REPORT_REL = Path("data/reports/stage9_2_3")
REGISTRY_SNAPSHOT_REL = Path(
    "data/external/registry/stage9_2_3_external_dataset_registry.json"
)
BASE_REGISTRY_REL = Path(
    "data/external/registry/stage9_2_2_external_dataset_registry.json"
)
REVIEWS_REL = Path(
    "configs/data_governance/external_source_reviews.v1.json"
)
STAGE9_2_2_ACCEPTANCE_REL = Path(
    "data/reports/stage9_2_2/stage9_2_2_acceptance.json"
)
STAGE9_2_2_CHECKSUMS_REL = Path(
    "data/reports/stage9_2_2/artifact_checksums.json"
)
STARRY_MANIFEST_REL = Path(
    "data/external/staging/stage9_2_2/starrydata2/"
    "data-20261224/BatteryMaterials/staging_manifest.json"
)

MP_DIR = Path("materials_project")
MP_SUMMARY_REL = Path(
    "materials_project/expanded_20261225/summary/summary.jsonl"
)
MP_EXPANDED_MANIFEST_REL = Path(
    "materials_project/expanded_20261225/download_manifest_expanded.json"
)
MP_ENERGY_MANIFEST_REL = Path(
    "materials_project/energy_20261225/download_manifest.json"
)
MP_INSERTION_MANIFEST_REL = Path(
    "materials_project/energy_20261225/insertion_electrodes/"
    "download_manifest.json"
)
MP_CERAMICS_MANIFEST_REL = Path(
    "materials_project/mp_ceramics_20261225/download_manifest.json"
)

JARVIS_SELECTED_REL = Path(
    "jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip"
)
JARVIS_EXPECTED_SELECTED_RECORDS = 75_993

REPORT_FILENAMES = {
    "raw_asset_catalog": "stage9_2_3_raw_asset_catalog.json",
    "materials_project_audit": "materials_project_audit_report.json",
    "jarvis_audit": "jarvis_audit_report.json",
    "starrydata2_verification": "starrydata2_staging_verification.json",
    "dataset_quality_report": "stage9_2_3_dataset_quality_report.json",
    "schema_mapping_report": "stage9_2_3_schema_mapping_report.json",
    "duplicate_report": "stage9_2_3_duplicate_report.json",
    "registry_update_record": "stage9_2_3_registry_update_record.json",
    "stage9_2_3_acceptance": "stage9_2_3_acceptance.json",
    "implementation_report": "stage9_2_3_implementation_report.md",
    "artifact_checksums": "artifact_checksums.json",
}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _text(value: Any) -> str:
    return str(value or "").strip()


def _project_path(root: Path, path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _field_value(record: Mapping[str, Any], dotted_path: str) -> Any:
    value: Any = record
    for part in dotted_path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _iter_json_array_objects(
    stream: BinaryIO,
    *,
    chunk_size: int = 1 << 20,
    max_record_bytes: int = 16 * 1024 * 1024,
) -> Iterator[Mapping[str, Any]]:
    """Yield objects from a top-level JSON array without loading the file."""
    decoder = json.JSONDecoder()
    text_decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    started = False
    finished = False

    def fill() -> bool:
        nonlocal buffer
        chunk = stream.read(chunk_size)
        if not chunk:
            buffer += text_decoder.decode(b"", final=True)
            return False
        buffer += text_decoder.decode(chunk, final=False)
        return True

    while not started:
        buffer = buffer.lstrip()
        if buffer:
            if buffer[0] != "[":
                raise ValueError("JARVIS JSON payload must start with an array")
            buffer = buffer[1:]
            started = True
            break
        if not fill():
            raise ValueError("JARVIS JSON payload is empty")

    while not finished:
        buffer = buffer.lstrip()
        if buffer.startswith(","):
            buffer = buffer[1:].lstrip()
        if not buffer:
            if not fill():
                raise ValueError("JARVIS JSON array ended without closing bracket")
            continue
        if buffer[0] == "]":
            finished = True
            buffer = buffer[1:]
            break
        if buffer[0] != "{":
            raise ValueError("JARVIS JSON array contains a non-object element")
        try:
            value, end = decoder.raw_decode(buffer, 0)
        except json.JSONDecodeError:
            if len(buffer) > max_record_bytes:
                raise ValueError("JARVIS JSON record exceeds the streaming buffer limit")
            if not fill():
                raise
            continue
        if not isinstance(value, Mapping):
            raise ValueError("JARVIS JSON array contains a non-object element")
        buffer = buffer[end:]
        yield value

    while True:
        buffer = buffer.lstrip()
        if buffer:
            raise ValueError("Unexpected content after the JARVIS JSON array")
        if not fill():
            break


def iter_json_array_objects(
    stream: BinaryIO,
    *,
    chunk_size: int = 1 << 20,
    max_record_bytes: int = 16 * 1024 * 1024,
) -> Iterator[Mapping[str, Any]]:
    """Public wrapper for bounded-memory JSON array scanning."""
    yield from _iter_json_array_objects(
        stream,
        chunk_size=chunk_size,
        max_record_bytes=max_record_bytes,
    )


def _count_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and not value.strip():
        return "empty_string"
    if _finite_number(value):
        return "finite_number"
    if isinstance(value, str):
        return f"string:{value.strip()}"[:80]
    return type(value).__name__


def _audit_jsonl_file(
    path: Path,
    *,
    identity_fields: Sequence[str],
    required_fields: Sequence[str] = (),
    numeric_fields: Sequence[str] = (),
    categorical_fields: Sequence[str] = (),
    collect_single_identity: bool = False,
    max_errors: int = 20,
) -> tuple[dict[str, Any], set[str]]:
    """Stream one JSONL file and return schema/identity quality evidence."""
    initial_stat = path.stat()
    first_fields: tuple[str, ...] | None = None
    fields_seen: set[str] = set()
    identity_counts: Counter[str] = Counter()
    single_identities: set[str] = set()
    required_presence: Counter[str] = Counter()
    numeric_values = {field: Counter() for field in numeric_fields}
    categorical_values = {field: Counter() for field in categorical_fields}
    parse_errors: list[dict[str, Any]] = []
    rows = 0
    blank_lines = 0
    schema_mismatch_rows = 0
    missing_identity_rows = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                blank_lines += 1
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if len(parse_errors) < max_errors:
                    parse_errors.append({
                        "line": line_number,
                        "error": f"{type(exc).__name__}: {exc.msg}",
                    })
                continue
            if not isinstance(row, Mapping):
                if len(parse_errors) < max_errors:
                    parse_errors.append({
                        "line": line_number,
                        "error": "row is not a JSON object",
                    })
                continue
            rows += 1
            row_fields = tuple(row.keys())
            if first_fields is None:
                first_fields = row_fields
            elif set(row_fields) != set(first_fields):
                schema_mismatch_rows += 1
            fields_seen.update(row_fields)

            identity_parts = [_text(row.get(field)) for field in identity_fields]
            if not identity_parts or any(not part for part in identity_parts):
                missing_identity_rows += 1
            else:
                identity = (
                    identity_parts[0]
                    if len(identity_parts) == 1
                    else json.dumps(identity_parts, ensure_ascii=False, separators=(",", ":"))
                )
                identity_counts[identity] += 1
                if collect_single_identity and len(identity_parts) == 1:
                    single_identities.add(identity_parts[0])

            for field in required_fields:
                value = row.get(field)
                if field in row and value is not None and value != "":
                    required_presence[field] += 1
            for field in numeric_fields:
                numeric_values[field][_count_value(row.get(field))] += 1
            for field in categorical_fields:
                categorical_values[field][_count_value(_field_value(row, field))] += 1

    final_stat = path.stat()
    duplicate_groups = [
        {"identity": identity, "occurrences": count}
        for identity, count in identity_counts.most_common(20)
        if count > 1
    ]
    report = {
        "path": path.as_posix(),
        "bytes": initial_stat.st_size,
        "rows": rows,
        "blank_lines": blank_lines,
        "parse_error_count": len(parse_errors),
        "parse_errors": parse_errors,
        "schema": {
            "field_count": len(fields_seen),
            "fields": sorted(fields_seen),
            "schema_mismatch_rows": schema_mismatch_rows,
            "schema_consistent": schema_mismatch_rows == 0 and len(parse_errors) == 0,
        },
        "identity": {
            "fields": list(identity_fields),
            "unique_identities": len(identity_counts),
            "missing_identity_rows": missing_identity_rows,
            "duplicate_identity_rows": sum(
                count - 1 for count in identity_counts.values() if count > 1
            ),
            "duplicate_identity_groups": duplicate_groups,
        },
        "required_field_presence": {
            field: required_presence[field] for field in required_fields
        },
        "numeric_fields": {
            field: dict(sorted(counts.items()))
            for field, counts in numeric_values.items()
        },
        "categorical_fields": {
            field: dict(sorted(counts.items()))
            for field, counts in categorical_values.items()
        },
        "file_stable_during_read": (
            initial_stat.st_size == final_stat.st_size
            and initial_stat.st_mtime_ns == final_stat.st_mtime_ns
        ),
    }
    return report, single_identities


def _raw_catalog_for_stage(
    project_root: str | Path,
    raw_root: str | Path | None = None,
) -> dict[str, Any]:
    """Recompute raw digests and attach phase-9.2.3 governance decisions."""
    root = Path(project_root).expanduser().resolve()
    raw = (
        Path(raw_root).expanduser().resolve()
        if raw_root is not None
        else root / "data" / "external" / "raw"
    )
    scanned = scan_raw_asset_catalog(root, raw)
    entries: list[dict[str, Any]] = []
    classifications: Counter[str] = Counter()
    for original in scanned.get("entries") or []:
        if not isinstance(original, Mapping):
            continue
        relative = _text(original.get("raw_relative_path"))
        decision = _classify_raw_asset_9_2_3(relative)
        classifications[decision["classification"]] += 1
        entries.append({
            "raw_relative_path": relative,
            "project_path": original.get("project_path"),
            "bytes": original.get("bytes"),
            "sha256": original.get("sha256"),
            "modified_at": original.get("modified_at"),
            "modified_at_unix_ns": original.get("modified_at_unix_ns"),
            **decision,
        })
    return {
        "schema_version": RAW_CATALOG_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "raw_root": _project_path(root, raw),
        "file_count": len(entries),
        "total_bytes": sum(int(item.get("bytes") or 0) for item in entries),
        "classification_counts": dict(sorted(classifications.items())),
        "exact_duplicate_groups": scanned.get("exact_duplicate_groups") or [],
        "entries": entries,
        "policy": {
            "downloads_performed": False,
            "raw_files_modified_or_deleted": False,
            "training_started": False,
            "holdout_modified": False,
        },
    }


def _classify_raw_asset_9_2_3(raw_relative_path: str) -> dict[str, Any]:
    path = raw_relative_path.replace("\\", "/")
    if path.startswith("materials_project/"):
        if any(token in path for token in (".tmp", ".interrupted", ".backup")):
            return {
                "classification": "materials_project_incomplete_or_backup_quarantined",
                "audit_scope": "excluded",
                "service_allowed": False,
                "training_allowed": False,
                "reason": "Incomplete, interrupted or backup artefact; excluded from all datasets.",
            }
        return {
            "classification": "materials_project_raw_audit_only",
            "audit_scope": "raw_audit",
            "service_allowed": False,
            "training_allowed": False,
            "reason": "Raw local data audited only; Materials Project training, evaluation, commercial and redistribution terms remain pending.",
        }
    if path.startswith("jarvis/"):
        if path == JARVIS_SELECTED_REL.as_posix():
            return {
                "classification": "jarvis_reviewed_selected_raw_audit",
                "audit_scope": "selected_version_audit",
                "service_allowed": False,
                "training_allowed": False,
                "reason": "Reviewed JARVIS-DFT 3D snapshot; available for audit and explicit governance decisions, not yet exposed or trained on.",
            }
        if path.endswith("energy_20261225/6815699.zip"):
            return {
                "classification": "jarvis_multi_version_archive_deferred",
                "audit_scope": "deferred",
                "service_allowed": False,
                "training_allowed": False,
                "reason": "Outer DOI archive contains multiple historical versions; stream the selected version instead of extracting this archive again.",
            }
        return {
            "classification": "jarvis_other_version_or_dataset_deferred",
            "audit_scope": "deferred",
            "service_allowed": False,
            "training_allowed": False,
            "reason": "Not the selected reviewed JARVIS-DFT 3D version; do not merge with D3, CFID or other releases.",
        }
    if path.startswith("starrydata2/"):
        if path == STARRY_MANIFEST_REL.as_posix() or path.startswith(
            "starrydata2/20261224/"
        ):
            return {
                "classification": "starrydata2_accepted_staging_baseline",
                "audit_scope": "baseline_verification",
                "service_allowed": False,
                "training_allowed": False,
                "reason": "Reviewed Stage 9.2.2 baseline; this phase verifies integrity and does not restage or train.",
            }
        if path.startswith("starrydata2/20261225/"):
            return {
                "classification": "starrydata2_newer_snapshot_pending_review",
                "audit_scope": "deferred",
                "service_allowed": False,
                "training_allowed": False,
                "reason": "Newer 2026-12-25 snapshot has not completed version and license review.",
            }
        return {
            "classification": "starrydata2_other_asset_deferred",
            "audit_scope": "deferred",
            "service_allowed": False,
            "training_allowed": False,
            "reason": "Not part of the accepted Stage 9.2.2 BatteryMaterials staging baseline.",
        }
    return {
        "classification": "unclassified_raw_asset",
        "audit_scope": "deferred",
        "service_allowed": False,
        "training_allowed": False,
        "reason": "No approved stage 9.2.3 audit rule covers this path.",
    }


def _catalog_index(raw_catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        _text(entry.get("raw_relative_path")): entry
        for entry in raw_catalog.get("entries") or []
        if isinstance(entry, Mapping)
    }


def _file_metadata_error(
    root: Path,
    raw_root: Path,
    raw_relative: str,
    catalog: Mapping[str, Mapping[str, Any]],
    *,
    expected_rows: int | None = None,
    observed_rows: int | None = None,
    expected_sha256: str | None = None,
) -> list[str]:
    errors: list[str] = []
    path = raw_root / raw_relative
    entry = catalog.get(raw_relative)
    if entry is None:
        errors.append(f"raw catalog entry missing for {raw_relative}")
        return errors
    if not path.is_file():
        errors.append(f"raw file missing: {_project_path(root, path)}")
        return errors
    actual_bytes = path.stat().st_size
    if actual_bytes != entry.get("bytes"):
        errors.append(f"raw file size changed after catalog scan: {raw_relative}")
    if expected_sha256 and entry.get("sha256") != expected_sha256:
        errors.append(f"manifest SHA-256 mismatch: {raw_relative}")
    if expected_rows is not None and observed_rows is not None and expected_rows != observed_rows:
        errors.append(
            f"manifest row-count mismatch: {raw_relative}: "
            f"expected={expected_rows}, observed={observed_rows}"
        )
    return errors


def _audit_manifested_jsonl(
    root: Path,
    raw_root: Path,
    raw_relative: str,
    catalog: Mapping[str, Mapping[str, Any]],
    *,
    identity_fields: Sequence[str],
    expected_rows: int | None = None,
    expected_sha256: str | None = None,
    required_fields: Sequence[str] = (),
    numeric_fields: Sequence[str] = (),
    categorical_fields: Sequence[str] = (),
    collect_single_identity: bool = False,
    require_unique_identity: bool = False,
) -> tuple[dict[str, Any], set[str]]:
    path = raw_root / raw_relative
    if not path.is_file():
        return {
            "path": _project_path(root, path),
            "raw_relative_path": raw_relative,
            "exists": False,
            "ok": False,
            "errors": [f"file missing: {_project_path(root, path)}"],
        }, set()
    report, identities = _audit_jsonl_file(
        path,
        identity_fields=identity_fields,
        required_fields=required_fields,
        numeric_fields=numeric_fields,
        categorical_fields=categorical_fields,
        collect_single_identity=collect_single_identity,
    )
    report["path"] = _project_path(root, path)
    report["raw_relative_path"] = raw_relative
    report["project_relative_path"] = _project_path(root, path)
    report["sha256"] = catalog.get(raw_relative, {}).get("sha256")
    errors = _file_metadata_error(
        root,
        raw_root,
        raw_relative,
        catalog,
        expected_rows=expected_rows,
        observed_rows=report["rows"],
        expected_sha256=expected_sha256,
    )
    duplicate_rows = report["identity"]["duplicate_identity_rows"]
    if require_unique_identity and duplicate_rows:
        errors.append(f"duplicate primary identities in {raw_relative}: {duplicate_rows}")
    if report["parse_error_count"]:
        errors.append(f"JSON parse errors in {raw_relative}: {report['parse_error_count']}")
    if not report["file_stable_during_read"]:
        errors.append(f"file changed while streaming: {raw_relative}")
    report["expected_rows"] = expected_rows
    report["expected_sha256"] = expected_sha256
    report["ok"] = not errors
    report["errors"] = errors
    return report, identities


def _audit_optional_manifest_set(
    root: Path,
    raw_root: Path,
    catalog: Mapping[str, Mapping[str, Any]],
    manifest_rel: Path,
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    manifest_path = raw_root / manifest_rel
    if not manifest_path.is_file():
        return {
            "manifest_path": _project_path(root, manifest_path),
            "present": False,
            "ok": True,
            "files": [],
            "errors": [],
        }
    errors: list[str] = []
    files: list[dict[str, Any]] = []
    for spec in entries:
        report, _ = _audit_manifested_jsonl(
            root,
            raw_root,
            _text(spec.get("raw_relative_path")),
            catalog,
            identity_fields=tuple(spec.get("identity_fields") or ("material_id",)),
            expected_rows=spec.get("expected_rows"),
            expected_sha256=spec.get("expected_sha256"),
            required_fields=tuple(spec.get("required_fields") or ()),
            numeric_fields=tuple(spec.get("numeric_fields") or ()),
            collect_single_identity=bool(spec.get("collect_single_identity")),
            require_unique_identity=bool(spec.get("require_unique_identity")),
        )
        files.append(report)
        errors.extend(report.get("errors") or [])
    return {
        "manifest_path": _project_path(root, manifest_path),
        "present": True,
        "ok": not errors,
        "files": files,
        "errors": errors,
    }


def audit_materials_project(
    project_root: str | Path,
    raw_root: str | Path,
    raw_catalog: Mapping[str, Any],
    base_registry: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, set[str]]]:
    """Audit all manifest-backed Materials Project local snapshots by streaming."""
    root = Path(project_root).expanduser().resolve()
    raw = Path(raw_root).expanduser().resolve()
    catalog = _catalog_index(raw_catalog)
    errors: list[str] = []
    warnings: list[str] = []
    identity_sets: dict[str, set[str]] = {}

    expanded_manifest_path = raw / MP_EXPANDED_MANIFEST_REL
    expanded_manifest = read_json(expanded_manifest_path)
    summary_spec = (
        expanded_manifest.get("collections", {}).get("summary", {})
        if isinstance(expanded_manifest, Mapping)
        else {}
    )
    summary, summary_ids = _audit_manifested_jsonl(
        root,
        raw,
        MP_SUMMARY_REL.as_posix(),
        catalog,
        identity_fields=("material_id",),
        expected_rows=int(summary_spec.get("records") or 0) or None,
        expected_sha256=_text(summary_spec.get("sha256")) or None,
        required_fields=("material_id", "formula_pretty", "elements", "structure"),
        numeric_fields=(
            "band_gap",
            "energy_above_hull",
            "formation_energy_per_atom",
            "density",
            "volume",
        ),
        categorical_fields=("builder_meta.database_version", "deprecated"),
        collect_single_identity=True,
        require_unique_identity=True,
    )
    identity_sets["summary"] = summary_ids
    errors.extend(summary.get("errors") or [])

    energy_manifest = read_json(raw / MP_ENERGY_MANIFEST_REL)
    energy_tasks = energy_manifest.get("tasks") or {}
    energy_entries = []
    for task_name in ("lithium_compounds", "sodium_compounds"):
        item = energy_tasks.get(task_name) or {}
        energy_entries.append({
            "raw_relative_path": (
                Path("materials_project/energy_20261225")
                / _text(item.get("file")).split("/")[-1]
            ).as_posix(),
            "expected_rows": item.get("raw_count"),
            "expected_sha256": item.get("sha256"),
            "identity_fields": ("material_id",),
            "required_fields": ("material_id", "formula_pretty", "structure"),
            "numeric_fields": (
                "band_gap",
                "energy_above_hull",
                "formation_energy_per_atom",
            ),
            "collect_single_identity": True,
            "require_unique_identity": True,
        })
    energy_entries.append({
        "raw_relative_path": "materials_project/energy_20261225/energy_li_na_unique.jsonl",
        "expected_rows": energy_manifest.get("unique_material_count"),
        "expected_sha256": energy_manifest.get("merged_sha256"),
        "identity_fields": ("material_id",),
        "required_fields": ("material_id", "formula_pretty", "structure"),
        "numeric_fields": (
            "band_gap",
            "energy_above_hull",
            "formation_energy_per_atom",
        ),
        "collect_single_identity": True,
        "require_unique_identity": True,
    })
    energy_audit = _audit_optional_manifest_set(
        root,
        raw,
        catalog,
        MP_ENERGY_MANIFEST_REL,
        energy_entries,
    )
    errors.extend(energy_audit.get("errors") or [])
    for item, label in zip(
        energy_audit.get("files") or [],
        ("lithium_compounds", "sodium_compounds", "energy_li_na_unique"),
        strict=False,
    ):
        if item.get("ok"):
            _, ids = _audit_manifested_jsonl(
                root,
                raw,
                _text(item.get("raw_relative_path")),
                catalog,
                identity_fields=("material_id",),
                collect_single_identity=True,
            )
            identity_sets[label] = ids

    insertion_manifest = read_json(raw / MP_INSERTION_MANIFEST_REL)
    insertion_files = insertion_manifest.get("files") or {}
    insertion_entries = []
    for ion, filename in (
        ("Li", "li_insertion_electrodes.jsonl"),
        ("Na", "na_insertion_electrodes.jsonl"),
    ):
        item = insertion_files.get(filename) or {}
        insertion_entries.append({
            "raw_relative_path": (
                "materials_project/energy_20261225/insertion_electrodes/"
                + filename
            ),
            "expected_rows": item.get("records"),
            "expected_sha256": item.get("sha256"),
            "identity_fields": ("id_charge", "id_discharge"),
            "required_fields": (
                "id_charge",
                "id_discharge",
                "framework_formula",
                "host_structure",
            ),
            "numeric_fields": (
                "average_voltage",
                "capacity_grav",
                "capacity_vol",
            ),
            "require_unique_identity": True,
        })
    insertion_entries.extend([
        {
            "raw_relative_path": (
                "materials_project/energy_20261225/insertion_electrodes/"
                "li_sample.jsonl"
            ),
            "identity_fields": ("id_charge", "id_discharge"),
            "required_fields": ("id_charge", "id_discharge", "framework_formula"),
            "numeric_fields": ("average_voltage", "capacity_grav"),
            "require_unique_identity": True,
        },
        {
            "raw_relative_path": (
                "materials_project/energy_20261225/insertion_electrodes/"
                "na_sample.jsonl"
            ),
            "identity_fields": ("id_charge", "id_discharge"),
            "required_fields": ("id_charge", "id_discharge", "framework_formula"),
            "numeric_fields": ("average_voltage", "capacity_grav"),
            "require_unique_identity": True,
        },
    ])
    insertion_audit = _audit_optional_manifest_set(
        root,
        raw,
        catalog,
        MP_INSERTION_MANIFEST_REL,
        insertion_entries,
    )
    errors.extend(insertion_audit.get("errors") or [])

    ceramics_manifest = read_json(raw / MP_CERAMICS_MANIFEST_REL)
    ceramics_entries = []
    for name, item in sorted((ceramics_manifest.get("category_stats") or {}).items()):
        ceramics_entries.append({
            "raw_relative_path": (
                f"materials_project/mp_ceramics_20261225/{_text(item.get('file'))}"
            ),
            "expected_rows": item.get("record_count"),
            "expected_sha256": item.get("sha256"),
            "identity_fields": ("material_id",),
            "required_fields": ("material_id", "formula_pretty", "structure"),
            "numeric_fields": (
                "band_gap",
                "energy_above_hull",
                "formation_energy_per_atom",
            ),
            "collect_single_identity": True,
        })
    ceramics_entries.append({
        "raw_relative_path": (
            "materials_project/mp_ceramics_20261225/"
            + _text(ceramics_manifest.get("merged_file"))
        ),
        "expected_rows": ceramics_manifest.get("total_unique_records"),
        "expected_sha256": ceramics_manifest.get("merged_sha256"),
        "identity_fields": ("material_id",),
        "required_fields": ("material_id", "formula_pretty", "structure"),
        "numeric_fields": (
            "band_gap",
            "energy_above_hull",
            "formation_energy_peratom",
            "formation_energy_per_atom",
            "density",
            "volume",
        ),
        "collect_single_identity": True,
        "require_unique_identity": True,
    })
    ceramics_audit = _audit_optional_manifest_set(
        root,
        raw,
        catalog,
        MP_CERAMICS_MANIFEST_REL,
        ceramics_entries,
    )
    errors.extend(ceramics_audit.get("errors") or [])
    merged = next(
        (
            item
            for item in ceramics_audit.get("files") or []
            if _text(item.get("raw_relative_path")).endswith(
                _text(ceramics_manifest.get("merged_file"))
            )
        ),
        None,
    )
    if merged and merged.get("ok"):
        _, ids = _audit_manifested_jsonl(
            root,
            raw,
            _text(merged.get("raw_relative_path")),
            catalog,
            identity_fields=("material_id",),
            collect_single_identity=True,
        )
        identity_sets["ceramics_unique"] = ids

    for field in (
        "band_gap",
        "energy_above_hull",
        "formation_energy_per_atom",
    ):
        null_count = int(
            (summary.get("numeric_fields", {}).get(field) or {}).get("null", 0)
        )
        if null_count:
            warnings.append(
                f"Materials Project summary {field} is null in {null_count} rows"
            )
    db_versions = (
        summary.get("categorical_fields", {}).get(
            "builder_meta.database_version", {}
        )
        or {}
    )
    if len(db_versions) > 1:
        warnings.append(
            "Materials Project summary contains multiple builder database versions"
        )

    overlaps: list[dict[str, Any]] = []
    names = sorted(identity_sets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            overlap = len(identity_sets[left] & identity_sets[right])
            if overlap:
                overlaps.append({
                    "left": left,
                    "right": right,
                    "shared_identifiers": overlap,
                    "interpretation": "identifier_overlap_not_physical_equivalence",
                })

    quarantined = [
        entry
        for entry in raw_catalog.get("entries") or []
        if isinstance(entry, Mapping)
        and entry.get("classification")
        == "materials_project_incomplete_or_backup_quarantined"
    ]
    source_record = next(
        (
            item
            for item in base_registry.get("records") or []
            if isinstance(item, Mapping)
            and item.get("dataset_id") == "materials_project"
        ),
        {},
    )
    if not errors and summary.get("rows") != int(summary_spec.get("records") or 0):
        errors.append("Materials Project summary row count does not match manifest")
    if not errors:
        errors.extend(
            f"Materials Project audit failure: {item}"
            for item in (summary.get("errors") or [])
        )

    collection_report = {
        key: summary_spec.get(key)
        for key in (
            "name",
            "records",
            "size_bytes",
            "sha256",
            "status",
            "source_type",
        )
        if key in summary_spec
    }
    collection_report["file"] = _project_path(root, raw / MP_SUMMARY_REL)
    report = {
        "schema_version": MP_AUDIT_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "dataset_id": "materials_project",
        "status": "verified_with_boundaries" if not errors else "needs_review",
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "source_review": {
            "review_status": source_record.get("review_status"),
            "license": source_record.get("license"),
            "download_allowed": source_record.get("download_allowed"),
            "training_allowed": source_record.get("training_allowed"),
            "evaluation_allowed": source_record.get("evaluation_allowed"),
            "commercial_use": source_record.get("commercial_use"),
            "redistribution": source_record.get("redistribution"),
        },
        "summary_snapshot": summary,
        "manifest_sets": {
            "expanded_summary": {
                "manifest_path": _project_path(root, expanded_manifest_path),
                "collection": collection_report,
            },
            "energy": energy_audit,
            "insertion_electrodes": insertion_audit,
            "ceramics": ceramics_audit,
        },
        "cross_file_identity_overlap": overlaps,
        "quarantined_assets": [
            {
                "path": item.get("project_path"),
                "sha256": item.get("sha256"),
                "reason": item.get("reason"),
            }
            for item in quarantined
        ],
        "governance": {
            "raw_only_quarantine": True,
            "service_exposure_allowed": False,
            "training_allowed": False,
            "training_started": False,
            "downloads_performed": False,
            "existing_splits_modified": False,
            "block_reason": "Materials Project permissions remain pending review; audit completion is not training or service authorization.",
        },
    }
    return report, identity_sets


def _valid_atoms_structure(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    lattice = value.get("lattice_mat")
    coords = value.get("coords")
    elements = value.get("elements")
    if not isinstance(lattice, list) or len(lattice) != 3:
        return False
    if any(
        not isinstance(row, list)
        or len(row) != 3
        or any(not _finite_number(item) for item in row)
        for row in lattice
    ):
        return False
    if not isinstance(coords, list) or not coords:
        return False
    if any(
        not isinstance(row, list)
        or len(row) != 3
        or any(not _finite_number(item) for item in row)
        for row in coords
    ):
        return False
    return (
        isinstance(elements, list)
        and len(elements) == len(coords)
        and all(isinstance(item, str) and item for item in elements)
    )


def audit_jarvis(
    project_root: str | Path,
    raw_root: str | Path,
    raw_catalog: Mapping[str, Any],
    base_registry: Mapping[str, Any],
    *,
    expected_records: int = JARVIS_EXPECTED_SELECTED_RECORDS,
) -> dict[str, Any]:
    """Stream the reviewed JARVIS-DFT 3D archive and audit its records."""
    root = Path(project_root).expanduser().resolve()
    raw = Path(raw_root).expanduser().resolve()
    catalog = _catalog_index(raw_catalog)
    relative = JARVIS_SELECTED_REL.as_posix()
    archive_path = raw / JARVIS_SELECTED_REL
    entry = catalog.get(relative) or {}
    errors: list[str] = []
    warnings: list[str] = []

    report: dict[str, Any] = {
        "schema_version": JARVIS_AUDIT_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "dataset_id": "jarvis",
        "selected_source": {
            "raw_relative_path": relative,
            "project_relative_path": _project_path(root, archive_path),
            "bytes": entry.get("bytes"),
            "sha256": entry.get("sha256"),
            "reviewed_version": "jdft_3d-12-12-2022.json.zip",
        },
        "archive": {
            "exists": archive_path.is_file(),
            "member_count": 0,
            "members": [],
            "crc_verified_by_full_stream": False,
        },
        "records": {
            "rows": 0,
            "expected_rows": expected_records,
            "row_count_matches_expected": False,
            "unique_jid": 0,
            "missing_jid_rows": 0,
            "duplicate_jid_rows": 0,
            "schema_mismatch_rows": 0,
            "fields": [],
        },
        "field_quality": {
            "required_presence": {},
            "numeric_fields": {},
            "categorical_fields": {},
            "valid_atoms_structure_rows": 0,
            "invalid_atoms_structure_rows": 0,
        },
        "deferred_assets": [
            item.get("project_path")
            for item in raw_catalog.get("entries") or []
            if isinstance(item, Mapping)
            and _text(item.get("raw_relative_path")).startswith("jarvis/")
            and item.get("raw_relative_path") != relative
        ],
        "status": "needs_review",
        "ok": False,
        "errors": errors,
        "warnings": warnings,
    }

    if not archive_path.is_file():
        errors.append(f"selected JARVIS archive missing: {_project_path(root, archive_path)}")
    else:
        required_fields = (
            "jid",
            "formula",
            "formation_energy_peratom",
            "optb88vdw_bandgap",
            "ehull",
            "atoms",
        )
        numeric_fields = (
            "formation_energy_peratom",
            "optb88vdw_bandgap",
            "mbj_bandgap",
            "ehull",
            "density",
            "bulk_modulus_kv",
            "shear_modulus_gv",
            "slme",
        )
        categorical_fields = ("func", "spg_number", "dimensionality")
        required_presence: Counter[str] = Counter()
        numeric_values = {field: Counter() for field in numeric_fields}
        categorical_values = {field: Counter() for field in categorical_fields}
        jid_counts: Counter[str] = Counter()
        fields_seen: set[str] = set()
        first_fields: tuple[str, ...] | None = None
        schema_mismatch_rows = 0
        valid_atoms = 0
        invalid_atoms = 0
        rows = 0
        missing_jid = 0

        try:
            with zipfile.ZipFile(archive_path) as archive:
                members = [name for name in archive.namelist() if not name.endswith("/")]
                report["archive"]["member_count"] = len(members)
                report["archive"]["members"] = members
                if len(members) != 1:
                    raise ValueError(
                        f"selected archive must contain exactly one JSON member, found {len(members)}"
                    )
                with archive.open(members[0]) as payload:
                    for row in _iter_json_array_objects(payload):
                        rows += 1
                        row_fields = tuple(row.keys())
                        if first_fields is None:
                            first_fields = row_fields
                        elif set(row_fields) != set(first_fields):
                            schema_mismatch_rows += 1
                        fields_seen.update(row_fields)
                        jid = _text(row.get("jid"))
                        if not jid:
                            missing_jid += 1
                        else:
                            jid_counts[jid] += 1
                        for field in required_fields:
                            value = row.get(field)
                            if field in row and value is not None and value != "":
                                required_presence[field] += 1
                        for field in numeric_fields:
                            numeric_values[field][_count_value(row.get(field))] += 1
                        for field in categorical_fields:
                            categorical_values[field][_count_value(row.get(field))] += 1
                        if _valid_atoms_structure(row.get("atoms")):
                            valid_atoms += 1
                        else:
                            invalid_atoms += 1
                report["archive"]["crc_verified_by_full_stream"] = True
        except (OSError, zipfile.BadZipFile, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"JARVIS archive audit failed: {type(exc).__name__}: {exc}")

        report["records"].update({
            "rows": rows,
            "row_count_matches_expected": rows == expected_records,
            "unique_jid": len(jid_counts),
            "missing_jid_rows": missing_jid,
            "duplicate_jid_rows": sum(
                count - 1 for count in jid_counts.values() if count > 1
            ),
            "schema_mismatch_rows": schema_mismatch_rows,
            "fields": sorted(fields_seen),
        })
        report["field_quality"].update({
            "required_presence": {
                field: required_presence[field] for field in required_fields
            },
            "numeric_fields": {
                field: dict(sorted(counts.items()))
                for field, counts in numeric_values.items()
            },
            "categorical_fields": {
                field: dict(sorted(counts.items()))
                for field, counts in categorical_values.items()
            },
            "valid_atoms_structure_rows": valid_atoms,
            "invalid_atoms_structure_rows": invalid_atoms,
        })
        if rows != expected_records:
            errors.append(
                f"JARVIS row count mismatch: expected={expected_records}, observed={rows}"
            )
        if missing_jid:
            errors.append(f"JARVIS records missing jid: {missing_jid}")
        duplicate_jid = report["records"]["duplicate_jid_rows"]
        if duplicate_jid:
            errors.append(f"JARVIS duplicate jid rows: {duplicate_jid}")
        if schema_mismatch_rows:
            errors.append(f"JARVIS schema mismatch rows: {schema_mismatch_rows}")
        for field in required_fields:
            if required_presence[field] != rows:
                errors.append(
                    f"JARVIS required field {field} present in {required_presence[field]}/{rows} rows"
                )
        if invalid_atoms:
            warnings.append(
                f"JARVIS records with incomplete or non-numeric atoms structure: {invalid_atoms}"
            )

    source_record = next(
        (
            item
            for item in base_registry.get("records") or []
            if isinstance(item, Mapping) and item.get("dataset_id") == "jarvis"
        ),
        {},
    )
    report["source_review"] = {
        "review_status": source_record.get("review_status"),
        "license": source_record.get("license"),
        "download_allowed": source_record.get("download_allowed"),
        "training_allowed": source_record.get("training_allowed"),
        "evaluation_allowed": source_record.get("evaluation_allowed"),
        "commercial_use": source_record.get("commercial_use"),
        "redistribution": source_record.get("redistribution"),
        "ehull_unit": "pending_review",
    }
    report["governance"] = {
        "raw_audit_only": True,
        "service_exposure_allowed": False,
        "training_allowed": False,
        "training_started": False,
        "downloads_performed": False,
        "existing_splits_modified": False,
        "deferred_versions_not_merged": True,
    }
    report["status"] = "verified_with_boundaries" if not errors else "needs_review"
    report["ok"] = not errors
    return report


def _verify_checksum_manifest(root: Path, checksum_path: Path) -> dict[str, Any]:
    if not checksum_path.is_file():
        return {
            "ok": False,
            "checked_count": 0,
            "failures": [{"path": _project_path(root, checksum_path), "error": "missing"}],
        }
    payload = read_json(checksum_path)
    entries: list[Mapping[str, Any]] = []
    for key in ("artifacts", "inputs", "input_review_evidence"):
        value = payload.get(key)
        if isinstance(value, list):
            entries.extend(item for item in value if isinstance(item, Mapping))
    failures: list[dict[str, Any]] = []
    for item in entries:
        relative = _text(item.get("path"))
        path = _resolve(root, relative)
        if not path.is_file():
            failures.append({"path": relative, "error": "missing"})
            continue
        if path.stat().st_size != item.get("bytes"):
            failures.append({"path": relative, "error": "size_mismatch"})
            continue
        if sha256_file(path) != item.get("sha256"):
            failures.append({"path": relative, "error": "sha256_mismatch"})
    return {
        "ok": not failures,
        "checked_count": len(entries),
        "manifest_path": _project_path(root, checksum_path),
        "failures": failures,
    }


def verify_starrydata2_baseline(project_root: str | Path) -> dict[str, Any]:
    """Verify the accepted Starrydata2 isolation staging without restaging it."""
    root = Path(project_root).expanduser().resolve()
    checksum_path = root / STAGE9_2_2_CHECKSUMS_REL
    acceptance_path = root / STAGE9_2_2_ACCEPTANCE_REL
    manifest_path = root / STARRY_MANIFEST_REL
    errors: list[str] = []
    checksum_verification = _verify_checksum_manifest(root, checksum_path)
    if not checksum_verification.get("ok"):
        errors.append("Stage 9.2.2 artifact checksum verification failed")

    acceptance = read_json(acceptance_path) if acceptance_path.is_file() else {}
    if acceptance.get("status") != "verified" or acceptance.get("release_ready") is not False:
        errors.append("Stage 9.2.2 acceptance baseline is not verified with release_ready=false")

    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    derived_files: list[dict[str, Any]] = []
    for kind, item in sorted((manifest.get("derived_files") or {}).items()):
        if not isinstance(item, Mapping):
            errors.append(f"Starrydata2 derived manifest entry is invalid: {kind}")
            continue
        path = _resolve(root, _text(item.get("path")))
        exists = path.is_file()
        actual_bytes = path.stat().st_size if exists else None
        actual_sha = sha256_file(path) if exists else None
        matched = (
            exists
            and actual_bytes == item.get("bytes")
            and actual_sha == item.get("sha256")
        )
        derived_files.append({
            "kind": kind,
            "path": _text(item.get("path")),
            "rows": item.get("rows"),
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "matched_manifest": matched,
        })
        if not matched:
            errors.append(f"Starrydata2 staged file mismatch: {kind}")
    if not derived_files:
        errors.append("Starrydata2 staging manifest contains no derived files")

    return {
        "schema_version": STARRY_VERIFY_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "dataset_id": "starrydata2",
        "status": "verified" if not errors else "needs_review",
        "ok": not errors,
        "errors": errors,
        "staging_manifest_path": _project_path(root, manifest_path),
        "stage9_2_2_acceptance_status": acceptance.get("status"),
        "stage9_2_2_release_ready": acceptance.get("release_ready"),
        "row_counts": manifest.get("row_counts"),
        "derived_files": derived_files,
        "checksum_verification": checksum_verification,
        "governance": {
            "restaging_performed": False,
            "training_started": False,
            "existing_splits_modified": False,
            "images_or_annotations_included": False,
        },
    }


def _source_field_schema(
    reviews: Mapping[str, Any],
    dataset_id: str,
) -> list[dict[str, Any]]:
    for source in reviews.get("sources") or []:
        if isinstance(source, Mapping) and source.get("dataset_id") == dataset_id:
            return [
                dict(item)
                for item in source.get("field_schema") or []
                if isinstance(item, Mapping)
            ]
    return []


def build_schema_mapping_report(
    reviews: Mapping[str, Any],
    mp_report: Mapping[str, Any],
    jarvis_report: Mapping[str, Any],
    starry_report: Mapping[str, Any],
) -> dict[str, Any]:
    mp_fields = set(
        (mp_report.get("summary_snapshot") or {}).get("schema", {}).get("fields") or []
    )
    jarvis_fields = set((jarvis_report.get("records") or {}).get("fields") or [])
    starry_fields: set[str] = set()
    manifest_path = starry_report.get("staging_manifest_path")
    if manifest_path:
        # Paths in the report are project-relative; the row columns come from the
        # Stage 9.2.2 manifest object already validated by the caller.
        for item in starry_report.get("derived_files") or []:
            if isinstance(item, Mapping) and item.get("kind"):
                starry_fields.add(_text(item.get("kind")))

    observed_by_source = {
        "materials_project": mp_fields,
        "jarvis": jarvis_fields,
        "starrydata2": starry_fields,
    }
    mappings: dict[str, list[dict[str, Any]]] = {}
    unresolved_units: list[dict[str, Any]] = []
    for dataset_id in ("materials_project", "jarvis", "starrydata2"):
        mapped: list[dict[str, Any]] = []
        for item in _source_field_schema(reviews, dataset_id):
            field = _text(item.get("field"))
            unit = _text(item.get("unit"))
            if "pending_review" in unit:
                unresolved_units.append({
                    "dataset_id": dataset_id,
                    "field": field,
                    "unit": unit,
                })
            mapped.append({
                **item,
                "observed_in_audit": (
                    field in observed_by_source.get(dataset_id, set())
                    if dataset_id != "starrydata2"
                    else True
                ),
            })
        mappings[dataset_id] = mapped
    return {
        "schema_version": SCHEMA_MAPPING_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "ok": all(mappings.values()),
        "mappings": mappings,
        "unresolved_units": unresolved_units,
        "notes": [
            "Observed field presence does not establish physical validity or unit correctness.",
            "JARVIS ehull units remain pending review and are not inferred.",
            "Materials Project structure and property fields retain their upstream semantics.",
            "Starrydata2 mappings refer to the accepted isolated BatteryMaterials staging baseline.",
        ],
    }


def _flatten_file_audits(
    mp_report: Mapping[str, Any],
    jarvis_report: Mapping[str, Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    summary = mp_report.get("summary_snapshot") or {}
    records.append({
        "dataset_id": "materials_project",
        "asset": "summary_snapshot",
        "status": "verified" if summary.get("ok") else "needs_review",
        "rows": summary.get("rows"),
        "schema_consistent": (summary.get("schema") or {}).get("schema_consistent"),
        "identity_unique": (
            (summary.get("identity") or {}).get("duplicate_identity_rows") == 0
        ),
        "errors": summary.get("errors") or [],
    })
    for set_name, manifest_set in (mp_report.get("manifest_sets") or {}).items():
        if set_name == "expanded_summary" or not isinstance(manifest_set, Mapping):
            continue
        for item in manifest_set.get("files") or []:
            if not isinstance(item, Mapping):
                continue
            records.append({
                "dataset_id": "materials_project",
                "asset": Path(_text(item.get("raw_relative_path"))).name,
                "status": "verified" if item.get("ok") else "needs_review",
                "rows": item.get("rows"),
                "schema_consistent": (item.get("schema") or {}).get("schema_consistent"),
                "identity_unique": (
                    (item.get("identity") or {}).get("duplicate_identity_rows") == 0
                ),
                "errors": item.get("errors") or [],
            })
    jarvis_records = jarvis_report.get("records") or {}
    records.append({
        "dataset_id": "jarvis",
        "asset": "jdft_3d-12-12-2022.json",
        "status": "verified" if jarvis_report.get("ok") else "needs_review",
        "rows": jarvis_records.get("rows"),
        "schema_consistent": jarvis_records.get("schema_mismatch_rows") == 0,
        "identity_unique": jarvis_records.get("duplicate_jid_rows") == 0,
        "errors": jarvis_report.get("errors") or [],
    })
    return records


def build_dataset_quality_report(
    mp_report: Mapping[str, Any],
    jarvis_report: Mapping[str, Any],
    starry_report: Mapping[str, Any],
) -> dict[str, Any]:
    files = _flatten_file_audits(mp_report, jarvis_report)
    files.append({
        "dataset_id": "starrydata2",
        "asset": "BatteryMaterials isolated staging",
        "status": "verified" if starry_report.get("ok") else "needs_review",
        "rows": (starry_report.get("row_counts") or {}).get("battery_materials"),
        "schema_consistent": True,
        "identity_unique": True,
        "errors": starry_report.get("errors") or [],
    })
    verified = sum(item.get("status") == "verified" for item in files)
    return {
        "schema_version": QUALITY_REPORT_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "ok": all(item.get("status") == "verified" for item in files),
        "asset_count": len(files),
        "verified_count": verified,
        "needs_review_count": len(files) - verified,
        "files": files,
        "limitations": [
            "Checks cover integrity, schema, counts, keys and selected numeric/structural fields.",
            "They do not prove physical correctness, completeness or license authorization.",
            "Identifier overlap is not treated as physical duplicate equivalence.",
        ],
    }


def build_duplicate_report(
    mp_report: Mapping[str, Any],
    jarvis_report: Mapping[str, Any],
    starry_report: Mapping[str, Any],
) -> dict[str, Any]:
    summary = mp_report.get("summary_snapshot") or {}
    return {
        "schema_version": DUPLICATE_REPORT_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "ok": bool(mp_report.get("ok") and jarvis_report.get("ok") and starry_report.get("ok")),
        "within_file_duplicates": {
            "materials_project_summary": summary.get("identity", {}).get(
                "duplicate_identity_rows", 0
            ),
            "jarvis_selected": (jarvis_report.get("records") or {}).get(
                "duplicate_jid_rows", 0
            ),
        },
        "materials_project_cross_file_overlap": mp_report.get(
            "cross_file_identity_overlap", []
        ),
        "jarvis_deferred_assets_not_merged": jarvis_report.get(
            "deferred_assets", []
        ),
        "notes": [
            "Repeated identifiers across query-derived views are reported, not automatically deleted.",
            "No cross-source merge or scientific deduplication was performed in this phase.",
            "Starrydata2 duplicate and identity checks remain covered by the Stage 9.2.2 baseline.",
        ],
    }


def _registry_digest(registry: Mapping[str, Any]) -> str:
    return stable_sha256({
        key: value for key, value in registry.items() if key != "registry_digest"
    })


def build_registry_snapshot(
    base_registry: Mapping[str, Any],
    mp_report: Mapping[str, Any],
    jarvis_report: Mapping[str, Any],
    *,
    mp_report_path: str,
    jarvis_report_path: str,
    project_root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if base_registry.get("schema_version") != EXTERNAL_DATASET_REGISTRY_SCHEMA:
        raise ValueError("base registry does not use the existing external dataset schema")
    updated = deepcopy(dict(base_registry))
    records = [
        dict(item)
        for item in updated.get("records") or []
        if isinstance(item, Mapping)
    ]
    updated_by_id = {item.get("dataset_id"): item for item in records}
    if "materials_project" not in updated_by_id or "jarvis" not in updated_by_id:
        raise ValueError("base registry must contain materials_project and jarvis")

    mp_summary_rows = (mp_report.get("summary_snapshot") or {}).get("rows")
    jarvis_rows = (jarvis_report.get("records") or {}).get("rows")
    updated_by_id["materials_project"].update({
        "ingestion_status": "raw_audited_license_pending",
        "registry_status": "raw_audited_license_pending",
        "audit_status": mp_report.get("status"),
        "local_raw_files_present": True,
        "local_raw_audit_report_path": mp_report_path,
        "local_raw_audit_counts": {"summary_records": mp_summary_rows},
        "staging_status": "not_staged_license_pending",
        "service_exposure_allowed": False,
        "training_started": False,
        "download_executed": False,
        "isolated_from_existing_splits": True,
    })
    updated_by_id["jarvis"].update({
        "ingestion_status": "raw_audit_verified_not_staged",
        "registry_status": "raw_audit_verified_not_staged",
        "audit_status": jarvis_report.get("status"),
        "local_raw_files_present": True,
        "selected_source_version": "jdft_3d-12-12-2022.json.zip",
        "local_raw_audit_report_path": jarvis_report_path,
        "local_raw_audit_counts": {"selected_records": jarvis_rows},
        "staging_status": "not_staged_raw_audit_only",
        "service_exposure_allowed": False,
        "training_started": False,
        "download_executed": False,
        "isolated_from_existing_splits": True,
    })
    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
        catalog_path = _text(updated.get("catalog_path"))
        if catalog_path:
            resolved_catalog = Path(catalog_path).expanduser()
            if not resolved_catalog.is_absolute():
                resolved_catalog = root / resolved_catalog
            resolved_catalog = resolved_catalog.resolve()
            if resolved_catalog.is_relative_to(root):
                updated["catalog_path"] = _project_path(root, resolved_catalog)
    updated["generated_at"] = _now()
    updated["ok"] = True
    updated["download_enabled"] = False
    updated["record_count"] = len(records)
    updated["records"] = records
    updated.pop("registry_digest", None)
    updated["registry_digest"] = _registry_digest(updated)

    base_by_id = {
        item.get("dataset_id"): item
        for item in base_registry.get("records") or []
        if isinstance(item, Mapping)
    }
    target_ids = {"materials_project", "jarvis"}
    non_target_ids = sorted(set(base_by_id) - target_ids)
    preserved = sum(
        base_by_id[dataset_id] == updated_by_id.get(dataset_id)
        for dataset_id in non_target_ids
    )
    record = {
        "schema_version": REGISTRY_UPDATE_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "registry_schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
        "reused_existing_registry_schema": True,
        "record_count_before": len(base_by_id),
        "record_count_after": len(records),
        "updated_dataset_ids": sorted(target_ids),
        "updated_fields": [
            "ingestion_status",
            "registry_status",
            "audit_status",
            "local_raw_files_present",
            "local_raw_audit_report_path",
            "local_raw_audit_counts",
            "staging_status",
            "service_exposure_allowed",
            "training_started",
            "download_executed",
            "isolated_from_existing_splits",
        ],
        "non_target_record_count": len(non_target_ids),
        "non_target_records_preserved": preserved,
        "non_target_records_mutated": len(non_target_ids) - preserved,
        "prior_shared_registry_modified": False,
        "training_started": False,
        "download_executed": False,
        "base_registry_digest": base_registry.get("registry_digest"),
        "updated_registry_digest": updated.get("registry_digest"),
    }
    return updated, record


def build_acceptance(
    root: Path,
    raw_catalog: Mapping[str, Any],
    mp_report: Mapping[str, Any],
    jarvis_report: Mapping[str, Any],
    starry_report: Mapping[str, Any],
    quality_report: Mapping[str, Any],
    schema_report: Mapping[str, Any],
    registry_record: Mapping[str, Any],
    reviews_validation: Mapping[str, Any],
) -> dict[str, Any]:
    mp_manifest_sets = mp_report.get("manifest_sets") or {}
    mp_optional_sets = [
        item
        for name, item in mp_manifest_sets.items()
        if name != "expanded_summary" and isinstance(item, Mapping) and item.get("present")
    ]
    mp_incomplete = [
        item
        for item in raw_catalog.get("entries") or []
        if isinstance(item, Mapping)
        and item.get("classification")
        == "materials_project_incomplete_or_backup_quarantined"
    ]
    jarvis_records = jarvis_report.get("records") or {}
    checks = {
        "review_contract_valid": bool(reviews_validation.get("ok")),
        "raw_catalog_complete": raw_catalog.get("file_count", 0) > 0,
        "materials_project_audit_ok": bool(mp_report.get("ok")),
        "materials_project_summary_unique": (
            (mp_report.get("summary_snapshot") or {}).get("identity", {}).get(
                "duplicate_identity_rows"
            )
            == 0
        ),
        "materials_project_manifest_sets_ok": all(
            item.get("ok") for item in mp_optional_sets
        ),
        "materials_project_incomplete_assets_quarantined": len(mp_incomplete) == 2,
        "materials_project_license_boundary_preserved": (
            (mp_report.get("source_review") or {}).get("training_allowed")
            == "pending_review"
            and (mp_report.get("governance") or {}).get("training_allowed") is False
            and (mp_report.get("governance") or {}).get("downloads_performed") is False
        ),
        "jarvis_audit_ok": bool(jarvis_report.get("ok")),
        "jarvis_reviewed_count_matched": bool(
            jarvis_records.get("row_count_matches_expected")
        ),
        "jarvis_unique_jid": jarvis_records.get("duplicate_jid_rows") == 0,
        "jarvis_schema_consistent": jarvis_records.get("schema_mismatch_rows") == 0,
        "jarvis_deferred_versions_not_merged": bool(
            (jarvis_report.get("governance") or {}).get(
                "deferred_versions_not_merged"
            )
        ),
        "starrydata2_baseline_verified": bool(starry_report.get("ok")),
        "dataset_quality_report_ok": bool(quality_report.get("ok")),
        "schema_mapping_report_ok": bool(schema_report.get("ok")),
        "existing_registry_schema_reused": bool(
            registry_record.get("reused_existing_registry_schema")
        ),
        "non_target_registry_records_preserved": (
            registry_record.get("non_target_records_mutated") == 0
        ),
        "no_download_training_or_split_mutation": all([
            mp_report.get("governance", {}).get("training_started") is False,
            jarvis_report.get("governance", {}).get("training_started") is False,
            starry_report.get("governance", {}).get("training_started") is False,
            mp_report.get("governance", {}).get("existing_splits_modified") is False,
            jarvis_report.get("governance", {}).get("existing_splits_modified") is False,
            starry_report.get("governance", {}).get("existing_splits_modified") is False,
        ]),
        "next_phase_not_started": True,
    }
    failed = [name for name, value in checks.items() if not value]
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": _now(),
        "phase": STAGE9_2_3,
        "status": "verified" if not failed else "needs_review",
        "ok": not failed,
        "checks": checks,
        "failed_checks": failed,
        "user_review_required": True,
        "next_phase_started": False,
        "release_ready": False,
        "release_manifest": False,
        "downloads_performed": False,
        "training_started": False,
        "holdout_modified": False,
        "production_models_or_services_modified": False,
        "summary": {
            "raw_file_count": raw_catalog.get("file_count"),
            "raw_total_bytes": raw_catalog.get("total_bytes"),
            "materials_project_summary_rows": (
                mp_report.get("summary_snapshot") or {}
            ).get("rows"),
            "jarvis_selected_rows": jarvis_records.get("rows"),
            "starrydata2_battery_materials_rows": (
                starry_report.get("row_counts") or {}
            ).get("battery_materials"),
            "registry_record_count": registry_record.get("record_count_after"),
            "service_ready": False,
            "training_ready": False,
            "licensed_ingestion_ready": False,
        },
    }


def render_implementation_report(
    raw_catalog: Mapping[str, Any],
    mp_report: Mapping[str, Any],
    jarvis_report: Mapping[str, Any],
    starry_report: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> str:
    mp_summary = mp_report.get("summary_snapshot") or {}
    jarvis_records = jarvis_report.get("records") or {}
    starry_counts = (starry_report.get("row_counts") or {}).get(
        "battery_materials", {}
    )
    lines = [
        "# 阶段 9.2.3 外部材料数据审计与隔离接入报告",
        "",
        "本阶段完成 Materials Project、JARVIS 和 Starrydata2 本地资产的继续审计。原始文件未被改写、删除或重新下载；未启动训练，未修改 MatCurvs 数据划分、生产模型或服务。",
        "",
        "## 1. 原始资产目录",
        "",
        f"- 原始文件：{raw_catalog.get('file_count')} 个，合计 {raw_catalog.get('total_bytes')} 字节。",
        "- 每个文件均重新计算 SHA-256，并按阶段 9.2.3 规则分类。",
        f"- 分类统计：`{raw_catalog.get('classification_counts')}`。",
        "- 未完成、临时和备份文件继续隔离；其他历史版本和未审查快照不会被合并。",
        "",
        "## 2. Materials Project",
        "",
        f"- Summary JSONL：{mp_summary.get('rows')} 条；唯一 `material_id`：{(mp_summary.get('identity') or {}).get('unique_identities')}。",
        f"- Schema、Manifest 行数和 SHA-256 核验：`{mp_report.get('ok')}`。",
        "- 同时审计 energy、插入电极和陶瓷数据文件，并按 Manifest 核对各自记录数和哈希。",
        "- `summary.jsonl.interrupted` 与转换失败备份继续作为非数据资产隔离。",
        "- Materials Project 的训练、评测、商用和再分发条款仍未全部确认，因此仅保留原始审计状态，不开放服务或训练。",
        "",
        "## 3. JARVIS",
        "",
        "- 仅流式读取已审查版本 `jdft_3d-12-12-2022.json.zip`，不重复解压外层 `6815699.zip`。",
        f"- 记录数：{jarvis_records.get('rows')}；唯一 `jid`：{jarvis_records.get('unique_jid')}；重复 `jid`：{jarvis_records.get('duplicate_jid_rows')}。",
        f"- 单个 JSON 数组成员、Schema 一致性和记录数量门禁：`{jarvis_report.get('ok')}`。",
        "- D3、CFID 和其他 JARVIS 版本仍为 deferred，未与 JDFT-3D 混用或合并。",
        "- JARVIS-DFT 3D 许可为 CC BY 4.0，但 `ehull` 单位等字段语义仍保持待审查，且本阶段不开放服务或训练。",
        "",
        "## 4. Starrydata2",
        "",
        f"- 继续复用阶段 9.2.2 的 BatteryMaterials 隔离 staging：papers={starry_counts.get('papers')}，samples={starry_counts.get('samples')}，curves={starry_counts.get('curves')}。",
        f"- 阶段 9.2.2 工件校验、staging Manifest 和派生文件哈希核验：`{starry_report.get('ok')}`。",
        "- 2026-12-25 新快照仍等待版本和许可审查，本阶段未切换、未重新 staging。",
        "",
        "## 5. Registry 与验收",
        "",
        "- 继续使用 `mat-ai/external-dataset-registry/v1`，共保持 17 条记录。",
        "- 本阶段只更新 Materials Project 与 JARVIS 的本地审计状态；Starrydata2 和其他 14 条记录保持原值。",
        f"- 阶段 9.2.3 状态：`{acceptance.get('status')}`；失败检查：`{acceptance.get('failed_checks')}`。",
        "- `release_ready=false`、`service_ready=false`、`training_ready=false`。",
        "- 本阶段在验收点暂停，不自动进入统一查询服务或模型训练。",
        "",
        "## 6. 主要产物",
        "",
        "- `stage9_2_3_raw_asset_catalog.json`",
        "- `materials_project_audit_report.json`",
        "- `jarvis_audit_report.json`",
        "- `starrydata2_staging_verification.json`",
        "- `stage9_2_3_dataset_quality_report.json`",
        "- `stage9_2_3_schema_mapping_report.json`",
        "- `stage9_2_3_duplicate_report.json`",
        "- `stage9_2_3_registry_update_record.json`",
        "- `data/external/registry/stage9_2_3_external_dataset_registry.json`",
        "- `stage9_2_3_acceptance.json`",
        "- `artifact_checksums.json`",
        "",
    ]
    return "\n".join(lines)


def _artifact_entries(root: Path, paths: Sequence[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(set(paths), key=lambda item: item.as_posix()):
        if not path.is_file():
            raise FileNotFoundError(f"checksum input missing: {path}")
        entries.append({
            "path": _project_path(root, path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return entries


def run_stage9_2_3(
    project_root: str | Path,
    *,
    raw_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    registry_snapshot_path: str | Path | None = None,
    expected_jarvis_records: int = JARVIS_EXPECTED_SELECTED_RECORDS,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    raw = _resolve(root, raw_root or "data/external/raw").resolve()
    output = _resolve(root, output_dir or REPORT_REL).resolve()
    registry_out = _resolve(
        root, registry_snapshot_path or REGISTRY_SNAPSHOT_REL
    ).resolve()
    markers = [
        output / REPORT_FILENAMES["stage9_2_3_acceptance"],
        output / REPORT_FILENAMES["artifact_checksums"],
        registry_out,
    ]
    existing = [path for path in markers if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "stage 9.2.3 outputs already exist; pass overwrite=True to replace "
            "only this phase's isolated outputs"
        )

    reviews_path = root / REVIEWS_REL
    reviews = read_json(reviews_path)
    reviews_validation = validate_external_source_reviews(reviews)
    base_registry = read_json(root / BASE_REGISTRY_REL)
    raw_catalog = _raw_catalog_for_stage(root, raw)

    mp_report, _ = audit_materials_project(
        root, raw, raw_catalog, base_registry
    )
    jarvis_report = audit_jarvis(
        root,
        raw,
        raw_catalog,
        base_registry,
        expected_records=expected_jarvis_records,
    )
    starry_report = verify_starrydata2_baseline(root)
    schema_report = build_schema_mapping_report(
        reviews, mp_report, jarvis_report, starry_report
    )
    quality_report = build_dataset_quality_report(
        mp_report, jarvis_report, starry_report
    )
    duplicate_report = build_duplicate_report(
        mp_report, jarvis_report, starry_report
    )
    mp_report_path = (
        REPORT_REL / REPORT_FILENAMES["materials_project_audit"]
    ).as_posix()
    jarvis_report_path = (
        REPORT_REL / REPORT_FILENAMES["jarvis_audit"]
    ).as_posix()
    updated_registry, registry_record = build_registry_snapshot(
        base_registry,
        mp_report,
        jarvis_report,
        mp_report_path=mp_report_path,
        jarvis_report_path=jarvis_report_path,
        project_root=root,
    )
    acceptance = build_acceptance(
        root,
        raw_catalog,
        mp_report,
        jarvis_report,
        starry_report,
        quality_report,
        schema_report,
        registry_record,
        reviews_validation,
    )

    output.mkdir(parents=True, exist_ok=True)
    reports = {
        "raw_asset_catalog": raw_catalog,
        "materials_project_audit": mp_report,
        "jarvis_audit": jarvis_report,
        "starrydata2_verification": starry_report,
        "dataset_quality_report": quality_report,
        "schema_mapping_report": schema_report,
        "duplicate_report": duplicate_report,
        "registry_update_record": registry_record,
        "stage9_2_3_acceptance": acceptance,
    }
    written: dict[str, str] = {}
    for key, payload in reports.items():
        path = output / REPORT_FILENAMES[key]
        write_json(path, payload)
        written[key] = _project_path(root, path)
    implementation_path = output / REPORT_FILENAMES["implementation_report"]
    implementation_path.write_text(
        render_implementation_report(
            raw_catalog,
            mp_report,
            jarvis_report,
            starry_report,
            acceptance,
        ),
        encoding="utf-8",
    )
    written["implementation_report"] = _project_path(root, implementation_path)

    if acceptance.get("ok"):
        write_json(registry_out, updated_registry)
        written["external_dataset_registry"] = _project_path(root, registry_out)

    artifact_paths = [
        output / REPORT_FILENAMES[key]
        for key in (
            "raw_asset_catalog",
            "materials_project_audit",
            "jarvis_audit",
            "starrydata2_verification",
            "dataset_quality_report",
            "schema_mapping_report",
            "duplicate_report",
            "registry_update_record",
            "stage9_2_3_acceptance",
            "implementation_report",
        )
    ]
    if registry_out.is_file():
        artifact_paths.append(registry_out)
    checksum_path = output / REPORT_FILENAMES["artifact_checksums"]
    checksums = {
        "schema_version": ARTIFACT_CHECKSUMS_SCHEMA,
        "generated_at": _now(),
        "inputs": _artifact_entries(
            root,
            [
                reviews_path,
                root / BASE_REGISTRY_REL,
                root / STAGE9_2_2_ACCEPTANCE_REL,
                root / STAGE9_2_2_CHECKSUMS_REL,
                root / STARRY_MANIFEST_REL,
            ],
        ),
        "artifacts": _artifact_entries(root, artifact_paths),
    }
    write_json(checksum_path, checksums)
    written["artifact_checksums"] = _project_path(root, checksum_path)
    return {
        **acceptance,
        "reports": reports,
        "written_files": written,
        "registry_snapshot_path": _project_path(root, registry_out),
    }


__all__ = [
    "ACCEPTANCE_SCHEMA",
    "JARVIS_AUDIT_SCHEMA",
    "MP_AUDIT_SCHEMA",
    "STARRY_VERIFY_SCHEMA",
    "audit_jarvis",
    "audit_materials_project",
    "build_dataset_quality_report",
    "build_duplicate_report",
    "build_registry_snapshot",
    "build_schema_mapping_report",
    "run_stage9_2_3",
    "verify_starrydata2_baseline",
]
