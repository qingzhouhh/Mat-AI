from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from matcurvs_patch.data_governance.asset_registry import (
    EXTERNAL_DATASET_REGISTRY_SCHEMA,
)
from matcurvs_patch.data_governance.external_staging import (
    STARRY_STAGING_MANIFEST_SCHEMA,
    build_registry_snapshot,
    extract_starrydata2_battery_subset,
    install_starry_staging,
    scan_raw_asset_catalog,
    verify_raw_files_unchanged,
    verify_staged_files,
)


PAPER_FIELDS = ["SID", "DOI", "title", "project_names", "extra"]
SAMPLE_FIELDS = ["SID", "sample_id", "composition", "DOI", "sample_info", "extra"]
CURVE_FIELDS = [
    "SID",
    "DOI",
    "sample_id",
    "figure_id",
    "figure_name",
    "prop_x",
    "prop_y",
    "unit_x",
    "unit_y",
    "x",
    "y",
    "project_names",
    "extra",
]


def _json_array(values: list[str]) -> str:
    return json.dumps(values, separators=(",", ":"))


def _write_gzip_csv(
    path: Path,
    fields: list[str],
    rows: list[dict[str, str]],
) -> dict[str, object]:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = gzip.compress(buffer.getvalue().encode("utf-8"), mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "filename": path.name,
        "rows": len(rows),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _build_fixture(
    tmp_path: Path,
    *,
    duplicate_curve_identity: bool = False,
) -> tuple[Path, Path]:
    root = tmp_path / "project"
    raw = root / "data" / "external" / "raw"
    release = raw / "starrydata2" / "20261224"

    papers = [
        {
            "SID": "P1",
            "DOI": "10.1000/p1",
            "title": "Battery paper",
            "project_names": _json_array(["BatteryMaterials"]),
            "extra": "keep-paper",
        },
        {
            "SID": "P2",
            "DOI": "10.1000/p2",
            "title": "Other paper",
            "project_names": _json_array(["OtherProject"]),
            "extra": "keep-other-paper",
        },
    ]
    samples = [
        {
            "SID": "P1",
            "sample_id": "sample-a",
            "composition": "LiFePO4",
            "DOI": "10.1000/p1",
            "sample_info": "{}",
            "extra": "keep-sample",
        },
        {
            "SID": "P2",
            "sample_id": "sample-a",
            "composition": "Fe3O4",
            "DOI": "10.1000/p2",
            "sample_info": "{}",
            "extra": "same-sample-id-different-sid",
        },
    ]
    second_figure = "fig-1" if duplicate_curve_identity else "fig-2"
    second_prop = (
        "Voltage"
        if duplicate_curve_identity
        else "Current"
    )
    curves = [
        {
            "SID": "P1",
            "DOI": "10.1000/p1",
            "sample_id": "sample-a",
            "figure_id": "fig-1",
            "figure_name": "Figure 1",
            "prop_x": "Voltage",
            "prop_y": "Capacity",
            "unit_x": "V",
            "unit_y": "mAh g-1",
            "x": "[0.0, 1.0]",
            "y": "[2.0, 3.0]",
            "project_names": _json_array(["BatteryMaterials"]),
            "extra": "keep-curve-1",
        },
        {
            "SID": "P1",
            "DOI": "10.1000/p1",
            "sample_id": "sample-a",
            "figure_id": second_figure,
            "figure_name": "Figure 1",
            "prop_x": second_prop,
            "prop_y": "Capacity",
            "unit_x": "V",
            "unit_y": "mAh g-1",
            "x": "[0.2]",
            "y": "[1.0]",
            "project_names": _json_array(["BatteryMaterials"]),
            "extra": "short-but-preserved",
        },
        {
            "SID": "P2",
            "DOI": "10.1000/p2",
            "sample_id": "sample-a",
            "figure_id": "fig-other",
            "figure_name": "Figure X",
            "prop_x": "Voltage",
            "prop_y": "Capacity",
            "unit_x": "V",
            "unit_y": "mAh g-1",
            "x": "[0.0, 1.0]",
            "y": "[4.0, 5.0]",
            "project_names": _json_array(["OtherProject"]),
            "extra": "do-not-stage",
        },
    ]

    full = {
        "papers": _write_gzip_csv(
            release / "all_papers.csv.gz", PAPER_FIELDS, papers
        ),
        "samples": _write_gzip_csv(
            release / "all_samples.csv.gz", SAMPLE_FIELDS, samples
        ),
        "curves": _write_gzip_csv(
            release / "all_curves.csv.gz", CURVE_FIELDS, curves
        ),
    }
    project = {
        "papers": {
            "filename": "BatteryMaterials_papers.csv.gz",
            "rows": 1,
            "bytes": 1,
            "sha256": "0" * 64,
        },
        "samples": {
            "filename": "BatteryMaterials_samples.csv.gz",
            "rows": 1,
            "bytes": 1,
            "sha256": "0" * 64,
        },
        "curves": {
            "filename": "BatteryMaterials_curves.csv.gz",
            "rows": 2,
            "bytes": 1,
            "sha256": "0" * 64,
        },
    }
    manifest = {
        "db_snapshot": "2026-12-25 02:00:02 UTC+0900 (JST)",
        "all_data": full,
        "projects": {"BatteryMaterials": project},
    }
    manifest_path = raw / "starrydata2" / "20261219" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for relative, content in {
        "materials_project/energy_20261225/summary.jsonl": b"pending-terms\n",
        "materials_project/energy_20261225/summary.jsonl.interrupted": b"partial\n",
        "jarvis/energy_20261225/6815699.zip": b"mixed-versions\n",
        "jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip": b"reviewed-not-selected\n",
        "starrydata2/20261225/archive.zip": b"newer-snapshot\n",
        "starrydata2/20261224/all_curves.csv": b"expanded-local-copy\n",
        "starrydata2/20261224/readme": b"local-note\n",
        "unclassified/unknown.bin": b"unknown\n",
    }.items():
        path = raw / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    return root, raw


def _entries_by_raw_path(catalog: dict) -> dict[str, dict]:
    return {
        entry["raw_relative_path"]: entry
        for entry in catalog["entries"]
    }


def test_scan_classifies_all_raw_files_and_preserves_unreviewed_assets(
    tmp_path: Path,
) -> None:
    root, raw = _build_fixture(tmp_path)
    before = {
        path.relative_to(raw).as_posix(): path.read_bytes()
        for path in raw.rglob("*")
        if path.is_file()
    }

    catalog = scan_raw_asset_catalog(root, raw)
    entries = _entries_by_raw_path(catalog)

    assert catalog["file_count"] == 12
    assert catalog["used_file_count"] == 4
    assert entries["starrydata2/20261219/manifest.json"]["classification"] == (
        "official_manifest_for_reviewed_release"
    )
    assert entries["starrydata2/20261224/all_curves.csv.gz"]["used_in_stage9_2_2"]
    assert entries["materials_project/energy_20261225/summary.jsonl.interrupted"][
        "classification"
    ] == "incomplete_or_backup"
    assert entries["materials_project/energy_20261225/summary.jsonl"][
        "classification"
    ] == "blocked_pending_materials_project_terms"
    assert entries["jarvis/energy_20261225/6815699.zip"]["classification"] == (
        "jarvis_doi_archive_not_selected"
    )
    assert entries["jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip"][
        "classification"
    ] == "reviewed_jarvis_dft3d_not_selected"
    assert entries["starrydata2/20261225/archive.zip"]["classification"] == (
        "newer_snapshot_pending_version_review"
    )
    assert entries["starrydata2/20261224/all_curves.csv"]["classification"] == (
        "expanded_duplicate_view_not_used"
    )
    assert entries["starrydata2/20261224/readme"]["classification"] == (
        "local_note_not_source"
    )

    assert verify_raw_files_unchanged(root, catalog)["ok"] is True
    after = {
        path.relative_to(raw).as_posix(): path.read_bytes()
        for path in raw.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_raw_verification_detects_changed_timestamp(tmp_path: Path) -> None:
    root, raw = _build_fixture(tmp_path)
    catalog = scan_raw_asset_catalog(root, raw)
    path = raw / "materials_project/energy_20261225/summary.jsonl"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    verification = verify_raw_files_unchanged(root, catalog)

    assert verification["ok"] is False
    assert verification["failures"][0]["error"] == "mtime_changed"


def test_extracts_battery_subset_with_composite_key_and_preserves_short_curve(
    tmp_path: Path,
) -> None:
    root, raw = _build_fixture(tmp_path)
    work = tmp_path / "work"

    extraction = extract_starrydata2_battery_subset(root, raw, work)
    manifest = extraction["manifest"]
    quality = extraction["quality_report"]
    identity = extraction["identity_report"]

    assert manifest["schema_version"] == STARRY_STAGING_MANIFEST_SCHEMA
    assert manifest["row_counts"]["full"] == {
        "papers": 2,
        "samples": 2,
        "curves": 3,
    }
    assert manifest["row_counts"]["battery_materials"] == {
        "papers": 1,
        "samples": 1,
        "curves": 2,
    }
    assert identity["composite_sample_key"] == ["SID", "sample_id"]
    assert identity["metrics"]["unique_composite_sample_keys"] == 1
    assert identity["metrics"]["sample_id_values_with_multiple_sids"] == 1
    assert identity["join_coverage"] == {
        "curve_to_paper": 1.0,
        "curve_to_sample": 1.0,
    }
    assert quality["status"] == "verified_with_warnings"
    assert quality["curve_validation"][
        "subset_curves_with_fewer_than_two_points"
    ] == 1
    assert any("fewer than 2 points" in warning for warning in quality["warnings"])
    assert manifest["governance"]["downloads_performed_by_pipeline"] is False
    assert manifest["governance"]["training_started"] is False
    assert manifest["governance"]["holdout_modified"] is False
    assert manifest["governance"]["images_included"] is False
    assert manifest["governance"]["standalone_annotations_included"] is False
    assert set(manifest["exclusions"]) >= {
        "raw paper images",
        "standalone manual annotations",
        "Materials Project raw files",
        "JARVIS raw files",
    }

    install = install_starry_staging(root, extraction)
    assert len(install["files"]) == 6
    verification = verify_staged_files(root, extraction)
    assert verification["ok"] is True
    assert verification["checked_count"] == 6
    staged_manifest = (
        root
        / "data"
        / "external"
        / "staging"
        / "stage9_2_2"
        / "starrydata2"
        / "data-20261224"
        / "BatteryMaterials"
        / "staging_manifest.json"
    )
    assert json.loads(staged_manifest.read_text(encoding="utf-8")) == manifest


def test_duplicate_extended_curve_identity_is_rejected(tmp_path: Path) -> None:
    root, raw = _build_fixture(tmp_path, duplicate_curve_identity=True)

    with pytest.raises(ValueError, match="share the extended curve identity"):
        extract_starrydata2_battery_subset(root, raw, tmp_path / "work")


def test_registry_snapshot_updates_only_starrydata2(tmp_path: Path) -> None:
    root, raw = _build_fixture(tmp_path)
    extraction = extract_starrydata2_battery_subset(root, raw, tmp_path / "work")
    base = {
        "schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
        "generated_at": "before",
        "records": [
            {
                "dataset_id": "starrydata2",
                "download_executed": False,
                "training_started": False,
            },
            {"dataset_id": "other_dataset", "keep": "unchanged"},
        ],
        "registry_digest": "old",
    }

    updated, record = build_registry_snapshot(
        base,
        extraction["manifest"],
        staging_manifest_path=(
            "data/external/staging/stage9_2_2/starrydata2/"
            "data-20261224/BatteryMaterials/staging_manifest.json"
        ),
    )

    starry = next(item for item in updated["records"] if item["dataset_id"] == "starrydata2")
    other = next(item for item in updated["records"] if item["dataset_id"] == "other_dataset")
    assert updated["schema_version"] == EXTERNAL_DATASET_REGISTRY_SCHEMA
    assert starry["ingestion_status"] == "staged_isolated_subset"
    assert starry["training_started"] is False
    assert starry["download_executed"] is False
    assert starry["isolated_from_existing_splits"] is True
    assert other == {"dataset_id": "other_dataset", "keep": "unchanged"}
    assert record["updated_dataset_ids"] == ["starrydata2"]
    assert record["non_target_records_mutated"] == 0
    assert record["prior_shared_registry_modified"] is False


def test_tampered_staged_curve_fails_digest_verification(tmp_path: Path) -> None:
    root, raw = _build_fixture(tmp_path)
    extraction = extract_starrydata2_battery_subset(root, raw, tmp_path / "work")
    install_starry_staging(root, extraction)
    curve_path = Path(extraction["installed_dir"]) / "BatteryMaterials_curves.csv.gz"
    curve_path.write_bytes(curve_path.read_bytes() + b"tampered")

    verification = verify_staged_files(root, extraction)

    assert verification["ok"] is False
    assert any(
        failure["error"] == "digest_or_size_mismatch"
        for failure in verification["failures"]
    )
