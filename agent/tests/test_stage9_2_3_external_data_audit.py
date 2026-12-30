from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import pytest

from matcurvs_patch.data_governance.contracts import read_json, sha256_file, write_json
from matcurvs_patch.data_governance.external_data_audit import (
    ACCEPTANCE_SCHEMA,
    JARVIS_AUDIT_SCHEMA,
    MP_AUDIT_SCHEMA,
    REGISTRY_SNAPSHOT_REL,
    REPORT_REL,
    audit_jarvis,
    audit_materials_project,
    run_stage9_2_3,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, value: object) -> None:
    write_json(path, value)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "records": len(rows),
    }


def _mp_row(material_id: str, formula: str = "LiFePO4") -> dict[str, object]:
    return {
        "material_id": material_id,
        "formula_pretty": formula,
        "elements": ["Fe", "Li", "O", "P"],
        "structure": {"lattice": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]},
        "band_gap": 1.2,
        "energy_above_hull": 0.0,
        "formation_energy_per_atom": -2.1,
        "density": 3.4,
        "volume": 140.0,
        "builder_meta": {"database_version": "2026.09.28"},
        "deprecated": False,
    }


def _jarvis_row(jid: str) -> dict[str, object]:
    return {
        "jid": jid,
        "formula": "TiCuSiAs",
        "formation_energy_peratom": -0.4,
        "optb88vdw_bandgap": 0.0,
        "mbj_bandgap": "na",
        "ehull": 0.04,
        "density": 5.9,
        "bulk_modulus_kv": "na",
        "shear_modulus_gv": "na",
        "slme": "na",
        "func": "OptB88vdW",
        "spg_number": "129",
        "dimensionality": "3D",
        "atoms": {
            "lattice_mat": [[3.5, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 9.4]],
            "coords": [[0.0, 0.0, 0.0], [1.0, 1.0, 2.0]],
            "elements": ["Ti", "As"],
        },
    }


def _write_zip_json_array(path: Path, member: str, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, json.dumps(rows, ensure_ascii=False))


def _write_starry_baseline(root: Path) -> None:
    staging = (
        root
        / "data"
        / "external"
        / "staging"
        / "stage9_2_2"
        / "starrydata2"
        / "data-20261224"
        / "BatteryMaterials"
    )
    staging.mkdir(parents=True, exist_ok=True)
    derived = {}
    for kind, filename, content in (
        ("papers", "BatteryMaterials_papers.csv.gz", b"papers"),
        ("samples", "BatteryMaterials_samples.csv.gz", b"samples"),
        ("curves", "BatteryMaterials_curves.csv.gz", b"curves"),
    ):
        path = staging / filename
        path.write_bytes(content)
        derived[kind] = {
            "path": path.relative_to(root).as_posix(),
            "rows": 1,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(content).hexdigest(),
            "columns": [],
        }
    manifest = {
        "schema_version": "mat-ai/stage9.2.2-starrydata-staging-manifest/v1",
        "phase": "9.2.2",
        "dataset_id": "starrydata2",
        "row_counts": {
            "battery_materials": {"papers": 1, "samples": 1, "curves": 1},
            "full": {"papers": 1, "samples": 1, "curves": 1},
        },
        "derived_files": derived,
    }
    manifest_path = staging / "staging_manifest.json"
    _write_json(manifest_path, manifest)
    acceptance = {
        "schema_version": "mat-ai/stage9.2.2-acceptance/v1",
        "status": "verified",
        "release_ready": False,
    }
    acceptance_path = root / "data" / "reports" / "stage9_2_2" / "stage9_2_2_acceptance.json"
    _write_json(acceptance_path, acceptance)

    checksum_paths = [
        manifest_path,
        acceptance_path,
        *(root / item["path"] for item in derived.values()),
        root / "data" / "external" / "registry" / "stage9_2_2_external_dataset_registry.json",
    ]
    checksums = {
        "schema_version": "mat-ai/stage9.2.2-artifact-checksums/v1",
        "inputs": [],
        "artifacts": [
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in checksum_paths
        ],
    }
    _write_json(
        root / "data" / "reports" / "stage9_2_2" / "artifact_checksums.json",
        checksums,
    )


def _build_fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "project"
    raw = root / "data" / "external" / "raw"
    registry_dir = root / "data" / "external" / "registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        PROJECT_ROOT / "data" / "external" / "registry" / "stage9_2_2_external_dataset_registry.json",
        registry_dir / "stage9_2_2_external_dataset_registry.json",
    )
    _write_starry_baseline(root)

    reviews_dir = root / "configs" / "data_governance"
    reviews_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        PROJECT_ROOT / "configs" / "data_governance" / "external_source_reviews.v1.json",
        reviews_dir / "external_source_reviews.v1.json",
    )

    mp_root = raw / "materials_project"
    summary_path = mp_root / "expanded_20261225" / "summary" / "summary.jsonl"
    summary_rows = [_mp_row("mp-1"), _mp_row("mp-2", "Fe3O4")]
    summary = _write_jsonl(summary_path, summary_rows)
    _write_json(
        mp_root / "expanded_20261225" / "download_manifest_expanded.json",
        {
            "collections": {
                "summary": {
                    "records": summary["records"],
                    "sha256": summary["sha256"],
                }
            }
        },
    )
    (mp_root / "expanded_20261225" / "summary" / "summary.jsonl.interrupted").write_text(
        "{}\n", encoding="utf-8"
    )
    (mp_root / "expanded_20261225" / "summary" / "summary.jsonl.backup").write_text(
        "{}\n", encoding="utf-8"
    )

    lithium_path = mp_root / "energy_20261225" / "lithium_compounds.jsonl"
    sodium_path = mp_root / "energy_20261225" / "sodium_compounds.jsonl"
    energy_path = mp_root / "energy_20261225" / "energy_li_na_unique.jsonl"
    lithium = _write_jsonl(lithium_path, [_mp_row("mp-1")])
    sodium = _write_jsonl(sodium_path, [_mp_row("mp-2", "NaCl")])
    energy = _write_jsonl(energy_path, [_mp_row("mp-1"), _mp_row("mp-2", "NaCl")])
    _write_json(
        mp_root / "energy_20261225" / "download_manifest.json",
        {
            "tasks": {
                "lithium_compounds": {
                    "file": lithium_path.as_posix(),
                    "raw_count": lithium["records"],
                    "sha256": lithium["sha256"],
                },
                "sodium_compounds": {
                    "file": sodium_path.as_posix(),
                    "raw_count": sodium["records"],
                    "sha256": sodium["sha256"],
                },
            },
            "unique_material_count": energy["records"],
            "merged_sha256": energy["sha256"],
        },
    )

    insertion_dir = mp_root / "energy_20261225" / "insertion_electrodes"
    insertion_file_rows = {
        "li_insertion_electrodes.jsonl": {
            "id_charge": "mp-1",
            "id_discharge": "mp-2",
            "framework_formula": "FePO4",
            "host_structure": {},
            "average_voltage": 3.4,
            "capacity_grav": 160.0,
            "capacity_vol": 600.0,
        },
        "na_insertion_electrodes.jsonl": {
            "id_charge": "mp-3",
            "id_discharge": "mp-4",
            "framework_formula": "FePO4",
            "host_structure": {},
            "average_voltage": 3.2,
            "capacity_grav": 150.0,
            "capacity_vol": 550.0,
        },
        "li_sample.jsonl": {
            "id_charge": "mp-5",
            "id_discharge": "mp-6",
            "framework_formula": "FePO4",
            "average_voltage": 3.3,
            "capacity_grav": 155.0,
        },
        "na_sample.jsonl": {
            "id_charge": "mp-7",
            "id_discharge": "mp-8",
            "framework_formula": "FePO4",
            "average_voltage": 3.1,
            "capacity_grav": 145.0,
        },
    }
    insertion_manifest_files: dict[str, object] = {}
    for filename, row in insertion_file_rows.items():
        item = _write_jsonl(insertion_dir / filename, [row])
        if filename.endswith("insertion_electrodes.jsonl"):
            insertion_manifest_files[filename] = item
    _write_json(
        insertion_dir / "download_manifest.json",
        {"files": insertion_manifest_files},
    )

    ceramics_dir = mp_root / "mp_ceramics_20261225"
    oxide = _write_jsonl(ceramics_dir / "oxides.jsonl", [_mp_row("mp-9", "TiO2")])
    merged = _write_jsonl(ceramics_dir / "mp_ceramics_all_unique.jsonl", [_mp_row("mp-9", "TiO2")])
    _write_json(
        ceramics_dir / "download_manifest.json",
        {
            "category_stats": {
                "oxides": {
                    "file": "oxides.jsonl",
                    "record_count": oxide["records"],
                    "sha256": oxide["sha256"],
                }
            },
            "total_unique_records": merged["records"],
            "merged_file": "mp_ceramics_all_unique.jsonl",
            "merged_sha256": merged["sha256"],
        },
    )

    jarvis_path = raw / "jarvis" / "energy_20261225" / "jdft_3d-12-12-2022.json.zip"
    _write_zip_json_array(jarvis_path, "jdft_3d-12-12-2022.json", [_jarvis_row("JVASP-1"), _jarvis_row("JVASP-2")])
    (raw / "jarvis" / "energy_20261225" / "d3-5-16-2021.json.zip").write_bytes(
        b"deferred"
    )
    return root, raw


def test_stage9_2_3_completes_audit_without_mutating_boundaries(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)

    result = run_stage9_2_3(root, expected_jarvis_records=2)

    assert result["ok"] is True
    assert result["status"] == "verified"
    assert result["schema_version"] == ACCEPTANCE_SCHEMA
    assert result["release_ready"] is False
    assert result["downloads_performed"] is False
    assert result["training_started"] is False
    assert result["reports"]["materials_project_audit"]["schema_version"] == MP_AUDIT_SCHEMA
    assert result["reports"]["jarvis_audit"]["schema_version"] == JARVIS_AUDIT_SCHEMA
    assert result["reports"]["materials_project_audit"]["summary_snapshot"]["rows"] == 2
    assert result["reports"]["jarvis_audit"]["records"]["rows"] == 2
    assert result["reports"]["starrydata2_verification"]["ok"] is True
    assert (root / REPORT_REL / "artifact_checksums.json").is_file()
    assert (root / REGISTRY_SNAPSHOT_REL).is_file()

    update = result["reports"]["registry_update_record"]
    assert update["updated_dataset_ids"] == ["jarvis", "materials_project"]
    assert update["non_target_records_mutated"] == 0
    assert update["non_target_records_preserved"] == update["non_target_record_count"]
    registry = read_json(root / REGISTRY_SNAPSHOT_REL)
    records = {item["dataset_id"]: item for item in registry["records"]}
    assert records["materials_project"]["ingestion_status"] == "raw_audited_license_pending"
    assert records["materials_project"]["service_exposure_allowed"] is False
    assert records["jarvis"]["ingestion_status"] == "raw_audit_verified_not_staged"
    assert records["jarvis"]["training_started"] is False
    assert records["starrydata2"]["ingestion_status"] == "staged_isolated_subset"


def test_materials_project_manifest_mismatch_is_reported(tmp_path: Path) -> None:
    root, raw = _build_fixture(tmp_path)
    manifest_path = (
        raw
        / "materials_project"
        / "expanded_20261225"
        / "download_manifest_expanded.json"
    )
    manifest = read_json(manifest_path)
    manifest["collections"]["summary"]["sha256"] = "0" * 64
    _write_json(manifest_path, manifest)
    registry = read_json(
        root
        / "data"
        / "external"
        / "registry"
        / "stage9_2_2_external_dataset_registry.json"
    )

    from matcurvs_patch.data_governance.external_data_audit import (
        _raw_catalog_for_stage,
    )

    catalog = _raw_catalog_for_stage(root, raw)
    report, _ = audit_materials_project(root, raw, catalog, registry)

    assert report["ok"] is False
    assert any("SHA-256 mismatch" in error for error in report["errors"])


def test_jarvis_duplicate_jid_is_rejected(tmp_path: Path) -> None:
    root, raw = _build_fixture(tmp_path)
    jarvis_path = raw / "jarvis" / "energy_20261225" / "jdft_3d-12-12-2022.json.zip"
    _write_zip_json_array(
        jarvis_path,
        "jdft_3d-12-12-2022.json",
        [_jarvis_row("JVASP-1"), _jarvis_row("JVASP-1")],
    )
    registry = read_json(
        root
        / "data"
        / "external"
        / "registry"
        / "stage9_2_2_external_dataset_registry.json"
    )

    from matcurvs_patch.data_governance.external_data_audit import (
        _raw_catalog_for_stage,
    )

    catalog = _raw_catalog_for_stage(root, raw)
    report = audit_jarvis(
        root,
        raw,
        catalog,
        registry,
        expected_records=2,
    )

    assert report["ok"] is False
    assert report["records"]["duplicate_jid_rows"] == 1
    assert any("duplicate jid" in error for error in report["errors"])


def test_stage9_2_3_does_not_overwrite_existing_output(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)
    run_stage9_2_3(root, expected_jarvis_records=2)

    with pytest.raises(FileExistsError, match="stage 9.2.3 outputs already exist"):
        run_stage9_2_3(root, expected_jarvis_records=2)
