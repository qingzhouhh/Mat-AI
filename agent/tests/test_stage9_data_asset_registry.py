from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.asset_registry import (
    EXTERNAL_SOURCE_CATALOG_SCHEMA,
    inventory_local_assets,
    run_stage9_acceptance,
    validate_source_catalog,
    write_stage9_reports,
)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _catalog() -> dict[str, Any]:
    return {
        "schema_version": EXTERNAL_SOURCE_CATALOG_SCHEMA,
        "policy": {"download_enabled": False},
        "sources": [{
            "dataset_id": "materials_project",
            "dataset_name": "Materials Project",
            "source_url": "https://materialsproject.org/",
            "organization": "Materials Project",
            "priority": 1,
            "domain": "materials",
            "task_type": ["crystal_structure", "material_property"],
            "access_controlled": True,
            "license_status": "review_required",
            "ingestion_status": "not_downloaded",
            "fields": ["material_id", "formula"],
        }],
    }


def test_catalog_validation_rejects_implicit_downloads_and_duplicate_ids() -> None:
    payload = _catalog()
    payload["policy"]["download_enabled"] = True
    payload["sources"].append(dict(payload["sources"][0]))
    result = validate_source_catalog(payload)
    assert result["ok"] is False
    assert any("download_enabled=false" in item for item in result["errors"])
    assert any("duplicate dataset_id" in item for item in result["errors"])


def test_inventory_records_digests_manifest_mapping_and_duplicate_identity(tmp_path: Path) -> None:
    dataset = tmp_path / "data" / "datasets"
    dataset.mkdir(parents=True)
    rows_path = dataset / "bandgap_samples.jsonl"
    rows_path.write_text(
        "\n".join([
            json.dumps({"sample_id": "s1", "material_id": "mp-1", "formula": "Si", "unit": "eV"}),
            json.dumps({"sample_id": "s2", "material_id": "mp-1", "formula": "Si", "unit": "eV"}),
        ]) + "\n",
        encoding="utf-8",
    )

    bundle = inventory_local_assets(tmp_path)
    assert bundle["inventory"]["asset_count"] == 1
    asset = bundle["inventory"]["assets"][0]
    assert asset["local_path"] == "data/datasets/bandgap_samples.jsonl"
    assert asset["target_schema"] == "MaterialPropertyRecord"
    assert asset["single_file_sha256"]
    assert asset["record_count"] == 2
    assert asset["license_status"] == "review_required"
    duplicate_row = bundle["duplicate_rows"][0]
    assert duplicate_row["duplicate_identities"][0]["identity_value"] == "mp-1"
    assert duplicate_row["duplicate_identities"][0]["scope"] == "identifier_only_not_physical_equivalence"


def test_stage9_writes_registry_reports_without_downloading(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.json"
    _write(catalog, _catalog())
    dataset = tmp_path / "data" / "datasets"
    dataset.mkdir(parents=True)
    (dataset / "materials.csv").write_text("material_id,formula\nmp-1,Si\n", encoding="utf-8")

    registry_path = tmp_path / "data" / "external" / "registry" / "registry.json"
    output = tmp_path / "data" / "reports" / "stage9"
    report = run_stage9_acceptance(
        tmp_path,
        catalog_path=catalog,
        registry_path=registry_path,
    )
    assert report["downloads_performed"] is False
    assert report["holdout_modified"] is False
    assert report["status"] == "requires_live_dataset"
    assert report["reports"]["dataset_registry_report"]["ok"] is True
    assert report["reports"]["dataset_registry_report"]["records"][0]["download_executed"] is False

    written = write_stage9_reports(report, output, registry_path=registry_path)
    assert set(written) >= {
        "stage9_acceptance",
        "dataset_registry_report",
        "license_audit",
        "dataset_quality_report",
        "duplicate_report",
        "schema_mapping_report",
        "external_dataset_registry",
    }
    assert registry_path.is_file()
    assert (output / "dataset_registry_report.json").is_file()
