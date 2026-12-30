from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import zipfile

import pytest

from matcurvs_patch.data_governance.contracts import sha256_file, write_json
from materials_data_service.acceptance import run_stage9_3
from materials_data_service.contracts import MaterialsDataError
from materials_data_service.service import MaterialsDataService


def _write_gzip_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mp_row(material_id: str, formula: str, band_gap: float) -> dict[str, object]:
    return {
        "material_id": material_id,
        "formula_pretty": formula,
        "chemsys": "Fe-Li-O-P" if formula == "LiFePO4" else "O-Ti",
        "band_gap": band_gap,
        "energy_above_hull": 0.01,
        "formation_energy_per_atom": -2.2,
        "density": 3.5,
        "volume": 120.0,
        "total_magnetization": 0.0,
        "is_stable": False,
        "is_metal": False,
        "symmetry": {"crystal_system": "Orthorhombic", "symbol": "Pnma"},
        "structure": {"@class": "Structure", "lattice": {"a": 10.0}},
        "builder_meta": {"database_version": "2026.09.28"},
    }


def _jarvis_row(jid: str) -> dict[str, object]:
    return {
        "jid": jid,
        "formula": "TiCuSiAs",
        "reference": "mp-12345",
        "func": "OptB88vdW",
        "optb88vdw_bandgap": 0.0,
        "mbj_bandgap": "na",
        "formation_energy_peratom": -0.42762,
        "density": 5.956,
        "bulk_modulus_kv": "na",
        "ehull": 0.0423,
        "slme": "na",
        "spg_number": "129",
        "spg_symbol": "P4/nmm",
        "crys": "tetragonal",
        "dimensionality": "3D-bulk",
        "atoms": {
            "lattice_mat": [
                [3.5, 0.0, 0.0],
                [0.0, 3.5, 0.0],
                [0.0, 0.0, 9.4],
            ],
            "coords": [[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]],
            "elements": ["Ti", "As"],
            "abc": [3.5, 3.5, 9.4],
            "angles": [90.0, 90.0, 90.0],
            "cartesian": True,
        },
    }


def _build_fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "project"
    registry_path = (
        root / "data" / "external" / "registry" / "stage9_2_3_external_dataset_registry.json"
    )
    registry = {
        "schema_version": "mat-ai/external-dataset-registry/v1",
        "registry_digest": "a" * 64,
        "records": [
            {
                "dataset_id": "materials_project",
                "registry_status": "raw_audited_license_pending",
                "license_status": "review_required",
                "license_verified": False,
                "service_exposure_allowed": False,
                "isolated_from_existing_splits": True,
                "local_raw_files_present": True,
                "local_raw_audit_report_path": "data/reports/stage9_2_3/mp.json",
                "version": "MP-test-v1",
            },
            {
                "dataset_id": "jarvis",
                "registry_status": "raw_audit_verified_not_staged",
                "license_status": "public_open",
                "license_verified": True,
                "service_exposure_allowed": False,
                "isolated_from_existing_splits": True,
                "local_raw_files_present": True,
                "local_raw_audit_report_path": "data/reports/stage9_2_3/jarvis.json",
                "version": "JARVIS-test-v1",
            },
            {
                "dataset_id": "starrydata2",
                "registry_status": "staged_isolated_subset",
                "license_status": "public_open",
                "license_verified": True,
                "service_exposure_allowed": False,
                "isolated_from_existing_splits": True,
                "staging_status": "verified",
                "version": "Starry-test-v1",
            },
        ],
    }
    write_json(registry_path, registry)

    mp_path = (
        root
        / "data"
        / "external"
        / "raw"
        / "materials_project"
        / "expanded_20261225"
        / "summary"
        / "summary.jsonl"
    )
    mp_path.parent.mkdir(parents=True, exist_ok=True)
    mp_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in (
                _mp_row("mp-1", "LiFePO4", 1.2),
                _mp_row("mp-2", "TiO2", 2.3),
            )
        ),
        encoding="utf-8",
    )

    jarvis_path = (
        root
        / "data"
        / "external"
        / "raw"
        / "jarvis"
        / "energy_20261225"
        / "jdft_3d-12-12-2022.json.zip"
    )
    jarvis_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(jarvis_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "jdft_3d-12-12-2022.json",
            json.dumps([
                _jarvis_row("JVASP-1"),
                {**_jarvis_row("JVASP-2"), "formula": "DyB6"},
            ]),
        )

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
    _write_gzip_csv(
        staging / "BatteryMaterials_papers.csv.gz",
        ["SID", "DOI", "title", "container_title", "issued"],
        [{
            "SID": "10",
            "DOI": "10.1000/test",
            "title": "Test paper",
            "container_title": "Test journal",
            "issued": "2026",
        }],
    )
    sample_info = json.dumps({
        "Cathode active material": {"category": "S|Sulfur", "comment": "test"},
    })
    _write_gzip_csv(
        staging / "BatteryMaterials_samples.csv.gz",
        [
            "sample_name",
            "sample_id",
            "composition",
            "composition_details",
            "SID",
            "DOI",
            "sample_info",
        ],
        [{
            "sample_name": "sample-one",
            "sample_id": "1",
            "composition": "Li|S",
            "composition_details": "test sample",
            "SID": "10",
            "DOI": "10.1000/test",
            "sample_info": sample_info,
        }],
    )
    curve_fields = [
        "SID",
        "DOI",
        "composition",
        "sample_id",
        "figure_id",
        "figure_name",
        "prop_x",
        "prop_y",
        "unit_x",
        "unit_y",
        "x",
        "y",
    ]
    _write_gzip_csv(
        staging / "BatteryMaterials_curves.csv.gz",
        curve_fields,
        [
            {
                "SID": "10",
                "DOI": "10.1000/test",
                "composition": "Li|S",
                "sample_id": "1",
                "figure_id": "20",
                "figure_name": "rate",
                "prop_x": "C rate",
                "prop_y": "Discharge capacity",
                "unit_x": "-",
                "unit_y": "A*s/kg",
                "x": "[0.2, 0.5]",
                "y": "[100, 90]",
            },
            {
                "SID": "10",
                "DOI": "10.1000/test",
                "composition": "Li|S",
                "sample_id": "1",
                "figure_id": "21",
                "figure_name": "single",
                "prop_x": "C rate",
                "prop_y": "Discharge capacity",
                "unit_x": "-",
                "unit_y": "A*s/kg",
                "x": "[0.1]",
                "y": "[95]",
            },
        ],
    )
    write_json(
        staging / "staging_manifest.json",
        {
            "schema_version": "mat-ai/stage9.2.2-starrydata-staging-manifest/v1",
            "dataset_id": "starrydata2",
        },
    )
    return root, registry_path


def _service(root: Path, *, mode: str, cached: bool = True) -> MaterialsDataService:
    return MaterialsDataService(
        project_root=root,
        access_mode=mode,
        use_index_cache=cached,
    )


def test_production_access_is_fail_closed_without_reading_assets(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)
    service = _service(root, mode="production", cached=True)

    mp_response = service.query_material("mp-1")
    jarvis_response = service.query_material("JVASP-1")
    curve_response = service.query_experimental_curves("10:1")

    for response in (mp_response, jarvis_response, curve_response):
        assert response["ok"] is False
        assert response["status"] == "blocked_by_access_policy"
        assert response["records"] == []
        assert response["provenance"]["external_data_exposed_as_production"] is False
    assert not (root / "data" / "external" / "derived" / "stage9_3").exists()


def test_local_audit_materials_project_properties_and_structure(tmp_path: Path) -> None:
    root, registry_path = _build_fixture(tmp_path)
    registry_before = sha256_file(registry_path)
    service = _service(root, mode="local_audit", cached=True)

    response = service.query_material("mp-1", trace_id="trace-mp")
    assert response["ok"] is True
    assert response["status"] == "ok"
    assert response["trace_id"] == "trace-mp"
    assert response["records"][0]["material_id"] == "mp-1"
    assert response["records"][0]["details"]["formula"] == "LiFePO4"
    assert any("local_audit_only" in item for item in response["warnings"])
    assert str(root) not in json.dumps(response, ensure_ascii=False)

    props = service.get_material_properties("mp-1", properties=["band_gap", "density"])
    assert props["status"] == "ok"
    values = {item["property"]: item for item in props["records"]}
    assert values["band_gap"]["value"] == 1.2
    assert values["band_gap"]["unit"] == "eV"
    assert values["density"]["value"] == 3.5
    assert values["density"]["unit"] == "g/cm^3"

    structure = service.get_crystal_structure("mp-1")
    assert structure["status"] == "ok"
    assert structure["records"][0]["property"] == "structure"
    assert structure["records"][0]["structure"]["@class"] == "Structure"
    assert (root / "data" / "external" / "derived" / "stage9_3" / "materials_project_summary_index.sqlite").is_file()
    assert sha256_file(registry_path) == registry_before


def test_local_audit_jarvis_preserves_pending_unit_and_structure(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)
    service = _service(root, mode="local_audit", cached=True)

    response = service.query_material("JVASP-1", trace_id="trace-jarvis")
    assert response["status"] == "ok"
    record = response["records"][0]
    assert record["source"] == "jarvis"
    assert record["calculation_method"] == "OptB88vdW"
    assert record["details"]["reference"] == "mp-12345"
    assert any("not_merged_identity" in item for item in record["warnings"])

    props = service.get_material_properties(
        "JVASP-1",
        properties=["optb88vdw_bandgap", "ehull"],
    )
    by_name = {item["property"]: item for item in props["records"]}
    assert by_name["optb88vdw_bandgap"]["unit"] == "eV"
    assert by_name["optb88vdw_bandgap"]["value"] == 0.0
    assert by_name["ehull"]["value"] is None
    assert by_name["ehull"]["unit"] == "pending_review"
    assert "unit_semantics_pending_review" in by_name["ehull"]["warnings"]

    structure = service.get_crystal_structure("JVASP-1", source="jarvis")
    normalized = structure["records"][0]["structure"]
    assert normalized["coordinate_mode"] == "cartesian"
    assert normalized["coordinate_unit"] == "angstrom"
    assert normalized["sites"][0]["element"] == "Ti"
    assert normalized["sites"][0]["coordinates"] == [1.0, 1.5, 2.0]
    assert normalized["lattice_parameters"]["abc"] == [3.5, 3.5, 9.4]
    assert (root / "data" / "external" / "derived" / "stage9_3" / "jarvis_jdft3d_record_cache.sqlite").is_file()


def test_starrydata2_material_and_curve_queries_join_metadata(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)
    service = _service(root, mode="local_audit", cached=False)

    material = service.query_material("10:1")
    assert material["status"] == "ok"
    material_record = material["records"][0]
    assert material_record["material_id"] == "10:1"
    assert material_record["experimental_conditions"]["Cathode active material"]["category"] == "S|Sulfur"
    assert material_record["details"]["paper"]["DOI"] == "10.1000/test"
    assert "composition_is_source_token_not_stoichiometric_formula" in material_record["warnings"]

    curves = service.query_experimental_curves(
        "10:1",
        property="Discharge",
        limit=2,
        trace_id="trace-curves",
    )
    assert curves["status"] == "ok"
    assert len(curves["records"]) == 2
    assert curves["metadata"]["sources"]["starrydata2"]["total_matched_curves"] == 2
    first = curves["records"][0]
    assert first["unit"] == "A*s/kg"
    assert first["details"]["axes"]["x"]["name"] == "C rate"
    assert first["details"]["axes"]["y"]["values"] == [100, 90]
    assert first["details"]["paper"]["title"] == "Test paper"
    assert first["details"]["curve_id"].startswith("starrydata2:10:1:")
    assert any("fewer_than_two_points" in item for item in curves["records"][1]["warnings"])


def test_cross_source_comparison_refuses_to_invent_scalar_from_curve(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)
    service = _service(root, mode="local_audit", cached=False)

    response = service.compare_computed_and_experimental(
        "mp-1",
        "10:1",
        "band_gap",
        experimental_property="Discharge capacity",
    )

    assert response["ok"] is True
    assert response["status"] == "needs_review"
    comparison = response["metadata"]["comparison"]
    assert comparison["comparable"] is False
    assert comparison["reason"] == "experimental_records_are_curves_not_scalar_values"
    assert "experimental_records_are_curves_not_scalar_values" in comparison["reason"]
    assert response["records"][0]["source"] == "materials_project"
    assert response["records"][-1]["source"] == "starrydata2"


def test_index_is_rebuilt_when_source_file_changes(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)
    service_one = _service(root, mode="local_audit", cached=True)
    assert service_one.query_material("mp-1")["status"] == "ok"
    mp_path = service_one.materials_project_summary_path
    with mp_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_mp_row("mp-3", "SiO2", 5.0)) + "\n")

    service_two = _service(root, mode="local_audit", cached=True)
    response = service_two.query_material("mp-3")
    assert response["status"] == "ok"
    assert response["records"][0]["material_id"] == "mp-3"


def test_invalid_requests_return_structured_errors(tmp_path: Path) -> None:
    root, _ = _build_fixture(tmp_path)
    service = _service(root, mode="local_audit", cached=False)

    with pytest.raises(MaterialsDataError) as caught:
        service.query_material("   ")
    assert caught.value.code == "invalid_material_query"

    with pytest.raises(MaterialsDataError) as caught:
        service.query_material("mp-1", limit=0)
    assert caught.value.code == "invalid_limit"


def test_stage9_3_acceptance_closes_local_checks_without_exposing_service(
    tmp_path: Path,
) -> None:
    root, registry_path = _build_fixture(tmp_path)
    registry_before = sha256_file(registry_path)

    result = run_stage9_3(root)

    assert result["ok"] is True
    assert result["status"] == "verified_with_access_boundary"
    assert result["failed_checks"] == []
    assert result["service_ready"] is False
    assert result["licensed_ingestion_ready"] is False
    assert result["training_ready"] is False
    assert result["production_exposure"] is False
    assert result["release_ready"] is False
    assert result["downloads_performed"] is False
    assert result["training_started"] is False
    assert result["checks"]["production_access_blocked"] is True
    assert result["checks"]["jarvis_pending_ehull_not_normalized"] is True
    assert result["checks"]["comparison_requires_metric_selection"] is True
    assert sha256_file(registry_path) == registry_before
    output = root / "data" / "reports" / "stage9_3"
    assert (output / "stage9_3_acceptance.json").is_file()
    assert (output / "stage9_3_query_probe.json").is_file()
    assert (output / "stage9_3_implementation_report.md").is_file()
