from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import zipfile

import pytest

from materials_data_service.entity_alignment import (
    align_material_candidates,
    assess_candidate_pair,
    candidate_from_source_record,
    normalize_formula_identity,
)
from materials_data_service.service import MaterialsDataService
from materials_data_service.unit_comparison import (
    assess_property_comparability,
    compare_quantities,
    convert_value,
    normalize_unit,
)
from mcp_servers import materials_data_tools


def _write_gzip_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mp_row(
    material_id: str,
    formula: str,
    *,
    space_group: str,
    crystal_system: str,
    abc: list[float],
    angles: list[float],
    band_gap: float,
) -> dict[str, object]:
    return {
        "material_id": material_id,
        "formula_pretty": formula,
        "chemsys": "-".join(sorted(normalize_formula_identity(formula)["elements"])),
        "band_gap": band_gap,
        "energy_above_hull": 0.0,
        "formation_energy_per_atom": -2.5,
        "density": 3.6,
        "volume": 280.0,
        "is_stable": True,
        "is_metal": False,
        "symmetry": {
            "crystal_system": crystal_system,
            "symbol": space_group,
            "number": 62 if space_group == "Pnma" else 14,
        },
        "structure": {
            "@class": "Structure",
            "lattice": {
                "a": abc[0],
                "b": abc[1],
                "c": abc[2],
                "alpha": angles[0],
                "beta": angles[1],
                "gamma": angles[2],
                "volume": 280.0,
            },
        },
        "builder_meta": {"database_version": "2026.09.28"},
    }


def _jarvis_row(
    jid: str,
    formula: str,
    *,
    space_group: str,
    crystal_system: str,
    abc: list[float],
    angles: list[float],
    reference: str | None = None,
    band_gap: float = 3.1,
) -> dict[str, object]:
    return {
        "jid": jid,
        "formula": formula,
        "reference": reference,
        "func": "OptB88vdW",
        "optb88vdw_bandgap": band_gap,
        "mbj_bandgap": band_gap + 0.2,
        "hse_gap": "na",
        "formation_energy_peratom": -2.4,
        "density": 3.55,
        "ehull": 0.012,
        "nat": 24,
        "spg_number": "62" if space_group == "Pnma" else "14",
        "spg_symbol": space_group,
        "crys": crystal_system,
        "dimensionality": "3D-bulk",
        "atoms": {
            "lattice_mat": [[abc[0], 0.0, 0.0], [0.0, abc[1], 0.0], [0.0, 0.0, abc[2]]],
            "coords": [[0.0, 0.0, 0.0]],
            "elements": ["Li"],
            "abc": abc,
            "angles": angles,
            "cartesian": True,
        },
    }


def _build_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    registry_path = (
        root
        / "data"
        / "external"
        / "registry"
        / "stage9_2_3_external_dataset_registry.json"
    )
    registry = {
        "schema_version": "mat-ai/external-dataset-registry/v1",
        "registry_digest": "c" * 64,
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
                "version": "MP-stage16",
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
                "version": "JARVIS-stage16",
            },
            {
                "dataset_id": "starrydata2",
                "registry_status": "staged_isolated_subset",
                "license_status": "public_open",
                "license_verified": True,
                "service_exposure_allowed": False,
                "isolated_from_existing_splits": True,
                "staging_status": "verified",
                "version": "Starry-stage16",
            },
        ],
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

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
    mp_rows = [
        _mp_row(
            "mp-1",
            "LiFePO4",
            space_group="Pnma",
            crystal_system="Orthorhombic",
            abc=[10.3, 6.0, 4.7],
            angles=[90.0, 90.0, 90.0],
            band_gap=3.2,
        ),
        _mp_row(
            "mp-2",
            "TiO2",
            space_group="P4_2/mnm",
            crystal_system="Tetragonal",
            abc=[4.6, 4.6, 3.0],
            angles=[90.0, 90.0, 90.0],
            band_gap=1.8,
        ),
        _mp_row(
            "mp-3",
            "TiO2",
            space_group="P2_1/c",
            crystal_system="Monoclinic",
            abc=[5.1, 4.7, 3.2],
            angles=[90.0, 99.0, 90.0],
            band_gap=3.0,
        ),
    ]
    mp_path.write_text(
        "".join(json.dumps(row) + "\n" for row in mp_rows),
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
    jarvis_rows = [
        _jarvis_row(
            "JVASP-100",
            "LiFePO4",
            space_group="Pnma",
            crystal_system="Orthorhombic",
            abc=[10.25, 5.98, 4.72],
            angles=[90.0, 90.0, 90.0],
            reference="mp-1",
        ),
        _jarvis_row(
            "JVASP-200",
            "TiO2",
            space_group="P4_2/mnm",
            crystal_system="Tetragonal",
            abc=[4.61, 4.61, 2.99],
            angles=[90.0, 90.0, 90.0],
            reference="mp-2",
        ),
        _jarvis_row(
            "JVASP-201",
            "TiO2",
            space_group="P4_2/mnm",
            crystal_system="Tetragonal",
            abc=[4.62, 4.62, 3.01],
            angles=[90.0, 90.0, 90.0],
            reference=None,
        ),
    ]
    with zipfile.ZipFile(jarvis_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("jdft_3d.json", json.dumps(jarvis_rows))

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
        ["SID", "DOI", "title"],
        [{"SID": "42", "DOI": "10.1000/stage16", "title": "Stage16 paper"}],
    )
    _write_gzip_csv(
        staging / "BatteryMaterials_samples.csv.gz",
        ["SID", "sample_id", "composition", "sample_name", "sample_info"],
        [{
            "SID": "42",
            "sample_id": "7",
            "composition": "LiFePO4",
            "sample_name": "sample-7",
            "sample_info": "{}",
        }],
    )
    _write_gzip_csv(
        staging / "BatteryMaterials_curves.csv.gz",
        [
            "SID", "DOI", "composition", "sample_id", "figure_id",
            "figure_name", "prop_x", "prop_y", "unit_x", "unit_y", "x", "y",
        ],
        [{
            "SID": "42",
            "DOI": "10.1000/stage16",
            "composition": "LiFePO4",
            "sample_id": "7",
            "figure_id": "3",
            "figure_name": "capacity",
            "prop_x": "C rate",
            "prop_y": "Discharge capacity",
            "unit_x": "-",
            "unit_y": "A*s/kg",
            "x": "[0.2, 0.5]",
            "y": "[900, 820]",
        }],
    )
    (staging / "staging_manifest.json").write_text(
        json.dumps({"dataset_id": "starrydata2", "version": "Starry-stage16"}),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def local_service(tmp_path: Path):
    root = _build_fixture(tmp_path)
    service = MaterialsDataService(
        project_root=root,
        access_mode="local_audit",
        use_index_cache=False,
    )
    return root, service


def test_formula_identity_normalization_is_structure_independent() -> None:
    first = normalize_formula_identity("LiFePO4")
    second = normalize_formula_identity("FeLiPO4")
    polymorph = normalize_formula_identity("Fe2O3")
    double = normalize_formula_identity("Fe4O6")
    assert first["valid"] is True
    assert first["canonical_formula"] == second["canonical_formula"]
    assert polymorph["canonical_formula"] == double["canonical_formula"]
    assert normalize_formula_identity("Li|S")["status"] == "not_stoichiometric_formula"
    assert normalize_formula_identity("YAG")["status"] == "ambiguous_acronym"


def test_unit_normalization_converts_only_known_compatible_dimensions() -> None:
    assert normalize_unit("meV/atom")["canonical"] == "eV/atom"
    assert convert_value(1000, "meV", "eV")["value"] == pytest.approx(1.0)
    assert convert_value(1, "nm^3", "A^3")["value"] == pytest.approx(1000.0)
    comparison = compare_quantities(
        {"value": 3200, "unit": "meV"},
        {"value": 3.2, "unit": "eV"},
    )
    assert comparison["comparable"] is True
    assert comparison["delta_right_minus_left"] == pytest.approx(0.0)
    assert compare_quantities(
        {"value": 1.0, "unit": "pending_review"},
        {"value": 1.0, "unit": "eV"},
    )["reason"] == "unit_pending_review"
    assert compare_quantities(
        {"value": 1.0, "unit": "custom_unit"},
        {"value": 1.0, "unit": "eV"},
    )["reason"] == "unknown_or_missing_unit"


def test_entity_alignment_requires_structure_evidence_and_keeps_samples_separate() -> None:
    mp = _mp_row(
        "mp-1",
        "LiFePO4",
        space_group="Pnma",
        crystal_system="Orthorhombic",
        abc=[10.3, 6.0, 4.7],
        angles=[90.0, 90.0, 90.0],
        band_gap=3.2,
    )
    jarvis = _jarvis_row(
        "JVASP-100",
        "LiFePO4",
        space_group="Pnma",
        crystal_system="Orthorhombic",
        abc=[10.25, 5.98, 4.72],
        angles=[90.0, 90.0, 90.0],
        reference="mp-1",
    )
    sample = {
        "material_id": "42:7",
        "source": "starrydata2",
        "details": {"sample": {"formula": "LiFePO4"}},
        "warnings": ["material_identity_is_paper_sample_scoped"],
    }
    mp_candidate = candidate_from_source_record({
        "material_id": "mp-1",
        "source": "materials_project",
        "details": {"formula": "LiFePO4", "identity": {
            "formula": "LiFePO4",
            "crystal_system": "Orthorhombic",
            "space_group_symbol": "Pnma",
            "space_group_number": 62,
            "lattice_parameters": {
                "abc": [10.3, 6.0, 4.7],
                "angles": [90.0, 90.0, 90.0],
            },
        }},
    })
    jarvis_candidate = candidate_from_source_record({
        "material_id": "JVASP-100",
        "source": "jarvis",
        "details": {"formula": "LiFePO4", "identity": {
            "formula": "LiFePO4",
            "crystal_system": "Orthorhombic",
            "space_group_symbol": "Pnma",
            "space_group_number": 62,
            "lattice_parameters": {
                "abc": [10.25, 5.98, 4.72],
                "angles": [90.0, 90.0, 90.0],
            },
            "reference": "mp-1",
        }},
    })
    pair = assess_candidate_pair(mp_candidate, jarvis_candidate)
    assert pair["status"] == "matched"
    assert pair["score_kind"] == "deterministic_rule_score_not_probability"

    alignment = align_material_candidates([mp_candidate, jarvis_candidate])
    assert alignment["status"] == "ok"
    assert any(cluster["member_count"] == 2 for cluster in alignment["clusters"])

    sample_pair = assess_candidate_pair(mp_candidate, candidate_from_source_record(sample))
    assert sample_pair["status"] == "needs_review"
    assert "paper_sample_identity_is_not_a_stoichiometric_material_entity" in sample_pair["reasons"]


def test_formula_property_queries_return_all_polymorph_candidates(
    local_service,
) -> None:
    root, service = local_service
    mp = service.get_material_properties(
        "TiO2",
        properties=["band_gap"],
        sources=["materials_project"],
        limit=10,
    )
    assert mp["status"] == "ok"
    assert {record["material_id"] for record in mp["records"]} == {"mp-2", "mp-3"}
    assert mp["metadata"]["sources"]["materials_project"]["candidate_count"] == 2
    assert "materials_project:formula_resolved_to_multiple_source_candidates" in mp["warnings"]

    structure = service.get_crystal_structure(
        "TiO2",
        source="materials_project",
        limit=10,
    )
    assert structure["status"] == "ok"
    assert {record["material_id"] for record in structure["records"]} == {"mp-2", "mp-3"}
    assert all(record["structure"]["@class"] == "Structure" for record in structure["records"])

    jarvis = service.get_material_properties(
        "TiO2",
        properties=["optb88vdw_bandgap"],
        sources=["jarvis"],
        limit=10,
    )
    assert {record["material_id"] for record in jarvis["records"]} == {
        "JVASP-200",
        "JVASP-201",
    }
    assert "jarvis:formula_resolved_to_multiple_source_candidates" in jarvis["warnings"]
    assert str(root) not in json.dumps(jarvis, ensure_ascii=False)


def test_mcp_formula_query_does_not_take_first_jarvis_record(
    monkeypatch,
    tmp_path: Path,
) -> None:
    root = _build_fixture(tmp_path)
    monkeypatch.setattr(materials_data_tools, "ROOT", root)
    monkeypatch.setenv("MATERIALS_DATA_ACCESS_MODE", "local_audit")
    materials_data_tools.clear_materials_data_service_cache()
    try:
        result = materials_data_tools.query_jarvis_material(
            "TiO2",
            properties=["optb88vdw_bandgap"],
            limit=10,
        )
        structure = materials_data_tools.query_materials_data(
            "TiO2",
            operation="get_crystal_structure",
            source="materials_project",
            limit=10,
        )
    finally:
        materials_data_tools.clear_materials_data_service_cache()
    assert result["status"] == "ok"
    assert len(result["records"]) == 2
    assert result["metadata"]["sources"]["jarvis"]["candidate_count"] == 2
    assert structure["status"] == "ok"
    assert len(structure["records"]) == 2


def test_cross_source_comparison_preserves_units_and_method_boundary(
    local_service,
) -> None:
    _, service = local_service
    response = service.compare_computed_properties(
        "LiFePO4",
        "band_gap",
        right_property_name="optb88vdw_bandgap",
        left_source="materials_project",
        right_source="jarvis",
    )
    assert response["ok"] is True
    assert response["status"] == "needs_review"
    comparison = response["metadata"]["comparison"]
    assert comparison["comparable"] is False
    assert comparison["count"] == 1
    row = comparison["comparisons"][0]
    assert row["left_canonical_value"] == pytest.approx(3.2)
    assert row["right_canonical_value"] == pytest.approx(3.1)
    assert row["canonical_unit"] == "eV"
    assert "calculation_method_not_verified_equivalent" in row["reasons"]
    assert any(
        cluster["member_count"] == 2
        for cluster in response["metadata"]["identity_alignment"]["clusters"]
    )
    assert all(record["trace_id"] == response["trace_id"] for record in response["records"])


def test_same_formula_without_matching_structure_is_not_merged(local_service) -> None:
    _, service = local_service
    response = service.compare_computed_properties(
        "TiO2",
        "band_gap",
        right_property_name="optb88vdw_bandgap",
        left_source="materials_project",
        right_source="jarvis",
    )
    assert response["status"] == "needs_review"
    alignment = response["metadata"]["identity_alignment"]
    assert alignment["status"] == "needs_review"
    comparisons = response["metadata"]["comparison"]["comparisons"]
    assert any(
        item["left_candidate_id"] == "materials_project:mp-2"
        and item["right_candidate_id"] == "jarvis:JVASP-200"
        for item in comparisons
    )
    assert not any(
        item["left_candidate_id"] == "materials_project:mp-3"
        for item in comparisons
    )


def test_computed_vs_experimental_comparability_requires_context(local_service) -> None:
    _, service = local_service
    computed = service.get_material_properties(
        "mp-1",
        properties=["band_gap"],
        sources=["materials_project"],
    )["records"][0]
    experimental = service.query_experimental_curves(
        "42:7",
        source="starrydata2",
        limit=1,
    )["records"][0]
    assessment = assess_property_comparability(computed, experimental)
    assert assessment["comparable"] is False
    assert "computed_and_experimental_are_not_interchangeable" in assessment["reasons"]

    curve_response = service.compare_computed_and_experimental(
        "mp-1",
        "42:7",
        "band_gap",
        experimental_property="Discharge capacity",
        limit=1,
    )
    assert curve_response["status"] == "needs_review"
    assert curve_response["metadata"]["comparison"]["reason"] == (
        "experimental_records_are_curves_not_scalar_values"
    )
    assert curve_response["metadata"]["identity_alignment"]["status"] == "needs_review"


def test_structure_identity_is_preserved_in_property_and_structure_records(
    local_service,
) -> None:
    _, service = local_service
    record = service.get_material_properties(
        "mp-1",
        properties=["band_gap"],
        sources=["materials_project"],
    )["records"][0]
    details = record["details"]
    assert details["identity"]["space_group_symbol"] == "Pnma"
    assert details["identity"]["lattice_parameters"]["abc"] == [10.3, 6.0, 4.7]
    assert record["provenance"]["dataset_id"] == "materials_project"
    assert record["trace_id"]
