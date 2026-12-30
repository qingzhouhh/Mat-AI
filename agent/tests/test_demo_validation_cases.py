from __future__ import annotations

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = ROOT / "docs" / "demo_validation_cases.json"
GUIDE_PATH = ROOT / "docs" / "DEMO_VALIDATION_CASES.md"


def _payload() -> dict:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def test_demo_validation_inventory_and_references() -> None:
    payload = _payload()
    assert payload["schema_version"] == "mat-ai/demo-validation-cases/v1"
    assert GUIDE_PATH.is_file()

    for relative_path in payload["source_refs"]:
        assert (ROOT / relative_path).is_file(), relative_path

    cases = payload["cases"]
    assert len(cases) == 28
    case_ids = [case["case_id"] for case in cases]
    assert len(case_ids) == len(set(case_ids))
    assert set(case_ids) == {f"DV-{index:03d}" for index in range(1, 29)}

    required_kinds = {"tool", "chat", "boundary"}
    assert {case["kind"] for case in cases} == required_kinds

    for case in cases:
        assert case["title"]
        assert case["entrypoint"]
        assert case["boundary"]
        if case["kind"] == "tool":
            assert case["tool_name"]
            assert isinstance(case["arguments"], dict)
            assertion_data = case["expectation"]["assertions"]
            assert assertion_data
            for assertion in assertion_data:
                assert assertion["field"]
                assert (
                    {"equals", "approx", "contains", "minimum", "type"}
                    & set(assertion)
                )
            for relative_path in case.get("upload_files", []):
                assert (ROOT / relative_path).is_file(), relative_path
        else:
            assert case.get("message") or case.get("attempt")


def test_documented_deterministic_values_are_reproducible() -> None:
    from mcp_servers.materials_calc import (
        analyze_curve_file,
        build_crystal,
        match_xrd_phases,
        predict_xrd_peaks,
        validate_charge,
    )
    from mcp_servers.structure import parse_composition

    parsed = parse_composition("LiFePO4")
    assert parsed["molar_mass_g_mol"] == 157.755
    assert parsed["atom_counts"] == {"Li": 1, "Fe": 1, "P": 1, "O": 4}

    charge = validate_charge("LiCoO2", {"Li": 1, "Co": 3, "O": -2})
    assert charge["result"]["valid"] is True
    assert charge["result"]["total_charge"] == 0.0

    crystal = build_crystal("fcc", "Cu", 3.61)
    assert crystal["result"]["n_atoms"] == 1
    assert crystal["result"]["cell_lengths_A"] == [2.553, 2.553, 2.553]
    assert crystal["result"]["volume_A3"] == 11.76

    xrd = predict_xrd_peaks(
        "SiO2",
        phase="alpha-quartz",
        max_two_theta=60,
        source="local",
    )
    assert xrd["status"] == "ok"
    assert xrd["result"]["n_peaks"] == 12
    assert [peak["two_theta"] for peak in xrd["result"]["peaks"][:4]] == [
        20.88,
        26.66,
        36.58,
        39.5,
    ]

    matched = match_xrd_phases(
        [31.7, 45.45, 56.47, 66.24, 75.3],
        candidate_formula="NaCl",
        top_k=3,
    )
    first = matched["result"]["candidates"][0]
    assert first["phase_id"] == "nacl-rock-salt"
    assert first["observed_coverage"] == 1.0
    assert first["score"] == pytest.approx(0.929597, abs=1e-6)
    assert matched["result"]["final_identification"] is False

    csv_08 = ROOT / "examples/sample_data/08_calibrated_peak_curve.csv"
    summary = analyze_curve_file(str(csv_08), task="summary")
    assert summary["status"] == "ok"
    assert summary["result"]["coordinate_space"] == "real"
    assert summary["result"]["n_points"] == 49
    assert summary["result"]["x_min"] == 18.0
    assert summary["result"]["x_max"] == 42.0
    assert summary["result"]["y_min"] == 0.05
    assert summary["result"]["y_max"] == 1.0

    y_at_x = analyze_curve_file(str(csv_08), task="y_at_x", x_query=26.5)
    assert y_at_x["result"]["y_at_x"] == 1.0

    peaks = analyze_curve_file(str(csv_08), task="peaks", max_peaks=5)
    assert [item["x"] for item in peaks["result"]["peaks"][:2]] == [
        26.5,
        35.0,
    ]

    fwhm = analyze_curve_file(str(csv_08), task="fwhm_main_peak")
    assert fwhm["result"]["peak_x"] == 26.5
    assert fwhm["result"]["fwhm"] == pytest.approx(1.41291, abs=1e-6)

    csv_09 = ROOT / "examples/sample_data/09_raman_id_ig_demo.csv"
    raman = analyze_curve_file(
        str(csv_09),
        task="raman_id_ig_ratio",
        d_range=[1250, 1450],
        g_range=[1500, 1680],
        ratio_mode="height",
        baseline_method="none",
    )
    assert raman["result"]["id_ig_ratio"] == pytest.approx(
        0.68912456,
        abs=1e-6,
    )


def test_cif_backend_is_available_but_studio_route_is_not_claimed() -> None:
    from model_services.structure import CrystalStructureService

    cif = ROOT / "agent/resources/xrd/cif/sio2_alpha_quartz.cif"
    report = CrystalStructureService().analyze_file(cif)
    assert report["ok"] is True
    assert report["structure"]["formula"] == "SiO2"
    assert report["structure"]["atom_count"] == 9
    assert report["structure"]["symmetry"]["space_group_number"] == 154
    assert report["structure"]["periodic_boundary_conditions"] == [
        True,
        True,
        True,
    ]

    payload = _payload()
    boundary = payload["capability_boundaries"]
    assert boundary["cif_backend_parser"]["available"] is True
    assert boundary["cif_backend_parser"]["user_facing_studio_upload"] is False
    assert boundary["structure_property_prediction"]["available"] is False
