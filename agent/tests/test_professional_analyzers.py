from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.analyzers.registry import analyze_family_profile
from agent.chart_analyzer import analyze_chart
from agent.electrochem_metrics import calculate_gcd_branches, fit_randles_cpe
from agent.micrograph_fibers import analyze_fibers
from agent.xps_analysis import fit_xps_spectrum
from agent.xrd_phase_match import (
    format_local_xrd_match_answer,
    match_local_xrd_phases,
    plan_local_xrd_match_request,
)
from mcp_servers import materials_calc


FAMILIES = (
    ("XRD", "degree"),
    ("Raman", "cm^-1"),
    ("XPS", "eV"),
    ("EIS", "ohm"),
    ("GCD", "h"),
    ("CV", "V"),
    ("UV-Vis", "nm"),
    ("SEM", ""),
)


def _curve_payload(space: str, points: list[list[float]]) -> dict:
    key = {
        "real": "real_points",
        "x_real_y_pixel": "x_real_y_pixel_points",
        "pixel": "pixel_points",
    }[space]
    return {
        "curves": [
            {
                "label": "sample",
                "coordinate_space": space,
                key: points,
            }
        ]
    }


def _write_curve(path: Path, rows: list[list[float]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y"])
        writer.writerows(rows)
    return path


@pytest.mark.parametrize(("family", "unit"), FAMILIES)
def test_eight_family_analyzers_publish_uniform_contracts(
    family: str,
    unit: str,
) -> None:
    if family == "SEM":
        data = {
            "status": "ok",
            "coordinate_space": "real",
            "curves": [],
            "calibration": {},
            "semantic_context": {"technique": "SEM"},
            "analysis_contract": {
                "analysis_type": "SEM",
                "status": "degraded",
                "inputs": {"physical_size_available": False},
                "metrics": [{"name": "foreground_object_count", "value": 3}],
                "warnings": [],
            },
        }
    else:
        data = {
            "status": "ok",
            "coordinate_space": "real",
            "curves": [
                {
                    "label": "sample",
                    "coordinate_space": "real",
                    "real_points": [[1.0, 2.0], [2.0, 3.0], [3.0, 2.0]],
                }
            ],
            "calibration": {
                "coordinate_space": "real",
                "x_axis_calibrated": True,
            },
            "semantic_context": {"technique": family, "axis_unit": unit},
        }

    chart = analyze_chart(data, "分析这个图")
    profile = chart["analysis_profile"]

    assert chart["chart_family"] == family
    assert profile["schema_version"] == "materials-agent/family-analyzer/v1"
    assert profile["family"] == family
    assert profile["analyzer_id"]
    assert profile["analyzer_version"]
    assert isinstance(profile["input_requirements"], list)
    assert isinstance(profile["measured_metrics"], dict)
    assert isinstance(profile["refusals"], list)
    assert isinstance(profile["limitations"], list)
    assert profile["limitations"]
    assert "research_readiness" in profile
    assert "features" in chart and "question_plan" in chart


def test_unknown_family_falls_back_to_generic_contract() -> None:
    profile = analyze_family_profile(
        family="UnsupportedChart",
        data={},
        features={},
        semantics={},
        calibration={},
        series=[],
        unit="",
        readiness=None,
    )
    assert profile["family"] == "General"
    assert profile["analyzer_id"] == "general"
    assert profile["schema_version"] == "materials-agent/family-analyzer/v1"


def test_local_xrd_phase_match_uses_reviewed_cif_library() -> None:
    result = match_local_xrd_phases(
        [31.70, 45.45, 56.47, 66.24, 75.32, 84.00],
        candidate_formula="NaCl",
        top_k=3,
    )
    assert result["status"] == "ok"
    assert result["task"] == "xrd_phase_candidate_screening"
    assert result["identification_status"] == "candidate_requires_confirmation"
    assert result["final_identification"] is False
    assert result["output_semantics"]["final_phase_identification"] is False
    assert result["library_scope"]["coverage_status"] == "small_local_subset"
    assert result["review_required"] is True
    assert result["top_candidate"]["phase_id"] == "nacl-rock-salt"
    assert result["top_candidate"]["candidate_label"] == "候选物相（需人工确认）"
    assert result["top_candidate"]["score"] > 0.9
    assert result["library_scope"]["note"].startswith("仅比较本地已验证 CIF")
    assert any("不能代替实验物相鉴定" in item["message"] for item in result["refusals"])

    via_mcp = materials_calc.match_xrd_phases(
        [31.70, 45.45, 56.47, 66.24, 75.32, 84.00],
        candidate_formula="NaCl",
    )
    assert via_mcp["status"] == "ok"
    assert via_mcp["review_required"] is True
    assert via_mcp["result"]["top_candidate"]["phase_id"] == "nacl-rock-salt"
    assert "match_xrd_phases" in materials_calc.TOOLS


def test_local_xrd_peak_list_routes_deterministically_and_formats_candidates() -> None:
    question = (
        "输入实测 2θ 峰位：20.8°, 26.6°, 36.5°, 39.5°, 40.3°, "
        "42.4°, 45.8°, 50.1°（Cu Kα），请筛查本地库中的候选物相。"
    )
    plan = plan_local_xrd_match_request(question)
    assert plan == {
        "tool": "match_xrd_phases",
        "args": {
            "observed_peaks": [
                20.8, 26.6, 36.5, 39.5, 40.3, 42.4, 45.8, 50.1,
            ],
        },
    }
    result = match_local_xrd_phases(
        **plan["args"],
        peak_tolerance_deg=0.35,
        top_k=5,
    )
    answer = format_local_xrd_match_answer({
        "status": result["status"],
        "result": result,
    })
    assert "候选物相筛查" in answer
    assert "不是最终物相鉴定" in answer
    assert "SiO2" in answer
    assert "sio2-alpha-quartz" in answer
    assert "仅比较本地已验证 CIF" in answer
    assert "[来源: match_xrd_phases]" in answer


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "扫描范围 10–80°，实测峰位为 20.8°、26.6°、36.5°，筛查本地物相",
            [20.8, 26.6, 36.5],
        ),
        (
            "根据下列峰位（20.8, 26.6, 36.5, 39.5）筛查本地 CIF 物相",
            [20.8, 26.6, 36.5, 39.5],
        ),
        (
            "20.8°, 26.6°, 36.5°, 39.5° 这些 XRD 峰能匹配哪些本地物相？",
            [20.8, 26.6, 36.5, 39.5],
        ),
        (
            "使用 Cu Kα 20.8°, 26.6°, 36.5° 匹配本地物相",
            [20.8, 26.6, 36.5],
        ),
        (
            "扫描范围 10 到 80 度，在 20.8 度、26.6 度处有峰，本地物相匹配",
            [20.8, 26.6],
        ),
        (
            "XRD 2θ 范围 10-80°，峰位 20.8°, 26.6°，筛查本地库",
            [20.8, 26.6],
        ),
    ],
)
def test_local_xrd_peak_list_parser_ignores_ranges_and_metadata(
    question: str,
    expected: list[float],
) -> None:
    plan = plan_local_xrd_match_request(question)
    assert plan is not None
    assert plan["args"]["observed_peaks"] == expected


def test_xps_multipeak_fit_and_pixel_inversion_are_explicit() -> None:
    x = np.linspace(96.0, 106.0, 401)
    signal = (
        0.8 * np.exp(-0.5 * ((x - 99.0) / 0.45) ** 2)
        + 0.6 * np.exp(-0.5 * ((x - 102.8) / 0.50) ** 2)
    )
    direct = fit_xps_spectrum(
        x,
        signal,
        coordinate_space="real",
        baseline_method="linear_endpoints",
        component_ranges=[[98.0, 100.0], [101.8, 103.8]],
        peak_model="gaussian",
        max_peaks=2,
    )
    assert direct["status"] == "ok"
    assert direct["quantitative_area_ready"] is True
    assert direct["fit_quality"]["r2"] > 0.999
    assert [item["center"] for item in direct["components"]] == pytest.approx([99.0, 102.8], abs=0.03)


def test_mcp_xps_deconvolution_inverts_top_left_pixel_y_and_keeps_review(
    tmp_path: Path,
) -> None:
    x = np.linspace(96.0, 106.0, 401)
    intensity = (
        0.8 * np.exp(-0.5 * ((x - 99.0) / 0.45) ** 2)
        + 0.6 * np.exp(-0.5 * ((x - 102.8) / 0.50) ** 2)
    )
    points = [[float(value), float(100.0 - peak)] for value, peak in zip(x, intensity)]
    path = tmp_path / "xps-pixel.json"
    path.write_text(
        json.dumps(_curve_payload("x_real_y_pixel", points)),
        encoding="utf-8",
    )
    envelope = materials_calc.analyze_curve_file(
        str(path),
        task="xps_deconvolution",
        analysis_type="XPS",
        baseline_method="linear_endpoints",
        x_ranges=[[98.0, 100.0], [101.8, 103.8]],
        peak_model="gaussian",
        max_peaks=2,
    )
    result = envelope["result"]
    assert envelope["status"] == "degraded"
    assert envelope["review_required"] is True
    assert [item["center"] for item in result["components"]] == pytest.approx([99.0, 102.8], abs=0.03)
    assert result["quantitative_area_ready"] is False
    assert result["analysis_contract"]["status"] == "degraded"


def _randles_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequency = np.logspace(-2, 5, 80)
    omega = 2.0 * np.pi * frequency
    impedance = 10.0 + 1.0 / (1.0 / 100.0 + 2e-5 * (1j * omega) ** 0.85)
    return impedance.real, -impedance.imag, frequency


def test_randles_cpe_recovers_known_parameters_and_mcp_keeps_frequency_alignment(
    tmp_path: Path,
) -> None:
    real, negative_imag, frequency = _randles_data()
    direct = fit_randles_cpe(real, negative_imag, frequency)
    assert direct["status"] == "ok"
    assert direct["parameters"]["Rs_ohm"] == pytest.approx(10.0, rel=1e-4)
    assert direct["parameters"]["Rct_ohm"] == pytest.approx(100.0, rel=1e-4)
    assert direct["parameters"]["Q_CPE"] == pytest.approx(2e-5, rel=1e-4)
    assert direct["parameters"]["n_CPE"] == pytest.approx(0.85, abs=1e-4)
    assert direct["fit_quality"]["r2_complex"] > 0.999

    path = _write_curve(
        tmp_path / "eis.csv",
        [[float(x_value), float(y_value)] for x_value, y_value in zip(real, negative_imag)],
    )
    envelope = materials_calc.analyze_curve_file(
        str(path),
        task="eis_metrics",
        analysis_type="EIS",
        frequency_hz=[float(value) for value in frequency],
    )
    result = envelope["result"]
    assert envelope["status"] == "ok"
    assert result["real_axis_crossings"] == []
    assert result["nyquist_geometry_only"] is False
    assert result["circuit_fit"]["status"] == "ok"
    assert result["circuit_fit"]["parameters"]["Rct_ohm"] == pytest.approx(100.0, rel=1e-4)


def test_eis_without_frequency_or_real_axis_crossing_refuses_quantitative_fit(
    tmp_path: Path,
) -> None:
    path = _write_curve(
        tmp_path / "eis-no-crossing.csv",
        [[10.0, 1.0], [20.0, 2.0], [30.0, 2.5], [40.0, 1.5], [50.0, 1.0]],
    )
    envelope = materials_calc.analyze_curve_file(
        str(path),
        task="eis_metrics",
        analysis_type="EIS",
    )
    assert envelope["status"] == "needs_review"
    assert envelope["result"]["analysis_contract"]["status"] == "insufficient_input"
    assert "frequency_hz" in envelope["result"]["error"]


def test_gcd_branch_capacity_efficiency_and_missing_inputs(tmp_path: Path) -> None:
    x = np.concatenate([np.linspace(0.0, 1.0, 61), np.linspace(1.1, 2.0, 55)])
    voltage = np.concatenate([np.linspace(3.0, 4.2, 61), np.linspace(4.0, 2.9, 55)])
    direct = calculate_gcd_branches(
        x,
        voltage,
        coordinate_space="real",
        current_a=1.0,
        sample_mass_g=1.0,
        time_unit="h",
        voltage_unit="V",
        branch="both",
        x_ranges=[[0.0, 1.0], [1.1, 2.0]],
    )
    assert direct["status"] == "ok"
    assert direct["charge"]["specific_capacity_mAh_g"] == pytest.approx(1000.0)
    assert direct["discharge"]["specific_capacity_mAh_g"] == pytest.approx(900.0)
    assert direct["coulombic_efficiency_percent"] == pytest.approx(90.0)
    assert direct["energy_efficiency_percent"] is not None

    missing = calculate_gcd_branches(
        x,
        voltage,
        coordinate_space="real",
        current_a=None,
        sample_mass_g=None,
        time_unit=None,
        voltage_unit=None,
    )
    assert missing["status"] == "insufficient_input"
    assert "current_a" in missing["error"]

    curve = _write_curve(
        tmp_path / "gcd.csv",
        [[float(x_value), float(y_value)] for x_value, y_value in zip(x, voltage)],
    )
    envelope = materials_calc.analyze_curve_file(
        str(curve),
        task="gcd_metrics",
        analysis_type="GCD",
        current_a=1.0,
        sample_mass_g=1.0,
        time_unit="h",
        voltage_unit="V",
        branch="both",
        x_ranges=[[0.0, 1.0], [1.1, 2.0]],
    )
    assert envelope["status"] == "ok"
    assert envelope["result"]["coulombic_efficiency_percent"] == pytest.approx(90.0)
    assert envelope["result"]["metrics"]


def _fiber_image() -> np.ndarray:
    image = np.zeros((200, 260), dtype=np.uint8)
    cv2.line(image, (20, 30), (220, 30), 255, 4)
    cv2.line(image, (30, 90), (240, 90), 255, 5)
    cv2.line(image, (40, 150), (220, 150), 255, 4)
    return image


def test_sem_fiber_segmentation_avoids_double_edges_and_reports_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _fiber_image()
    direct = analyze_fibers(image, pixels_per_um=10.0, polarity="bright")
    assert direct["status"] == "ok"
    assert direct["fiber_count"] == 3
    assert direct["fiber_orientation_deg"]["alignment_R"] > 0.99
    assert direct["fiber_length_px"]["mean"] > 200.0
    assert direct["physical_metrics"]["fiber_width_um"]["mean"] == pytest.approx(1.0, abs=0.3)

    path = tmp_path / "fibers.png"
    assert cv2.imwrite(str(path), image)
    calibrated = materials_calc.analyze_image(
        image_path=str(path),
        mode="fibers",
        fiber_polarity="bright",
        scale_bar_value=100.0,
        scale_bar_unit="um",
        scale_bar_pixels=1000.0,
    )
    result = calibrated["result"]
    assert calibrated["status"] == "ok"
    assert result["mode"] == "fibers"
    assert result["fiber_count"] == 3
    assert result["physical_size_available"] is True
    assert result["analysis_contract"]["analysis_type"] == "SEM"
    assert result["physical_metrics"]["fiber_length_um"]["mean"] > 20.0

    monkeypatch.setattr(materials_calc, "_scale_bar_ocr_payload", lambda **_: None)
    uncalibrated = materials_calc.analyze_image(
        image_path=str(path),
        mode="fibers",
        fiber_polarity="bright",
    )
    assert uncalibrated["status"] == "degraded"
    assert uncalibrated["result"]["physical_metrics"] is None
    assert uncalibrated["result"]["fiber_length_px"]["mean"] > 200.0


def test_sem_fiber_analyzer_refuses_empty_or_uniform_input() -> None:
    invalid = analyze_fibers(np.zeros((8, 8), dtype=np.uint8))
    assert invalid["status"] == "insufficient_input"
    assert "2-D grayscale" in invalid["error"]

    empty = analyze_fibers(np.zeros((120, 120), dtype=np.uint8), polarity="bright")
    assert empty["status"] == "degraded"
    assert empty["fiber_count"] == 0
    assert empty["review_required"] is True
