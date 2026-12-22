from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from agent.chart_analyzer import analyze_chart
from agent.core import MaterialsAgent
from matcurvs_patch.characterization_priors import (
    check_xps_spin_orbit_order,
    classify_xps_curve_roles,
    parse_xps_orbital,
    summarize_eis_curves,
)
from mcp_servers import matcurvs_tool


def _pixel_curve(xs: np.ndarray, intensity: np.ndarray, label: str = "") -> dict:
    # 像素坐标中 y 向下增大；因此用 300 - intensity 表示“越强越靠上”。
    return {
        "label": label,
        "coordinate_space": "x_real_y_pixel",
        "x_real_y_pixel_points": [
            [float(x), float(300.0 - y)]
            for x, y in zip(xs, intensity)
        ],
    }


def _xps_curves() -> list[dict]:
    xs = np.linspace(700.0, 740.0, 180)
    background = 260.0 - 0.25 * (xs - 700.0)
    sample = background - (
        70.0 * np.exp(-0.5 * ((xs - 711.0) / 1.8) ** 2)
        + 52.0 * np.exp(-0.5 * ((xs - 724.0) / 2.0) ** 2)
    )
    return [
        {
            "label": "curve_1",
            "coordinate_space": "x_real_y_pixel",
            "x_real_y_pixel_points": [
                [float(x), float(y)] for x, y in zip(xs, background)
            ],
        },
        {
            "label": "curve_2",
            "coordinate_space": "x_real_y_pixel",
            "x_real_y_pixel_points": [
                [float(x), float(y)] for x, y in zip(xs, sample)
            ],
        },
    ]


def test_parse_xps_orbital_handles_compressed_ocr_and_rejects_formula() -> None:
    assert parse_xps_orbital("C1s")["canonical"] == "C 1s"
    assert parse_xps_orbital("01s")["canonical"] == "O 1s"
    assert parse_xps_orbital("Fe2P12")["canonical"] == "Fe 2p1/2"
    assert parse_xps_orbital("Fe2P312")["canonical"] == "Fe 2p3/2"
    assert parse_xps_orbital("Fe2P₃12")["canonical"] == "Fe 2p3/2"
    assert parse_xps_orbital("Fe2P_{1{2")["canonical"] == "Fe 2p1/2"
    assert parse_xps_orbital("Fe2P") is None
    assert parse_xps_orbital("TiO2") is None


def test_xps_role_classifier_separates_baseline_from_sample_spectrum() -> None:
    roles = classify_xps_curve_roles(
        _xps_curves(),
        figure_kind="xps_spectrum",
        technique="XPS",
    )
    by_index = {item["curve_index"]: item for item in roles}
    assert by_index[1]["role"] == "background"
    assert by_index[1]["peak_applicable"] is False
    assert by_index[2]["role"] == "sample_spectrum"
    assert by_index[2]["peak_applicable"] is True


def test_spin_orbit_order_conflict_respects_increasing_and_decreasing_axes() -> None:
    increasing = {
        "x_direction": "increasing",
        "x": {"ticks": [
            {"pixel": 0.0, "value": 700.0},
            {"pixel": 100.0, "value": 740.0},
        ]},
    }
    correct = [
        {"text": "Fe 2p3/2", "center_x": 30.0},
        {"text": "Fe 2p1/2", "center_x": 80.0},
    ]
    wrong = [
        {"text": "Fe 2p1/2", "center_x": 30.0},
        {"text": "Fe 2p3/2", "center_x": 80.0},
    ]
    conflicts = check_xps_spin_orbit_order(wrong, increasing)
    assert [item["code"] for item in conflicts] == ["spin_orbit_label_order_conflict"]
    assert conflicts[0]["expected_low_to_high_energy"] == [
        "Fe 2p3/2", "Fe 2p1/2",
    ]
    assert check_xps_spin_orbit_order(correct, increasing) == []

    decreasing = {
        "x_direction": "decreasing",
        "x": {"ticks": [
            {"pixel": 0.0, "value": 740.0},
            {"pixel": 100.0, "value": 700.0},
        ]},
    }
    # 递减轴从右到左对应结合能升高，因此左 1/2、右 3/2 反而是正确顺序。
    assert check_xps_spin_orbit_order(wrong, decreasing) == []


def test_eis_summary_disables_spectral_peaks_and_reports_geometry_only() -> None:
    xs = np.linspace(0.0, 220.0, 180)
    smaller_arc = np.where(
        xs <= 140.0,
        22.0 * np.sin(np.pi * xs / 140.0),
        22.0 * np.sin(np.pi) + 0.55 * (xs - 140.0),
    )
    larger_arc = np.where(
        xs <= 140.0,
        42.0 * np.sin(np.pi * xs / 140.0),
        42.0 * np.sin(np.pi) + 0.22 * (xs - 140.0),
    )
    curves = [
        _pixel_curve(xs, smaller_arc, "Fe2O3@PPy"),
        _pixel_curve(xs, larger_arc, "Bare Fe2O3"),
    ]
    calibration = {
        "coordinate_space": "x_real_y_pixel",
        "x_axis_calibrated": True,
        "y_axis_calibrated": False,
    }
    summary = summarize_eis_curves(curves, calibration, axis_unit="ohm")
    assert summary["spectral_peak_analysis"] == "not_applicable"
    assert summary["x_axis_real"] is True
    assert summary["y_axis_real"] is False
    assert summary["quantitative_ready"] is False
    comparison = summary["geometry_comparisons"][0]
    assert comparison["lower_in_mid_band"] == "Fe2O3@PPy"
    assert comparison["steeper_low_frequency_tail"] == "Fe2O3@PPy"
    assert comparison["quantitative_claim"] is False


def test_zero_anchored_axis_does_not_extrapolate_negative_coordinates() -> None:
    """可见刻度从 0 开始时，图框外少量外推应钳制到 0。"""
    left, right, changed = matcurvs_tool._clamp_extent_to_zero_boundary(
        [0.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        -29.0744,
        500.0,
    )
    assert (left, right, changed) == (0.0, 500.0, True)
    # 明确包含负刻度的轴不能被误钳制。
    left, right, changed = matcurvs_tool._clamp_extent_to_zero_boundary(
        [-100.0, 0.0, 100.0],
        -150.0,
        100.0,
    )
    assert (left, right, changed) == (-150.0, 100.0, False)

    calibration = {
        "coordinate_space": "x_real_y_pixel",
        "x_axis_calibrated": True,
        "y_axis_calibrated": False,
        "x": {
            "kind": "linear",
            "coefficients": [1.0, 0.0],
            "ticks": [
                {"pixel": 0.0, "value": 0.0},
                {"pixel": 100.0, "value": 100.0},
                {"pixel": 200.0, "value": 200.0},
            ],
        },
        "y": {"kind": "unavailable", "coefficients": [], "ticks": []},
    }
    curves = [{
        "label": "Fe2O3@PPy",
        "coordinate_space": "x_real_y_pixel",
        "pixel_points": [[-4.406, 100.0], [120.0, 80.0]],
        "x_real_y_pixel_points": [[-4.406, 100.0], [120.0, 80.0]],
    }]
    mapped, space = matcurvs_tool._map_curves_to_calibration(curves, calibration)
    assert space == "x_real_y_pixel"
    assert mapped[0]["x_real_y_pixel_points"][0][0] == 0.0
    assert mapped[0]["x_values_clamped_to_zero"] == 1


def test_spectrum_peak_analysis_skips_eis_and_xps_background() -> None:
    assert matcurvs_tool._analyze_spectrum_peaks(
        _xps_curves(),
        {"technique": "EIS", "figure_kind": "eis_spectrum"},
    ) == []

    peaks = matcurvs_tool._analyze_spectrum_peaks(
        _xps_curves(),
        {
            "technique": "XPS",
            "figure_kind": "xps_spectrum",
            "axis_unit": "eV",
            "series_bindings": [
                {"curve_index": 1, "series": "Fe2P312"},
                {"curve_index": 2, "series": "Fe2P12"},
            ],
        },
    )
    by_index = {item["curve_index"]: item for item in peaks}
    assert by_index[1]["characterization_role"] == "background"
    assert by_index[1]["peak_applicable"] is False
    assert by_index[1]["peaks"] == []
    assert by_index[2]["characterization_role"] == "sample_spectrum"
    assert len(by_index[2]["peaks"]) == 2
    assert all(not item["series"].startswith("Fe2P") for item in peaks)


def test_xps_deconvolution_role_ledger_excludes_auxiliary_traces_from_data_k() -> None:
    curves = [
        {"label": "总包络"},
        {"label": "拟合组分 3"},
        {"label": "背景/基线"},
        {"label": "拟合组分 2"},
        {"label": "拟合组分 1"},
    ]
    data = {
        "n_curves": len(curves),
        "curves": curves,
        "calibration": {},
        "curve_count_guard": {
            "expected_count": 4,
            "final_count": 5,
            "passed": False,
        },
    }
    semantics = {
        "technique": "XPS",
        "figure_kind": "xps_deconvolution",
        "series_bindings": [],
    }
    matcurvs_tool._apply_characterization_checks(data, semantics)
    breakdown = data["curve_role_breakdown"]
    assert breakdown["total_traces"] == 5
    assert breakdown["data_curves"] == 4
    assert breakdown["measured_envelopes"] == 1
    assert breakdown["fitted_components"] == 3
    assert breakdown["background_baselines"] == 1
    assert breakdown["auxiliary_traces"] == 1
    assert breakdown["peak_applicable_curves"] == 4
    guard = data["curve_count_guard"]
    assert guard["expected_count"] == 4
    assert guard["final_count"] == 5
    assert guard["role_adjusted_count"] == 4
    assert guard["n_curves_semantics"] == "total_extracted_traces"
    assert guard["role_adjusted_semantics"] == (
        "data_curves_excluding_background_and_fitted_envelope_aids"
    )


def test_contract_records_xps_conflict_and_never_exports_orbital_as_series() -> None:
    curves = _xps_curves()
    calibration = {
        "coordinate_space": "x_real_y_pixel",
        "calibration_confidence": 0.94,
        "x_axis_calibrated": True,
        "x_tick_range": [700.0, 740.0],
        "x_direction": "increasing",
        "x": {
            "kind": "linear",
            "coefficients": [0.4, 700.0],
            "ticks": [
                {"pixel": 0.0, "value": 700.0},
                {"pixel": 100.0, "value": 740.0},
            ],
        },
    }
    semantics = {
        "technique": "XPS",
        "figure_kind": "xps_spectrum",
        "axis_unit": "eV",
        "orbital": "Fe 2p",
        "orbital_labels": ["Fe 2p1/2", "Fe 2p3/2"],
        "series_bindings": [
            {"curve_index": 1, "series": "Fe2P312"},
            {"curve_index": 2, "series": "Fe2P12"},
        ],
        "series_labels": ["Fe2P312", "Fe2P12"],
        "annotation_positions": [
            {"text": "Fe 2p1/2", "center_x": 80.0},
            {"text": "Fe 2p3/2", "center_x": 330.0},
        ],
    }
    data = {
        "n_curves": 2,
        "curves": curves,
        "calibration": calibration,
        "peak_analysis": matcurvs_tool._analyze_spectrum_peaks(curves, semantics),
        "semantic_context": semantics,
    }
    matcurvs_tool._apply_analysis_contract(data, semantics)
    assert [curve["label"] for curve in data["curves"]] == ["背景/基线", "样品谱"]
    peak_by_index = {
        item["curve_index"]: item for item in data["peak_analysis"]
    }
    assert peak_by_index[1]["peaks"] == []
    assert peak_by_index[2]["series"] == "样品谱"
    assert "spin_orbit_label_order_conflict" in data["review_reasons"]
    assert "xps_background_label_misbinding" in data["review_reasons"]
    assert data["review_required"] is True
    # 纠错来源允许保留在 label_correction 作为审计记录，但活动字段（曲线名、
    # 峰表 series、绑定上下文）里不得再出现轨道压缩名。
    assert all("Fe2P" not in curve["label"] for curve in data["curves"])
    assert all(
        "Fe2P" not in str(item.get("series") or "")
        for item in data["peak_analysis"]
    )
    assert "Fe2P" not in json.dumps(
        data["semantic_context"], ensure_ascii=False,
    )


def test_export_caps_confidence_for_physical_label_conflict(tmp_path: Path) -> None:
    image_path = tmp_path / "xps.png"
    image = np.full((260, 420, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 30), (390, 220), (0, 0, 0), 1)
    assert cv2.imwrite(str(image_path), image)
    curves = _xps_curves()
    calibration = {
        "coordinate_space": "x_real_y_pixel",
        "calibration_confidence": 0.96,
        "x_axis_calibrated": True,
        "x_tick_range": [700.0, 740.0],
        "x_direction": "increasing",
        "x": {
            "kind": "linear",
            "coefficients": [0.4, 700.0],
            "ticks": [
                {"pixel": 40.0, "value": 700.0},
                {"pixel": 390.0, "value": 740.0},
            ],
        },
        "y_axis_calibrated": False,
        "y": {"kind": "linear", "coefficients": [1.0, 0.0]},
    }
    semantics = {
        "technique": "XPS",
        "figure_kind": "xps_spectrum",
        "axis_unit": "eV",
        "orbital": "Fe 2p",
        "annotation_positions": [
            {"text": "Fe 2p1/2", "center_x": 150.0},
            {"text": "Fe 2p3/2", "center_x": 300.0},
        ],
        "series_bindings": [],
        "series_labels": [],
        "series_label_confidence": None,
    }
    data = {
        "n_curves": 2,
        "curves": curves,
        "calibration": calibration,
        "peak_analysis": matcurvs_tool._analyze_spectrum_peaks(curves, semantics),
        "curve_completeness": {
            "passed": True,
            "score": 1.0,
        },
        "status": "ok",
    }
    exported = matcurvs_tool._write_curve_exports(
        tmp_path / "out",
        image_path=str(image_path),
        data=data,
        semantics=semantics,
    )
    assert exported["overall_confidence"] <= 0.72
    assert exported["review_required"] is True
    assert exported["confidence_components"]["confidence_cap"] == 0.72
    assert any("自旋–轨道顺序冲突" in item for item in exported["warnings"])


def test_agent_answers_explain_xps_roles_and_eis_boundaries() -> None:
    curves = _xps_curves()
    calibration = {
        "coordinate_space": "x_real_y_pixel",
        "calibration_confidence": 0.94,
        "x_axis_calibrated": True,
        "x_tick_range": [700.0, 740.0],
        "x_direction": "increasing",
        "x": {
            "kind": "linear",
            "coefficients": [0.4, 700.0],
            "ticks": [
                {"pixel": 0.0, "value": 700.0},
                {"pixel": 100.0, "value": 740.0},
            ],
        },
    }
    semantics = {
        "technique": "XPS",
        "figure_kind": "xps_spectrum",
        "axis_unit": "eV",
        "orbital": "Fe 2p",
        "orthogonal": False,
        "annotation_positions": [
            {"text": "Fe 2p1/2", "center_x": 22.0},
            {"text": "Fe 2p3/2", "center_x": 82.0},
        ],
        "series_bindings": [],
        "series_labels": [],
    }
    data = {
        "n_curves": 2,
        "curves": curves,
        "calibration": calibration,
        "semantic_context": semantics,
        "peak_analysis": matcurvs_tool._analyze_spectrum_peaks(curves, semantics),
    }
    matcurvs_tool._apply_analysis_contract(data, semantics)
    data["chart_analysis"] = analyze_chart(data, "分析 XPS")
    evidence = [{
        "tool": "extract_curves",
        "result": {
            "status": "degraded",
            "result": data,
        },
    }]
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._image_evidence_answer(evidence)
    assert "XPS Fe 2p 高分辨谱" in answer
    assert "背景/基线 1 条" in answer
    assert "低结合能侧应为 Fe 2p3/2" in answer
    assert "curve_1=Fe2P312" not in answer

    eis_data = {
        "n_curves": 0,
        "curves": [],
        "calibration": {
            "coordinate_space": "x_real_y_pixel",
            "x_axis_calibrated": True,
            "x_tick_range": [0.0, 400.0],
        },
        "semantic_context": {
            "technique": "EIS",
            "figure_kind": "eis_spectrum",
            "axis_unit": "ohm",
        },
        "peak_analysis": [{
            "series": "Bare Fe2O3",
            "peaks": [{"peak_position": 102.691}],
        }],
        "eis_analysis": {
            "x_axis_real": True,
            "y_axis_real": False,
            "curves": [
                {"series": "Fe2O3@PPy"},
                {"series": "Bare Fe2O3"},
            ],
            "geometry_comparisons": [{
                "mid_band_x_range": [40.0, 150.0],
                "lower_in_mid_band": "Fe2O3@PPy",
                "steeper_low_frequency_tail": "Fe2O3@PPy",
                "approx_crossings_x": [160.0],
            }],
            "quantitative_limits": [
                "当前只有 x 轴真实坐标，y 轴为像素坐标"
            ],
        },
    }
    eis_data["chart_analysis"] = analyze_chart(eis_data, "分析 EIS")
    eis_answer = agent._image_evidence_answer([{
        "tool": "extract_curves",
        "result": {"status": "ok", "result": eis_data},
    }])
    assert "EIS 阻抗谱" in eis_answer
    assert "已禁用普通光谱寻峰" in eis_answer
    assert "主峰 102.691" not in eis_answer
    assert "Fe2O3@PPy 在约 40–150 Ω 的中段整体更低" in eis_answer

