from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from agent.chart_analyzer import analyze_chart
from agent.core import MaterialsAgent
from mcp_servers.matcurvs_tool import (
    _annotate_xps_survey_peaks,
    _apply_analysis_contract,
    _analyze_spectrum_peaks,
    _deconvolution_role_bindings,
    _detect_peaks_for_figure,
    _looks_like_xps_deconvolution_components,
    _merge_close_xps_peaks,
    _normalize_material_label,
    _parse_xps_component_label,
    _write_curve_overlay,
)
from matcurvs_patch import lite_engine


def _xps_evidence() -> dict:
    return {
        "tool": "extract_curves",
        "result": {
            "status": "degraded",
            "result": {
                "n_curves": 1,
                "fallback_tool": "plottracer",
                "mean_confidence": 0.914,
                "overall_confidence": 0.7357,
                "degradation_reasons": [
                    "matcurvs_lite_fallback",
                    "legend_binding_unconfirmed",
                ],
                "curves": [{"confidence": 0.8}],
                "calibration": {
                    "coordinate_space": "x_real_y_pixel",
                    "calibration_confidence": 0.547,
                    "x_tick_range": [480.0, 505.0],
                    "x_quality": {"confidence": 0.9116},
                    "x": {
                        "ticks": [
                            {"value": 480.0},
                            {"value": 485.0},
                            {"value": 490.0},
                            {"value": 495.0},
                            {"value": 500.0},
                            {"value": 505.0},
                        ]
                    },
                },
                "semantic_context": {
                    "available": True,
                    "technique": "XPS",
                    "orbital": "Sn 3d",
                    "axis_unit": "eV",
                    "labels": ["Sn 3d"],
                    "annotation_labels": ["22", "30"],
                },
                "peak_analysis": [{
                    "series": "curve_1",
                    "peaks": [
                        {
                            "binding_energy_eV": 487.271,
                            "peak_position": 487.271,
                            "peak_unit": "eV",
                            "relative_intensity": 0.9819,
                            "detection_confidence": 0.9608,
                        },
                        {
                            "binding_energy_eV": 495.706,
                            "peak_position": 495.706,
                            "peak_unit": "eV",
                            "relative_intensity": 0.7048,
                            "detection_confidence": 0.8235,
                        },
                    ],
                }],
                "chart_analysis": {
                    "chart_family": "XPS",
                    "features": {},
                    "question_plan": {},
                },
            },
        },
    }


def test_xps_summary_lists_sn_doublet_and_filters_ocr_noise() -> None:
    evidence = _xps_evidence()
    data = evidence["result"]["result"]
    data["chart_analysis"] = analyze_chart(data, "分析这个图")
    doublet = data["chart_analysis"]["features"]["xps_doublets"][0]
    assert doublet["peak_spacing_eV"] == 8.435
    assert doublet["components"][0]["assignment"] == "Sn 3d5/2"
    assert doublet["oxidation_state_candidate"] == "Sn(IV)/SnO2-like"

    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._image_evidence_answer([evidence])
    assert "487.271 eV（Sn 3d5/2）" in answer
    assert "495.706 eV（Sn 3d3/2）" in answer
    assert "峰间距约 8.44 eV" in answer
    assert "Sn(IV)/SnO₂" in answer
    assert "C 1s 荷电校正" in answer
    assert "图中可读的数值标注：22、30" not in answer
    assert "峰高，不是积分峰面积" in answer
    assert "规则质量分（非概率）：0.736" in answer
    assert "主链路不可用，改用轻量 CV 引擎" in answer
    assert "图例/样品名未可靠绑定" in answer
    verification = agent._verify(answer, [evidence])
    assert verification["passed"] is True
    assert verification["unsupported_numbers"] == []


def test_mn_2p_spacing_is_structured_evidence_and_verifies() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # Mn 2p 的常见分裂约 11–12 eV，必须能被识别并在回答中完成溯源。
    data = {
        "n_curves": 1,
        "curves": [{"confidence": 0.98}],
        "calibration": {
            "coordinate_space": "x_real_y_pixel",
            "calibration_confidence": 0.92,
            "x_tick_range": [635.0, 655.0],
        },
        "semantic_context": {
            "technique": "XPS",
            "figure_kind": "xps_spectrum",
            "orbital": "Mn 2p",
            "axis_unit": "eV",
        },
        "peak_analysis": [{
            "series": "样品谱",
            "curve_index": 1,
            "peaks": [
                {
                    "binding_energy_eV": 641.171,
                    "peak_position": 641.171,
                    "detection_confidence": 0.85,
                },
                {
                    "binding_energy_eV": 653.086,
                    "peak_position": 653.086,
                    "detection_confidence": 0.69,
                },
            ],
        }],
    }
    data["chart_analysis"] = analyze_chart(data, "分析 Mn 2p XPS")

    spacings = data["chart_analysis"]["features"]["xps_peak_spacings"]
    assert spacings[0]["peak_spacing_eV"] == 11.915
    doublet = data["chart_analysis"]["features"]["xps_doublets"][0]
    assert doublet["peak_spacing_eV"] == 11.915

    evidence = [{
        "tool": "extract_curves",
        "result": {"status": "ok", "result": data},
    }]
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._image_evidence_answer(evidence)
    assert "峰间距约 11.91 eV" in answer
    verification = agent._verify(answer, evidence)
    assert verification["passed"] is True
    assert verification["unsupported_numbers"] == []


def test_annotation_filter_uses_calibrated_axis_range() -> None:
    semantics = {
        "annotation_labels": ["22", "30", "98.9", "99.5", "94"],
    }
    calibration = {
        "x_tick_range": [94.0, 106.0],
        "x": {
            "ticks": [
                {"value": 94.0},
                {"value": 100.0},
                {"value": 106.0},
            ]
        },
    }
    assert MaterialsAgent._plausible_annotation_labels(
        semantics,
        calibration,
    ) == ["98.9", "99.5"]


def test_curve_overlay_artifact_is_generated() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        image_path = root / "xps.png"
        image = np.full((220, 360, 3), 255, dtype=np.uint8)
        cv2.line(image, (55, 150), (310, 150), (35, 45, 220), 2)
        cv2.imwrite(str(image_path), image)
        overlay = _write_curve_overlay(
            output_dir=root,
            image_path=str(image_path),
            curves=[{
                "label": "1",
                "pixel_points": [[55, 150], [180, 100], [310, 150]],
                "x_real_y_pixel_points": [[80, 150], [75, 100], [70, 150]],
            }],
            semantics={
                "technique": "XPS",
                "orbital": "Al 2p",
                "series_bindings": [{
                    "curve_index": 1,
                    "series": "LIA",
                }],
            },
            peak_analysis=[{
                "curve_index": 1,
                "peaks": [{"peak_position": 75, "binding_energy_eV": 75}],
            }],
            calibration={
                "x": {
                    "ticks": [
                        {"pixel": 55, "value": 80},
                        {"pixel": 310, "value": 70},
                    ]
                }
            },
        )
        assert overlay is not None
        assert overlay.is_file()
        assert overlay.stat().st_size > 5000


def test_xps_peak_labels_follow_curve_index_not_stack_order() -> None:
    x_values = np.linspace(70.0, 80.0, 140)

    def curve(base_y: float, peak_x: float):
        y_values = base_y - 35 * np.exp(
            -0.5 * ((x_values - peak_x) / 0.55) ** 2
        )
        points = [
            [float(x), float(y)]
            for x, y in zip(x_values, y_values)
        ]
        return {
            "pixel_points": [[float(i * 3), float(y)] for i, y in enumerate(y_values)],
            "x_real_y_pixel_points": points,
            "coordinate_space": "x_real_y_pixel",
            "confidence": 0.8,
        }

    curves = [
        curve(200, 74.0),
        curve(100, 75.4),
    ]
    semantics = {
        "technique": "XPS",
        "axis_unit": "eV",
        "series_labels": ["Al2O3", "LIA"],
        "series_bindings": [
            {"curve_index": 1, "series": "Al2O3"},
            {"curve_index": 2, "series": "LIA"},
        ],
    }
    results = _analyze_spectrum_peaks(curves, semantics)
    by_curve = {
        item["curve_index"]: item["series"]
        for item in results
    }
    assert by_curve == {1: "Al2O3", 2: "LIA"}


def test_close_xps_local_maxima_merge_into_one_broad_peak() -> None:
    merged = _merge_close_xps_peaks([
        {
            "peak_position": 98.44,
            "binding_energy_eV": 98.44,
            "relative_intensity": 0.933,
            "prominence": 0.42,
            "detection_confidence": 0.91,
        },
        {
            "peak_position": 99.75,
            "binding_energy_eV": 99.75,
            "relative_intensity": 0.939,
            "prominence": 0.38,
            "detection_confidence": 0.93,
        },
        {
            "peak_position": 102.92,
            "binding_energy_eV": 102.92,
            "relative_intensity": 0.85,
            "prominence": 0.22,
            "detection_confidence": 0.84,
        },
    ])
    assert len(merged) == 2
    assert 99.0 < merged[0]["peak_position"] < 99.2
    assert merged[0]["merged_local_maxima"] == 2
    assert merged[1]["peak_position"] == 102.92


def test_close_xps_peaks_with_resolved_valley_are_preserved() -> None:
    """同一曲线内相邻尖峰若存在真实谷底，不能再被间距规则强并。"""
    x = np.linspace(98.0, 101.0, 301)
    y_pixel = 300.0 - 220.0 * (
        np.exp(-0.5 * ((x - 99.0) / 0.10) ** 2)
        + 0.85 * np.exp(-0.5 * ((x - 99.5) / 0.10) ** 2)
    )
    peaks = [
        {
            "peak_position": 99.0,
            "relative_intensity": 0.9,
            "prominence": 0.40,
            "detection_confidence": 0.85,
        },
        {
            "peak_position": 99.5,
            "relative_intensity": 0.8,
            "prominence": 0.35,
            "detection_confidence": 0.82,
        },
    ]
    resolved = _merge_close_xps_peaks(
        peaks,
        tolerance_ev=0.8,
        x_values=x,
        y_pixel=y_pixel,
    )
    assert [item["peak_position"] for item in resolved] == [99.0, 99.5]
    assert all(
        item["close_peak_resolution"] == "resolved_valley"
        for item in resolved
    )

    shallow_y = 300.0 - 100.0 * (1.0 - ((x - 100.0) / 1.5) ** 2)
    shallow_peaks = [
        {**peaks[0], "peak_position": 99.9},
        {**peaks[1], "peak_position": 100.1},
    ]
    shallow = _merge_close_xps_peaks(
        shallow_peaks,
        tolerance_ev=0.8,
        x_values=x,
        y_pixel=shallow_y,
    )
    assert len(shallow) == 1
    assert shallow[0]["merged_local_maxima"] == 2
    assert shallow[0]["merged_candidate_positions"] == [99.9, 100.1]


def test_analysis_contract_forces_curve_index_names_and_filters_range() -> None:
    data = {
        "n_curves": 2,
        "calibration": {"x_tick_range": [70.0, 106.0]},
        "peak_analysis": [
            {
                "curve_index": 2,
                "series": "Al2O3",
                "peaks": [{"peak_position": 99.4}],
            },
            {
                "curve_index": 1,
                "series": "LIA",
                "peaks": [
                    {"peak_position": 73.9},
                    {"peak_position": 130.0},
                ],
            },
        ],
    }
    semantics = {
        "series_bindings": [
            {"curve_index": 1, "series": "Al2O3"},
            {"curve_index": 2, "series": "LIA"},
        ],
    }
    report = _apply_analysis_contract(data, semantics)
    assert report["passed"] is True
    assert report["out_of_range_peaks_removed"] == 1
    assert {
        item["curve_index"]: item["series"]
        for item in data["peak_analysis"]
    } == {1: "Al2O3", 2: "LIA"}


def test_contract_allows_unlabelled_single_spectrum() -> None:
    data = {
        "n_curves": 1,
        "calibration": {"x_tick_range": [480.0, 505.0]},
        "peak_analysis": [{
            "curve_index": 1,
            "series": "curve_1",
            "peaks": [{"peak_position": 487.27}],
        }],
    }
    report = _apply_analysis_contract(data, {"series_bindings": []})
    assert report["passed"] is True
    assert report["unresolved_peak_curves"] == [1]
    assert report["requires_complete_binding"] is False


def test_lite_parallel_split_keeps_lone_run_on_one_branch() -> None:
    mask = np.zeros((100, 60), dtype=np.uint8)
    for x in range(5, 55):
        mask[20:22, x] = 1
        # Leave only the upper branch visible in the middle columns.
        if x < 28 or x > 35:
            mask[70:72, x] = 1
    split = lite_engine._split_parallel_runs(mask)
    assert split is not None
    upper, lower = split
    assert upper[20:22, 30:35].any()
    assert not lower[20:22, 30:35].any()


def test_filter_components_drops_ocr_text_and_legend_swatch() -> None:
    mask = np.zeros((200, 300), dtype=np.uint8)
    for x in range(10, 55):
        y = int(round(95 - 0.18 * (x - 10)))
        mask[y:y + 2, x] = 1
    for x in range(62, 112):
        mask[85:87, x] = 1
    # Detached legend swatch immediately left of its OCR label.
    mask[150:152, 185:211] = 1
    # Text glyphs inside the legend label box.
    mask[148:158, 216:222] = 1
    mask[148:158, 228:234] = 1

    clean = lite_engine.filter_components(
        mask,
        exclude_boxes=[[212.0, 145.0, 270.0, 163.0]],
    )
    assert clean[:, 180:].sum() == 0
    assert clean[:, 10:55].sum() > 0
    assert clean[:, 62:112].sum() > 0


def test_deconvolution_roles_separate_fit_envelope_and_baseline() -> None:
    xs = np.linspace(0.0, 100.0, 101)

    def gaussian(center: float, width: float, height: float, base: float = 210.0):
        ys = base - height * np.exp(-0.5 * ((xs - center) / width) ** 2)
        return {
            "pixel_points": [
                [float(x), float(y)] for x, y in zip(xs, ys)
            ]
        }

    curves = [
        gaussian(55.0, 9.0, 130.0),
        {
            "pixel_points": [
                [float(x), float(y + 2.0)]
                for x, y in gaussian(55.0, 9.0, 130.0)["pixel_points"][10:91]
            ]
        },
        {
            "pixel_points": [
                [float(x), 220.0 - 0.015 * float(x)] for x in xs
            ]
        },
        gaussian(31.0, 4.0, 45.0, base=219.0),
        gaussian(62.0, 3.5, 85.0, base=219.0),
    ]
    bindings = _deconvolution_role_bindings(curves)
    roles = {item["curve_index"]: item["series"] for item in bindings}
    assert roles == {
        1: "总包络",
        2: "拟合包络",
        3: "基线/辅助线",
        4: "拟合组分 1",
        5: "拟合组分 2",
    }


def test_deconvolution_boundary_peak_is_marked_visibility_limited() -> None:
    x = np.linspace(531.0, 534.0, 80)
    y = 250.0 - 180.0 / (1.0 + np.exp(-(x - 532.3) / 0.35))
    peaks = _detect_peaks_for_figure(
        x,
        y,
        technique="XPS",
        figure_kind="xps_deconvolution",
        curve_confidence=0.7,
    )
    assert len(peaks) == 1
    assert peaks[0]["visibility_limited"] is True
    assert peaks[0]["peak_kind"] == "component_endpoint_candidate"


def test_xps_survey_orbital_candidates_follow_visible_labels() -> None:
    peaks = [
        {"peak_position": 232.323, "binding_energy_eV": 232.323},
        {"peak_position": 284.848, "binding_energy_eV": 284.848},
        {"peak_position": 397.980, "binding_energy_eV": 397.980},
        {"peak_position": 531.313, "binding_energy_eV": 531.313},
    ]
    annotated = _annotate_xps_survey_peaks(
        peaks,
        {"orbital_labels": ["Mo 3d", "C 1s", "N 1s", "Mo 3p", "O 1s"]},
    )
    assert annotated[0]["orbital_candidates"] == ["Mo 3d"]
    assert annotated[1]["orbital_candidates"] == ["C 1s"]
    assert set(annotated[2]["orbital_candidates"]) == {"Mo 3p", "N 1s"}
    assert annotated[3]["orbital_candidates"] == ["O 1s"]


def test_xps_survey_answer_separates_assigned_and_unassigned_peaks() -> None:
    semantics = {
        "available": True,
        "technique": "XPS",
        "figure_kind": "xps_survey",
        "axis_unit": "eV",
        "labels": ["Mo 3d", "C 1s", "N 1s", "Mo 3p", "O 1s"],
        "orbital_labels": ["Mo 3d", "C 1s", "N 1s", "Mo 3p", "O 1s"],
        "series_bindings": [],
    }
    peaks = _annotate_xps_survey_peaks(
        [
            {
                "peak_position": position,
                "binding_energy_eV": position,
                "peak_unit": "eV",
                "relative_intensity": 0.5,
                "detection_confidence": 0.7,
            }
            for position in (
                232.323,
                284.848,
                397.980,
                418.182,
                531.313,
                551.515,
                979.798,
            )
        ],
        semantics,
    )
    data = {
        "status": "ok",
        "engine": "matcurvs_lite",
        "coordinate_space": "x_real_y_pixel",
        "n_curves": 1,
        "curves": [{
            "confidence": 0.93,
            "coordinate_space": "x_real_y_pixel",
            "x_real_y_pixel_points": [[200.0, 50.0], [1000.0, 200.0]],
        }],
        "calibration": {
            "coordinate_space": "x_real_y_pixel",
            "x_axis_calibrated": True,
            "y_axis_calibrated": False,
            "calibration_confidence": 0.95,
            "x_tick_range": [200.0, 1000.0],
            "x_quality": {"calibrated": True, "confidence": 0.95},
        },
        "semantic_context": semantics,
        "peak_analysis": [{
            "series": "curve_1",
            "curve_index": 1,
            "curve_confidence": 0.93,
            "peaks": peaks,
        }],
    }
    data["chart_analysis"] = analyze_chart(data, "分析上传的图谱")
    data["research_readiness"] = data["chart_analysis"]["research_readiness"]

    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._image_evidence_answer([{
        "tool": "extract_curves",
        "result": data,
    }])

    assert "## 图谱结论" in answer
    assert "XPS 全谱（survey）" in answer
    assert "全谱候选峰：" in answer
    assert "232.323 eV（Mo 3d 候选）" in answer
    assert "397.980 eV（Mo 3p/N 1s 邻近候选，需窄扫区分）" in answer
    assert "其他未归属局部峰（需复核" in answer
    assert "418.182 eV" in answer
    assert "不能据此判断价态比例" in answer
    assert "关键坐标与结构检查已通过，可用于候选定量分析" not in answer


def test_material_label_normalization_removes_latex_and_duplicates() -> None:
    assert _normalize_material_label("$Al2O3$") == "Al2O3"
    assert _normalize_material_label("Al2O3 $Al2O3$") == "Al2O3"
    assert _normalize_material_label("Li$_2$MoO$_4$") == "Li2MoO4"


def test_xps_component_labels_identify_deconvolution_without_treating_states_as_samples() -> None:
    """Zn0/ZnO/Zn(OH) 是同一谱图的化学态分峰提示，不是三个样品。"""
    assert _parse_xps_component_label("Zn{") == "Zn0"
    assert _parse_xps_component_label("ZnO") == "ZnO"
    assert _parse_xps_component_label("Zn(OH)") == "Zn(OH)"
    candidates = [
        {"text": "Zn0", "center_x": 356.0, "center_y": 42.5},
        {"text": "ZnO", "center_x": 359.5, "center_y": 63.0},
        {"text": "Zn(OH)", "center_x": 370.5, "center_y": 84.0},
    ]
    assert _looks_like_xps_deconvolution_components(
        candidates,
        (300, 450),
    ) is True


def test_three_colored_xps_components_are_not_promoted_to_envelope() -> None:
    """三组可见拟合组分不应因为其中一条更长就被强标为总包络。"""
    def component(center: float, width: float, height: float, low: float, high: float):
        xs = np.linspace(low, high, 90)
        ys = 220.0 - height * np.exp(-0.5 * ((xs - center) / width) ** 2)
        return {"pixel_points": [[float(x), float(y)] for x, y in zip(xs, ys)]}

    curves = [
        component(70.0, 20.0, 35.0, 0.0, 100.0),
        component(40.0, 10.0, 34.0, 10.0, 100.0),
        component(50.0, 8.0, 130.0, 25.0, 75.0),
    ]
    bindings = _deconvolution_role_bindings(curves)
    assert all("拟合组分" in item["series"] for item in bindings)
    assert all(item["binding_note"] == "structural_role_not_sample_name" for item in bindings)


def test_xps_deconvolution_answer_names_component_roles_not_sample_spectra() -> None:
    roles = [
        {
            "curve_index": index,
            "role": "fitted_component",
            "role_label": label,
            "peak_applicable": True,
        }
        for index, label in enumerate(
            [
                "拟合组分 1（Zn0）",
                "拟合组分 2（ZnO）",
                "拟合组分 3（Zn(OH)）",
            ],
            start=1,
        )
    ]
    curves = [
        {
            "label": item["role_label"],
            "characterization_role": "fitted_component",
            "role_label": item["role_label"],
            "peak_applicable": True,
            "confidence": 0.9,
        }
        for item in roles
    ]
    peaks = [
        {
            "series": label,
            "curve_index": index,
            "curve_confidence": 0.9,
            "peaks": [{
                "binding_energy_eV": position,
                "peak_position": position,
                "relative_intensity": 1.0,
                "detection_confidence": 0.9,
            }],
        }
        for index, (label, position) in enumerate(
            [
                ("拟合组分 1（Zn0）", 1021.371),
                ("拟合组分 2（ZnO）", 1022.213),
                ("拟合组分 3（Zn(OH)）", 1023.178),
            ],
            start=1,
        )
    ]
    semantics = {
        "available": True,
        "technique": "XPS",
        "figure_kind": "xps_deconvolution",
        "orbital": "Zn 2p",
        "axis_unit": "eV",
        "labels": ["Zn 2p", "Zn0", "ZnO", "Zn(OH)"],
        "series_bindings": [],
    }
    data = {
        "n_curves": 3,
        "engine": "matcurvs_lite",
        "curves": curves,
        "calibration": {
            "coordinate_space": "x_real_y_pixel",
            "x_axis_calibrated": True,
            "y_axis_calibrated": False,
            "calibration_confidence": 0.93,
            "x_tick_range": [1018.0, 1026.0],
        },
        "semantic_context": semantics,
        "characterization_checks": {"xps_roles": roles},
        "peak_analysis": peaks,
    }
    data["chart_analysis"] = analyze_chart(data, "分析图谱")
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._image_evidence_answer([{
        "tool": "extract_curves",
        "result": data,
    }])
    assert "XPS Zn 2p 分峰/拟合图" in answer
    assert "曲线角色：拟合组分 3 条" in answer
    assert "峰分析仅针对样品谱" not in answer
    assert "样品谱 3 条" not in answer
    assert "1021.371 eV" in answer
    assert "Zn(OH)" in answer
