from __future__ import annotations

import cv2
import numpy as np

from agent.chart_analyzer import analyze_chart, infer_chart_family
from agent.core import MaterialsAgent
from mcp_servers.matcurvs_tool import _bind_series_by_color


def _xrd_layout_data() -> dict:
    return {
        "n_curves": 3,
        "curves": [
            {"confidence": 0.8},
            {"confidence": 0.8},
            {"confidence": 0.8},
        ],
        "calibration": {
            "coordinate_space": "x_real_y_pixel",
            "calibration_confidence": 0.7,
            "x_tick_range": [10, 80],
            "x_quality": {"confidence": 0.93},
            "x": {
                "ticks": [
                    {"value": 10},
                    {"value": 20},
                    {"value": 80},
                ]
            },
        },
        "semantic_context": {
            "available": True,
            "technique": None,
            "axis_unit": None,
            "axis_titles": ["Intensity (a.u.)"],
            "labels": [
                "Co2(OH)3Cl@GS",
                "bare Co2(OH)3Cl",
                "JCPDS 73-2134",
            ],
            "series_bindings": [
                {"curve_index": 1, "series": "Co2(OH)3Cl@GS"},
                {"curve_index": 2, "series": "bare Co2(OH)3Cl"},
                {"curve_index": 3, "series": "JCPDS 73-2134"},
            ],
            "annotation_labels": ["101", "113", "024", "220"],
            "miller_labels": ["101", "113", "024", "220"],
        },
        "peak_analysis": [
            {
                "series": "Co2(OH)3Cl@GS",
                "curve_index": 1,
                "peaks": [
                    {"peak_position": 16.685, "relative_intensity": 0.42},
                    {"peak_position": 31.636, "relative_intensity": 0.43},
                    {"peak_position": 39.23, "relative_intensity": 0.46},
                ],
            },
            {
                "series": "bare Co2(OH)3Cl",
                "curve_index": 2,
                "peaks": [
                    {"peak_position": 15.973, "relative_intensity": 1.0},
                    {"peak_position": 38.993, "relative_intensity": 0.64},
                ],
            },
            {
                "series": "JCPDS 73-2134",
                "curve_index": 3,
                "peaks": [{"peak_position": 38.993, "relative_intensity": 1.0}],
            },
        ],
    }


def test_jcpds_layout_recovers_xrd_when_ocr_misses_2theta() -> None:
    data = _xrd_layout_data()
    assert infer_chart_family(data, "分析上传的图谱") == "XRD"
    result = analyze_chart(data, "分析上传的图谱")
    assert result["chart_family"] == "XRD"
    first = result["features"]["peak_series"][0]["peaks"][0]
    assert abs(first["d_spacing_angstrom"] - 5.3) < 0.2


def test_xrd_answer_marks_miller_indices_and_jcpds_reference() -> None:
    data = _xrd_layout_data()
    data["semantic_context"]["technique"] = "XRD"
    data["semantic_context"]["axis_unit"] = "degree"
    data["chart_analysis"] = analyze_chart(data, "分析上传的图谱")
    evidence = [{
        "tool": "extract_curves",
        "result": {"status": "degraded", "result": data},
    }]
    answer = MaterialsAgent.__new__(MaterialsAgent)._image_evidence_answer(
        evidence
    )
    assert "结论：这是一张 XRD 谱图" in answer
    assert "Co2(OH)3Cl@GS：检测到 3 个候选峰" in answer
    assert "d≈" in answer
    assert "图中参考谱：JCPDS 73-2134" in answer
    assert "Miller 指数，不是 2θ 数值" in answer
    assert "可读的数值标注：113、024、220" not in answer


def test_legend_color_binding_leaves_jcpds_unbound_without_blue_curve() -> None:
    image = np.full((240, 420, 3), 255, dtype=np.uint8)
    cv2.line(image, (80, 100), (390, 100), (10, 10, 10), 2)
    cv2.line(image, (80, 150), (390, 150), (40, 40, 220), 2)
    candidates = [
        {
            "text": "Co2(OH)3Cl@GS",
            "cleaned_text": "Co2(OH)3Cl@GS",
            "center_y": 20,
            "color_class": "black",
            "ocr_score": 0.98,
        },
        {
            "text": "bare Co2(OH)3Cl",
            "cleaned_text": "bare Co2(OH)3Cl",
            "center_y": 35,
            "color_class": "red",
            "ocr_score": 0.98,
        },
        {
            "text": "JCPDS 73-2134",
            "cleaned_text": "JCPDS 73-2134",
            "center_y": 50,
            "color_class": "blue",
            "ocr_score": 0.98,
        },
    ]
    curves = [
        {"pixel_points": [[80, 100], [220, 100], [390, 100]]},
        {"pixel_points": [[80, 150], [220, 150], [390, 150]]},
        {"pixel_points": [[80, 100], [220, 100], [390, 100]]},
    ]
    bindings = _bind_series_by_color(candidates, curves, image)
    assert [(item["curve_index"], item["series"]) for item in bindings] == [
        (1, "Co2(OH)3Cl@GS"),
        (2, "bare Co2(OH)3Cl"),
    ]
