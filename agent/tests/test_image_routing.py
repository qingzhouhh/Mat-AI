from __future__ import annotations

import tempfile
from pathlib import Path

from agent.core import MaterialsAgent
from agent.contracts import TaskContext


def test_explicit_image_type_is_extracted_from_current_question() -> None:
    history = (
        "user: 分析这个显微图\n"
        "当前问题：分析这个Rietveld图"
    )
    requested = MaterialsAgent._requested_image_analysis(history)
    assert requested == {"family": "chart", "technique": "Rietveld"}


def test_explicit_ftir_and_uv_vis_optical_types_are_routed_as_charts() -> None:
    cases = {
        "分析这个 FTIR 透射谱": "FTIR",
        "分析这个反射率谱图": "UV-Vis",
        "分析这个透过率谱图": "UV-Vis",
        "analyze this reflectance spectrum": "UV-Vis",
    }
    for question, expected in cases.items():
        requested = MaterialsAgent._requested_image_analysis(
            f"当前问题：{question}"
        )
        assert requested == {"family": "chart", "technique": expected}


def test_explicit_rietveld_conflicts_with_confident_micrograph() -> None:
    requested = {"family": "chart", "technique": "Rietveld"}
    detected = {
        "type": "micrograph",
        "foreground_ratio": 0.576,
        "has_frame": False,
    }
    decision = MaterialsAgent._image_route_decision(
        requested,
        "micrograph",
        detected,
    )
    assert decision["route"] == "blocked_conflict"
    assert decision["needs_review"] is True
    assert decision["detected_type"] == "micrograph"
    assert decision["requested_type"] == "Rietveld"


def test_explicit_chart_can_override_weak_visual_detection() -> None:
    requested = {"family": "chart", "technique": "XRD"}
    detected = {
        "type": "micrograph",
        "foreground_ratio": 0.20,
        "has_frame": False,
    }
    decision = MaterialsAgent._image_route_decision(
        requested,
        "micrograph",
        detected,
    )
    assert decision["route"] == "explicit_intent_overrides_detector"
    assert decision["effective_family"] == "chart"
    assert decision["needs_review"] is True


def test_generic_curve_wording_is_corrected_for_textured_sem() -> None:
    requested = {"family": "chart", "technique": "chart"}
    detected = {
        "type": "micrograph",
        "foreground_ratio": 0.513,
        "col_cv": 0.15,
        "row_cv": 0.13,
        "has_frame": True,
        "horizontal_rules": 76,
        "vertical_rules": 2,
    }
    decision = MaterialsAgent._image_route_decision(
        requested,
        "micrograph",
        detected,
    )
    assert decision["route"] == "requested_type_corrected"
    assert decision["effective_family"] == "micrograph"
    assert decision["effective_type"] == "micrograph"
    assert decision["needs_review"] is True


def test_failed_chart_extraction_does_not_fall_back_to_wrong_image_tools() -> None:
    with tempfile.TemporaryDirectory() as directory:
        image = Path(directory) / "xps_o1s.jpg"
        image.write_bytes(b"fake-image")
        agent = MaterialsAgent(client=object())
        calls: list[tuple[str, dict]] = []

        def detect_image_type(**kwargs):
            calls.append(("detect_image_type", kwargs))
            return {
                "status": "ok",
                "result": {
                    "type": "line_chart",
                    "recommended_route": "chart",
                    "foreground_ratio": 0.08,
                    "has_frame": True,
                },
            }

        def extract_curves(**kwargs):
            calls.append(("extract_curves", kwargs))
            return {
                "status": "error",
                "result": {
                    "error": "curve_extraction_failed",
                    "detail": "simulated cold-cache failure",
                },
                "error": {
                    "code": "curve_extraction_failed",
                    "detail": "simulated cold-cache failure",
                },
            }

        def unexpected_tool(name: str):
            def _call(**kwargs):
                calls.append((name, kwargs))
                raise AssertionError(
                    f"{name} must not be called after a routed chart failure"
                )
            return _call

        agent.register("detect_image_type", detect_image_type)
        agent.register("extract_curves", extract_curves)
        agent.register("analyze_image", unexpected_tool("analyze_image"))
        agent.register(
            "analyze_curve_file",
            unexpected_tool("analyze_curve_file"),
        )
        result = agent.run(
            "分析上传的图谱，提取曲线、峰值和可靠性。\n"
            f"附件路径：{image}",
            answer_mode="deterministic",
            context=TaskContext("test", "test", "test"),
        )

    called = [name for name, _ in calls]
    assert "extract_curves" in called
    assert "analyze_image" not in called
    assert "analyze_curve_file" not in called
    assert "没有把该图改当显微图处理" in result["answer"]
    assert "比例尺" not in result["answer"]
    trace_tools = [item["tool"] for item in result["trace"]]
    assert "extract_curves" in trace_tools
    assert "analyze_image" not in trace_tools
    assert "analyze_curve_file" not in trace_tools
    assert trace_tools[-1] == "finish"
