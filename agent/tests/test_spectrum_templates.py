from __future__ import annotations

from unittest import mock

from agent.contracts import TaskContext
from agent.core import MaterialsAgent


def _context(task_id: str) -> TaskContext:
    return TaskContext(
        user_id="template-test-user",
        session_id="template-session",
        task_id=task_id,
        workflow_id="template-workflow",
        request_id=f"{task_id}-request",
    )


def test_requested_spectrum_templates_are_detected_without_hijacking_analysis() -> None:
    assert MaterialsAgent._spectrum_template_families("输出典型的xps，xrd图") == [
        "xps",
        "xrd",
    ]
    assert MaterialsAgent._spectrum_template_families(
        "输出典型的xps,xrd，els图"
    ) == ["xps", "xrd", "eels"]
    assert MaterialsAgent._spectrum_template_families(
        "输出典型 EELS 谱图"
    ) == ["eels"]
    assert MaterialsAgent._spectrum_template_families("画一张XRD示意图") == ["xrd"]
    assert MaterialsAgent._spectrum_template_families("分析上传的XRD图") == []
    assert MaterialsAgent._spectrum_template_families(
        "分析上传的XRD图，提取曲线和峰位"
    ) == []
    assert MaterialsAgent._spectrum_template_families(
        "结合知识库解释上传图谱的物理意义"
    ) == []
    assert MaterialsAgent._spectrum_template_families("XPS 的横轴是什么") == []
    assert not MaterialsAgent._attachment_analysis_requested(
        "输出典型XPS图，不要分析附件",
        has_attachment=True,
    )
    assert MaterialsAgent._attachment_analysis_requested(
        "分析这张上传的XRD图",
        has_attachment=True,
    )


def test_template_request_returns_illustrative_png_artifacts(tmp_path) -> None:
    agent = MaterialsAgent(client=object())
    context = _context("template-task")
    with mock.patch(
        "agent.core._load_config",
        return_value={"paths": {"outputs_dir": str(tmp_path)}},
    ):
        result = agent.run("输出典型的xps，xrd图", context=context)

    files = result["figure_files"]
    assert result["outcome_class"] == "success"
    assert result["illustrative_only"] is True
    assert len(files) == 2
    assert [path.endswith((".png",)) for path in files] == [True, True]
    assert [path.rsplit("/", 1)[-1] for path in files] == [
        "typical_xps_survey.png",
        "typical_xrd_pattern.png",
    ]
    for filename in files:
        with open(filename, "rb") as handle:
            assert handle.read(8) == b"\x89PNG\r\n\x1a\n"
    assert "不是实测数据" in result["answer"]
    assert "spectrum_template_generator" in result["evidence"][0]["tool"]


def test_illustrative_request_wins_even_when_an_image_is_attached(tmp_path) -> None:
    image = tmp_path / "test_xrd_pattern.png"
    image.write_bytes(b"not-needed-for-template-generation")
    agent = MaterialsAgent(client=object())

    with mock.patch(
        "agent.core._load_config",
        return_value={"paths": {"outputs_dir": str(tmp_path / "outputs")}},
    ):
        result = agent.run(
            "输出典型的xps,xrd，els图\n"
            f"附件路径：{image}",
            context=_context("attached-template-task"),
        )

    files = result["figure_files"]
    assert result["outcome_class"] == "success"
    assert result["illustrative_only"] is True
    assert [path.rsplit("/", 1)[-1] for path in files] == [
        "typical_xps_survey.png",
        "typical_xrd_pattern.png",
        "typical_eels_spectrum.png",
    ]
    assert "EELS" in result["answer"]
    assert "不是实测数据" in result["answer"]
    assert not any(
        item.get("tool") in {"analyze_xrd_image", "extract_curves"}
        for item in result["evidence"]
    )
    for filename in files:
        with open(filename, "rb") as handle:
            assert handle.read(8) == b"\x89PNG\r\n\x1a\n"


def test_measured_attachment_analysis_keeps_priority_over_generic_plot_wording(
    tmp_path,
) -> None:
    image = tmp_path / "test_xrd_pattern.png"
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
            "result": {"error": "synthetic_test_stop"},
            "error": {"code": "synthetic_test_stop"},
        }

    agent.register("detect_image_type", detect_image_type)
    agent.register("extract_curves", extract_curves)
    result = agent.run(
        "分析上传的XRD图，提取曲线和峰位\n"
        f"附件路径：{image}",
        context=_context("attachment-analysis-task"),
    )

    assert "extract_curves" in [name for name, _ in calls]
    assert "spectrum_templates" not in result
    assert not result.get("figure_files")


def test_mixed_request_returns_attachment_analysis_and_templates_separately(
    tmp_path,
) -> None:
    image = tmp_path / "mixed.png"
    image.write_bytes(b"fake-image")
    agent = MaterialsAgent(client=object())
    calls: list[str] = []

    def detect_image_type(**kwargs):
        calls.append("detect_image_type")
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
        calls.append("extract_curves")
        return {
            "status": "error",
            "result": {"error": "synthetic_test_stop"},
            "error": {"code": "synthetic_test_stop"},
        }

    agent.register("detect_image_type", detect_image_type)
    agent.register("extract_curves", extract_curves)
    with mock.patch(
        "agent.core._load_config",
        return_value={"paths": {"outputs_dir": str(tmp_path / "outputs")}},
    ):
        result = agent.run(
            "分析这张上传的XRD图，并输出典型 XPS 和 EELS 示意图\n"
            f"附件路径：{image}",
            context=_context("mixed-template-task"),
        )

    assert "extract_curves" in calls
    template_block = result["spectrum_templates"]
    assert template_block["families"] == ["xps", "eels"]
    assert template_block["illustrative_only"] is True
    assert [path.rsplit("/", 1)[-1] for path in template_block["figure_files"]] == [
        "typical_xps_survey.png",
        "typical_eels_spectrum.png",
    ]
    assert "非实测数据" in result["answer"]
