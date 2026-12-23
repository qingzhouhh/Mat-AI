from __future__ import annotations

from unittest import mock

from agent.contracts import TaskContext
from agent.core import MaterialsAgent


def test_requested_spectrum_templates_are_detected_without_hijacking_analysis() -> None:
    assert MaterialsAgent._spectrum_template_families("输出典型的xps，xrd图") == [
        "xps",
        "xrd",
    ]
    assert MaterialsAgent._spectrum_template_families("画一张XRD示意图") == ["xrd"]
    assert MaterialsAgent._spectrum_template_families("分析上传的XRD图") == []
    assert MaterialsAgent._spectrum_template_families("XPS 的横轴是什么") == []


def test_template_request_returns_illustrative_png_artifacts(tmp_path) -> None:
    agent = MaterialsAgent(client=object())
    context = TaskContext(
        user_id="template-test-user",
        session_id="template-session",
        task_id="template-task",
        workflow_id="template-workflow",
        request_id="template-request",
    )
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
