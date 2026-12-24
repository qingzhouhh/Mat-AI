from __future__ import annotations

import pytest

from agent.request_router import route_request
from agent.xrd_prediction_route import (
    extract_xrd_formula,
    extract_xrd_source,
    plan_xrd_prediction_request,
)


@pytest.mark.parametrize(
    ("question", "formula", "source", "material_id"),
    [
        (
            "模拟 Fe3O4 的 XRD，明确使用 Materials Project。",
            "Fe3O4",
            "materials_project",
            None,
        ),
        (
            "使用 Materials Project（mp-19306）模拟 Fe3O4 的 XRD",
            "Fe3O4",
            "materials_project",
            "mp-19306",
        ),
        (
            "用 MP库查 Fe3O4 的 XRD 衍射峰",
            "Fe3O4",
            "materials_project",
            None,
        ),
        (
            "用 Materials Project 模拟 mp-19306 的 XRD",
            None,
            "materials_project",
            "mp-19306",
        ),
        (
            "用Materials Project模拟mp-19306的XRD",
            None,
            "materials_project",
            "mp-19306",
        ),
        (
            "使用 Cu Kα 输出 SiO2 的 XRD",
            "SiO2",
            "local",
            None,
        ),
        (
            "输出SIO2 alpha-quartz的XRD",
            "SiO2",
            "local",
            None,
        ),
    ],
)
def test_xrd_prediction_plan_handles_general_source_and_formula_forms(
    question: str,
    formula: str | None,
    source: str,
    material_id: str | None,
) -> None:
    plan = plan_xrd_prediction_request(question)
    assert plan == {
        "formula": formula,
        "source": source,
        "material_id": material_id,
    }


def test_xrd_source_extraction_distinguishes_radiation_from_material() -> None:
    assert extract_xrd_formula("使用 Cu Kα 模拟 Fe3O4 的 XRD") == "Fe3O4"
    assert extract_xrd_source("使用 Cu Kα 模拟 Fe3O4 的 XRD") == ("local", None)
    assert extract_xrd_source("用 MPAPI 对比 Fe3O4 的 XRD") == (
        "materials_project",
        None,
    )


@pytest.mark.parametrize(
    "question",
    [
        "解释 Fe3O4 的 XRD 原理",
        "Fe3O4 的 XRD 峰位偏移原因是什么？",
        "对比 Fe3O4 和 Fe2O3 的 XRD",
        "提取 YSZ 薄膜的 XRD 峰位",
        "XRD 是什么",
    ],
)
def test_xrd_plan_does_not_capture_knowledge_or_ambiguous_requests(
    question: str,
) -> None:
    assert plan_xrd_prediction_request(question) is None
    route = route_request(question)
    assert route["resource_class"] == "model", question


@pytest.mark.parametrize(
    "question",
    [
        "模拟 Fe3O4 的 XRD，明确使用 Materials Project。",
        "用 MP库查 Fe3O4 的 XRD 衍射峰",
        "用 Materials Project 模拟 mp-19306 的 XRD",
        "用Materials Project模拟mp-19306的XRD",
        "输出SIO2 alpha-quartz的XRD",
        "使用 Cu Kα 模拟 Fe3O4 的 XRD",
    ],
)
def test_router_sends_explicit_xrd_prediction_to_cpu(question: str) -> None:
    route = route_request(question)
    assert route["route"] == "structured_xrd"
    assert route["resource_class"] == "cpu"
    assert route["requires_model"] is False
    assert route["planned_tool"] == "predict_xrd_peaks"
