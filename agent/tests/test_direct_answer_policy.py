from __future__ import annotations

from agent.core import MaterialsAgent
from agent.routing.direct_answer_policy import (
    DIRECT_ROUTE_ACRONYM_DEFINITION,
    DIRECT_ROUTE_CAPABILITY_BOUNDARY,
    DIRECT_ROUTE_GENERAL_KNOWLEDGE,
    DIRECT_ROUTE_LITERATURE,
    DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR,
    DIRECT_ROUTE_NONE,
    current_request_text,
    plan_direct_answer,
)


def test_direct_answer_routes_have_deterministic_precedence() -> None:
    acronym = plan_direct_answer("YSZ是什么材料？")
    assert acronym.route == DIRECT_ROUTE_ACRONYM_DEFINITION
    assert acronym.skips_planner is True

    overview = plan_direct_answer("王小明课题组做什么的？")
    assert overview.route == DIRECT_ROUTE_GENERAL_KNOWLEDGE
    assert overview.entity_prior is None

    prior = plan_direct_answer("刘建军课题组是做什么材料的？")
    assert prior.route == DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR
    assert prior.entity_prior is not None
    assert "刘建军" in str(prior.entity_prior.get("canonical_name") or "")

    literature = plan_direct_answer("解释XRD Rietveld精修的基本原理。")
    assert literature.route == DIRECT_ROUTE_LITERATURE
    assert literature.literature_query == "解释XRD Rietveld精修的基本原理。"

    structured = plan_direct_answer("计算LiCoO2的摩尔质量")
    assert structured.route == DIRECT_ROUTE_NONE

    structure_property = plan_direct_answer(
        "如果提供 CIF 文件，当前系统能否预测形成能、体积、力或应力？"
    )
    assert structure_property.route == DIRECT_ROUTE_CAPABILITY_BOUNDARY
    assert "11 维成分级" in (structure_property.capability_answer or "")
    assert "并不是 Materials Project 许可限制" in (
        structure_property.capability_answer or ""
    )

    poscar = plan_direct_answer(
        "当前系统能否把上传的 CIF 文件转换为 POSCAR？"
    )
    assert poscar.route == DIRECT_ROUTE_CAPABILITY_BOUNDARY
    assert "不支持将上传的 CIF 文件转换为 POSCAR" in (
        poscar.capability_answer or ""
    )


def test_direct_answer_respects_attachment_and_tool_availability() -> None:
    attached = plan_direct_answer(
        "解释XRD Rietveld精修的基本原理",
        has_attachment=True,
    )
    assert attached.route == DIRECT_ROUTE_NONE
    assert attached.reason == "attachment_route_takes_precedence"

    unavailable = plan_direct_answer(
        "解释XRD Rietveld精修的基本原理",
        literature_available=False,
    )
    assert unavailable.route == DIRECT_ROUTE_NONE


def test_direct_answer_uses_only_current_request_not_history() -> None:
    question = (
        "上一轮讨论了刘建军课题组。"
        "当前问题：李四课题组主要用于哪些材料研究？"
    )
    decision = plan_direct_answer(question)
    assert current_request_text(question) == "李四课题组主要用于哪些材料研究？"
    assert decision.route == DIRECT_ROUTE_GENERAL_KNOWLEDGE
    assert decision.entity_prior is None


def test_core_compatibility_wrappers_delegate_to_central_policy() -> None:
    acronym = "YSZ是什么材料？"
    assert (
        MaterialsAgent._should_answer_acronym_definition_directly(acronym)
        is True
    )
    assert (
        MaterialsAgent._should_use_general_knowledge_directly(
            "王小明课题组做什么的？"
        )
        is True
    )
    assert (
        MaterialsAgent._should_route_literature_directly(
            "解释XRD Rietveld精修的基本原理"
        )
        is True
    )
    assert MaterialsAgent._current_request_text(
        "历史文本。当前问题：解释XRD原理"
    ) == "解释XRD原理"
