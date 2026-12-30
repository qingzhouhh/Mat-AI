from __future__ import annotations

from typing import Any

import pytest

from agent.context_governance import (
    CONTEXT_METRICS,
    context_checkpoint,
    extract_constraints,
    govern_conversation,
    render_context_prompt,
    verify_context_checkpoint,
)
from agent.worker import _agent_prompt


def _job(*, checkpoint_json: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "job_id": "job-context",
        "workflow_id": "workflow-context",
        "operation": "agent.analyze",
        "user_id": "user-context",
        "session_id": "session-context",
        "request_id": "request-context",
        "checkpoint_json": checkpoint_json,
    }


def test_extracts_structured_material_constraints() -> None:
    constraints = extract_constraints(
        "分析 Fe2O3 在 573 K、2.5 GPa 下的 DFT 计算数据。",
        source_turn=1,
    )
    rendered = {(item.attribute, item.value) for item in constraints}

    assert ("formula", "Fe2O3") in rendered
    assert ("temperature", "573 K") in rendered
    assert ("pressure", "2.5 GPa") in rendered
    assert ("method", "DFT") in rendered
    assert ("evidence_domain", "calculation") in rendered


def test_explicit_user_revision_supersedes_old_constraints() -> None:
    history = [{"role": "user", "content": "分析 Fe2O3 在 300 K 的 DFT 结果"}]
    governed = govern_conversation(
        "改为 500 K，只用实验数据",
        history,
        record_metrics=False,
    )

    assert governed["requires_review"] is False
    assert governed["conflicts"] == []
    active = {
        item["attribute"]: item["value"]
        for item in governed["active_constraints"]
    }
    assert active["temperature"] == "500 K"
    assert active["evidence_domain"] == "experiment"
    superseded = {
        item["attribute"]: item["value"]
        for item in governed["superseded_constraints"]
    }
    assert superseded["temperature"] == "300 K"
    assert superseded["evidence_domain"] == "calculation"


def test_unmarked_contradiction_requires_review() -> None:
    history = [{"role": "user", "content": "分析 Fe2O3 在 300 K 的 DFT 结果"}]
    governed = govern_conversation(
        "再分析 Fe2O3 在 600 K 的 DFT 结果",
        history,
        record_metrics=False,
    )

    assert governed["requires_review"] is True
    assert governed["conflicts"][0]["attribute"] == "temperature"
    values = {
        item["value"]
        for item in governed["conflicts"][0]["candidates"]
    }
    assert values == {"300 K", "600 K"}
    prompt = render_context_prompt("再分析 Fe2O3 在 600 K 的 DFT 结果", governed)
    assert "未解决冲突" in prompt
    assert "必须进入 needs_review" in prompt
    assert "当前问题：" in prompt


def test_new_formula_question_supersedes_previous_formula_scope() -> None:
    history = [
        {
            "role": "user",
            "content": "模拟 α-石英 SiO2 的 Cu Kα XRD（2θ≤60°），列出前四个峰位。",
        },
        {"role": "assistant", "content": "已给出 SiO2 的四个峰位。"},
    ]
    governed = govern_conversation(
        "计算 LiFePO4 的摩尔质量、元素组成和质量分数。",
        history,
        record_metrics=False,
    )

    assert governed["requires_review"] is False
    assert governed["conflicts"] == []
    active_formulas = [
        item["value"]
        for item in governed["active_constraints"]
        if item["attribute"] == "formula"
    ]
    assert active_formulas == ["LiFePO4"]
    superseded = [
        item
        for item in governed["superseded_constraints"]
        if item["attribute"] == "formula"
    ]
    assert len(superseded) == 1
    assert superseded[0]["value"] == "SiO2"
    assert superseded[0]["superseded_by"] == "LiFePO4"
    assert superseded[0]["reason"] == "explicit_formula_scope_change"


def test_multiple_formulas_in_same_turn_are_comparison_not_conflict() -> None:
    history = [{"role": "user", "content": "分析 SiO2 的 XRD 峰位。"}]
    governed = govern_conversation(
        "比较 LiCoO2、LiFePO4 和 LiMn2O4 的理论容量。",
        history,
        record_metrics=False,
    )

    assert governed["requires_review"] is False
    assert governed["conflicts"] == []
    active_formulas = {
        item["value"]
        for item in governed["active_constraints"]
        if item["attribute"] == "formula"
    }
    assert active_formulas == {"LiCoO2", "LiFePO4", "LiMn2O4"}


def test_long_turn_constraints_survive_display_truncation() -> None:
    noisy_history = "背景说明 " * 350
    history = [{
        "role": "user",
        "content": noisy_history + " 目标条件为 450 K，使用 PBE 计算。",
    }]
    governed = govern_conversation(
        "继续",
        history,
        max_turn_chars=120,
        record_metrics=False,
    )

    active = {
        item["attribute"]: item["value"]
        for item in governed["active_constraints"]
    }
    assert active["temperature"] == "450 K"
    assert active["method"] == "PBE"
    assert governed["summary"]["truncated_turn_count"] == 1
    assert governed["summary"]["compressed"] is True
    assert len(governed["history_turns"][0]["content"]) <= 120


def test_history_budget_is_bounded_deterministic_and_auditable() -> None:
    history = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"turn-{index} " + ("x" * 180)}
        for index in range(12)
    ]
    first = govern_conversation(
        "current question",
        history,
        max_history_turns=4,
        max_chars=420,
        max_turn_chars=160,
        record_metrics=False,
    )
    second = govern_conversation(
        "current question",
        history,
        max_history_turns=4,
        max_chars=420,
        max_turn_chars=160,
        record_metrics=False,
    )

    assert first["summary"]["turn_count_original"] == 12
    assert first["summary"]["turn_count_kept"] < 4
    assert first["summary"]["omitted_turn_count"] > 0
    assert first["summary"]["compressed"] is True
    assert first["summary"]["summary_sha256"] == second["summary"]["summary_sha256"]
    assert first["history_turns"] == second["history_turns"]
    assert first["history_turns"][-1]["content"].startswith("turn-11")
    rendered_chars = sum(len(item["content"]) for item in first["history_turns"])
    assert rendered_chars <= 420


def test_checkpoint_round_trip_and_mismatch_fail_closed() -> None:
    history = [{"role": "user", "content": "分析 Fe2O3 在 300 K 的 DFT 结果"}]
    governed = govern_conversation("继续", history, record_metrics=False)
    checkpoint = context_checkpoint(governed)
    verification = verify_context_checkpoint(
        governed,
        {"context_governance": checkpoint},
        record_metrics=False,
    )

    assert verification["status"] == "resumed"
    assert verification["resumed"] is True
    assert verification["expected_summary_sha256"] == checkpoint["summary_sha256"]

    before = CONTEXT_METRICS.snapshot()["checkpoint_mismatch"]
    changed = govern_conversation("改为 500 K", history, record_metrics=False)
    with pytest.raises(ValueError, match="context checkpoint mismatch"):
        verify_context_checkpoint(
            changed,
            {"context_governance": checkpoint},
            record_metrics=True,
        )
    after = CONTEXT_METRICS.snapshot()["checkpoint_mismatch"]
    assert after == before + 1


def test_worker_conflicting_context_stops_before_tool_or_model() -> None:
    class FailIfCalledAgent:
        def run(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("agent must not run with unresolved context conflict")

    result = _agent_prompt(
        FailIfCalledAgent(),
        {
            "message": "分析 Fe2O3 在 600 K 的 DFT 结果",
            "conversation": [
                {"role": "user", "content": "分析 Fe2O3 在 300 K 的 DFT 结果"}
            ],
        },
        _job(),
    )

    assert result["status"] == "needs_review"
    assert result["review_required"] is True
    assert result["warnings"] == ["context_constraint_conflict"]
    assert result["context_governance"]["requires_review"] is True
    assert result["conflicts"][0]["attribute"] == "temperature"
    assert "不执行工具或模型" in result["answer"]


def test_worker_explicit_revision_reaches_agent_with_governed_context() -> None:
    received: list[str] = []

    class FakeAgent:
        def run(
            self,
            prompt: str,
            *,
            context: Any = None,
            answer_mode: str = "auto",
            progress_callback: Any = None,
            answer_delta_callback: Any = None,
        ) -> dict[str, Any]:
            received.append(prompt)
            return {
                "status": "ok",
                "answer": "已按 500 K 更新。",
                "evidence": [],
            }

    result = _agent_prompt(
        FakeAgent(),
        {
            "message": "改为 500 K",
            "conversation": [
                {"role": "user", "content": "分析 Fe2O3 在 300 K 的 DFT 结果"}
            ],
        },
        _job(),
    )

    assert len(received) == 1
    assert "已被替代约束" in received[0]
    assert "temperature=500 K" in received[0]
    assert result["status"] == "ok"
    assert result["context_governance"]["superseded_constraint_count"] >= 1
    assert result["context_governance"]["checkpoint_status"] == "fresh"


def test_worker_new_formula_question_reaches_agent_without_review() -> None:
    received: list[str] = []

    class FakeAgent:
        def run(
            self,
            prompt: str,
            *,
            context: Any = None,
            answer_mode: str = "auto",
            progress_callback: Any = None,
            answer_delta_callback: Any = None,
        ) -> dict[str, Any]:
            received.append(prompt)
            return {
                "status": "ok",
                "answer": "LiFePO4 的摩尔质量为 157.76 g/mol。",
                "evidence": [],
            }

    result = _agent_prompt(
        FakeAgent(),
        {
            "message": "计算 LiFePO4 的摩尔质量、元素组成和质量分数。",
            "conversation": [
                {
                    "role": "user",
                    "content": "模拟 α-石英 SiO2 的 Cu Kα XRD（2θ≤60°）。",
                },
                {"role": "assistant", "content": "已给出 SiO2 的峰位。"},
            ],
        },
        _job(),
    )

    assert len(received) == 1
    assert "formula=LiFePO4" in received[0]
    assert "formula=SiO2" in received[0]
    assert result["status"] == "ok"
    assert result.get("review_required") is not True
    assert result["context_governance"]["requires_review"] is False
    assert result["context_governance"]["superseded_constraint_count"] == 1
    assert result["context_governance"]["conflict_count"] == 0


def test_worker_checkpoint_mismatch_prevents_agent_execution() -> None:
    class FailIfCalledAgent:
        def run(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("agent must not run after context checkpoint mismatch")

    old = govern_conversation(
        "分析 Fe2O3 在 300 K 的 DFT 结果",
        [],
        record_metrics=False,
    )
    old_checkpoint = context_checkpoint(old)
    job = _job(checkpoint_json={"context_governance": old_checkpoint})

    with pytest.raises(ValueError, match="context checkpoint mismatch"):
        _agent_prompt(
            FailIfCalledAgent(),
            {
                "message": "改为 500 K",
                "conversation": [
                    {"role": "user", "content": "分析 Fe2O3 在 300 K 的 DFT 结果"}
                ],
            },
            job,
        )
