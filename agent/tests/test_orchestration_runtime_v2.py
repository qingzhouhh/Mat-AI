from __future__ import annotations

import pytest

from agent.core import MaterialsAgent
from agent.orchestration import (
    EvidenceVerifierV2,
    ORCHESTRATION_PROFILE_ENV,
    OrchestrationRuntime,
    OrchestrationRuntimeV2,
    build_orchestration_runtime,
)
from agent.tool_contracts import normalize_tool_result
from agent.workflows.verifier_v2 import AgentTaskVerifierV2


def _literature_evidence(
    *,
    sufficiency: str,
    outer_status: str = "ok",
    results: list[dict[str, str]] | None = None,
) -> dict:
    payload = normalize_tool_result(
        "search_literature",
        {
            "status": outer_status,
            "result": {
                "results": results
                if results is not None
                else [{"source": "fixture-paper"}],
                "evidence_sufficiency": sufficiency,
            },
            "source": "literature-index",
        },
    )
    return {
        "tool": "search_literature",
        "args": {"query": "fixture query"},
        "result": payload.model_dump(mode="json"),
    }


def test_runtime_factory_defaults_to_v2_and_has_explicit_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ORCHESTRATION_PROFILE_ENV, raising=False)
    runtime = build_orchestration_runtime()
    assert type(runtime) is OrchestrationRuntimeV2
    assert isinstance(runtime.verifier, EvidenceVerifierV2)

    contract = OrchestrationRuntimeV2.component_contract()
    assert contract["schema_version"] == "mat-ai/orchestration-contract/v2"
    assert contract["selected_profile"] == "v2"
    assert contract["components"]["verifier"] == (
        "agent.orchestration.runtime_v2.EvidenceVerifierV2"
    )
    assert contract["components"]["task_verifier"] == (
        "agent.workflows.verifier_v2.AgentTaskVerifierV2"
    )
    assert contract["rollback"]["environment_variable"] == (
        ORCHESTRATION_PROFILE_ENV
    )

    monkeypatch.setenv(ORCHESTRATION_PROFILE_ENV, "v1")
    rollback = build_orchestration_runtime()
    assert type(rollback) is OrchestrationRuntime


def test_runtime_rejects_unknown_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ORCHESTRATION_PROFILE_ENV, "v3")
    with pytest.raises(ValueError, match="expected v1 or v2"):
        build_orchestration_runtime()


def test_agent_entrypoint_uses_v2_runtime_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ORCHESTRATION_PROFILE_ENV, raising=False)
    agent = MaterialsAgent.__new__(MaterialsAgent)
    runtime = agent._orchestration_runtime()
    assert type(runtime) is OrchestrationRuntimeV2
    assert isinstance(runtime.verifier, EvidenceVerifierV2)


def test_v2_evidence_verifier_keeps_partial_evidence_conditional() -> None:
    verification = EvidenceVerifierV2().verify(
        "该条件给出部分证据",
        [_literature_evidence(sufficiency="partial")],
    )
    assert verification["schema_version"] == "evidence-verification/v2"
    assert verification["status"] == "degraded"
    assert verification["evidence_sufficiency"] == "partial"
    assert verification["quality_contract"]["status"] == "degraded"
    assert verification["quality_contract"]["answer_allowed"] is True
    assert verification["answer_allowed"] is True


def test_v2_evidence_verifier_blocks_out_of_corpus_answer() -> None:
    verification = EvidenceVerifierV2().verify(
        "不应给出确定性结论",
        [
            _literature_evidence(
                sufficiency="out_of_corpus",
                outer_status="needs_review",
                results=[],
            )
        ],
    )
    assert verification["status"] == "needs_review"
    assert verification["evidence_sufficiency"] == "out_of_corpus"
    assert verification["quality_contract"]["status"] == "needs_review"
    assert verification["quality_contract"]["answer_allowed"] is False
    assert verification["answer_allowed"] is False
    assert verification["review_required"] is True
    assert verification["review_items"][-1]["status"] == "out_of_corpus"


def test_v2_evidence_verifier_finds_nested_literature_sources() -> None:
    payload = normalize_tool_result(
        "search_literature",
        {
            "status": "ok",
            "result": {
                "results": [{"source": "nested-paper.md", "text": "evidence"}],
                "evidence_sufficiency": "sufficient",
            },
        },
    )
    assert payload.source is None
    verification = EvidenceVerifierV2().verify(
        "该结论来自本地文献。",
        [{"tool": "search_literature", "result": payload.model_dump(mode="json")}],
    )
    assert verification["provenance_issues"] == []
    assert verification["review_required"] is False
    assert verification["quality_contract"]["review_required"] is False


def test_v2_workflow_executor_uses_v2_task_verifier() -> None:
    runtime = OrchestrationRuntimeV2()
    executor = runtime.workflow_executor(
        tools={"echo": lambda value="ok": {"status": "ok", "value": value}},
    )
    assert isinstance(executor.verifier, AgentTaskVerifierV2)
    assert executor.verifier.evidence_verifier is runtime.verifier


def test_agent_verify_facade_propagates_v2_out_of_corpus_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ORCHESTRATION_PROFILE_ENV, raising=False)
    agent = MaterialsAgent.__new__(MaterialsAgent)
    verification = agent._verify(
        "不予确定回答",
        [
            _literature_evidence(
                sufficiency="out_of_corpus",
                outer_status="needs_review",
                results=[],
            )
        ],
    )
    assert verification["quality_contract"]["evidence_sufficiency"] == (
        "out_of_corpus"
    )
    assert verification["quality_contract"]["answer_allowed"] is False
    assert verification["review_required"] is True
