"""Versioned orchestration runtime with v2 evidence-sufficiency semantics.

The v1 runtime remains the historical compatibility contract. Production
entrypoints select v2 by default and can explicitly roll back to v1 through
``MATERIAL_AGENT_ORCHESTRATION_PROFILE=v1``.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

from agent.orchestration.runtime import OrchestrationRuntime
from agent.quality_contract_v2 import (
    assess_tool_quality,
    combine_quality_assessments,
)
from agent.tool_contracts import (
    ToolCallPolicy,
    normalize_tool_result,
)
from agent.verification.evidence_verifier import EvidenceVerifier
from agent.workflows.executor import WorkflowExecutor
from agent.workflows.verifier_v2 import AgentTaskVerifierV2


ORCHESTRATION_PROFILE_ENV = "MATERIAL_AGENT_ORCHESTRATION_PROFILE"
_V1_NAMES = frozenset({"v1", "legacy"})
_V2_NAMES = frozenset({"v2", "current"})


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    dumped = getattr(value, "model_dump", None)
    if callable(dumped):
        result = dumped(mode="json")
        return dict(result) if isinstance(result, Mapping) else {}
    return {}


def _looks_like_tool_envelope(value: Mapping[str, Any]) -> bool:
    return bool(
        value.get("schema_version") == "1.0"
        or "outcome_class" in value
        or (
            "status" in value
            and any(key in value for key in ("result", "error", "source"))
        )
    )


def _evidence_envelope(entry: Any) -> dict[str, Any]:
    """Normalize one Agent evidence entry to a ToolResultEnvelope mapping."""
    item = _mapping(entry)
    tool = str(item.get("tool") or "").strip()
    nested = item.get("envelope")
    if nested is not None:
        envelope = _mapping(nested)
    else:
        raw_payload = item.get("result") if "result" in item else item
        payload = _mapping(raw_payload)
        if payload and _looks_like_tool_envelope(payload):
            envelope = payload
        else:
            envelope = normalize_tool_result(tool, raw_payload).model_dump(
                mode="json"
            )
    if tool and not envelope.get("tool"):
        envelope["tool"] = tool
    if item.get("trace_id") and not envelope.get("trace_id"):
        envelope["trace_id"] = item["trace_id"]
    return envelope


class EvidenceVerifierV2(EvidenceVerifier):
    """Preserve v1 traceability fields while adding v2 quality semantics."""

    def verify(
        self,
        answer: str,
        evidence: list[dict[str, Any]] | list[Any],
    ) -> dict[str, Any]:
        result = super().verify(answer, evidence)
        entries = list(evidence or [])
        envelopes = [_evidence_envelope(item) for item in entries]
        assessments = [assess_tool_quality(envelope) for envelope in envelopes]
        quality = combine_quality_assessments(assessments)
        traceability_passed = bool(result.get("passed"))

        result["traceability_passed"] = traceability_passed
        result["schema_version"] = "evidence-verification/v2"
        result["status"] = quality.status
        result["evidence_sufficiency"] = quality.evidence_sufficiency
        result["quality_contract"] = quality.as_dict()
        result["answer_allowed"] = bool(
            quality.answer_allowed and traceability_passed
        )
        result["review_required"] = bool(
            quality.review_required
            or result.get("review_required_count")
            or result.get("provenance_issues")
            or result.get("unit_issues")
            or not traceability_passed
        )
        if quality.status in {"needs_review", "failed"}:
            review_items = list(result.get("review_items") or [])
            review_items.append({
                "tool": "evidence_pipeline",
                "status": quality.evidence_sufficiency,
                "next_action": quality.next_action,
            })
            result["review_items"] = review_items
        result["boundary"] = (
            "v2 证据验证保留数值溯源结果，并将工具质量与 evidence sufficiency "
            "单独暴露；任何状态均不代表科学结论已获领域专家确认。"
        )
        return result


class OrchestrationRuntimeV2(OrchestrationRuntime):
    """Use v2 quality semantics across Agent verification and workflows."""

    def __init__(self, verifier: EvidenceVerifier | None = None) -> None:
        super().__init__(verifier or EvidenceVerifierV2())

    @staticmethod
    def component_contract() -> dict[str, Any]:
        contract = dict(OrchestrationRuntime.component_contract())
        contract["schema_version"] = "mat-ai/orchestration-contract/v2"
        contract["assembly_boundary"] = (
            "agent.orchestration.runtime_v2.OrchestrationRuntimeV2"
        )
        contract["selected_profile"] = "v2"
        contract["rollback"] = {
            "environment_variable": ORCHESTRATION_PROFILE_ENV,
            "value": "v1",
            "runtime": "agent.orchestration.runtime.OrchestrationRuntime",
        }
        components = dict(contract.get("components") or {})
        components.update({
            "verifier": (
                "agent.orchestration.runtime_v2.EvidenceVerifierV2"
            ),
            "task_verifier": (
                "agent.workflows.verifier_v2.AgentTaskVerifierV2"
            ),
        })
        contract["components"] = components
        return contract

    def workflow_executor(
        self,
        *,
        tools: Mapping[str, Callable[..., Any]],
        policies: Mapping[str, ToolCallPolicy] | None = None,
        contracts: Mapping[str, Any] | None = None,
    ) -> WorkflowExecutor:
        return WorkflowExecutor(
            tools,
            policies=policies,
            contracts=contracts,
            verifier=AgentTaskVerifierV2(self.verifier),
            tool_executor_factory=lambda **options: self.tool_executor(**options),
        )


def current_orchestration_profile() -> str:
    """Resolve the explicit runtime profile; v2 is the production default."""
    raw = os.environ.get(ORCHESTRATION_PROFILE_ENV, "v2").strip().lower()
    if raw in _V1_NAMES:
        return "v1"
    if raw in _V2_NAMES:
        return "v2"
    raise ValueError(
        f"unsupported {ORCHESTRATION_PROFILE_ENV}: {raw!r} "
        "(expected v1 or v2)"
    )


def build_orchestration_runtime(
    verifier: EvidenceVerifier | None = None,
) -> OrchestrationRuntime:
    """Build the selected runtime for each Agent facade instance."""
    if current_orchestration_profile() == "v1":
        return OrchestrationRuntime(verifier)
    return OrchestrationRuntimeV2(verifier)


__all__ = [
    "EvidenceVerifierV2",
    "ORCHESTRATION_PROFILE_ENV",
    "OrchestrationRuntimeV2",
    "build_orchestration_runtime",
    "current_orchestration_profile",
]
