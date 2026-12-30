"""Versioned task verifier with explicit evidence-sufficiency propagation.

The frozen v1 verifier remains byte-for-byte unchanged for historical audit
reproducibility.  This subclass reuses its execution, citation, unit and
conflict checks and adds the RAG evidence-sufficiency decision boundary.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent.quality_contract_v2 import (
    evidence_sufficiency_requires_review,
    extract_evidence_sufficiency,
    most_severe_evidence_sufficiency,
    quality_from_verification,
)
from agent.verification.evidence_verifier import EvidenceVerifier
from agent.workflows.contracts import TaskRoute
from agent.workflows.verifier import AgentTaskVerifier, _normalized_envelope


class AgentTaskVerifierV2(AgentTaskVerifier):
    """Apply v2 quality semantics without mutating the frozen v1 verifier."""

    def __init__(self, evidence_verifier: EvidenceVerifier | None = None) -> None:
        super().__init__(evidence_verifier)

    def verify(
        self,
        route: TaskRoute,
        tool_calls: list[dict[str, Any]],
        *,
        answer: str = "",
        citations: list[dict[str, Any]] | None = None,
        artifacts: list[str] | None = None,
        execution_mode: str = "live",
    ) -> dict[str, Any]:
        envelopes = [
            _normalized_envelope(dict(item))
            for item in tool_calls
            if isinstance(item, Mapping)
        ]
        explicit = most_severe_evidence_sufficiency(
            extract_evidence_sufficiency(envelope)
            for envelope in envelopes
        )
        result = super().verify(
            route,
            tool_calls,
            answer=answer,
            citations=citations,
            artifacts=artifacts,
            execution_mode=execution_mode,
        )
        result["evidence_sufficiency"] = explicit
        if explicit is None:
            return result

        status = str(result.get("status") or "needs_review")
        if explicit == "partial" and status in {"verified", "contract_verified"}:
            status = "degraded"
        if evidence_sufficiency_requires_review(explicit) and status in {
            "verified",
            "contract_verified",
            "degraded",
        }:
            status = "needs_review"
        result["status"] = status
        result["passed"] = status in {
            "verified",
            "contract_verified",
            "degraded",
        }
        result["review_required"] = status in {
            "degraded",
            "needs_review",
            "failed",
        }

        issues = list(result.get("issues") or [])
        if evidence_sufficiency_requires_review(explicit):
            if not any(
                isinstance(item, Mapping)
                and item.get("code") == "evidence_sufficiency_requires_review"
                for item in issues
            ):
                issues.append({
                    "code": "evidence_sufficiency_requires_review",
                    "status": explicit,
                })
            review_items = list(result.get("review_items") or [])
            if not any(
                isinstance(item, Mapping)
                and item.get("tool") == "evidence_pipeline"
                and item.get("status") == explicit
                for item in review_items
            ):
                review_items.append({
                    "tool": "evidence_pipeline",
                    "status": explicit,
                })
            result["review_items"] = review_items
        result["issues"] = issues
        result["quality_contract"] = quality_from_verification(result).as_dict()
        return result


__all__ = ["AgentTaskVerifierV2"]
