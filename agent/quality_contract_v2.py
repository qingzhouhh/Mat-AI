"""Versioned Agent quality contract with explicit evidence-sufficiency handling.

The frozen v1 contract remains unchanged for historical audit reproducibility.
This module reuses its public data shape and conservative tool status mapping,
while ensuring that explicit RAG evidence sufficiency can never be upgraded to
a definitive answer by one of the legacy status mappings.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from agent.quality_contract import (
    AgentQualityAssessment,
    QualityAction,
    QualityStatus,
    assess_tool_quality as _base_assess_tool_quality,
    combine_quality_assessments as _base_combine_quality_assessments,
    quality_from_verification as _base_quality_from_verification,
)


_CANONICAL_SUFFICIENCY = frozenset({
    "sufficient",
    "partial",
    "insufficient",
    "conflicting",
    "out_of_corpus",
    "metadata_mismatch",
    "low_confidence",
})
_REVIEW_SUFFICIENCY = frozenset({
    "insufficient",
    "conflicting",
    "out_of_corpus",
    "metadata_mismatch",
    "low_confidence",
})
_SUFFICIENCY_ALIASES = {
    "sufficient_for_current_tool_scope": "sufficient",
    "partial_with_limitations": "partial",
    "insufficient_without_review": "insufficient",
    "unavailable": "insufficient",
}
_SUFFICIENCY_SEVERITY = {
    "sufficient": 0,
    "sufficient_for_current_tool_scope": 0,
    "partial": 1,
    "partial_with_limitations": 1,
    "low_confidence": 2,
    "insufficient": 2,
    "insufficient_without_review": 2,
    "metadata_mismatch": 3,
    "conflicting": 4,
    "out_of_corpus": 4,
    "unavailable": 5,
}
_STATUS_SEVERITY = {
    "verified": 0,
    "degraded": 1,
    "needs_review": 2,
    "failed": 3,
}


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    dumped = getattr(value, "model_dump", None)
    if callable(dumped):
        result = dumped()
        return dict(result) if isinstance(result, Mapping) else {}
    return {}


def _canonical_sufficiency(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    text = _SUFFICIENCY_ALIASES.get(text, text)
    return text if text in _CANONICAL_SUFFICIENCY else None


def extract_evidence_sufficiency(payload: Any) -> str | None:
    """Return a canonical sufficiency value supplied by a tool or verifier."""
    envelope = _mapping(payload)
    result = _mapping(envelope.get("result"))
    meta = _mapping(result.get("meta"))
    assessment = _mapping(result.get("evidence_assessment"))
    quality = _mapping(envelope.get("quality_contract"))
    for candidate in (
        envelope.get("evidence_sufficiency"),
        result.get("evidence_sufficiency"),
        meta.get("evidence_sufficiency"),
        assessment.get("status"),
        quality.get("evidence_sufficiency"),
    ):
        normalized = _canonical_sufficiency(candidate)
        if normalized is not None:
            return normalized
    return None


def evidence_sufficiency_requires_review(value: str | None) -> bool:
    """Whether an explicit sufficiency value must block a conclusive answer."""
    return _canonical_sufficiency(value) in _REVIEW_SUFFICIENCY


def most_severe_evidence_sufficiency(
    values: Sequence[str | None],
) -> str | None:
    canonical = [
        value
        for value in (_canonical_sufficiency(item) for item in values)
        if value is not None
    ]
    if not canonical:
        return None
    return max(canonical, key=lambda value: _SUFFICIENCY_SEVERITY[value])


def _apply_explicit_sufficiency(
    status: QualityStatus,
    sufficiency: str | None,
) -> QualityStatus:
    if sufficiency is None or status == "failed":
        return status
    if sufficiency == "partial":
        return "degraded" if status == "verified" else status
    if sufficiency in _REVIEW_SUFFICIENCY and status in {"verified", "degraded"}:
        return "needs_review"
    return status


def _default_sufficiency(status: QualityStatus) -> str:
    return {
        "verified": "sufficient_for_current_tool_scope",
        "degraded": "partial_with_limitations",
        "needs_review": "insufficient_without_review",
        "failed": "unavailable",
    }[status]


def _select_sufficiency(
    status: QualityStatus,
    explicit: str | None,
) -> str:
    default = _default_sufficiency(status)
    if status == "failed":
        return "unavailable"
    if explicit is None:
        return default
    if status == "verified" and explicit == "sufficient":
        return explicit
    if status == "degraded" and explicit == "partial":
        return explicit
    if status == "needs_review" and explicit in _REVIEW_SUFFICIENCY:
        return explicit
    return default


def _action_for(status: QualityStatus, fallback: QualityAction) -> QualityAction:
    if status == "failed":
        return fallback if fallback in {"retry", "fail"} else "fail"
    return {
        "verified": "continue",
        "degraded": "degrade",
        "needs_review": "needs_review",
    }[status]


def assess_tool_quality(
    payload: Any,
    *,
    attempts: int | None = None,
    max_attempts: int | None = None,
) -> AgentQualityAssessment:
    """Assess a tool result, preserving explicit evidence-sufficiency semantics."""
    base = _base_assess_tool_quality(
        payload,
        attempts=attempts,
        max_attempts=max_attempts,
    )
    explicit = extract_evidence_sufficiency(payload)
    if explicit is None:
        return base
    status = _apply_explicit_sufficiency(base.status, explicit)
    return replace(
        base,
        status=status,
        review_required=status in {"needs_review", "failed"},
        evidence_sufficiency=_select_sufficiency(status, explicit),
        next_action=_action_for(status, base.next_action),
    )


def combine_quality_assessments(
    assessments: Sequence[AgentQualityAssessment],
    *,
    extra_warnings: Sequence[str] = (),
) -> AgentQualityAssessment:
    """Aggregate a tool chain without hiding the most severe evidence gap."""
    items = list(assessments)
    combined = _base_combine_quality_assessments(
        items,
        extra_warnings=extra_warnings,
    )
    if not items:
        return combined
    worst = max(
        items,
        key=lambda item: (
            _STATUS_SEVERITY[item.status],
            _SUFFICIENCY_SEVERITY.get(item.evidence_sufficiency, 2),
        ),
    )
    return replace(
        combined,
        status=worst.status,
        review_required=worst.status in {"needs_review", "failed"},
        evidence_sufficiency=worst.evidence_sufficiency,
        next_action=worst.next_action,
        retryable=worst.status == "failed" and worst.retryable,
    )


def quality_from_verification(
    verification: Mapping[str, Any],
) -> AgentQualityAssessment:
    """Project verification output while retaining explicit sufficiency state."""
    base = _base_quality_from_verification(verification)
    explicit = extract_evidence_sufficiency(verification)
    if explicit is None:
        return base
    status = _apply_explicit_sufficiency(base.status, explicit)
    return replace(
        base,
        status=status,
        review_required=base.review_required or status in {"needs_review", "failed"},
        evidence_sufficiency=_select_sufficiency(status, explicit),
        next_action=_action_for(status, base.next_action),
    )


__all__ = [
    "AgentQualityAssessment",
    "QualityAction",
    "QualityStatus",
    "assess_tool_quality",
    "combine_quality_assessments",
    "evidence_sufficiency_requires_review",
    "extract_evidence_sufficiency",
    "most_severe_evidence_sufficiency",
    "quality_from_verification",
]
