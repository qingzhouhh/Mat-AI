"""Agent-facing quality contract over normalized tool results.

The contract does not replace scientific validation. It maps existing tool
execution evidence into one conservative status and an explicit next action so
low-quality evidence cannot be presented as a verified conclusion.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal


QualityStatus = Literal["verified", "degraded", "needs_review", "failed"]
QualityAction = Literal["continue", "degrade", "needs_review", "retry", "fail"]

_STATUS_SEVERITY = {
    "verified": 0,
    "degraded": 1,
    "needs_review": 2,
    "failed": 3,
}


@dataclass(frozen=True)
class AgentQualityAssessment:
    schema_version: str = "materials-agent/agent-quality/v1"
    status: QualityStatus = "needs_review"
    confidence: float | None = None
    warnings: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    model_id: str | None = None
    model_version: str | None = None
    data_version: str | None = None
    trace_id: str | None = None
    review_required: bool = True
    evidence_sufficiency: str = "insufficient_without_review"
    next_action: QualityAction = "needs_review"
    retryable: bool = False
    boundary: str = (
        "质量契约只描述执行质量与证据充分性，不代表科学结论正确或已获专家确认。"
    )

    @property
    def answer_allowed(self) -> bool:
        return self.status in {"verified", "degraded"}

    @property
    def presentation_mode(self) -> str:
        return {
            "verified": "conclusive",
            "degraded": "caveated",
            "needs_review": "review_only",
            "failed": "error_only",
        }[self.status]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "answer_allowed": self.answer_allowed,
            "presentation_mode": self.presentation_mode,
            "confidence": self.confidence,
            "warnings": list(self.warnings),
            "evidence_refs": list(self.evidence_refs),
            "model_id": self.model_id,
            "model_version": self.model_version,
            "data_version": self.data_version,
            "trace_id": self.trace_id,
            "review_required": self.review_required,
            "evidence_sufficiency": self.evidence_sufficiency,
            "next_action": self.next_action,
            "retryable": self.retryable,
            "boundary": self.boundary,
        }


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _finite_confidence(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return max(0.0, min(1.0, parsed))


def _unique(values: Sequence[Any]) -> tuple[str, ...]:
    output: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in output:
            output.append(text)
    return tuple(output)


def assess_tool_quality(
    payload: Any,
    *,
    attempts: int | None = None,
    max_attempts: int | None = None,
) -> AgentQualityAssessment:
    """Assess one raw or normalized tool result without changing its payload."""
    envelope = _mapping(getattr(payload, "model_dump", lambda: payload)()) if not isinstance(payload, Mapping) else dict(payload)
    result = _mapping(envelope.get("result"))
    error = _mapping(envelope.get("error"))
    fallback = _mapping(envelope.get("fallback"))
    raw_status = str(envelope.get("status") or "").strip().lower()
    outcome = str(envelope.get("outcome_class") or "").strip().lower()
    error_code = str(error.get("code") or envelope.get("error_code") or "").strip()
    warnings: list[str] = []
    for item in [
        envelope.get("caveat"),
        fallback.get("reason") if fallback.get("used") else None,
        error.get("detail") if error else None,
        *(result.get("warnings") or []),
        *(result.get("degradation_reasons") or []),
    ]:
        if isinstance(item, Mapping):
            warnings.append(str(item.get("code") or item.get("message") or ""))
        elif item:
            warnings.append(str(item))

    source = str(envelope.get("source") or result.get("source") or "").strip()
    evidence_refs = [source] if source else []
    trace_id = str(
        envelope.get("trace_id")
        or result.get("trace_id")
        or ""
    ).strip() or None
    confidence = _finite_confidence(
        envelope.get("confidence")
        if envelope.get("confidence") is not None
        else result.get("confidence")
    )
    explicit_review = bool(
        envelope.get("review_required") or result.get("review_required")
    )

    has_evidence = bool(
        result.get("results")
        or result.get("records")
        or result.get("curves")
        or result.get("peaks")
        or result.get("metrics")
        or result.get("answer")
        or source
    )
    if raw_status in {"error", "failed"} or error:
        status: QualityStatus = "failed"
    elif raw_status in {"needs_review"} or outcome == "low_confidence":
        status = "needs_review"
    elif raw_status in {"degraded", "partial"} or fallback.get("used"):
        status = "degraded"
    elif outcome in {"no_match", "recognition_failure"} or not has_evidence:
        status = "needs_review"
    elif raw_status in {"", "ok", "verified", "success"}:
        status = "verified"
    else:
        status = "needs_review"
        warnings.append(f"unrecognized_tool_status:{raw_status}")

    if explicit_review and status == "verified":
        status = "needs_review"

    retryable = bool(error.get("retryable") or envelope.get("retryable"))
    current_attempts = max(0, int(attempts if attempts is not None else envelope.get("attempts") or 0))
    limit = max(0, int(max_attempts or 0))
    can_retry = bool(retryable and (limit == 0 or current_attempts < limit))
    action: QualityAction = {
        "verified": "continue",
        "degraded": "degrade",
        "needs_review": "needs_review",
        "failed": "retry" if can_retry else "fail",
    }[status]
    sufficiency = {
        "verified": "sufficient_for_current_tool_scope",
        "degraded": "partial_with_limitations",
        "needs_review": "insufficient_without_review",
        "failed": "unavailable",
    }[status]
    return AgentQualityAssessment(
        status=status,
        confidence=confidence,
        warnings=_unique(warnings),
        evidence_refs=tuple(evidence_refs),
        model_id=str(envelope.get("model_id") or result.get("model_id") or "") or None,
        model_version=str(envelope.get("model_version") or result.get("model_version") or "") or None,
        data_version=str(envelope.get("data_version") or result.get("data_version") or "") or None,
        trace_id=trace_id,
        review_required=status in {"needs_review", "failed"},
        evidence_sufficiency=sufficiency,
        next_action=action,
        retryable=can_retry,
    )


def combine_quality_assessments(
    assessments: Sequence[AgentQualityAssessment],
    *,
    extra_warnings: Sequence[str] = (),
) -> AgentQualityAssessment:
    """Aggregate a chain conservatively; a later success cannot hide an earlier failure."""
    items = list(assessments)
    if not items:
        return AgentQualityAssessment(
            status="needs_review",
            warnings=_unique([*extra_warnings, "no_tool_quality_evidence"]),
            review_required=True,
            evidence_sufficiency="insufficient_without_review",
            next_action="needs_review",
        )
    worst = max(items, key=lambda item: _STATUS_SEVERITY[item.status])
    confidences = [item.confidence for item in items if item.confidence is not None]
    warnings = _unique([
        *(warning for item in items for warning in item.warnings),
        *extra_warnings,
    ])
    evidence_refs = _unique([
        ref for item in items for ref in item.evidence_refs
    ])
    retryable = worst.status == "failed" and worst.retryable
    return AgentQualityAssessment(
        status=worst.status,
        confidence=min(confidences) if confidences else None,
        warnings=warnings,
        evidence_refs=evidence_refs,
        model_id=worst.model_id or next((item.model_id for item in reversed(items) if item.model_id), None),
        model_version=worst.model_version or next((item.model_version for item in reversed(items) if item.model_version), None),
        data_version=worst.data_version or next((item.data_version for item in reversed(items) if item.data_version), None),
        trace_id=worst.trace_id or next((item.trace_id for item in reversed(items) if item.trace_id), None),
        review_required=worst.status in {"needs_review", "failed"},
        evidence_sufficiency=worst.evidence_sufficiency,
        next_action=worst.next_action,
        retryable=retryable,
    )


def quality_from_verification(verification: Mapping[str, Any]) -> AgentQualityAssessment:
    """Project an Agent verification summary into the public quality contract."""
    raw_status = str(verification.get("status") or "").lower()
    warnings = [
        str(item.get("code") or item.get("message") or item)
        for item in (verification.get("issues") or [])
    ]
    if verification.get("degraded_count"):
        warnings.append("tool_pipeline_degraded")
    if verification.get("review_required"):
        warnings.append("review_required")
    if raw_status == "failed":
        status: QualityStatus = "failed"
    elif raw_status in {"needs_review", "blocked"}:
        status = "needs_review"
    elif raw_status == "degraded" or verification.get("degraded_count"):
        status = "degraded"
    elif raw_status == "verified":
        status = "verified"
    else:
        status = "needs_review"
        warnings.append("non_live_or_unverified_execution")

    evidence_refs = []
    for item in verification.get("evidence_items") or []:
        if isinstance(item, Mapping) and item.get("source"):
            evidence_refs.append(str(item["source"]))
    return AgentQualityAssessment(
        status=status,
        confidence=None,
        warnings=_unique(warnings),
        evidence_refs=_unique(evidence_refs),
        trace_id=str(verification.get("trace_id") or "") or None,
        review_required=status in {"needs_review", "failed"} or bool(verification.get("review_required")),
        evidence_sufficiency={
            "verified": "sufficient_for_current_tool_scope",
            "degraded": "partial_with_limitations",
            "needs_review": "insufficient_without_review",
            "failed": "unavailable",
        }[status],
        next_action={
            "verified": "continue",
            "degraded": "degrade",
            "needs_review": "needs_review",
            "failed": "fail",
        }[status],
    )
