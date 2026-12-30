"""Accept, caveat, queue for review, or abstain on model-derived results."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping

from matcurvs_patch.runtime.model_arbitration import ArbitrationDecision
from matcurvs_patch.runtime.model_contracts import ModelInferenceResult


GateStatus = Literal["accepted", "accepted_with_caveat", "needs_review", "abstained"]


@dataclass(frozen=True)
class ConfidenceGatePolicy:
    """One policy shared by model results, arbitration and answer assembly."""

    minimum_confidence: float = 0.5
    allow_degraded: bool = True

    def __post_init__(self) -> None:
        value = float(self.minimum_confidence)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("minimum_confidence must be between 0 and 1")


@dataclass(frozen=True)
class ResultGateDecision:
    schema_version: str = "materials-agent/result-gate/v1"
    status: GateStatus = "abstained"
    answer_allowed: bool = False
    review_required: bool = False
    reason: str = "insufficient_confidence"
    confidence: float | None = None
    prediction: dict[str, Any] | None = None
    conflicts: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "answer_allowed": self.answer_allowed,
            "review_required": self.review_required,
            "reason": self.reason,
            "confidence": self.confidence,
            "prediction": (
                dict(self.prediction) if self.prediction is not None else None
            ),
            "conflicts": list(self.conflicts),
        }


def _finite_confidence(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        return None
    return parsed


class ResultAcceptanceGate:
    """Keep uncertain model output out of user-facing scientific conclusions.

    ``needs_review`` is deliberately not treated as an answer. Callers may store
    the candidate prediction for human review, but answer assembly receives
    ``answer_allowed=False`` until the uncertainty is resolved.
    """

    def __init__(self, policy: ConfidenceGatePolicy | None = None) -> None:
        self.policy = policy or ConfidenceGatePolicy()

    def evaluate_model_result(
        self,
        result: ModelInferenceResult,
        *,
        policy: ConfidenceGatePolicy | None = None,
    ) -> ResultGateDecision:
        active = policy or self.policy
        if result.status == "error" or not result.usable:
            return ResultGateDecision(
                status="abstained",
                answer_allowed=False,
                reason="model_error",
                confidence=_finite_confidence(result.confidence),
                prediction=dict(result.prediction) if result.prediction else None,
                conflicts=tuple(str(item.get("code") or "") for item in result.attempts if isinstance(item, Mapping) and item.get("status") == "error"),
            )

        confidence = _finite_confidence(result.confidence)
        if result.review_required or result.status == "needs_review":
            return ResultGateDecision(
                status="abstained",
                answer_allowed=False,
                review_required=True,
                reason="model_requires_review",
                confidence=confidence,
                prediction=dict(result.prediction),
            )
        if confidence is None:
            return ResultGateDecision(
                status="abstained",
                answer_allowed=False,
                review_required=True,
                reason="confidence_missing",
                prediction=dict(result.prediction),
            )
        if confidence < active.minimum_confidence:
            return ResultGateDecision(
                status="abstained",
                answer_allowed=False,
                review_required=True,
                reason="confidence_below_threshold",
                confidence=confidence,
                prediction=dict(result.prediction),
            )
        if result.status == "degraded":
            if not active.allow_degraded:
                return ResultGateDecision(
                    status="needs_review",
                    answer_allowed=False,
                    review_required=True,
                    reason="degraded_output_not_allowed",
                    confidence=confidence,
                    prediction=dict(result.prediction),
                )
            return ResultGateDecision(
                status="accepted_with_caveat",
                answer_allowed=True,
                reason="degraded_output_within_threshold",
                confidence=confidence,
                prediction=dict(result.prediction),
            )
        return ResultGateDecision(
            status="accepted",
            answer_allowed=True,
            reason="confidence_and_status_accepted",
            confidence=confidence,
            prediction=dict(result.prediction),
        )

    def evaluate_arbitration(
        self,
        decision: ArbitrationDecision,
        *,
        policy: ConfidenceGatePolicy | None = None,
    ) -> ResultGateDecision:
        active = policy or self.policy
        conflicts = tuple(str(item) for item in decision.conflicts)
        confidence = _finite_confidence(decision.confidence)
        if decision.status == "error" or decision.selected_result is None:
            return ResultGateDecision(
                status="abstained",
                answer_allowed=False,
                review_required=True,
                reason="arbitration_error",
                confidence=confidence,
                conflicts=conflicts,
            )
        if decision.needs_review or decision.status != "ok":
            return ResultGateDecision(
                status="abstained",
                answer_allowed=False,
                review_required=True,
                reason=str(decision.reason or "arbitration_requires_review"),
                confidence=confidence,
                prediction=dict(decision.selected_result),
                conflicts=conflicts,
            )
        if confidence is None or confidence < active.minimum_confidence:
            return ResultGateDecision(
                status="abstained",
                answer_allowed=False,
                review_required=True,
                reason="arbitration_confidence_below_threshold",
                confidence=confidence,
                prediction=dict(decision.selected_result),
                conflicts=conflicts,
            )
        if decision.fallback_used:
            if not active.allow_degraded:
                return ResultGateDecision(
                    status="needs_review",
                    answer_allowed=False,
                    review_required=True,
                    reason="fallback_output_not_allowed",
                    confidence=confidence,
                    prediction=dict(decision.selected_result),
                    conflicts=conflicts,
                )
            return ResultGateDecision(
                status="accepted_with_caveat",
                answer_allowed=True,
                reason="arbitration_fallback_within_threshold",
                confidence=confidence,
                prediction=dict(decision.selected_result),
                conflicts=conflicts,
            )
        return ResultGateDecision(
            status="accepted",
            answer_allowed=True,
            reason="arbitration_accepted",
            confidence=confidence,
            prediction=dict(decision.selected_result),
            conflicts=conflicts,
        )
