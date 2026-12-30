"""Independent evidence arbitration for online model inference results.

The arbitrator does not load models and does not use curve-specific candidate
logic. It treats each model as one source, collapses correlated models and uses
confidence-weighted consensus rather than raw majority voting.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Literal

from matcurvs_patch.runtime.model_contracts import ModelInferenceResult


ArbitrationStatus = Literal["ok", "needs_review", "error"]


@dataclass(frozen=True)
class ArbitrationPolicy:
    """Thresholds for when independent confidence is sufficient to decide."""

    min_confidence: float = 0.55
    single_source_min_confidence: float = 0.80
    min_independent_sources: int = 2
    min_consensus_share: float = 0.55

    def __post_init__(self) -> None:
        for name in ("min_confidence", "single_source_min_confidence", "min_consensus_share"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if int(self.min_independent_sources) < 2:
            raise ValueError("min_independent_sources must be at least 2")


@dataclass(frozen=True)
class ArbitrationDecision:
    """Stable output shape for model evidence fusion."""

    schema_version: str = "materials-agent/model-arbitration/v1"
    status: ArbitrationStatus = "error"
    selected_result: dict[str, Any] | None = None
    confidence: float | None = None
    model_evidence: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    fallback_used: bool = False
    needs_review: bool = False
    consensus_share: float = 0.0
    reason: str = "no_model_evidence"

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "selected_result": (
                dict(self.selected_result)
                if self.selected_result is not None
                else None
            ),
            "confidence": self.confidence,
            "model_evidence": [dict(item) for item in self.model_evidence],
            "conflicts": list(self.conflicts),
            "fallback_used": self.fallback_used,
            "needs_review": self.needs_review,
            "consensus_share": self.consensus_share,
            "reason": self.reason,
        }


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _agreement_key(result: ModelInferenceResult) -> str:
    if result.agreement_key:
        return str(result.agreement_key)
    return _canonical_digest(result.prediction)


def _independent_group(result: ModelInferenceResult) -> str:
    # Equal weights are one evidence source even if two adapters expose them
    # under different model IDs. An explicit shared source group has the same
    # effect for independently packaged derivatives of one base model.
    if result.source_group:
        return f"source:{result.source_group}"
    if result.weight_sha256:
        return f"weights:{result.weight_sha256}"
    return f"model:{result.model_id}"


def _confidence(result: ModelInferenceResult) -> float | None:
    if result.confidence is None:
        return None
    try:
        value = float(result.confidence)
    except (TypeError, ValueError):
        return None
    if value != value or value < 0.0 or value > 1.0:
        return None
    return value


def _best_result(results: Sequence[ModelInferenceResult]) -> ModelInferenceResult:
    return sorted(
        results,
        key=lambda item: (
            -(_confidence(item) if _confidence(item) is not None else -1.0),
            item.model_id,
            item.trace_id,
        ),
    )[0]


def _evidence_record(
    result: ModelInferenceResult,
    *,
    group: str,
    selected_trace_id: str | None,
) -> dict[str, Any]:
    error = dict(result.error) if result.error else None
    return {
        "model_id": result.model_id,
        "model_version": result.model_version,
        "trace_id": result.trace_id,
        "status": result.status,
        "independent_group": group,
        "agreement_key": _agreement_key(result) if result.usable else None,
        "confidence": _confidence(result),
        "prediction_sha256": result.output_sha256 or _canonical_digest(result.prediction),
        "fallback_used": result.fallback_used,
        "error": error,
        "selected": bool(selected_trace_id and result.trace_id == selected_trace_id),
    }


class EvidenceArbitrator:
    """Fuse online model outputs without treating correlated models as voters."""

    def arbitrate(
        self,
        results: Sequence[ModelInferenceResult],
        *,
        policy: ArbitrationPolicy | None = None,
    ) -> ArbitrationDecision:
        active_policy = policy or ArbitrationPolicy()
        evidence_records: list[dict[str, Any]] = []
        conflicts: list[str] = []
        usable_by_group: dict[str, list[ModelInferenceResult]] = defaultdict(list)
        fallback_used = False

        for result in results:
            group = _independent_group(result)
            fallback_used = fallback_used or bool(result.fallback_used)
            if result.usable:
                usable_by_group[group].append(result)
            error = result.error or {}
            if result.status == "error":
                conflicts.append(
                    f"model_error:{result.model_id}:{error.get('code') or 'unknown'}"
                )

        if not usable_by_group:
            for result in results:
                evidence_records.append(
                    _evidence_record(
                        result,
                        group=_independent_group(result),
                        selected_trace_id=None,
                    )
                )
            return ArbitrationDecision(
                status="error",
                selected_result=None,
                confidence=None,
                model_evidence=evidence_records,
                conflicts=conflicts,
                fallback_used=fallback_used,
                needs_review=False,
                reason="no_usable_model_evidence",
            )

        representatives: list[ModelInferenceResult] = []
        for group, group_results in sorted(usable_by_group.items()):
            if len(group_results) > 1:
                conflicts.append(f"correlated_evidence_collapsed:{group}")
                if len({_agreement_key(item) for item in group_results}) > 1:
                    conflicts.append(f"correlated_source_disagreement:{group}")
            representatives.append(_best_result(group_results))

        selected: ModelInferenceResult | None = None
        selected_group: str | None = None
        confidence: float | None = None
        status: ArbitrationStatus = "needs_review"
        needs_review = True
        reason = "insufficient_independent_confidence"
        consensus_share = 0.0

        if len(representatives) == 1:
            selected = representatives[0]
            selected_group = _independent_group(selected)
            confidence = _confidence(selected)
            if confidence is not None and confidence >= active_policy.single_source_min_confidence:
                status = "ok"
                needs_review = False
                reason = "single_source_above_threshold"
            else:
                reason = "single_source_confidence_below_threshold"
        else:
            clusters: dict[str, list[ModelInferenceResult]] = defaultdict(list)
            for result in representatives:
                clusters[_agreement_key(result)].append(result)
            total_weight = sum(_confidence(item) or 0.0 for item in representatives)

            def cluster_summary(
                items: list[ModelInferenceResult],
            ) -> tuple[str, float, float, ModelInferenceResult]:
                key = _agreement_key(items[0])
                values = [_confidence(item) for item in items]
                known = [value for value in values if value is not None]
                mean_confidence = sum(known) / len(known) if known else 0.0
                weight = sum(_confidence(item) or 0.0 for item in items)
                share = weight / total_weight if total_weight > 1e-12 else 0.0
                return key, mean_confidence, share, _best_result(items)

            summaries = [cluster_summary(items) for items in clusters.values()]
            summaries.sort(
                key=lambda item: (-item[2], -item[1], -len(clusters[item[0]]), item[0])
            )

            if len(summaries) == 1:
                key, mean_confidence, share, best = summaries[0]
                selected = best
                selected_group = _independent_group(best)
                confidence = mean_confidence
                consensus_share = share
                if mean_confidence >= active_policy.min_confidence:
                    status = "ok"
                    needs_review = False
                    reason = "independent_models_agree"
                else:
                    reason = "agreement_confidence_below_threshold"
            else:
                conflicts.append("independent_evidence_conflict")
                eligible = [
                    summary for summary in summaries
                    if (
                        len(clusters[summary[0]]) >= active_policy.min_independent_sources
                        and summary[1] >= active_policy.min_confidence
                        and summary[2] >= active_policy.min_consensus_share
                    )
                ]
                chosen = eligible[0] if eligible else summaries[0]
                key, mean_confidence, share, best = chosen
                selected = best
                selected_group = _independent_group(best)
                confidence = mean_confidence
                consensus_share = share
                if eligible:
                    status = "ok"
                    needs_review = False
                    reason = "confidence_weighted_consensus"
                else:
                    reason = "independent_evidence_conflict"

        selected_trace_id = selected.trace_id if selected is not None else None
        for result in results:
            evidence_records.append(
                _evidence_record(
                    result,
                    group=_independent_group(result),
                    selected_trace_id=selected_trace_id,
                )
            )

        return ArbitrationDecision(
            status=status,
            selected_result=(
                dict(selected.prediction) if selected is not None else None
            ),
            confidence=confidence,
            model_evidence=evidence_records,
            conflicts=conflicts,
            fallback_used=fallback_used,
            needs_review=needs_review,
            consensus_share=round(float(consensus_share), 6),
            reason=reason,
        )
