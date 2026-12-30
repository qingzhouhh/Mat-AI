"""Deterministic candidate agreement and pseudo-label arbitration."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any

from matcurvs_patch.data_governance.contracts import stable_sha256
from matcurvs_patch.pseudolabels.contracts import (
    DECISION_SCHEMA,
    PseudoLabelError,
    finite_float,
)
from matcurvs_patch.pseudolabels.policy import PseudoLabelPolicy


def _dedupe_strings(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        text = str(value)
        if text not in seen:
            seen.add(text)
            ordered.append(text)
    return ordered


def score_candidate(
    candidate: Mapping[str, Any],
    policy: PseudoLabelPolicy,
) -> dict[str, Any]:
    evidence = candidate.get("evidence") or {}
    evidence_map = evidence if isinstance(evidence, Mapping) else {}
    weight_map = policy.feature_weight_map()
    positive_weights = [weight for weight in weight_map.values() if weight > 0.0]
    fallback_weight = (
        sum(positive_weights) / len(positive_weights)
        if positive_weights
        else 1.0
    )
    task = str(candidate.get("task") or "")
    required_map = dict(policy.required_evidence)
    required = required_map.get(task, ())
    required_profile_configured = bool(required)
    reported_features: dict[str, float] = {}
    for feature, raw in evidence_map.items():
        value = finite_float(raw)
        if value is not None:
            reported_features[str(feature)] = max(0.0, min(1.0, value))
    applicable_features = set(reported_features) | set(required)
    denominator = sum(
        float(weight_map.get(feature, fallback_weight))
        for feature in applicable_features
    )
    numerator = sum(
        float(weight_map.get(feature, fallback_weight)) * value
        for feature, value in reported_features.items()
    )
    evidence_score = numerator / denominator if denominator else 0.0
    confidence = finite_float(candidate.get("confidence"))
    confidence = 0.0 if confidence is None else confidence
    confidence_weight = float(policy.confidence_weight)
    score = (
        confidence_weight * max(0.0, min(1.0, confidence))
        + (1.0 - confidence_weight) * evidence_score
    )
    missing_required = [
        feature
        for feature in required
        if finite_float(evidence_map.get(feature)) is None
    ]
    hard_failures = list(candidate.get("hard_failures") or [])
    validation_issues = list(candidate.get("validation_issues") or [])
    return {
        "candidate_id": candidate["candidate_id"],
        "source_model": candidate["source_model"],
        "model_version": candidate["model_version"],
        "weight_sha256": candidate.get("weight_sha256"),
        "verified_source": policy.verify_source(candidate),
        "confidence": confidence,
        "evidence_score": round(evidence_score, 8),
        "decision_score": round(score, 8),
        "prediction_digest": stable_sha256(candidate.get("prediction") or {}),
        "curve_count": _prediction_curve_count(candidate.get("prediction") or {}),
        "hard_failures": hard_failures,
        "validation_issues": validation_issues,
        "missing_required_evidence": missing_required,
        "required_evidence_profile_configured": required_profile_configured,
        "selectable": not hard_failures,
    }


def _prediction_curve_count(prediction: Mapping[str, Any]) -> int | None:
    for key in ("curve_count", "count", "n_curves"):
        value = prediction.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return max(0, int(value))
    curves = prediction.get("curves") or prediction.get("lines")
    if isinstance(curves, list):
        return len(curves)
    return None


def _points(value: Any) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        return []
    points: list[tuple[float, float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x = finite_float(point[0])
        y = finite_float(point[1])
        if x is not None and y is not None:
            points.append((x, y))
    return points


def _curve_box(curve: Any) -> tuple[float, float, float, float] | None:
    if isinstance(curve, Mapping):
        raw_box = curve.get("bbox")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4:
            values = [finite_float(item) for item in raw_box[:4]]
            if all(value is not None for value in values):
                return tuple(float(value) for value in values)  # type: ignore[return-value]
        for key in ("pixel_points", "points", "centerline", "polyline"):
            points = _points(curve.get(key))
            if points:
                break
        else:
            points = []
    else:
        points = _points(curve)
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _curve_boxes(prediction: Mapping[str, Any]) -> list[tuple[float, float, float, float]]:
    curves = prediction.get("curves") or prediction.get("lines")
    if not isinstance(curves, list):
        return []
    return [box for curve in curves if (box := _curve_box(curve)) is not None]


def _box_similarity(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    left_cx = (left[0] + left[2]) / 2.0
    left_cy = (left[1] + left[3]) / 2.0
    right_cx = (right[0] + right[2]) / 2.0
    right_cy = (right[1] + right[3]) / 2.0
    left_w = max(0.0, left[2] - left[0])
    left_h = max(0.0, left[3] - left[1])
    right_w = max(0.0, right[2] - right[0])
    right_h = max(0.0, right[3] - right[1])
    scale = max(left_w, left_h, right_w, right_h, 5.0)
    distance = math.hypot(left_cx - right_cx, left_cy - right_cy)
    center_similarity = max(0.0, 1.0 - distance / scale)

    def size_similarity(a: float, b: float) -> float:
        if max(a, b) <= 1e-9:
            return 1.0
        return min(a, b) / max(a, b)

    size = 0.5 * (
        size_similarity(left_w, right_w)
        + size_similarity(left_h, right_h)
    )
    return 0.5 * center_similarity + 0.5 * size


def _greedy_box_agreement(
    left: list[tuple[float, float, float, float]],
    right: list[tuple[float, float, float, float]],
) -> float:
    if not left or len(left) != len(right):
        return 0.0
    pairs = sorted(
        (
            (_box_similarity(a, b), left_index, right_index)
            for left_index, a in enumerate(left)
            for right_index, b in enumerate(right)
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    used_left: set[int] = set()
    used_right: set[int] = set()
    scores: list[float] = []
    for score, left_index, right_index in pairs:
        if left_index in used_left or right_index in used_right:
            continue
        used_left.add(left_index)
        used_right.add(right_index)
        scores.append(score)
    return sum(scores) / len(left) if scores else 0.0


def _scalar_tokens(value: Any, *, depth: int = 0) -> list[str]:
    if depth > 5:
        return []
    if value is None or isinstance(value, (str, bool, int, float)):
        return [f"{type(value).__name__}:{value}"]
    if isinstance(value, Mapping):
        tokens: list[str] = []
        for key in sorted(value, key=str)[:64]:
            item = value[key]
            if key in {"pixel_points", "points", "real_points"}:
                continue
            tokens.extend(_scalar_tokens(item, depth=depth + 1))
        return tokens[:256]
    if isinstance(value, list):
        tokens = []
        for item in value[:64]:
            tokens.extend(_scalar_tokens(item, depth=depth + 1))
        return tokens[:256]
    return [f"{type(value).__name__}:{value}"]


def _token_jaccard(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    left_tokens = set(_scalar_tokens(left))
    right_tokens = set(_scalar_tokens(right))
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 0.0


def _count_similarity(left: int | None, right: int | None) -> float | None:
    if left is None or right is None:
        return None
    if left == right:
        return 1.0
    return max(0.0, 1.0 - abs(left - right) / max(1, left, right))


def _pair_agreement(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    task: str,
) -> float | None:
    left_prediction = left.get("prediction") if isinstance(left.get("prediction"), Mapping) else {}
    right_prediction = right.get("prediction") if isinstance(right.get("prediction"), Mapping) else {}
    if stable_sha256(left_prediction) == stable_sha256(right_prediction):
        return 1.0

    if task == "curve_count":
        return _count_similarity(
            _prediction_curve_count(left_prediction),
            _prediction_curve_count(right_prediction),
        )

    if task in {"trajectory", "instance"}:
        left_count = _prediction_curve_count(left_prediction)
        right_count = _prediction_curve_count(right_prediction)
        count_similarity = _count_similarity(left_count, right_count)
        if count_similarity is None:
            return None
        left_boxes = _curve_boxes(left_prediction)
        right_boxes = _curve_boxes(right_prediction)
        if left_boxes and right_boxes and len(left_boxes) == len(right_boxes):
            shape_similarity = _greedy_box_agreement(left_boxes, right_boxes)
            return 0.5 * count_similarity + 0.5 * shape_similarity
        return 0.5 * count_similarity

    if task == "foreground":
        left_mask = left_prediction.get("mask_sha256")
        right_mask = right_prediction.get("mask_sha256")
        if left_mask and right_mask:
            return 1.0 if left_mask == right_mask else 0.0
        left_box = _curve_box(left_prediction.get("bbox") or left_prediction)
        right_box = _curve_box(right_prediction.get("bbox") or right_prediction)
        if left_box and right_box:
            return _box_similarity(left_box, right_box)
        return _token_jaccard(left_prediction, right_prediction)

    return _token_jaccard(left_prediction, right_prediction)


def representative_candidates(
    candidates: Sequence[Mapping[str, Any]],
    policy: PseudoLabelPolicy | None = None,
) -> list[Mapping[str, Any]]:
    """Keep the strongest hard-valid candidate for each independent source."""
    best_by_source: dict[str, Mapping[str, Any]] = {}
    for candidate in candidates:
        if candidate.get("hard_failures"):
            continue
        source = str(candidate.get("source_model") or "")
        existing = best_by_source.get(source)
        if existing is None:
            best_by_source[source] = candidate
            continue

        def rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
            verified = policy.verify_source(row) if policy is not None else True
            score = (
                float(score_candidate(row, policy)["decision_score"])
                if policy is not None
                else float(finite_float(row.get("confidence")) or 0.0)
            )
            return (
                int(verified),
                score,
                -len(row.get("validation_issues") or []),
                float(finite_float(row.get("confidence")) or 0.0),
                stable_sha256(row.get("prediction") or {}),
            )

        existing_key = rank(existing)
        candidate_key = rank(candidate)
        if candidate_key > existing_key:
            best_by_source[source] = candidate
    return [best_by_source[key] for key in sorted(best_by_source)]


def _source_identity(candidate: Mapping[str, Any]) -> str:
    """Collapse aliases that expose the same model weights into one source."""
    weight_sha256 = candidate.get("weight_sha256")
    if isinstance(weight_sha256, str) and weight_sha256:
        return f"weights:{weight_sha256}"
    return f"source:{candidate.get('source_model') or ''}"


def _independent_source_identities(
    candidates: Sequence[Mapping[str, Any]],
) -> list[str]:
    return sorted({_source_identity(candidate) for candidate in candidates})


def _shared_weight_conflicts(
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_weight: dict[str, set[str]] = defaultdict(set)
    for candidate in candidates:
        weight_sha256 = candidate.get("weight_sha256")
        source = str(candidate.get("source_model") or "")
        if isinstance(weight_sha256, str) and weight_sha256 and source:
            by_weight[weight_sha256].add(source)
    return [
        {
            "weight_sha256": weight_sha256,
            "source_models": sorted(sources),
        }
        for weight_sha256, sources in sorted(by_weight.items())
        if len(sources) > 1
    ]


def _pairwise_agreement(
    candidates: Sequence[Mapping[str, Any]],
    *,
    task: str,
    policy: PseudoLabelPolicy | None = None,
) -> tuple[float | None, float | None, list[dict[str, Any]]]:
    ordered = representative_candidates(candidates, policy=policy)
    pairs: list[dict[str, Any]] = []
    for left_index, left in enumerate(ordered):
        for right in ordered[left_index + 1 :]:
            value = _pair_agreement(left, right, task=task)
            pairs.append({
                "left": left["candidate_id"],
                "right": right["candidate_id"],
                "left_source": left["source_model"],
                "right_source": right["source_model"],
                "agreement": None if value is None else round(value, 8),
            })
    values = [pair["agreement"] for pair in pairs if pair["agreement"] is not None]
    if not values:
        return None, None, pairs
    return sum(values) / len(values), min(values), pairs


def _within_source_disagreements(
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Flag a source that emitted conflicting hard-valid predictions for one group."""
    by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        if candidate.get("hard_failures"):
            continue
        by_source[str(candidate.get("source_model") or "")].append(candidate)
    conflicts: list[dict[str, Any]] = []
    for source, rows in sorted(by_source.items()):
        digests = sorted({stable_sha256(row.get("prediction") or {}) for row in rows})
        if len(digests) > 1:
            conflicts.append({
                "source_model": source,
                "distinct_predictions": len(digests),
                "candidate_ids": sorted(str(row.get("candidate_id") or "") for row in rows),
            })
    return conflicts


def _candidate_sort_key(score: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        not bool(score["verified_source"]),
        -float(score["decision_score"]),
        len(score.get("validation_issues") or []),
        len(score.get("missing_required_evidence") or []),
        score["source_model"],
        score["model_version"],
        score["candidate_id"],
    )


def _group_decision(
    *,
    sample_id: str,
    task: str,
    candidates: Sequence[Mapping[str, Any]],
    policy: PseudoLabelPolicy,
    holdout_sample_ids: set[str],
    holdout_group_ids: set[str],
    policy_sha256: str,
    candidate_manifest_sha256: str,
    version_id: str | None,
) -> dict[str, Any]:
    scores = [score_candidate(candidate, policy) for candidate in candidates]
    scores.sort(key=_candidate_sort_key)
    selectable = [score for score in scores if score["selectable"]]
    selected_score = selectable[0] if selectable else None

    pairwise_mean, pairwise_min, pair_rows = _pairwise_agreement(
        candidates,
        task=task,
        policy=policy,
    )
    representatives = representative_candidates(candidates, policy=policy)
    independent_sources = sorted({
        str(candidate.get("source_model") or "")
        for candidate in representatives
        if candidate.get("source_model")
    })
    independent_source_identities = _independent_source_identities(representatives)
    verified_independent_sources = sorted({
        str(candidate.get("source_model") or "")
        for candidate in representatives
        if candidate.get("source_model") and policy.verify_source(candidate)
    })
    verified_source_identities = _independent_source_identities([
        candidate
        for candidate in representatives
        if policy.verify_source(candidate)
    ])
    shared_weight_conflicts = _shared_weight_conflicts(representatives)
    within_source_disagreements = _within_source_disagreements(candidates)
    curve_counts = {
        str(candidate.get("source_model") or "") : _prediction_curve_count(
            candidate.get("prediction") if isinstance(candidate.get("prediction"), Mapping) else {}
        )
        for candidate in representatives
    }
    numeric_counts = {
        source: count for source, count in curve_counts.items() if count is not None
    }
    count_disagreement = len(set(numeric_counts.values())) > 1

    splits = {str(candidate.get("split") or "unclassified") for candidate in candidates}
    group_ids = {
        str(candidate.get("group_id"))
        for candidate in candidates
        if candidate.get("group_id")
    }
    split = next(iter(splits)) if len(splits) == 1 else "conflict"
    group_id = next(iter(group_ids)) if len(group_ids) == 1 else None
    paper_ids = {
        str(candidate.get("paper_id"))
        for candidate in candidates
        if candidate.get("paper_id")
    }
    paper_id = next(iter(paper_ids)) if len(paper_ids) == 1 else None

    conflicts: list[dict[str, Any]] = []
    if len(splits) != 1 or "conflict" in splits:
        conflicts.append({
            "type": "split_conflict",
            "values": sorted(splits),
        })
    if len(group_ids) > 1 or any(not candidate.get("group_id") for candidate in candidates):
        conflicts.append({
            "type": "group_id_conflict_or_missing",
            "values": sorted(group_ids),
        })
    if len(paper_ids) > 1:
        conflicts.append({
            "type": "paper_id_conflict",
            "values": sorted(paper_ids),
        })
    if count_disagreement:
        conflicts.append({
            "type": "curve_count_disagreement",
            "values": dict(sorted(numeric_counts.items())),
        })
    if len(independent_source_identities) < policy.min_independent_sources:
        conflicts.append({
            "type": "insufficient_independent_sources",
            "count": len(independent_source_identities),
            "required": policy.min_independent_sources,
            "sources": independent_sources,
        })
    if len(verified_source_identities) < policy.min_independent_sources:
        conflicts.append({
            "type": "insufficient_verified_sources",
            "count": len(verified_source_identities),
            "required": policy.min_independent_sources,
            "sources": verified_independent_sources,
        })
    if shared_weight_conflicts:
        conflicts.append({
            "type": "shared_model_weights",
            "groups": shared_weight_conflicts,
        })
    if within_source_disagreements:
        conflicts.append({
            "type": "within_source_disagreement",
            "sources": within_source_disagreements,
        })
    if pairwise_mean is None:
        if len(independent_sources) >= 2:
            conflicts.append({
                "type": "non_comparable_predictions",
                "pair_count": len(pair_rows),
            })
    elif (
        pairwise_mean < policy.min_pairwise_agreement
        or (pairwise_min is not None and pairwise_min < policy.min_pairwise_agreement)
    ):
        conflicts.append({
            "type": "low_model_agreement",
            "mean": round(pairwise_mean, 8),
            "minimum": None if pairwise_min is None else round(pairwise_min, 8),
            "required": policy.min_pairwise_agreement,
        })

    reasons: list[str] = []
    protected = bool(
        sample_id in holdout_sample_ids
        or split == "holdout"
        or (group_id and group_id in holdout_group_ids)
        or any(
            candidate.get("group_id") in holdout_group_ids
            or candidate.get("paper_id") in holdout_group_ids
            for candidate in candidates
        )
    )
    if protected:
        reasons.append("holdout_protected")
        conflicts.append({"type": "holdout_protected"})
    if split == "unclassified":
        reasons.append("split_missing")
    elif split == "conflict":
        reasons.append("split_conflict")
    elif split != "train":
        reasons.append("split_not_train")
    if not group_id:
        reasons.append("group_id_unavailable")

    grade = "C"
    status = "rejected"
    selected_candidate_id: str | None = None
    proposed_candidate_id = (
        selected_score["candidate_id"] if selected_score is not None else None
    )

    if reasons:
        status = "rejected"
        proposed_candidate_id = None
    elif selected_score is None:
        status = "abstained"
        reasons.append("all_candidates_failed_hard_constraints")
        proposed_candidate_id = None
    elif float(selected_score["decision_score"]) < policy.review_threshold:
        status = "abstained"
        reasons.append("decision_score_below_review_threshold")
        proposed_candidate_id = None
    else:
        blockers: list[str] = []
        if policy.mode != "calibrated":
            blockers.append("policy_not_calibrated")
        if float(selected_score["decision_score"]) < policy.accept_threshold:
            blockers.append("decision_score_below_accept_threshold")
        if not selected_score["verified_source"]:
            blockers.append("source_not_verified")
        if selected_score.get("validation_issues"):
            blockers.append("candidate_validation_issues")
        if selected_score.get("missing_required_evidence"):
            blockers.append("required_evidence_missing")
        if not selected_score.get("required_evidence_profile_configured", False):
            blockers.append("required_evidence_profile_missing")
        if len(independent_source_identities) < policy.min_independent_sources:
            blockers.append("insufficient_independent_sources")
        if len(verified_source_identities) < policy.min_independent_sources:
            blockers.append("insufficient_verified_sources")
        if shared_weight_conflicts:
            blockers.append("shared_model_weights")
        if within_source_disagreements:
            blockers.append("within_source_disagreement")
        if pairwise_mean is None:
            blockers.append("model_agreement_unavailable")
        elif (
            pairwise_mean < policy.min_pairwise_agreement
            or (pairwise_min is not None and pairwise_min < policy.min_pairwise_agreement)
        ):
            blockers.append("model_agreement_below_threshold")
        if count_disagreement:
            blockers.append("curve_count_disagreement")
        if len(conflicts) > 0:
            blockers.append("conflicts_present")

        if not blockers:
            grade = "A"
            status = "auto_accepted"
            selected_candidate_id = selected_score["candidate_id"]
        else:
            grade = "B"
            status = "needs_review"
            reasons.extend(blockers)

    decision_id = f"dec_{stable_sha256({'sample_id': sample_id, 'task': task})[:24]}"
    return {
        "schema_version": DECISION_SCHEMA,
        "decision_id": decision_id,
        "version_id": version_id,
        "sample_id": sample_id,
        "panel_id": next(
            (
                candidate.get("panel_id")
                for candidate in candidates
                if candidate.get("panel_id")
            ),
            None,
        ),
        "paper_id": paper_id,
        "group_id": group_id,
        "split": split,
        "task": task,
        "grade": grade,
        "status": status,
        "selected_candidate_id": selected_candidate_id,
        "proposed_candidate_id": proposed_candidate_id,
        "decision_score": (
            None
            if selected_score is None
            else float(selected_score["decision_score"])
        ),
        "agreement": {
            "independent_source_count": len(independent_source_identities),
            "sources": independent_sources,
            "verified_sources": verified_independent_sources,
            "verified_independent_source_count": len(verified_source_identities),
            "shared_model_weights": shared_weight_conflicts,
            "within_source_disagreements": within_source_disagreements,
            "pairwise_mean": None if pairwise_mean is None else round(pairwise_mean, 8),
            "pairwise_min": None if pairwise_min is None else round(pairwise_min, 8),
            "pairs": pair_rows,
            "curve_counts": dict(sorted(curve_counts.items())),
        },
        "candidate_scores": scores,
        "conflicts": conflicts,
        "reasons": _dedupe_strings(reasons),
        "label_use": {
            "training_eligible": grade == "A" and split == "train" and not protected,
            "same_round_evaluation_allowed": False,
            "requires_human_review": grade == "B",
        },
        "provenance": {
            "policy_id": policy.policy_id,
            "policy_mode": policy.mode,
            "policy_sha256": policy_sha256,
            "candidate_manifest_sha256": candidate_manifest_sha256,
        },
    }


def arbitrate_candidates(
    candidates: Sequence[Mapping[str, Any]],
    policy: PseudoLabelPolicy,
    *,
    holdout_sample_ids: Iterable[str] = (),
    holdout_group_ids: Iterable[str] = (),
    policy_sha256: str | None = None,
    candidate_manifest_sha256: str = "",
    version_id: str | None = None,
) -> list[dict[str, Any]]:
    """Arbitrate candidate groups into traceable A/B/C decisions."""
    if not isinstance(policy, PseudoLabelPolicy):
        raise PseudoLabelError("invalid_policy", "policy must be PseudoLabelPolicy")
    policy_digest = policy_sha256 or policy.digest()
    protected_samples = {str(value) for value in holdout_sample_ids}
    protected_groups = {str(value) for value in holdout_group_ids}
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise PseudoLabelError(
                "candidate_not_object",
                "normalized candidates must contain objects",
            )
        grouped[
            (str(candidate.get("sample_id") or ""), str(candidate.get("task") or ""))
        ].append(candidate)
    decisions = [
        _group_decision(
            sample_id=sample_id,
            task=task,
            candidates=sorted(
                group,
                key=lambda row: str(row.get("candidate_id") or ""),
            ),
            policy=policy,
            holdout_sample_ids=protected_samples,
            holdout_group_ids=protected_groups,
            policy_sha256=policy_digest,
            candidate_manifest_sha256=candidate_manifest_sha256,
            version_id=version_id,
        )
        for (sample_id, task), group in sorted(grouped.items())
    ]
    return decisions
