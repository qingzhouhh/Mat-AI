"""Deterministic candidate evidence scoring and greedy arbitration.

This module owns candidate comparison only. Image extraction, scoring features,
model inference, calibration, and exporting remain in their own modules. Policy
constants are injected by callers so refactoring cannot silently change tuned
thresholds.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ArbitrationPolicy:
    alpha: float
    min_score_gain: float
    dedup_iou: float


@dataclass(frozen=True)
class ArbitrationResult:
    selected_indices: list[int]
    score: float
    evidence_count: int
    conflicts: list[str] = field(default_factory=list)
    reason: str = "selected"

    def as_tuple(self) -> tuple[list[int], float]:
        return list(self.selected_indices), float(self.score)


def score_evidence_candidate(
    features: Mapping[str, float],
    *,
    weights: Mapping[str, float],
    continuous_quality_limits: Mapping[str, tuple[str, float, float]],
    completeness_bonus: float,
    completeness_ramps: Mapping[str, tuple[float, float]],
) -> float:
    """Score one same-image candidate using deterministic visual evidence."""
    marker_strength = float(features.get("marker") or 0.0)
    marker_candidate = bool(
        marker_strength > 0.0
        or float(features.get("origin_marker") or 0.0) > 0.0
    )
    marker_darkness = features.get("core_darkness")
    marker_contrast = (
        1.0
        if marker_darkness is None
        else float(np.clip(float(marker_darkness), 0.0, 1.0))
    )
    continuous_penalty = 0.0
    continuous_completeness_bonus = 0.0
    if not marker_candidate:
        for name, (direction, limit, weight) in continuous_quality_limits.items():
            raw_value = features.get(name)
            if raw_value is None:
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            value = float(np.clip(value, 0.0, 1.0))
            violation = (
                max(0.0, float(limit) - value)
                if direction == "min"
                else max(0.0, value - float(limit))
            )
            continuous_penalty += float(weight) * violation

        completeness_values: list[float] = []
        for name, (floor, full) in completeness_ramps.items():
            raw_value = features.get(name)
            if raw_value is None:
                completeness_values = []
                break
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                completeness_values = []
                break
            if not np.isfinite(value):
                completeness_values = []
                break
            span = max(1.0e-6, float(full) - float(floor))
            completeness_values.append(
                float(np.clip((value - float(floor)) / span, 0.0, 1.0))
            )
        if len(completeness_values) == len(completeness_ramps):
            continuous_completeness_bonus = (
                float(completeness_bonus) * min(completeness_values)
            )

    base_score = (
        weights["support1"] * float(features.get("support1") or 0.0)
        + weights["support2"] * float(features.get("support2") or 0.0)
        + weights["span"] * float(features.get("span") or 0.0)
        + weights["xcov"] * float(features.get("xcov") or 0.0)
        + weights["cnt"] * float(features.get("cnt") or 0.0)
        + weights.get("marker", 0.0) * marker_strength * marker_contrast
        - weights["text"] * float(features.get("text") or 0.0)
        - weights["legend"] * float(features.get("legend") or 0.0)
        - weights["outside"] * float(features.get("outside") or 0.0)
        - weights["border"] * float(features.get("border") or 0.0)
        - weights["gap"] * float(features.get("gap") or 0.0)
        - weights["jump"] * float(features.get("jump") or 0.0)
    )
    return base_score - continuous_penalty + continuous_completeness_bonus


def select_evidence_candidates(
    candidates: list[dict[str, Any]],
    overlap: np.ndarray,
    foreground_iou: np.ndarray,
    expected_count: int,
    *,
    score_fn: Callable[[Mapping[str, float]], float],
    policy: ArbitrationPolicy,
    pool: list[int] | None = None,
    score_values: list[float] | None = None,
    duplicate_matrix: np.ndarray | None = None,
    coverage_weight: float | None = None,
) -> ArbitrationResult:
    """Greedily select K high-evidence, non-duplicate candidates."""
    if expected_count < 1 or not candidates:
        return ArbitrationResult([], 0.0, 0, ["no_candidates"], "empty")
    remaining = list(pool) if pool is not None else list(range(len(candidates)))
    if not remaining:
        return ArbitrationResult([], 0.0, 0, ["empty_pool"], "empty")

    raw_scores: dict[int, float] = {}
    for index in remaining:
        raw_scores[index] = (
            float(score_values[index])
            if score_values is not None and index < len(score_values)
            else float(score_fn(candidates[index]["features"]))
        )

    effective_coverage = (
        float(policy.alpha)
        if coverage_weight is None
        else float(coverage_weight)
    )
    selected: list[int] = []
    total = 0.0
    conflicts: list[str] = []
    for _ in range(min(int(expected_count), len(remaining))):
        best_index: int | None = None
        best_value = -1e9
        best_new_coverage = 0.0
        for index in remaining:
            max_iou = max(
                (float(foreground_iou[index, chosen]) for chosen in selected),
                default=0.0,
            )
            covered_fraction = max(
                (float(overlap[index, chosen]) for chosen in selected),
                default=0.0,
            )
            new_coverage = max(0.0, 1.0 - covered_fraction)
            candidate_score = raw_scores[index]
            value = candidate_score + effective_coverage * new_coverage
            duplicate = False
            if selected:
                if duplicate_matrix is not None:
                    duplicate = any(
                        bool(duplicate_matrix[index, chosen])
                        for chosen in selected
                    )
                else:
                    duplicate = max_iou >= float(policy.dedup_iou)
            if duplicate:
                value -= 1.0 + max_iou
            if value > best_value:
                best_value = value
                best_index = index
                best_new_coverage = new_coverage
        if best_index is None:
            break
        selected.append(best_index)
        remaining.remove(best_index)
        chosen_score = raw_scores[best_index]
        total += chosen_score + effective_coverage * best_new_coverage

    if remaining:
        conflicts.append("unselected_candidates_remain")
    score = total / len(selected) if selected else 0.0
    return ArbitrationResult(
        selected_indices=selected,
        score=score,
        evidence_count=len(candidates),
        conflicts=conflicts,
        reason="selected" if selected else "no_selection",
    )


def should_replace_baseline_with_fusion(
    *,
    baseline_count: int,
    expected_count: int,
    extra_selected: bool,
    fused_score: float,
    baseline_score: float,
    min_score_gain: float,
) -> bool:
    """Apply the evidence-gain margin before replacing a complete baseline."""
    if int(baseline_count) < int(expected_count):
        return True
    if not extra_selected:
        return False
    return (
        float(fused_score) - float(baseline_score)
        >= float(min_score_gain)
    )


def empty_evidence_fusion_report(
    *,
    expected_count: int,
    reason: str,
    min_score_gain: float,
    baseline_count: int = 0,
    extra_counts: dict[str, int] | None = None,
    ranker_requested: bool = False,
    ranker_used: bool = False,
    ranker_version: str | None = None,
    ranker_reason: str | None = None,
) -> dict[str, Any]:
    """Build the stable, auditable no-fusion report shape."""
    return {
        "enabled": True,
        "applied": False,
        "reason": reason,
        "coordinate_space": "pixel",
        "expected_count": int(expected_count),
        "baseline_count": int(baseline_count),
        "extra_counts": dict(extra_counts or {}),
        "candidate_count": 0,
        "selected_origins": [],
        "baseline_score": None,
        "fused_score": None,
        "score_delta": None,
        "min_score_gain": round(float(min_score_gain), 6),
        "selected_score_mean": None,
        "selected_score_min": None,
        "selected_score_max": None,
        "changes": 0,
        "ranker_requested": bool(ranker_requested),
        "ranker_used": bool(ranker_used),
        "ranker_version": ranker_version,
        "ranker_reason": ranker_reason,
    }
