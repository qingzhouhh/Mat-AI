"""WP10.4 governed curve-count and curve-tracking post-processing experiment."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.curve_count import (
    extract_curve_count_signals,
    summarize_curve_count_rows,
)
from matcurvs_patch.model_optimization.dataset import load_governed_dataset
from matcurvs_patch.model_optimization.embedding import _rasterize
from matcurvs_patch.model_optimization.reference_benchmarks import (
    load_synthetic_samples,
    validate_frozen_benchmark,
)
from matcurvs_patch.model_optimization.tracking import (
    TrackSegment,
    _component_polyline,
    _ordered_points,
    _panel_context,
    _panel_pair_rows,
    _reconstruct_components,
    _split_polyline,
    hard_subset_metrics,
    load_governed_connection_model,
    pair_feature_vector,
    pair_metrics,
    panel_difficulty_tags,
    score_connection,
    score_tracking_rows,
)


SCHEMA_VERSION = "mat-ai/wp10.4-curve-count-tracking/v1"
ACCEPTANCE_SCHEMA_VERSION = "mat-ai/wp10.4-acceptance/v1"
RESULT_FILENAME = "WP10_4_CURVE_COUNT_TRACKING.json"
REPORT_FILENAME = "WP10_4_CURVE_COUNT_TRACKING_REPORT.md"
ACCEPTANCE_FILENAME = "WP10_4_ACCEPTANCE.json"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"
CURVE_COUNT_ROWS_FILENAME = "wp10_4_curve_count_rows.jsonl"
TRACKING_PANEL_ROWS_FILENAME = "wp10_4_tracking_panel_rows.jsonl"
TRACKING_PAIR_ROWS_FILENAME = "wp10_4_tracking_pair_rows.jsonl"
SYNTHETIC_ROWS_FILENAME = "wp10_4_synthetic_rows.jsonl"

CONFIG_RELATIVE_PATH = "configs/model_optimization/curve_count_tracking_v1.json"
TRACKING_BASELINE_THRESHOLD = 0.5
TRACKING_METRIC_KEYS = (
    "curve_lr05",
    "curve_lr06",
    "curve_lr07",
    "mean_matched_iou",
    "false_merge_rate",
    "false_split_rate",
    "track_continuity",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(parsed) if math.isfinite(parsed) else float(default)


def _latency_summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None}
    array = np.asarray(values, dtype=float)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
    }


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def load_curve_count_tracking_contract(
    project_root: str | Path,
) -> tuple[Path, dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    path = root / CONFIG_RELATIVE_PATH
    if not path.is_file():
        raise ModelOptimizationError(
            "wp10_4_config_missing",
            f"missing experiment config: {CONFIG_RELATIVE_PATH}",
        )
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "wp10_4_config_invalid",
            "WP10.4 config must be a JSON object",
        )
    if payload.get("schema_version") != "mat-ai/wp10.4-curve-count-tracking-config/v1":
        raise ModelOptimizationError(
            "wp10_4_config_schema_mismatch",
            "unexpected WP10.4 config schema",
        )
    return path, dict(payload)


def validate_pinned_sources(
    project_root: str | Path,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify every source pinned by the contract and return relative refs."""
    root = Path(project_root).expanduser().resolve()
    expected = config.get("source_integrity") or {}
    errors: list[str] = []
    refs: list[dict[str, Any]] = []
    for relative, digest in sorted(expected.items()):
        target = root / str(relative)
        if not target.is_file():
            errors.append(f"source_missing:{relative}")
            continue
        actual = sha256_file(target)
        if actual != str(digest):
            errors.append(f"source_sha256_mismatch:{relative}")
        refs.append({
            "path": str(relative),
            "sha256": actual,
            "role": "pinned_experiment_source",
        })
    historical_refs = [
        "mat-ai-change-codex-wp8-wp12.md",
        "docs/audit/wp10_1_baseline_freeze_20261229T114328Z/WP10_1_BASELINE_FREEZE.json",
        "docs/audit/wp10_2_optimization_priority_20261229T122322Z/WP10_2_OPTIMIZATION_PRIORITY.json",
        "docs/audit/wp10_3_instance_separation_20261229T130045Z/WP10_3_INSTANCE_SEPARATION.json",
    ]
    for relative in historical_refs:
        target = root / relative
        if not target.is_file():
            errors.append(f"historical_source_missing:{relative}")
            continue
        refs.append({
            "path": relative,
            "sha256": sha256_file(target),
            "role": "historical_context_reference",
        })
    config_path = root / CONFIG_RELATIVE_PATH
    if config_path.is_file():
        refs.append({
            "path": CONFIG_RELATIVE_PATH,
            "sha256": sha256_file(config_path),
            "role": "experiment_contract",
        })
    return sorted(refs, key=lambda item: item["path"]), errors


def chart_type_decision(
    chart_type: str | None,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed unless the chart type is explicitly enabled for geometry rules."""
    normalized = str(chart_type or "unknown").strip().lower() or "unknown"
    enabled = {
        str(item).strip().lower()
        for item in policy.get("enabled_chart_types") or []
    }
    disabled = {
        str(item).strip().lower()
        for item in policy.get("known_disabled_chart_types") or []
    }
    if normalized in enabled:
        return {
            "chart_type": normalized,
            "eligible": True,
            "behavior": "enabled_guarded_candidate",
            "reason": "explicitly_enabled_chart_type",
        }
    if normalized in disabled:
        return {
            "chart_type": normalized,
            "eligible": False,
            "behavior": "baseline_fallback",
            "reason": "known_disabled_chart_type",
        }
    return {
        "chart_type": normalized,
        "eligible": False,
        "behavior": str(policy.get("unknown_behavior") or "baseline_fallback"),
        "reason": "unknown_chart_type_fail_closed",
    }


def apply_curve_count_candidate(
    signals: Mapping[str, Any],
    *,
    baseline_prediction: int,
    candidate: Mapping[str, Any],
    chart_type: str | None,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply one deterministic curve-count post-processor under a type guard."""
    count_config = config.get("curve_count") or {}
    policy = config.get("chart_type_policy") or {}
    decision = chart_type_decision(chart_type, policy)
    max_count = max(1, int(count_config.get("max_count") or 8))
    baseline = min(max_count, max(1, int(baseline_prediction)))
    method = str(candidate.get("method") or "baseline")
    if method == "baseline" or not decision["eligible"]:
        return {
            "prediction": baseline,
            "applied": False,
            "method": method,
            "type_decision": decision,
            "reason": "baseline" if method == "baseline" else decision["reason"],
        }

    features = signals.get("features") or {}
    confidence = float(signals.get("cv_confidence") or 0.0)
    legend = int(max(0, _safe_float(features.get("legend_count"))))
    long_span = int(max(0, _safe_float(features.get("long_span"))))
    colors = int(max(0, _safe_float(features.get("color_clusters"))))
    min_colors = max(2, int(count_config.get("min_color_clusters_for_rescue") or 2))
    max_colors = max(
        min_colors,
        int(count_config.get("max_color_clusters_for_rescue") or max_count),
    )
    rescue_confidence = float(count_config.get("min_confidence_for_rescue") or 0.5)
    shrink_confidence = float(
        count_config.get("low_confidence_shrink_threshold") or 0.35
    )

    observation_values = [baseline]
    for value in (legend, long_span, colors):
        if 1 <= value <= max_count:
            observation_values.append(value)

    def bounded(value: float | int) -> int:
        return min(max_count, max(1, _round_half_up(float(value))))

    def bounded_color_rescue(value: int) -> int:
        if (
            value <= 1
            and confidence >= rescue_confidence
            and min_colors <= colors <= max_colors
            and colors <= max_count
        ):
            return max(value, colors)
        return value

    prediction = baseline
    reason = "candidate_conditions_not_met"
    if method == "bounded_color_rescue":
        prediction = bounded_color_rescue(baseline)
        reason = "color_cluster_under_count_rescue"
    elif method == "median_signal_calibration":
        prediction = bounded(statistics.median(observation_values))
        reason = "median_of_available_count_signals"
    elif method == "min_signal_consensus":
        prediction = bounded(min(observation_values))
        reason = "minimum_positive_count_signal"
    elif method == "low_confidence_shrink":
        if confidence < shrink_confidence and baseline >= 2:
            prediction = baseline - 1
            reason = "low_confidence_count_shrink"
    elif method == "combined_rescue_and_shrink":
        rescued = bounded_color_rescue(baseline)
        if confidence < shrink_confidence and rescued >= 2:
            prediction = rescued - 1
            reason = "color_rescue_then_low_confidence_shrink"
        else:
            prediction = rescued
            reason = "color_cluster_under_count_rescue"
    else:
        raise ModelOptimizationError(
            "unknown_curve_count_candidate",
            f"unknown curve-count candidate method: {method}",
        )

    prediction = min(max_count, max(1, int(prediction)))
    return {
        "prediction": prediction,
        "applied": prediction != baseline,
        "method": method,
        "type_decision": decision,
        "reason": reason,
    }


def _segment_span_x(segment: TrackSegment) -> float:
    if not segment.points:
        return 0.0
    xs = [float(point[0]) for point in segment.points]
    return max(xs) - min(xs)


def _tracking_candidate_edges(
    context: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any] | None,
    candidate: Mapping[str, Any],
    max_gap_norm: float,
    guards: Mapping[str, Any],
) -> list[tuple[float, str, str]]:
    segments: list[TrackSegment] = list(context["segments"])
    by_uid = {segment.uid: segment for segment in segments}
    sample_id = str(context["row"].get("sample_id") or "")
    panel_rows = [row for row in rows if str(row.get("sample_id") or "") == sample_id]
    high = float(candidate.get("high_threshold") or TRACKING_BASELINE_THRESHOLD)
    low = min(high, float(candidate.get("low_threshold") or high))
    short_span = float(guards.get("minimum_segment_span_px") or 18.0)
    max_dy = float(guards.get("maximum_dy_norm") or 1.0)
    max_direction = float(guards.get("maximum_direction_mismatch") or 1.0)
    max_overlap = float(guards.get("maximum_overlap_fraction") or 0.25)
    max_recovery_gap = min(
        float(max_gap_norm),
        float(guards.get("maximum_gap_norm") or max_gap_norm),
    )

    scored: list[tuple[str, str, float, Mapping[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    if panel_rows:
        for row in panel_rows:
            left = by_uid.get(str(row.get("left_id") or ""))
            right = by_uid.get(str(row.get("right_id") or ""))
            if left is None or right is None or left.uid == right.uid:
                continue
            features = row.get("features") or {}
            gap = float(features.get("gap_norm") or 0.0)
            if gap > float(max_gap_norm):
                continue
            key = (left.uid, right.uid)
            if key in seen:
                continue
            seen.add(key)
            score = float(score_connection(dict(features), dict(model) if model else None))
            scored.append((left.uid, right.uid, score, features))
    else:
        for index, first in enumerate(segments):
            for second in segments[index + 1:]:
                left, right, features = pair_feature_vector(
                    first,
                    second,
                    image=context["image"],
                    crop_rect=context["crop_rect"],
                )
                key = (left.uid, right.uid)
                if key in seen or float(features["gap_norm"]) > float(max_gap_norm):
                    continue
                seen.add(key)
                score = float(
                    score_connection(dict(features), dict(model) if model else None)
                )
                scored.append((left.uid, right.uid, score, features))

    accepted: list[tuple[float, str, str]] = []
    for left_id, right_id, score, features in scored:
        left = by_uid[left_id]
        right = by_uid[right_id]
        if min(_segment_span_x(left), _segment_span_x(right)) < short_span:
            required = high
        else:
            required = low
        if score < required:
            continue
        if score < high:
            gap = float(features.get("gap_norm") or 0.0)
            dy = float(features.get("dy_norm") or 0.0)
            direction = float(features.get("direction_mismatch") or 0.0)
            overlap = float(features.get("overlap_fraction") or 0.0)
            if (
                gap > max_recovery_gap
                or dy > max_dy
                or direction > max_direction
                or overlap > max_overlap
            ):
                continue
        accepted.append((score, left_id, right_id))
    accepted.sort(key=lambda item: (-item[0], item[1], item[2]))
    return accepted


def reconstruct_guarded_components(
    context: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any] | None,
    candidate: Mapping[str, Any],
    chart_type: str | None,
    config: Mapping[str, Any],
) -> tuple[list[list[TrackSegment]], dict[str, Any]]:
    """Reconstruct trajectories, falling back to the frozen threshold on guarded types."""
    policy = config.get("chart_type_policy") or {}
    decision = chart_type_decision(chart_type, policy)
    method = str(candidate.get("method") or "baseline")
    if method == "baseline" or not decision["eligible"]:
        components = _reconstruct_components(
            context,
            rows,
            model=model,
            threshold=TRACKING_BASELINE_THRESHOLD,
        )
        return components, {
            "applied": False,
            "type_decision": decision,
            "reason": "baseline" if method == "baseline" else decision["reason"],
        }

    tracking_config = config.get("curve_tracking") or {}
    max_gap_norm = float(tracking_config.get("max_gap_norm") or 2.0)
    guards = tracking_config.get("risk_guards_for_recovered_edges") or {}
    edges = _tracking_candidate_edges(
        context,
        rows,
        model=model,
        candidate=candidate,
        max_gap_norm=max_gap_norm,
        guards=guards,
    )
    by_uid = {segment.uid: segment for segment in context["segments"]}
    successor: dict[str, str] = {}
    predecessor: dict[str, str] = {}
    for _score, left_id, right_id in edges:
        if left_id in successor or right_id in predecessor:
            continue
        successor[left_id] = right_id
        predecessor[right_id] = left_id
    visited: set[str] = set()
    components: list[list[TrackSegment]] = []
    segments: list[TrackSegment] = list(context["segments"])
    for segment in segments:
        if segment.uid in visited or segment.uid in predecessor:
            continue
        component: list[TrackSegment] = []
        current = segment.uid
        while current in by_uid and current not in visited:
            visited.add(current)
            component.append(by_uid[current])
            if current not in successor:
                break
            current = successor[current]
        components.append(component)
    for segment in segments:
        if segment.uid not in visited:
            components.append([segment])
    return components, {
        "applied": True,
        "type_decision": decision,
        "reason": "guarded_threshold_recovery",
        "accepted_edges": len(edges),
    }


def summarize_tracking_components(
    context: Mapping[str, Any],
    components: Sequence[Sequence[TrackSegment]],
) -> dict[str, Any]:
    """Compute the frozen Oracle-K tracking and topology metrics for one panel."""
    curves = list(context.get("curves") or [])
    crop = context["image"]
    truth_masks = [_rasterize(curve, crop.shape[:2], 5) for curve in curves]
    predictions = [
        _rasterize(_component_polyline(component), crop.shape[:2], 5)
        for component in components
        if len(_component_polyline(component)) >= 2
    ]
    matched: list[float] = []
    if truth_masks and predictions:
        matrix = np.asarray([
            [
                float(np.logical_and(truth, predicted).sum())
                / max(1, int(np.logical_or(truth, predicted).sum()))
                for predicted in predictions
            ]
            for truth in truth_masks
        ])
        row_indices, columns = linear_sum_assignment(-matrix)
        matched = [
            float(matrix[row, column])
            for row, column in zip(row_indices, columns)
        ]
    curve_count = max(1, len(truth_masks))
    merged_components = sum(
        len({segment.curve_id for segment in component}) > 1
        for component in components
    )
    curve_components: dict[str, set[int]] = defaultdict(set)
    for index, component in enumerate(components):
        for segment in component:
            curve_components[segment.curve_id].add(index)
    curve_ids = sorted({segment.curve_id for segment in context["segments"]})
    false_split_events = sum(
        len(curve_components.get(curve_id, set())) > 1 for curve_id in curve_ids
    )
    continuity: list[float] = []
    for curve_id in curve_ids:
        segment_count = sum(
            segment.curve_id == curve_id for segment in context["segments"]
        )
        best = max(
            (
                sum(segment.curve_id == curve_id for segment in component)
                for component in components
            ),
            default=0,
        )
        continuity.append(best / max(1, segment_count))
    return {
        "sample_id": str(context["row"]["sample_id"]),
        "original_sample_id": str(
            context["row"].get("original_sample_id")
            or context["row"]["sample_id"]
        ),
        "panel_id": str(context["row"].get("panel_id") or "panel_1"),
        "difficulty_tags": list(context["tags"]),
        "ground_truth_curves": len(curves),
        "predicted_curves": len(components),
        "matched_ious": matched,
        "curve_lr05": sum(value >= 0.5 for value in matched) / curve_count,
        "curve_lr06": sum(value >= 0.6 for value in matched) / curve_count,
        "curve_lr07": sum(value >= 0.7 for value in matched) / curve_count,
        "mean_matched_iou": float(np.mean(matched)) if matched else 0.0,
        "false_merge_rate": float(merged_components / max(1, len(components))),
        "false_split_rate": float(false_split_events / curve_count),
        "track_continuity": float(np.mean(continuity)) if continuity else 0.0,
    }


def summarize_tracking(
    panel_rows: Sequence[Mapping[str, Any]],
    pair_rows: Sequence[Mapping[str, Any]],
    pair_scores: Sequence[float],
    *,
    pair_threshold: float,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        key: (
            float(np.mean([float(row[key]) for row in panel_rows]))
            if panel_rows
            else 0.0
        )
        for key in TRACKING_METRIC_KEYS
    }
    pair_summary = pair_metrics(
        [int(row["label"]) for row in pair_rows],
        [float(value) for value in pair_scores],
        threshold=float(pair_threshold),
    )
    metrics.update({
        "pair_roc_auc": float(pair_summary.get("pair_roc_auc", 0.5)),
        "pair_average_precision": float(pair_summary.get("pair_average_precision", 0.0)),
        "pair_accuracy": float(pair_summary.get("pair_accuracy", 0.0)),
        "pair_samples": int(len(pair_rows)),
    })
    return {
        "metrics": metrics,
        "hard_subsets": {"all": {"samples": len(panel_rows), **metrics}, **hard_subset_metrics(panel_rows)},
    }


def _curve_count_hard_subsets(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        for tag in row.get("difficulty_tags") or []:
            buckets[str(tag)].append(row)
    result: dict[str, dict[str, Any]] = {
        "all": {"samples": len(rows), **summarize_curve_count_rows(rows)}
    }
    for tag, subset in sorted(buckets.items()):
        result[tag] = {
            "samples": len(subset),
            **summarize_curve_count_rows(subset),
        }
    return result


def evaluate_curve_count_gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    base = baseline["metrics"]
    cand = candidate["metrics"]
    failures: list[str] = []
    exact_gain = float(cand["exact_k_rate"]) - float(base["exact_k_rate"])
    if exact_gain + 1e-12 < float(gate["minimum_exact_k_gain"]):
        failures.append("exact_k_gain_below_minimum")
    mae_increase = float(cand["mean_abs_error"]) - float(base["mean_abs_error"])
    if mae_increase > float(gate["maximum_mean_abs_error_increase"]) + 1e-12:
        failures.append("mean_abs_error_increased")
    ece_increase = float(cand["ece"]) - float(base["ece"])
    if ece_increase > float(gate["maximum_ece_increase"]) + 1e-12:
        failures.append("ece_increased")
    within_drop = float(base["within_1_rate"]) - float(cand["within_1_rate"])
    if within_drop > float(gate["maximum_within_1_drop"]) + 1e-12:
        failures.append("within_1_rate_dropped")
    over_increase = float(cand["over_prediction_rate"]) - float(base["over_prediction_rate"])
    if over_increase > float(gate["maximum_over_prediction_increase"]) + 1e-12:
        failures.append("over_prediction_rate_increased")
    under_increase = float(cand["under_prediction_rate"]) - float(base["under_prediction_rate"])
    if under_increase > float(gate["maximum_under_prediction_increase"]) + 1e-12:
        failures.append("under_prediction_rate_increased")
    coverage_drop = float(base["coverage_rate"]) - float(cand["coverage_rate"])
    if coverage_drop > float(gate["maximum_coverage_drop"]) + 1e-12:
        failures.append("coverage_rate_dropped")
    base_p95 = baseline.get("latency_ms", {}).get("postprocess_p95")
    cand_p95 = candidate.get("latency_ms", {}).get("postprocess_p95")
    if base_p95 is not None and cand_p95 is not None:
        overhead = float(cand_p95) - float(base_p95)
        if overhead > float(gate["maximum_latency_p95_overhead_ms"]) + 1e-12:
            failures.append("postprocess_latency_p95_overhead_exceeded")
        ratio = float(cand_p95) / max(1e-9, float(base_p95))
        if ratio > float(gate["maximum_latency_p95_ratio"]) + 1e-12:
            failures.append("postprocess_latency_p95_ratio_exceeded")
    return {
        "passed": not failures,
        "failures": failures,
        "deltas": {
            "exact_k_gain": exact_gain,
            "mean_abs_error_increase": mae_increase,
            "ece_increase": ece_increase,
            "within_1_drop": within_drop,
            "over_prediction_increase": over_increase,
            "under_prediction_increase": under_increase,
            "coverage_drop": coverage_drop,
        },
    }


def evaluate_tracking_gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    base = baseline["metrics"]
    cand = candidate["metrics"]
    failures: list[str] = []
    lr_gain = float(cand["curve_lr05"]) - float(base["curve_lr05"])
    if lr_gain + 1e-12 < float(gate["minimum_curve_lr05_gain"]):
        failures.append("curve_lr05_gain_below_minimum")
    for metric, key in (
        ("curve_lr06", "maximum_curve_lr06_drop"),
        ("curve_lr07", "maximum_curve_lr07_drop"),
        ("mean_matched_iou", "maximum_matched_iou_drop"),
        ("track_continuity", "maximum_continuity_drop"),
    ):
        drop = float(base[metric]) - float(cand[metric])
        if drop > float(gate[key]) + 1e-12:
            failures.append(f"{metric}_dropped")
    merge_increase = float(cand["false_merge_rate"]) - float(base["false_merge_rate"])
    if merge_increase > float(gate["maximum_false_merge_increase"]) + 1e-12:
        failures.append("false_merge_rate_increased")
    split_increase = float(cand["false_split_rate"]) - float(base["false_split_rate"])
    if split_increase > float(gate["maximum_false_split_increase"]) + 1e-12:
        failures.append("false_split_rate_increased")

    base_subsets = baseline.get("hard_subsets") or {}
    cand_subsets = candidate.get("hard_subsets") or {}
    for subset, max_lr_drop in (gate.get("hard_subset_max_curve_lr05_drop") or {}).items():
        if subset not in base_subsets or subset not in cand_subsets:
            failures.append(f"hard_subset_missing:{subset}")
            continue
        drop = float(base_subsets[subset]["curve_lr05"]) - float(
            cand_subsets[subset]["curve_lr05"]
        )
        if drop > float(max_lr_drop) + 1e-12:
            failures.append(f"hard_subset_curve_lr05_dropped:{subset}")
        merge_delta = float(cand_subsets[subset]["false_merge_rate"]) - float(
            base_subsets[subset]["false_merge_rate"]
        )
        if merge_delta > float(gate["maximum_hard_subset_false_merge_increase"]) + 1e-12:
            failures.append(f"hard_subset_false_merge_increased:{subset}")

    base_p95 = baseline.get("latency_ms", {}).get("selection_p95")
    cand_p95 = candidate.get("latency_ms", {}).get("selection_p95")
    if base_p95 is not None and cand_p95 is not None:
        overhead = float(cand_p95) - float(base_p95)
        if overhead > float(gate["maximum_latency_p95_overhead_ms"]) + 1e-12:
            failures.append("selection_latency_p95_overhead_exceeded")
        ratio = float(cand_p95) / max(1e-9, float(base_p95))
        if ratio > float(gate["maximum_latency_p95_ratio"]) + 1e-12:
            failures.append("selection_latency_p95_ratio_exceeded")
    return {
        "passed": not failures,
        "failures": failures,
        "deltas": {
            "curve_lr05_gain": lr_gain,
            "false_merge_increase": merge_increase,
            "false_split_increase": split_increase,
            "matched_iou_change": float(cand["mean_matched_iou"]) - float(base["mean_matched_iou"]),
            "continuity_change": float(cand["track_continuity"]) - float(base["track_continuity"]),
        },
    }


def _governance_curve_count(
    root: Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    scope = config.get("scope") or {}
    dataset_dir = root / str(scope["governance_dataset"])
    view = load_governed_dataset(
        dataset_dir,
        "curve_count",
        splits=(str(scope["governance_validation_split"]),),
        verify_dataset=True,
    )
    chart_scope = scope.get("governance_validation_chart_type") or {}
    chart_type = str(chart_scope.get("value") or "unknown")
    count_config = config.get("curve_count") or {}
    candidates = list(count_config.get("candidates") or [])
    extracted: list[tuple[dict[str, Any], dict[str, Any]]] = []
    extraction_ms: list[float] = []
    for raw_row in view.records("val"):
        started = time.perf_counter()
        signals = extract_curve_count_signals(view.image_path(raw_row))
        extraction_ms.append((time.perf_counter() - started) * 1000.0)
        extracted.append((dict(raw_row), signals))

    candidate_results: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        rows: list[dict[str, Any]] = []
        latencies: list[float] = []
        type_decisions: list[dict[str, Any]] = []
        for raw_row, signals in extracted:
            started = time.perf_counter()
            result = apply_curve_count_candidate(
                signals,
                baseline_prediction=int(signals["cv_count"]),
                candidate=candidate,
                chart_type=chart_type,
                config=config,
            )
            latencies.append((time.perf_counter() - started) * 1000.0)
            type_decisions.append(result["type_decision"])
            truth = int(raw_row.get("annotation_curve_count") or 0)
            prediction = int(result["prediction"])
            rows.append({
                "dataset_role": "governed_validation",
                "candidate_id": str(candidate["candidate_id"]),
                "sample_id": str(raw_row["sample_id"]),
                "paper_id": str(raw_row.get("paper_id") or ""),
                "split": "val",
                "truth": truth,
                "prediction": prediction,
                "raw_prediction": float(signals["cv_count"]),
                "confidence": float(signals["cv_confidence"]),
                "confidence_kind": "estimator_reported_non_calibrated",
                "abstained": False,
                "abs_error": abs(truth - prediction),
                "cv_count": int(signals["cv_count"]),
                "cv_confidence": float(signals["cv_confidence"]),
                "source": signals["source"],
                "plot_box": signals["plot_box"],
                "features": signals["features"],
                "difficulty_tags": list(raw_row.get("difficulty_tags") or []),
                "chart_type": chart_type,
                "type_decision": result["type_decision"],
                "candidate_applied": bool(result["applied"]),
                "candidate_reason": result["reason"],
            })
        evidence_rows.extend(rows)
        metrics = summarize_curve_count_rows(rows)
        candidate_results.append({
            "candidate_id": str(candidate["candidate_id"]),
            "method": str(candidate.get("method") or ""),
            "metrics": metrics,
            "hard_subsets": _curve_count_hard_subsets(rows),
            "latency_ms": {"postprocess": _latency_summary(latencies)},
            "type_guard": {
                "declared_chart_type": chart_type,
                "scope_source": chart_scope.get("source"),
                "explicit_per_sample_metadata": bool(
                    chart_scope.get("explicit_per_sample_metadata")
                ),
                "eligible_samples": sum(bool(item["eligible"]) for item in type_decisions),
                "total_samples": len(type_decisions),
            },
            "applied_samples": sum(bool(row["candidate_applied"]) for row in rows),
        })

    baseline = next(
        item for item in candidate_results if item["candidate_id"] == "baseline_auto_k"
    )
    baseline_summary = {
        **baseline,
        "latency_ms": {
            "extraction": _latency_summary(extraction_ms),
            "postprocess": baseline["latency_ms"]["postprocess"],
            "postprocess_p95": baseline["latency_ms"]["postprocess"]["p95"],
        },
    }
    for item in candidate_results:
        if item["candidate_id"] == "baseline_auto_k":
            continue
        gate_result = evaluate_curve_count_gate(
            baseline_summary,
            item,
            count_config.get("selection_gate") or {},
        )
        item["selection_gate"] = gate_result

    result = {
        "dataset": {
            "dataset_id": view.dataset_id,
            "dataset_version": view.dataset_version,
            "dataset_digest": view.dataset_digest,
            "usage_snapshot_digest": view.snapshot_digest,
            "split": "validation",
            "samples": len(extracted),
            "curves": sum(
                int(row.get("annotation_curve_count") or 0)
                for row, _ in extracted
            ),
            "historical_holdout_used": False,
        },
        "baseline": baseline_summary,
        "candidates": [
            item for item in candidate_results if item["candidate_id"] != "baseline_auto_k"
        ],
        "feature_extraction_latency_ms": _latency_summary(extraction_ms),
    }
    return result, evidence_rows, view.snapshot()


def _governance_tracking(
    root: Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    scope = config.get("scope") or {}
    tracking_config = config.get("curve_tracking") or {}
    dataset_dir = root / str(scope["governance_dataset"])
    view = load_governed_dataset(
        dataset_dir,
        "curve_tracking",
        splits=(str(scope["governance_validation_split"]),),
        verify_dataset=True,
    )
    model_path = root / str(tracking_config["model_path"])
    model, model_sha256, model_payload = load_governed_connection_model(model_path)
    expected_model_sha = str(tracking_config.get("model_sha256") or "")
    if expected_model_sha and model_sha256 != expected_model_sha:
        raise ModelOptimizationError(
            "wp10_4_tracking_model_sha_mismatch",
            "tracking model SHA-256 does not match the experiment contract",
        )
    chart_scope = scope.get("governance_validation_chart_type") or {}
    chart_type = str(chart_scope.get("value") or "unknown")
    max_gap_norm = float(tracking_config.get("max_gap_norm") or 2.0)

    contexts: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    feature_ms: list[float] = []
    for raw_row in view.records("val"):
        started = time.perf_counter()
        context = _panel_context(view, raw_row)
        panel_pairs = _panel_pair_rows(
            raw_row,
            context,
            split="val",
            max_gap_norm=max_gap_norm,
        )
        feature_ms.append((time.perf_counter() - started) * 1000.0)
        contexts.append(context)
        pair_rows.extend(panel_pairs)
    pair_scores = score_tracking_rows(pair_rows, model)

    candidate_results: list[dict[str, Any]] = []
    all_panel_rows: list[dict[str, Any]] = []
    for candidate in list(tracking_config.get("candidates") or []):
        panel_rows: list[dict[str, Any]] = []
        selection_ms: list[float] = []
        decisions: list[dict[str, Any]] = []
        for context in contexts:
            started = time.perf_counter()
            components, decision = reconstruct_guarded_components(
                context,
                pair_rows,
                model=model,
                candidate=candidate,
                chart_type=chart_type,
                config=config,
            )
            selection_ms.append((time.perf_counter() - started) * 1000.0)
            decisions.append(decision)
            row = summarize_tracking_components(context, components)
            row.update({
                "dataset_role": "governed_validation",
                "candidate_id": str(candidate["candidate_id"]),
                "chart_type": chart_type,
                "type_decision": decision,
                "candidate_applied": bool(decision["applied"]),
            })
            panel_rows.append(row)
        all_panel_rows.extend(panel_rows)
        pair_threshold = float(
            candidate.get("low_threshold") or TRACKING_BASELINE_THRESHOLD
        )
        summary = summarize_tracking(
            panel_rows,
            pair_rows,
            pair_scores.tolist(),
            pair_threshold=pair_threshold,
        )
        candidate_results.append({
            "candidate_id": str(candidate["candidate_id"]),
            "method": str(candidate.get("method") or ""),
            "thresholds": {
                "high": float(candidate.get("high_threshold") or 0.5),
                "low": float(candidate.get("low_threshold") or 0.5),
                "pair_metric_threshold": pair_threshold,
            },
            "metrics": summary["metrics"],
            "hard_subsets": summary["hard_subsets"],
            "latency_ms": {"selection": _latency_summary(selection_ms)},
            "type_guard": {
                "declared_chart_type": chart_type,
                "scope_source": chart_scope.get("source"),
                "explicit_per_sample_metadata": bool(
                    chart_scope.get("explicit_per_sample_metadata")
                ),
                "eligible_panels": sum(
                    bool(item["type_decision"]["eligible"]) for item in decisions
                ),
                "total_panels": len(decisions),
            },
            "applied_panels": sum(bool(item["applied"]) for item in decisions),
        })

    baseline = next(
        item for item in candidate_results
        if item["candidate_id"] == "baseline_threshold_050"
    )
    baseline_summary = {
        **baseline,
        "latency_ms": {
            "feature_extraction": _latency_summary(feature_ms),
            "selection": baseline["latency_ms"]["selection"],
            "selection_p95": baseline["latency_ms"]["selection"]["p95"],
        },
    }
    for item in candidate_results:
        if item["candidate_id"] == "baseline_threshold_050":
            continue
        item["selection_gate"] = evaluate_tracking_gate(
            baseline_summary,
            item,
            tracking_config.get("selection_gate") or {},
        )

    result = {
        "dataset": {
            "dataset_id": view.dataset_id,
            "dataset_version": view.dataset_version,
            "dataset_digest": view.dataset_digest,
            "usage_snapshot_digest": view.snapshot_digest,
            "split": "validation",
            "panels": len(contexts),
            "curves": sum(len(context["curves"]) for context in contexts),
            "pair_candidates": len(pair_rows),
            "historical_holdout_used": False,
        },
        "model": {
            "model_path": str(tracking_config["model_path"]),
            "model_sha256": model_sha256,
            "model_config": _sanitized_tracking_model_config(model),
        },
        "baseline": baseline_summary,
        "candidates": [
            item for item in candidate_results
            if item["candidate_id"] != "baseline_threshold_050"
        ],
        "feature_extraction_latency_ms": _latency_summary(feature_ms),
    }
    return result, all_panel_rows, pair_rows, view.snapshot()


def _synthetic_chart_type(
    sample: Mapping[str, Any],
    scope: Mapping[str, Any],
) -> tuple[str, str]:
    explicit = sample.get("chart_type")
    if explicit:
        return str(explicit), "explicit_sample_metadata"
    mapping = scope.get("synthetic_scenario_chart_types") or {}
    scenario = str(sample.get("scenario") or "")
    if scenario in mapping:
        return str(mapping[scenario]), "benchmark_scenario_scope"
    return "unknown", "unknown_chart_type_fail_closed"


def _evaluate_synthetic_curve_count(
    root: Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scope = config.get("scope") or {}
    benchmark_root = root / str(scope["independent_benchmark"])
    samples = [
        sample
        for sample in load_synthetic_samples(benchmark_root)
        if str(sample.get("split") or "") == str(scope.get("independent_benchmark_split") or "test")
    ]
    extracted: list[tuple[dict[str, Any], dict[str, Any], str, str]] = []
    for sample in samples:
        signals = extract_curve_count_signals(benchmark_root / str(sample["image_path"]))
        chart_type, chart_source = _synthetic_chart_type(sample, scope)
        extracted.append((dict(sample), signals, chart_type, chart_source))

    results: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    for candidate in list((config.get("curve_count") or {}).get("candidates") or []):
        rows: list[dict[str, Any]] = []
        latencies: list[float] = []
        for sample, signals, chart_type, chart_source in extracted:
            started = time.perf_counter()
            result = apply_curve_count_candidate(
                signals,
                baseline_prediction=int(signals["cv_count"]),
                candidate=candidate,
                chart_type=chart_type,
                config=config,
            )
            latencies.append((time.perf_counter() - started) * 1000.0)
            truth = int(sample.get("curve_count") or 0)
            prediction = int(result["prediction"])
            rows.append({
                "dataset_role": "independent_synthetic_test",
                "candidate_id": str(candidate["candidate_id"]),
                "sample_id": str(sample["sample_id"]),
                "paper_id": str(sample.get("parameter_family") or ""),
                "split": "test",
                "scenario": str(sample.get("scenario") or ""),
                "scenario_family": str(sample.get("scenario_family") or ""),
                "truth": truth,
                "prediction": prediction,
                "raw_prediction": float(signals["cv_count"]),
                "confidence": float(signals["cv_confidence"]),
                "confidence_kind": "estimator_reported_non_calibrated",
                "abstained": False,
                "abs_error": abs(truth - prediction),
                "cv_count": int(signals["cv_count"]),
                "cv_confidence": float(signals["cv_confidence"]),
                "source": signals["source"],
                "plot_box": signals["plot_box"],
                "features": signals["features"],
                "difficulty_tags": list(sample.get("difficulty_tags") or []),
                "chart_type": chart_type,
                "chart_type_source": chart_source,
                "type_decision": result["type_decision"],
                "candidate_applied": bool(result["applied"]),
                "candidate_reason": result["reason"],
            })
        evidence_rows.extend(rows)
        results.append({
            "candidate_id": str(candidate["candidate_id"]),
            "method": str(candidate.get("method") or ""),
            "metrics": summarize_curve_count_rows(rows),
            "hard_subsets": _curve_count_hard_subsets(rows),
            "latency_ms": {"postprocess": _latency_summary(latencies)},
            "applied_samples": sum(bool(row["candidate_applied"]) for row in rows),
        })
    return {
        "benchmark": {
            "benchmark_id": "wp9-independent-reference-v1",
            "split": "test",
            "samples": len(samples),
            "curves": sum(int(sample.get("curve_count") or 0) for sample in samples),
            "claim_scope": "deterministic_generator_domain_only",
        },
        "candidates": results,
    }, evidence_rows


def _clamped_crop(
    box: Sequence[Any],
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    values = [_safe_float(item) for item in list(box)[:4]]
    while len(values) < 4:
        values.append(0.0)
    left = int(np.clip(math.floor(values[0]), 0, max(0, width - 2)))
    top = int(np.clip(math.floor(values[1]), 0, max(0, height - 2)))
    right = int(np.clip(math.ceil(values[2]), left + 2, max(left + 2, width)))
    bottom = int(np.clip(math.ceil(values[3]), top + 2, max(top + 2, height)))
    return left, top, right, bottom


def _synthetic_panel_contexts(
    root: Path,
    benchmark_root: Path,
    sample: Mapping[str, Any],
    *,
    max_gap_norm: float,
) -> list[tuple[dict[str, Any], list[dict[str, Any]], str, str]]:
    image_path = benchmark_root / str(sample["image_path"])
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ModelOptimizationError(
            "wp10_4_synthetic_image_unreadable",
            f"cannot read synthetic image: {sample.get('image_path')}",
        )
    annotation = read_json(benchmark_root / str(sample["annotation_path"]))
    height, width = image.shape[:2]
    axis = annotation.get("axis") if isinstance(annotation.get("axis"), Mapping) else {}
    axes = [
        item for item in (axis.get("plot_axes") or [])
        if isinstance(item, Mapping)
    ]
    axes_by_panel = {
        str(item.get("panel_id") or f"panel_{index + 1}"): item
        for index, item in enumerate(axes)
    }
    curves_by_panel: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for curve in annotation.get("curves") or []:
        if not isinstance(curve, Mapping):
            continue
        panel_id = str(curve.get("panel_id") or "panel_1")
        curves_by_panel[panel_id].append(curve)
    if not curves_by_panel:
        return []

    scope = sample.get("_scope") if isinstance(sample.get("_scope"), Mapping) else {}
    chart_type, chart_source = _synthetic_chart_type(sample, scope)
    panel_total = len(curves_by_panel)
    contexts: list[tuple[dict[str, Any], list[dict[str, Any]], str, str]] = []
    for panel_id, panel_curves in sorted(curves_by_panel.items()):
        axis_item = axes_by_panel.get(panel_id)
        box = axis_item.get("box") if axis_item else None
        if not box and axes_by_panel:
            box = next(iter(axes_by_panel.values())).get("box")
        if not box and axis.get("plot_boxes"):
            box = (axis.get("plot_boxes") or [])[0]
        crop = _clamped_crop(box or [0, 0, width, height], width=width, height=height)
        left, top, right, bottom = crop
        local_image = image[top:bottom, left:right]
        local_curves: list[tuple[tuple[float, float], ...]] = []
        segments: list[TrackSegment] = []
        for curve_index, curve in enumerate(panel_curves):
            raw_points = curve.get("pixel_points") or []
            local = [
                (float(point[0]) - left, float(point[1]) - top)
                for point in raw_points
                if isinstance(point, Sequence)
                and not isinstance(point, (str, bytes))
                and len(point) >= 2
            ]
            ordered = _ordered_points(local)
            if len(ordered) < 2:
                continue
            curve_id = f"curve_{curve_index + 1:03d}"
            local_curves.append(ordered)
            segments.extend(_split_polyline(curve_id, curve_index, ordered))
        if not local_curves or not segments:
            continue
        tags = set(str(item) for item in (sample.get("difficulty_tags") or []))
        tags.update(panel_difficulty_tags(local_curves, width=max(2, right - left)))
        if panel_total > 1:
            tags.add("multi_panel")
        row = {
            "sample_id": f"{sample['sample_id']}::{panel_id}",
            "original_sample_id": str(sample["sample_id"]),
            "panel_id": panel_id,
            "paper_id": str(sample.get("parameter_family") or ""),
            "split": "test",
            "source_crop_rect": list(crop),
        }
        context = {
            "row": row,
            "image": local_image,
            "crop_rect": (0, 0, max(2, right - left), max(2, bottom - top)),
            "source_crop_rect": crop,
            "segments": segments,
            "curves": local_curves,
            "tags": sorted(tags),
        }
        pairs = _panel_pair_rows(
            row,
            context,
            split="test",
            max_gap_norm=max_gap_norm,
        )
        contexts.append((context, pairs, chart_type, chart_source))
    return contexts


def _evaluate_synthetic_tracking(
    root: Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    scope = config.get("scope") or {}
    tracking_config = config.get("curve_tracking") or {}
    benchmark_root = root / str(scope["independent_benchmark"])
    samples = [
        sample
        for sample in load_synthetic_samples(benchmark_root)
        if str(sample.get("split") or "") == str(scope.get("independent_benchmark_split") or "test")
    ]
    model_path = root / str(tracking_config["model_path"])
    model, model_sha256, _ = load_governed_connection_model(model_path)
    max_gap_norm = float(tracking_config.get("max_gap_norm") or 2.0)
    context_rows: list[tuple[dict[str, Any], list[dict[str, Any]], str, str]] = []
    for sample in samples:
        enriched = dict(sample)
        enriched["_scope"] = scope
        context_rows.extend(
            _synthetic_panel_contexts(
                root,
                benchmark_root,
                enriched,
                max_gap_norm=max_gap_norm,
            )
        )
    all_pairs = [row for _, pairs, _, _ in context_rows for row in pairs]
    pair_scores = score_tracking_rows(all_pairs, model)

    candidate_results: list[dict[str, Any]] = []
    panel_evidence: list[dict[str, Any]] = []
    for candidate in list(tracking_config.get("candidates") or []):
        panel_rows: list[dict[str, Any]] = []
        selection_ms: list[float] = []
        eligible_panels = 0
        applied_panels = 0
        for context, pairs, chart_type, chart_source in context_rows:
            started = time.perf_counter()
            components, decision = reconstruct_guarded_components(
                context,
                pairs,
                model=model,
                candidate=candidate,
                chart_type=chart_type,
                config=config,
            )
            selection_ms.append((time.perf_counter() - started) * 1000.0)
            eligible_panels += int(bool(decision["type_decision"]["eligible"]))
            applied_panels += int(bool(decision["applied"]))
            row = summarize_tracking_components(context, components)
            row.update({
                "dataset_role": "independent_synthetic_test",
                "candidate_id": str(candidate["candidate_id"]),
                "scenario": next(
                    (
                        sample.get("scenario")
                        for sample in samples
                        if str(sample.get("sample_id") or "")
                        == str(context["row"].get("original_sample_id") or "")
                    ),
                    "",
                ),
                "chart_type": chart_type,
                "chart_type_source": chart_source,
                "type_decision": decision,
                "candidate_applied": bool(decision["applied"]),
            })
            panel_rows.append(row)
        panel_evidence.extend(panel_rows)
        pair_threshold = float(
            candidate.get("low_threshold") or TRACKING_BASELINE_THRESHOLD
        )
        summary = summarize_tracking(
            panel_rows,
            all_pairs,
            pair_scores.tolist(),
            pair_threshold=pair_threshold,
        )
        candidate_results.append({
            "candidate_id": str(candidate["candidate_id"]),
            "method": str(candidate.get("method") or ""),
            "thresholds": {
                "high": float(candidate.get("high_threshold") or 0.5),
                "low": float(candidate.get("low_threshold") or 0.5),
                "pair_metric_threshold": pair_threshold,
            },
            "metrics": summary["metrics"],
            "hard_subsets": summary["hard_subsets"],
            "latency_ms": {"selection": _latency_summary(selection_ms)},
            "type_guard": {
                "eligible_panels": eligible_panels,
                "total_panels": len(panel_rows),
                "fail_closed_panels": len(panel_rows) - eligible_panels,
            },
            "applied_panels": applied_panels,
        })
    return {
        "benchmark": {
            "benchmark_id": "wp9-independent-reference-v1",
            "split": "test",
            "samples": len(samples),
            "panels": len(context_rows),
            "curves": sum(len(context["curves"]) for context, _, _, _ in context_rows),
            "pair_candidates": len(all_pairs),
            "model_sha256": model_sha256,
            "claim_scope": "deterministic_generator_domain_only",
        },
        "candidates": candidate_results,
    }, panel_evidence, all_pairs


def _candidate_by_id(
    container: Mapping[str, Any],
    candidate_id: str,
) -> dict[str, Any]:
    candidates = list(container.get("candidates") or [])
    baseline = container.get("baseline")
    if isinstance(baseline, Mapping) and str(baseline.get("candidate_id")) == candidate_id:
        return dict(baseline)
    for candidate in candidates:
        if str(candidate.get("candidate_id")) == candidate_id:
            return dict(candidate)
    raise ModelOptimizationError(
        "wp10_4_candidate_not_found",
        f"candidate {candidate_id!r} is missing from evaluation",
    )


def select_curve_count_candidate(validation: Mapping[str, Any]) -> dict[str, Any]:
    passing = [
        candidate
        for candidate in validation.get("candidates") or []
        if (candidate.get("selection_gate") or {}).get("passed") is True
        and (candidate.get("type_guard") or {}).get("eligible_samples", 0) > 0
    ]
    passing.sort(key=lambda item: (
        -float(item["metrics"]["exact_k_rate"]),
        float(item["metrics"]["mean_abs_error"]),
        float(item["metrics"]["ece"]),
        float((item.get("latency_ms") or {}).get("postprocess", {}).get("p95") or 0.0),
        str(item["candidate_id"]),
    ))
    selected = passing[0]["candidate_id"] if passing else None
    return {
        "selected_candidate_id": selected,
        "passing_candidate_ids": [str(item["candidate_id"]) for item in passing],
        "basis": (
            "all curve-count gates must pass; rank by Exact-K, MAE, ECE, then latency"
        ),
    }


def select_tracking_candidate(validation: Mapping[str, Any]) -> dict[str, Any]:
    passing = [
        candidate
        for candidate in validation.get("candidates") or []
        if (candidate.get("selection_gate") or {}).get("passed") is True
        and (candidate.get("type_guard") or {}).get("eligible_panels", 0) > 0
    ]
    passing.sort(key=lambda item: (
        -float(item["metrics"]["curve_lr05"]),
        float(item["metrics"]["false_merge_rate"]),
        float(item["metrics"]["false_split_rate"]),
        -float(item["metrics"]["track_continuity"]),
        float((item.get("latency_ms") or {}).get("selection", {}).get("p95") or 0.0),
        str(item["candidate_id"]),
    ))
    selected = passing[0]["candidate_id"] if passing else None
    return {
        "selected_candidate_id": selected,
        "passing_candidate_ids": [str(item["candidate_id"]) for item in passing],
        "basis": (
            "False Merge must not increase; rank passing candidates by LR@0.5, "
            "False Merge, False Split, continuity, then latency"
        ),
    }


def confirm_curve_count_direction(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    base = baseline["metrics"]
    cand = candidate["metrics"]
    checks = {
        "exact_k_not_reduced": float(cand["exact_k_rate"]) >= float(base["exact_k_rate"]) - 1e-9,
        "mean_abs_error_not_increased": float(cand["mean_abs_error"]) <= float(base["mean_abs_error"]) + 0.02,
        "ece_not_increased": float(cand["ece"]) <= float(base["ece"]) + 0.02,
        "coverage_not_reduced": float(cand["coverage_rate"]) >= float(base["coverage_rate"]) - 1e-9,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "direction_only": True,
        "selection_allowed_on_this_split": False,
    }


def confirm_tracking_direction(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    base = baseline["metrics"]
    cand = candidate["metrics"]
    checks = {
        "curve_lr05_not_reduced": float(cand["curve_lr05"]) >= float(base["curve_lr05"]) - 0.01,
        "curve_lr06_not_reduced": float(cand["curve_lr06"]) >= float(base["curve_lr06"]) - 0.01,
        "curve_lr07_not_reduced": float(cand["curve_lr07"]) >= float(base["curve_lr07"]) - 0.01,
        "matched_iou_not_reduced": float(cand["mean_matched_iou"]) >= float(base["mean_matched_iou"]) - 0.005,
        "false_merge_not_increased": float(cand["false_merge_rate"]) <= float(base["false_merge_rate"]) + 1e-9,
        "false_split_not_increased": float(cand["false_split_rate"]) <= float(base["false_split_rate"]) + 0.01,
        "continuity_not_reduced": float(cand["track_continuity"]) >= float(base["track_continuity"]) - 0.01,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "direction_only": True,
        "selection_allowed_on_this_split": False,
    }


def _sanitized_tracking_model_config(model: Mapping[str, Any]) -> dict[str, Any]:
    metadata = model.get("metadata") if isinstance(model.get("metadata"), Mapping) else {}
    safe_metadata = {
        str(key): value
        for key, value in metadata.items()
        if not str(key).endswith(("_path", "_file", "_manifest"))
        and not (isinstance(value, str) and value.startswith("/"))
    }
    return {
        "schema_version": model.get("schema_version"),
        "feature_names": list(model.get("feature_names") or []),
        "weights": list(model.get("weights") or []),
        "intercept": float(model.get("intercept") or 0.0),
        "metadata": safe_metadata,
    }


def _build_report_markdown(report: Mapping[str, Any]) -> str:
    count_validation = report["governance_validation"]["curve_count"]
    tracking_validation = report["governance_validation"]["curve_tracking"]
    count_baseline = count_validation["baseline"]
    tracking_baseline = tracking_validation["baseline"]
    count_selected = report["conclusion"]["selected_curve_count_candidate_id"]
    tracking_selected = report["conclusion"]["selected_curve_tracking_candidate_id"]
    count_confirm = report["independent_reference_test"]["curve_count_confirmatory_check"]
    tracking_confirm = report["independent_reference_test"]["tracking_confirmatory_check"]
    lines = [
        "# WP10.4 MatCurvs Curve Count 与 Tracking 受控实验",
        "",
        "## 执行结论",
        "",
        f"- 曲线计数候选：`{count_selected}`。",
        f"- 曲线追踪候选：`{tracking_selected}`。",
        f"- 冻结合成 Test 方向复核：计数 `{count_confirm['passed']}`，追踪 `{tracking_confirm['passed']}`。",
        "- 两个候选均只标记为待人工复核暂时候选，不自动晋级或发布。",
        f"- 历史 Stage 4 Holdout 复用：`{str(report['boundary']['historical_stage4_holdout_reused']).lower()}`。",
        f"- 训练或改权重：`false`；模型晋级：`false`；正式发布：`false`。",
        "",
        "## 类型保护",
        "",
        "- 只有显式标记为 `functional_line_chart` 的数据启用几何恢复和颜色簇救援。",
        "- `eis_nyquist`、`galvanostatic_curve`、XPS、XRD、Raman、异常图型及未知图型统一回退冻结基线。",
        "- 治理 Validation 没有逐样本 chart_type 字段，因此按 MatCurvs L1 的线图基准范围声明；该来源在 JSON 中明确记录。",
        "",
        "## 曲线计数 Validation",
        "",
        f"数据集：{count_validation['dataset']['samples']} 个样本、{count_validation['dataset']['curves']} 条曲线。",
        "",
        "| 候选 | Exact-K | MAE | ECE | Within-1 | Coverage | 门禁 |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| {count_baseline['candidate_id']} | {count_baseline['metrics']['exact_k_rate']:.4f} | {count_baseline['metrics']['mean_abs_error']:.4f} | {count_baseline['metrics']['ece']:.4f} | {count_baseline['metrics']['within_1_rate']:.4f} | {count_baseline['metrics']['coverage_rate']:.4f} | baseline |",
    ]
    for candidate in count_validation["candidates"]:
        metrics = candidate["metrics"]
        gate = candidate["selection_gate"]
        gate_text = "PASS" if gate["passed"] else "FAIL: " + ", ".join(gate["failures"])
        lines.append(
            f"| {candidate['candidate_id']} | {metrics['exact_k_rate']:.4f} | {metrics['mean_abs_error']:.4f} | {metrics['ece']:.4f} | {metrics['within_1_rate']:.4f} | {metrics['coverage_rate']:.4f} | {gate_text} |"
        )
    lines.extend([
        "",
        "选区规则要求 Exact-K 提升，同时 MAE、ECE、覆盖率和错误方向不能越过门限。中间信号、最低信号与低置信度收缩候选未同时满足这些条件。",
        "",
        "## 曲线追踪 Validation",
        "",
        f"数据集：{tracking_validation['dataset']['panels']} 个 panel、{tracking_validation['dataset']['curves']} 条曲线、{tracking_validation['dataset']['pair_candidates']} 个候选 pair。",
        "",
        "| 候选 | LR@0.5 | LR@0.6 | LR@0.7 | Matched IoU | False Merge | False Split | Continuity | 门禁 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| {tracking_baseline['candidate_id']} | {tracking_baseline['metrics']['curve_lr05']:.4f} | {tracking_baseline['metrics']['curve_lr06']:.4f} | {tracking_baseline['metrics']['curve_lr07']:.4f} | {tracking_baseline['metrics']['mean_matched_iou']:.4f} | {tracking_baseline['metrics']['false_merge_rate']:.4f} | {tracking_baseline['metrics']['false_split_rate']:.4f} | {tracking_baseline['metrics']['track_continuity']:.4f} | baseline |",
    ])
    for candidate in tracking_validation["candidates"]:
        metrics = candidate["metrics"]
        gate = candidate["selection_gate"]
        gate_text = "PASS" if gate["passed"] else "FAIL: " + ", ".join(gate["failures"])
        lines.append(
            f"| {candidate['candidate_id']} | {metrics['curve_lr05']:.4f} | {metrics['curve_lr06']:.4f} | {metrics['curve_lr07']:.4f} | {metrics['mean_matched_iou']:.4f} | {metrics['false_merge_rate']:.4f} | {metrics['false_split_rate']:.4f} | {metrics['track_continuity']:.4f} | {gate_text} |"
        )
    lines.extend([
        "",
        "追踪候选只对达到正常阈值的边直接接受；低于正常阈值的边还必须通过 gap、纵向偏差、方向不一致、重叠比例和短碎片跨度保护。False Merge 允许的最大增量为 0。",
        "",
        "## 冻结合成 Test 方向复核",
        "",
        "该层只用于确认所选候选没有方向回退，不参与候选选择，也不能当作 Human Gold 准确率。",
        "",
        f"- 曲线计数：{json.dumps(count_confirm['checks'], ensure_ascii=False, sort_keys=True)}",
        f"- 曲线追踪：{json.dumps(tracking_confirm['checks'], ensure_ascii=False, sort_keys=True)}",
        "",
        "## 边界",
        "",
        "- 不训练模型、不修改权重、不下载数据、不启动服务、不执行 Git 写操作。",
        "- 结果只适用于治理 Validation 与 WP9 生成器定义域，不代表真实论文全分布。",
        "- 两处候选均保持 `model_promotion_allowed=false`、`release_ready=false`、`wp10_5_started=false`。",
        "",
    ])
    return "\n".join(lines)


def _write_artifacts(
    audit_dir: Path,
    *,
    report: dict[str, Any],
    acceptance: dict[str, Any],
    curve_count_rows: Sequence[Mapping[str, Any]],
    tracking_panel_rows: Sequence[Mapping[str, Any]],
    tracking_pair_rows: Sequence[Mapping[str, Any]],
    synthetic_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if audit_dir.exists() and any(audit_dir.iterdir()):
        raise FileExistsError(f"audit directory is not empty: {audit_dir}")
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(audit_dir / CURVE_COUNT_ROWS_FILENAME, curve_count_rows)
    write_jsonl(audit_dir / TRACKING_PANEL_ROWS_FILENAME, tracking_panel_rows)
    write_jsonl(audit_dir / TRACKING_PAIR_ROWS_FILENAME, tracking_pair_rows)
    write_jsonl(audit_dir / SYNTHETIC_ROWS_FILENAME, synthetic_rows)
    report = dict(report)
    report["content_digest"] = stable_sha256({
        key: value for key, value in report.items() if key != "content_digest"
    })
    write_json(audit_dir / RESULT_FILENAME, report)
    acceptance = dict(acceptance)
    acceptance["curve_count_tracking_content_digest"] = report["content_digest"]
    acceptance["verification_errors"] = []
    write_json(audit_dir / ACCEPTANCE_FILENAME, acceptance)
    markdown = _build_report_markdown(report)
    (audit_dir / REPORT_FILENAME).write_text(markdown, encoding="utf-8")
    artifact_paths = [
        CURVE_COUNT_ROWS_FILENAME,
        TRACKING_PANEL_ROWS_FILENAME,
        TRACKING_PAIR_ROWS_FILENAME,
        SYNTHETIC_ROWS_FILENAME,
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
    ]
    manifest = {
        "schema_version": "mat-ai/wp10.4-artifact-manifest/v1",
        "stage": "WP10.4",
        "generated_at": utc_now_iso(),
        "artifacts": [
            {
                "path": relative,
                "bytes": (audit_dir / relative).stat().st_size,
                "sha256": sha256_file(audit_dir / relative),
            }
            for relative in artifact_paths
        ],
    }
    write_json(audit_dir / ARTIFACT_MANIFEST_FILENAME, manifest)
    checksum_lines = []
    for relative in sorted([*artifact_paths, ARTIFACT_MANIFEST_FILENAME]):
        checksum_lines.append(
            f"{sha256_file(audit_dir / relative)}  {relative}"
        )
    (audit_dir / SHA256SUMS_FILENAME).write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    return report


def run_wp10_4_curve_count_tracking(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    _config_path, config = load_curve_count_tracking_contract(root)
    sources, source_errors = validate_pinned_sources(root, config)
    if source_errors:
        raise ModelOptimizationError(
            "wp10_4_pinned_source_mismatch",
            ", ".join(source_errors),
        )
    scope = config.get("scope") or {}
    benchmark_root = root / str(scope["independent_benchmark"])
    frozen_validation = validate_frozen_benchmark(
        benchmark_root,
        project_root=root,
        expected_freeze_sha256=str(
            scope.get("independent_benchmark_freeze_sha256") or ""
        ),
    )
    if not frozen_validation.get("ok"):
        raise ModelOptimizationError(
            "wp10_4_independent_benchmark_not_frozen",
            ", ".join(str(item) for item in frozen_validation.get("errors") or []),
        )

    count_validation, count_rows, _ = _governance_curve_count(root, config)
    tracking_validation, tracking_panel_rows, tracking_pair_rows, _ = (
        _governance_tracking(root, config)
    )
    count_selection = select_curve_count_candidate(count_validation)
    tracking_selection = select_tracking_candidate(tracking_validation)
    count_validation["selection"] = count_selection
    tracking_validation["selection"] = tracking_selection

    synthetic_count, synthetic_count_rows = _evaluate_synthetic_curve_count(root, config)
    synthetic_tracking, synthetic_tracking_rows, _ = _evaluate_synthetic_tracking(
        root,
        config,
    )
    selected_count_id = count_selection.get("selected_candidate_id")
    selected_tracking_id = tracking_selection.get("selected_candidate_id")
    if selected_count_id:
        count_confirm = confirm_curve_count_direction(
            synthetic_count["candidates"][0],
            _candidate_by_id(synthetic_count, str(selected_count_id)),
        )
    else:
        count_confirm = {
            "passed": False,
            "checks": {},
            "direction_only": True,
            "selection_allowed_on_this_split": False,
            "reason": "no_curve_count_candidate_passed_validation_gate",
        }
    if selected_tracking_id:
        tracking_confirm = confirm_tracking_direction(
            synthetic_tracking["candidates"][0],
            _candidate_by_id(synthetic_tracking, str(selected_tracking_id)),
        )
    else:
        tracking_confirm = {
            "passed": False,
            "checks": {},
            "direction_only": True,
            "selection_allowed_on_this_split": False,
            "reason": "no_tracking_candidate_passed_validation_gate",
        }

    for row in count_rows:
        row["task"] = "curve_count"
        row["dataset_role"] = "governed_validation"
    for row in tracking_panel_rows:
        row["task"] = "curve_tracking"
        row["dataset_role"] = "governed_validation"
    for row in tracking_pair_rows:
        row["task"] = "curve_tracking"
        row["dataset_role"] = "governed_validation"
        row["sample_id"] = str(row.get("sample_id") or "")
    synthetic_rows = []
    for row in synthetic_count_rows:
        item = dict(row)
        item["task"] = "curve_count"
        synthetic_rows.append(item)
    for row in synthetic_tracking_rows:
        item = dict(row)
        item["task"] = "curve_tracking"
        synthetic_rows.append(item)

    both_selected = bool(selected_count_id and selected_tracking_id)
    candidate_status = (
        "provisional_candidate_pending_human_review"
        if both_selected
        else "no_complete_candidate_selected"
    )
    recommendation = (
        "保留两个暂时候选供人工复核；不得根据本轮结果自动晋级或发布。"
        if both_selected
        else "至少一个任务没有通过验证门禁，保持基线和待复核状态。"
    )
    boundary = {
        "formal_release": False,
        "historical_stage4_holdout_reused": False,
        "historical_round2_holdout_reused": False,
        "training_executed": False,
        "model_weights_modified": False,
        "production_configuration_modified": False,
        "production_service_modified": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "git_write_operations": False,
        "human_gold_accuracy_claimed": False,
        "synthetic_accuracy_scope": "deterministic_generator_domain_only",
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "WP10.4",
        "status": "experiment_complete",
        "generated_at": utc_now_iso(),
        "sources": sources,
        "scope": {
            "governance_split": "validation",
            "independent_benchmark_split": "test",
            "type_guard_policy": dict(config.get("chart_type_policy") or {}),
            "governance_validation_chart_type": dict(
                scope.get("governance_validation_chart_type") or {}
            ),
            "synthetic_scenario_chart_types": dict(
                scope.get("synthetic_scenario_chart_types") or {}
            ),
            "claim_boundaries": dict(config.get("claim_boundaries") or {}),
        },
        "governance_validation": {
            "curve_count": count_validation,
            "curve_tracking": tracking_validation,
        },
        "independent_reference_test": {
            "freeze_validation": {
                "ok": bool(frozen_validation.get("ok")),
                "errors": list(frozen_validation.get("errors") or []),
                "checked_files": int(frozen_validation.get("checked_files") or 0),
                "freeze_sha256": frozen_validation.get("freeze_sha256"),
                "historical_holdout_reused": bool(
                    frozen_validation.get("historical_holdout_reused")
                ),
            },
            "curve_count": synthetic_count,
            "curve_tracking": synthetic_tracking,
            "curve_count_confirmatory_check": count_confirm,
            "tracking_confirmatory_check": tracking_confirm,
            "role": "frozen_independent_direction_check_not_selection",
        },
        "conclusion": {
            "candidate_status": candidate_status,
            "selected_curve_count_candidate_id": selected_count_id,
            "selected_curve_tracking_candidate_id": selected_tracking_id,
            "both_tasks_have_provisional_candidate": both_selected,
            "summary": recommendation,
        },
        "boundary": boundary,
    }
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        "stage": "WP10.4",
        "generated_at": utc_now_iso(),
        "wp10_4_curve_count_tracking_complete": True,
        "experiment_executed": True,
        "inference_executed": True,
        "training_executed": False,
        "model_weights_modified": False,
        "historical_stage4_holdout_reused": False,
        "historical_round2_holdout_reused": False,
        "historical_reports_overwritten": False,
        "service_started_or_stopped": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "git_write_operations": False,
        "candidate_status": candidate_status,
        "selected_curve_count_candidate_id": selected_count_id,
        "selected_curve_tracking_candidate_id": selected_tracking_id,
        "model_promotion_allowed": False,
        "release_ready": False,
        "g7_ready": False,
        "human_gold_evaluation_complete": False,
        "scientific_validation_complete": False,
        "wp10_5_started": False,
        "verification_errors": [],
    }
    written = _write_artifacts(
        destination,
        report=report,
        acceptance=acceptance,
        curve_count_rows=count_rows,
        tracking_panel_rows=tracking_panel_rows,
        tracking_pair_rows=tracking_pair_rows,
        synthetic_rows=synthetic_rows,
    )
    return {
        "audit_dir": str(destination),
        "status": written["status"],
        "candidate_status": candidate_status,
        "selected_curve_count_candidate_id": selected_count_id,
        "selected_curve_tracking_candidate_id": selected_tracking_id,
        "model_promotion_allowed": False,
        "release_ready": False,
        "content_digest": written["content_digest"],
    }


def verify_wp10_4_curve_count_tracking(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    if destination.is_file():
        destination = destination.parent
    errors: list[str] = []
    required = (
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        ARTIFACT_MANIFEST_FILENAME,
        SHA256SUMS_FILENAME,
    )
    for filename in required:
        if not (destination / filename).is_file():
            errors.append(f"required_file_missing:{filename}")
    checksum_path = destination / SHA256SUMS_FILENAME
    checked_artifacts = 0
    if checksum_path.is_file():
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, relative = line.split(None, 1)
            target = destination / relative.strip()
            checked_artifacts += 1
            if not target.is_file():
                errors.append(f"checksum_target_missing:{relative.strip()}")
            elif sha256_file(target) != expected:
                errors.append(f"checksum_mismatch:{relative.strip()}")
    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        for item in manifest.get("artifacts") or []:
            if not isinstance(item, Mapping):
                continue
            relative = str(item.get("path") or "")
            target = destination / relative
            if not target.is_file():
                errors.append(f"manifest_target_missing:{relative}")
            elif sha256_file(target) != item.get("sha256"):
                errors.append(f"manifest_sha256_mismatch:{relative}")
    result_path = destination / RESULT_FILENAME
    report: dict[str, Any] = {}
    if result_path.is_file():
        report = read_json(result_path)
        expected_digest = stable_sha256({
            key: value for key, value in report.items() if key != "content_digest"
        })
        if report.get("content_digest") != expected_digest:
            errors.append("result_content_digest_mismatch")
        for source in report.get("sources") or []:
            relative = str(source.get("path") or "")
            target = root / relative
            if not target.is_file():
                errors.append(f"source_missing:{relative}")
            elif sha256_file(target) != source.get("sha256"):
                errors.append(f"source_sha256_mismatch:{relative}")
    acceptance_path = destination / ACCEPTANCE_FILENAME
    if acceptance_path.is_file():
        acceptance = read_json(acceptance_path)
        if acceptance.get("curve_count_tracking_content_digest") != report.get("content_digest"):
            errors.append("acceptance_content_digest_mismatch")
        for field in (
            "historical_stage4_holdout_reused",
            "historical_round2_holdout_reused",
            "training_executed",
            "model_weights_modified",
            "model_promotion_allowed",
            "release_ready",
            "wp10_5_started",
        ):
            if acceptance.get(field) is not False:
                errors.append(f"acceptance_must_remain_false:{field}")
        if acceptance.get("wp10_4_curve_count_tracking_complete") is not True:
            errors.append("wp10_4_complete_must_be_true")
    return {
        "ok": not errors,
        "errors": errors,
        "checked_artifacts": checked_artifacts,
        "result_sha256": sha256_file(result_path) if result_path.is_file() else None,
    }


def audit_dir_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_4_curve_count_tracking_{stamp}"


def write_wp10_4_curve_count_tracking(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(audit_dir).expanduser().resolve()
        if audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = run_wp10_4_curve_count_tracking(root, destination)
    verification = verify_wp10_4_curve_count_tracking(root, destination)
    result.update({
        "verification": verification,
        "ok": bool(verification.get("ok")),
    })
    return result
