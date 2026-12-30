"""Pure helpers for the controlled MatCurvs round-2 validation batch.

The round-2 experiments may inspect Train and Validation only.  Holdout is
reserved for a later final gate and is intentionally rejected by the batch
loader.  This module contains deterministic analysis helpers; the command-line
runner owns cache isolation and calls the production ``extract_curves`` tool.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from matcurvs_patch.data_governance.contracts import stable_sha256
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from mcp_servers.curve_tracking_utils import (
    curve_horizontal_span_fraction,
    curve_pixel_points,
    filter_short_span_curves,
)


ROUND2_BASELINE_SCHEMA = "mat-ai/matcurvs-round2-baseline/v1"
ROUND2_BATCH_SCHEMA = "mat-ai/matcurvs-round2-batch/v1"
ROUND2_ALLOWED_SPLITS = frozenset({"train", "val"})
COUNT_EVIDENCE_SOURCES = (
    "independent_lite_tracks",
    "legend_ocr",
    "cv_hue",
    "structural_capacity",
)
ROUND2_SPAN_FILTER_THRESHOLD = 0.45
ROUND2_SPAN_FILTER_GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.60)


def utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def require_round2_split(split: str, *, allow_holdout: bool = False) -> str:
    normalized = str(split or "").strip().lower()
    if normalized == "validation":
        normalized = "val"
    if normalized == "holdout" and allow_holdout:
        return normalized
    if normalized not in ROUND2_ALLOWED_SPLITS:
        raise ModelOptimizationError(
            "round2_holdout_or_unknown_split_rejected",
            "round-2 experiments may use only train and val",
        )
    return normalized


def assign_grouped_folds(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_folds: int = 5,
    group_key: str = "paper_id",
) -> dict[str, Any]:
    """Assign whole papers to balanced deterministic folds without leakage."""
    if int(n_folds) < 2:
        raise ValueError("n_folds must be at least 2")
    counts: Counter[str] = Counter()
    for row in rows:
        group_id = str(row.get(group_key) or "").strip()
        if not group_id:
            raise ValueError(f"row is missing {group_key}")
        counts[group_id] += 1
    if len(counts) < int(n_folds):
        raise ValueError("not enough groups for requested folds")

    def order_key(group_id: str) -> tuple[int, str]:
        digest = hashlib.sha256(
            f"matcurvs-round2-fold-v1:{group_id}".encode("utf-8")
        ).hexdigest()
        return (-counts[group_id], digest)

    buckets: list[list[str]] = [[] for _ in range(int(n_folds))]
    bucket_rows = [0 for _ in range(int(n_folds))]
    for group_id in sorted(counts, key=order_key):
        fold_index = min(
            range(int(n_folds)),
            key=lambda index: (bucket_rows[index], len(buckets[index]), index),
        )
        buckets[fold_index].append(group_id)
        bucket_rows[fold_index] += counts[group_id]

    group_to_fold = {
        group_id: fold_index
        for fold_index, groups in enumerate(buckets)
        for group_id in groups
    }
    fold_counts = []
    for fold_index, groups in enumerate(buckets):
        sample_count = sum(counts[group] for group in groups)
        fold_counts.append({
            "fold": fold_index,
            "groups": len(groups),
            "samples": sample_count,
        })
    return {
        "n_folds": int(n_folds),
        "group_key": group_key,
        "group_to_fold": group_to_fold,
        "fold_counts": fold_counts,
        "fold_digest": stable_sha256({
            "n_folds": int(n_folds),
            "group_key": group_key,
            "fold_counts": fold_counts,
            "buckets": buckets,
        }),
    }


def classify_count_error(
    truth: int | None,
    prediction: int | None,
    *,
    execution_error: bool = False,
) -> str:
    if execution_error:
        return "execution_error"
    if truth is None or prediction is None:
        return "missing"
    target = int(truth)
    observed = int(prediction)
    if observed == target:
        return "exact"
    return "over" if observed > target else "under"


def normalized_ground_truth_points(
    annotation: Mapping[str, Any],
) -> list[list[list[float]]]:
    """Read pixel curve points from either normalized or Hold90 annotations."""
    curves = annotation.get("curves")
    if isinstance(curves, Sequence) and not isinstance(curves, (str, bytes)):
        result: list[list[list[float]]] = []
        for curve in curves:
            if not isinstance(curve, Mapping):
                continue
            raw_points = (
                curve.get("pixel_points")
                or curve.get("pixel_coordinates")
                or curve.get("points")
                or []
            )
            points = _parse_points(raw_points)
            if len(points) >= 2:
                result.append(points)
        if result:
            return result
    lines = annotation.get("lines")
    if isinstance(lines, Mapping):
        result = []
        for line in lines.values():
            if not isinstance(line, Mapping):
                continue
            points = _parse_points(line.get("points") or [])
            if len(points) >= 2:
                result.append(points)
        return result
    return []


def _parse_points(raw_points: Any) -> list[list[float]]:
    points: list[list[float]] = []
    for point in raw_points or []:
        if isinstance(point, Mapping):
            pixel = point.get("pixel")
            if not isinstance(pixel, (list, tuple)) or len(pixel) < 2:
                continue
            x, y = pixel[0], pixel[1]
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            x, y = point[0], point[1]
        else:
            continue
        try:
            parsed = [float(x), float(y)]
        except (TypeError, ValueError):
            continue
        if all(np.isfinite(value) for value in parsed):
            points.append(parsed)
    return points


def normalized_axis_annotation(
    annotation: Mapping[str, Any],
) -> dict[str, Any]:
    """Adapt governed normalized annotations to the Hold90 frame helpers."""
    existing = annotation.get("axis_detection")
    if isinstance(existing, Mapping):
        return {"axis_detection": dict(existing)}
    axis = annotation.get("axis")
    if isinstance(axis, Mapping):
        return {"axis_detection": dict(axis)}
    return {}


def count_evidence_map(count_resolution: Mapping[str, Any]) -> dict[str, int]:
    arbiter = count_resolution.get("auto_k_arbiter")
    evidence = arbiter.get("evidence") if isinstance(arbiter, Mapping) else []
    result: dict[str, int] = {}
    for item in evidence or []:
        if not isinstance(item, Mapping):
            continue
        source = str(item.get("source") or "").strip()
        try:
            count = int(item.get("count"))
        except (TypeError, ValueError):
            continue
        if source and count >= 1:
            result[source] = count
    independent = count_resolution.get("independent_count")
    if independent is not None and "independent_lite_tracks" not in result:
        try:
            value = int(independent)
        except (TypeError, ValueError):
            value = 0
        if value >= 1:
            result["independent_lite_tracks"] = value
    return result


def attribute_count_error(
    *,
    truth: int,
    final_count: int,
    count_resolution: Mapping[str, Any],
    execution_error: bool = False,
) -> str:
    """Conservatively label where a final curve-count error first emerged."""
    if execution_error:
        return "execution_error"
    if int(final_count) == int(truth):
        return "no_count_error"
    try:
        selected = int(count_resolution.get("selected_count", count_resolution.get("count")))
    except (TypeError, ValueError):
        return "missing_count_resolution"
    selected_source = str(count_resolution.get("source") or "unknown")
    if selected != int(truth):
        evidence = count_evidence_map(count_resolution)
        exact_sources = sorted(
            source for source, count in evidence.items() if int(count) == int(truth)
        )
        if selected_source == "independent_lite_tracks" and exact_sources:
            if len(exact_sources) >= 2:
                return "independent_primary_ignored_consensus"
            return "independent_primary_with_correct_secondary_evidence"
        if selected_source != "independent_lite_tracks" and exact_sources:
            return "arbiter_or_fallback_ignored_correct_evidence"
        if evidence:
            return "all_count_evidence_wrong"
        return "selector_without_auditable_evidence"
    return "downstream_tracking_changed_selected_count"


def overcount_evidence_sources(
    *,
    truth: int,
    count_resolution: Mapping[str, Any],
) -> list[str]:
    return sorted(
        source
        for source, count in count_evidence_map(count_resolution).items()
        if int(count) > int(truth)
    )


def summarize_round2_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate curve-count, structure, latency and review metrics."""
    total = len(records)
    if not total:
        return {
            "panels": 0,
            "curves_gt": 0,
            "execution_error_rate": 0.0,
            "exact_k_rate": 0.0,
            "mean_abs_error": 0.0,
            "within_1_rate": 0.0,
            "over_prediction_rate": 0.0,
            "under_prediction_rate": 0.0,
            "panel_lr05": 0.0,
            "panel_lr06": 0.0,
            "panel_lr07": 0.0,
            "curve_weighted_lr05": 0.0,
            "curve_weighted_lr06": 0.0,
            "curve_weighted_lr07": 0.0,
            "mean_matched_iou": 0.0,
            "zero_match_panels": 0,
            "partial_match_panels": 0,
            "full_match_panels": 0,
            "latency_p50_seconds": None,
            "latency_p95_seconds": None,
        }

    truth = [int(record.get("n_gt") or 0) for record in records]
    predicted = [
        0 if record.get("execution_error") else int(record.get("n_pred") or 0)
        for record in records
    ]
    errors = [abs(target - value) for target, value in zip(truth, predicted)]
    directions = [
        classify_count_error(
            target,
            value,
            execution_error=bool(record.get("execution_error")),
        )
        for target, value, record in zip(truth, predicted, records)
    ]
    gt_total = sum(truth)
    matched_totals = {
        key: sum(int((record.get("matched_counts") or {}).get(key) or 0) for record in records)
        for key in ("lr05", "lr06", "lr07")
    }
    panel_scores = {
        key: [
            float((record.get("panel_lr") or {}).get(key) or 0.0)
            for record in records
        ]
        for key in ("lr05", "lr06", "lr07")
    }
    zero = partial = full = 0
    for record, target in zip(records, truth):
        recovered = sum(
            float(value) >= 0.5
            for value in record.get("matched_ious") or []
        )
        if recovered == 0:
            zero += 1
        elif recovered < target:
            partial += 1
        else:
            full += 1
    latencies = [
        float(record.get("latency_seconds") or 0.0)
        for record in records
    ]
    source_counts = Counter(
        str(record.get("count_resolution_source") or "unknown")
        for record in records
    )
    root_cause_counts = Counter(
        str(record.get("count_error_root_cause") or "unknown")
        for record in records
    )
    return {
        "panels": total,
        "curves_gt": gt_total,
        "execution_error_rate": sum(bool(r.get("execution_error")) for r in records) / total,
        "exact_k_rate": sum(direction == "exact" for direction in directions) / total,
        "mean_abs_error": float(np.mean(errors)),
        "within_1_rate": sum(error <= 1 for error in errors) / total,
        "over_prediction_rate": sum(direction == "over" for direction in directions) / total,
        "under_prediction_rate": sum(direction == "under" for direction in directions) / total,
        "panel_lr05": float(np.mean(panel_scores["lr05"])),
        "panel_lr06": float(np.mean(panel_scores["lr06"])),
        "panel_lr07": float(np.mean(panel_scores["lr07"])),
        "curve_weighted_lr05": matched_totals["lr05"] / gt_total if gt_total else 0.0,
        "curve_weighted_lr06": matched_totals["lr06"] / gt_total if gt_total else 0.0,
        "curve_weighted_lr07": matched_totals["lr07"] / gt_total if gt_total else 0.0,
        "mean_matched_iou": float(np.mean([
            float(record.get("mean_matched_iou") or 0.0)
            for record in records
        ])),
        "zero_match_panels": zero,
        "partial_match_panels": partial,
        "full_match_panels": full,
        "latency_p50_seconds": float(np.percentile(latencies, 50)),
        "latency_p95_seconds": float(np.percentile(latencies, 95)),
        "count_resolution_sources": dict(sorted(source_counts.items())),
        "count_error_root_causes": dict(sorted(root_cause_counts.items())),
        "review_required_rate": sum(
            bool(record.get("review_required")) for record in records
        ) / total,
        "fallback_rate": sum(
            bool(record.get("fallback_tool")) for record in records
        ) / total,
    }


def build_breakdowns(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    def count_direction(record: Mapping[str, Any]) -> str:
        explicit = str(record.get("count_direction") or "").strip().lower()
        if explicit and explicit != "unknown":
            return explicit
        truth = record.get("n_gt")
        prediction = record.get("n_pred")
        try:
            truth_value = int(truth) if truth is not None else None
            prediction_value = int(prediction) if prediction is not None else None
        except (TypeError, ValueError):
            return "missing"
        return classify_count_error(
            truth_value,
            prediction_value,
            execution_error=bool(record.get("execution_error")),
        )

    def bucketize(key_fn) -> dict[str, dict[str, Any]]:
        buckets: defaultdict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for record in records:
            keys = key_fn(record)
            if not keys:
                keys = ["unclassified"]
            for key in keys:
                buckets[str(key)].append(record)
        return {
            key: summarize_round2_records(items)
            for key, items in sorted(buckets.items())
        }

    def truth_bucket(record: Mapping[str, Any]) -> list[str]:
        target = int(record.get("n_gt") or 0)
        if target <= 1:
            return ["1"]
        if target == 2:
            return ["2"]
        if target <= 4:
            return ["3-4"]
        return ["5+"]

    return {
        "by_count_direction": bucketize(
            lambda record: [count_direction(record)]
        ),
        "by_truth_curve_count": bucketize(truth_bucket),
        "by_difficulty_tag": bucketize(
            lambda record: list(record.get("difficulty_tags") or ["untagged"])
        ),
        "by_count_resolution_source": bucketize(
            lambda record: [str(record.get("count_resolution_source") or "unknown")]
        ),
        "by_count_error_root_cause": bucketize(
            lambda record: [str(record.get("count_error_root_cause") or "unknown")]
        ),
        "by_engine": bucketize(
            lambda record: [str(record.get("engine_source") or "unknown")]
        ),
    }


def build_batch_manifest(
    *,
    dataset_id: str,
    dataset_version: str,
    dataset_digest: str,
    sample_manifest_sha256: str,
    usage_snapshot_digest: str,
    split: str,
    rows: Sequence[Mapping[str, Any]],
    excluded: Sequence[Mapping[str, Any]],
    allow_holdout: bool = False,
) -> dict[str, Any]:
    normalized_split = require_round2_split(
        split,
        allow_holdout=allow_holdout,
    )
    folds = None
    if normalized_split == "train":
        assignment = assign_grouped_folds(rows, n_folds=5, group_key="paper_id")
        folds = {
            "n_folds": assignment["n_folds"],
            "group_key": assignment["group_key"],
            "fold_counts": assignment["fold_counts"],
            "fold_digest": assignment["fold_digest"],
        }
        group_to_fold = assignment["group_to_fold"]
    else:
        group_to_fold = {}
    panel_rows = []
    for row in rows:
        paper_id = str(row.get("paper_id") or "")
        panel_rows.append({
            "sample_id": str(row["sample_id"]),
            "paper_id": paper_id,
            "curve_count": int(row.get("annotation_curve_count") or 0),
            "difficulty_tags": list(row.get("difficulty_tags") or []),
            "image_sha256": str(row.get("image_sha256") or ""),
            "annotation_sha256": str(row.get("normalized_annotation_sha256") or ""),
            "cv_fold": group_to_fold.get(paper_id),
        })
    return {
        "schema_version": ROUND2_BATCH_SCHEMA,
        "dataset": {
            "id": dataset_id,
            "version": dataset_version,
            "digest": dataset_digest,
            "sample_manifest_sha256": sample_manifest_sha256,
            "usage_snapshot_digest": usage_snapshot_digest,
        },
        "split": normalized_split,
        "holdout_used": normalized_split == "holdout",
        "panel_count": len(panel_rows),
        "curve_count": sum(row["curve_count"] for row in panel_rows),
        "paper_count": len({row["paper_id"] for row in panel_rows if row["paper_id"]}),
        "excluded_count": len(excluded),
        "excluded_sample_ids": sorted(
            str(item.get("sample_id") or "")
            for item in excluded
            if item.get("sample_id")
        ),
        "grouped_cv": folds,
        "panels": panel_rows,
        "batch_digest": stable_sha256(panel_rows),
    }
