"""Controlled WP10.3 instance-separation experiments and side-effect gates."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.dataset import load_governed_dataset
from matcurvs_patch.model_optimization.embedding import (
    _annotation_crop_rect,
    _annotation_curve_points,
    _centerline_metrics,
    _curve_masks,
    _infer,
    _load_model,
    _rasterize,
)
from matcurvs_patch.model_optimization.reference_benchmarks import (
    load_synthetic_samples,
    validate_frozen_benchmark,
)
from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path


SCHEMA_VERSION = "mat-ai/wp10.3-instance-separation/v1"
ACCEPTANCE_SCHEMA_VERSION = "mat-ai/wp10.3-instance-acceptance/v1"
CONFIG_RELPATH = "configs/model_optimization/instance_separation_v1.json"
REPORT_FILENAME = "WP10_3_INSTANCE_SEPARATION_REPORT.md"
RESULT_FILENAME = "WP10_3_INSTANCE_SEPARATION.json"
ACCEPTANCE_FILENAME = "WP10_3_ACCEPTANCE.json"
PANEL_ROWS_FILENAME = "wp10_3_panel_rows.jsonl"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"

METRIC_NAMES = (
    "embedding_lr05",
    "embedding_lr06",
    "embedding_lr07",
    "instance_precision",
    "instance_recall",
    "instance_f1",
    "mean_matched_iou",
    "false_merge_rate",
    "false_split_rate",
    "instance_continuity",
    "instance_purity",
    "instance_pixel_coverage",
    "centerline_f1",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _relative_path(project_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as exc:
        raise ModelOptimizationError(
            "instance_separation_path_outside_project",
            f"path must stay inside the project root: {path}",
        ) from exc


def load_instance_separation_contract(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    payload = read_json(root / CONFIG_RELPATH)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "instance_separation_contract_invalid",
            "instance-separation contract must be a JSON object",
        )
    if payload.get("stage") != "WP10.3":
        raise ModelOptimizationError(
            "instance_separation_stage_invalid",
            "instance-separation contract must target WP10.3",
        )
    experiment = payload.get("experiment")
    if not isinstance(experiment, Mapping):
        raise ModelOptimizationError(
            "instance_separation_experiment_missing",
            "instance-separation contract has no experiment block",
        )
    if experiment.get("governance_split") != "val":
        raise ModelOptimizationError(
            "historical_holdout_not_allowed",
            "WP10.3 may only use governed validation data for selection",
        )
    if experiment.get("allow_historical_stage4_holdout") is not False:
        raise ModelOptimizationError(
            "historical_holdout_not_allowed",
            "historical Stage 4 Holdout must remain disabled",
        )
    return dict(payload)


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _l2_normalize_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norms, 1e-8)


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    union = int(np.logical_or(first, second).sum())
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _masked_smooth_embeddings(
    embeddings: np.ndarray,
    foreground: np.ndarray,
    sigma: float,
) -> np.ndarray:
    if sigma <= 0:
        return embeddings.astype(np.float32, copy=True)
    mask = foreground.astype(np.float32)
    weights = cv2.GaussianBlur(mask, (0, 0), float(sigma), borderType=cv2.BORDER_REPLICATE)
    weights = np.maximum(weights, 1e-4)
    output = np.empty_like(embeddings, dtype=np.float32)
    for channel in range(embeddings.shape[0]):
        weighted = embeddings[channel].astype(np.float32) * mask
        output[channel] = cv2.GaussianBlur(
            weighted,
            (0, 0),
            float(sigma),
            borderType=cv2.BORDER_REPLICATE,
        ) / weights
    return _l2_normalize_rows(output.transpose(1, 2, 0)).transpose(2, 0, 1)


def _scaled_standardized_block(values: np.ndarray, weight: float) -> np.ndarray:
    if weight <= 0 or values.size == 0:
        return np.zeros((len(values), 0), dtype=np.float32)
    if float(np.var(values)) <= 1e-12:
        standardized = np.zeros_like(values, dtype=np.float32)
    else:
        standardized = StandardScaler().fit_transform(values.astype(np.float32))
    return _l2_normalize_rows(standardized) * float(weight)


def _feature_matrix(
    embeddings: np.ndarray,
    foreground: np.ndarray,
    crop: np.ndarray,
    *,
    smooth_sigma: float,
    color_weight: float,
    spatial_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    ys, xs = np.where(foreground)
    if len(xs) == 0:
        empty = np.zeros((0, embeddings.shape[0]), dtype=np.float32)
        return empty, ys, xs, None
    effective = _masked_smooth_embeddings(embeddings, foreground, smooth_sigma)
    base = _l2_normalize_rows(effective[:, ys, xs].T)
    blocks = [base]
    color_values: np.ndarray | None = None
    if color_weight > 0:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        color_values = lab[ys, xs].astype(np.float32)
        blocks.append(_scaled_standardized_block(color_values, color_weight))
    if spatial_weight > 0:
        height, width = foreground.shape[:2]
        spatial = np.column_stack([
            xs.astype(np.float32) / max(1, width - 1),
            ys.astype(np.float32) / max(1, height - 1),
        ])
        spatial = (spatial - spatial.mean(axis=0, keepdims=True)) / np.maximum(
            spatial.std(axis=0, keepdims=True),
            1e-6,
        )
        blocks.append(_l2_normalize_rows(spatial) * float(spatial_weight))
    return np.concatenate(blocks, axis=1).astype(np.float32), ys, xs, color_values


def _cluster_features(features: np.ndarray, k: int) -> np.ndarray | None:
    if k <= 0:
        return np.zeros(0, dtype=np.int16)
    if len(features) < max(50, k * 10):
        return None
    unique_count = len(np.unique(features, axis=0))
    if unique_count < k:
        return None
    try:
        return KMeans(
            n_clusters=int(k),
            n_init=5,
            random_state=42,
        ).fit_predict(features).astype(np.int16)
    except ValueError:
        return None


def _graph_refine_labels(
    features: np.ndarray,
    labels: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    shape: tuple[int, int],
    *,
    k: int,
    iterations: int,
    pairwise_weight: float,
    change_margin: float,
    edge_color_weight: float,
    edge_color_sigma: float,
    color_values: np.ndarray | None,
) -> np.ndarray:
    if k <= 1 or iterations <= 0 or pairwise_weight <= 0 or len(labels) == 0:
        return labels
    refined = labels.astype(np.int16, copy=True)
    index_grid = np.full(shape, -1, dtype=np.int32)
    index_grid[ys, xs] = np.arange(len(labels), dtype=np.int32)
    offsets = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    height, width = shape
    for _ in range(max(0, int(iterations))):
        centers = np.zeros((k, features.shape[1]), dtype=np.float32)
        for cluster in range(k):
            selected = refined == cluster
            if selected.any():
                centers[cluster] = features[selected].mean(axis=0)
        centers = _l2_normalize_rows(centers)
        similarity = features @ centers.T
        unary = 1.0 - similarity
        support = np.zeros((len(refined), k), dtype=np.float32)
        for dy, dx in offsets:
            neighbor_y = ys + dy
            neighbor_x = xs + dx
            valid = (
                (neighbor_y >= 0)
                & (neighbor_y < height)
                & (neighbor_x >= 0)
                & (neighbor_x < width)
            )
            if not valid.any():
                continue
            neighbor_indices = np.full(len(refined), -1, dtype=np.int32)
            neighbor_indices[valid] = index_grid[
                neighbor_y[valid],
                neighbor_x[valid],
            ]
            has_neighbor = neighbor_indices >= 0
            if not has_neighbor.any():
                continue
            source_indices = np.where(has_neighbor)[0]
            target_indices = neighbor_indices[has_neighbor]
            embedding_affinity = np.clip(
                np.sum(
                    features[source_indices] * features[target_indices],
                    axis=1,
                ),
                0.0,
                1.0,
            )
            affinities = embedding_affinity
            if (
                edge_color_weight > 0
                and color_values is not None
                and color_values.shape[1] >= 3
            ):
                color_delta = (
                    color_values[source_indices] - color_values[target_indices]
                )
                color_distance = np.mean(color_delta * color_delta, axis=1)
                color_affinity = np.exp(
                    -color_distance
                    / max(1e-6, 2.0 * float(edge_color_sigma) ** 2)
                )
                weight = float(edge_color_weight)
                affinities = (
                    (1.0 - weight) * embedding_affinity
                    + weight * color_affinity
                )
            distance = math.sqrt(float(dy * dy + dx * dx))
            weighted = (affinities / distance).astype(np.float32)
            neighbor_labels = refined[target_indices]
            for cluster in range(k):
                selected = neighbor_labels == cluster
                if selected.any():
                    np.add.at(
                        support,
                        (source_indices[selected], cluster),
                        weighted[selected],
                    )
        scores = unary - float(pairwise_weight) * support
        updated = np.argmin(scores, axis=1).astype(np.int16)
        current_score = scores[np.arange(len(refined)), refined]
        next_score = scores[np.arange(len(refined)), updated]
        accept = next_score < current_score - float(change_margin)
        refined[accept] = updated[accept]
    return refined


def _rasterize_clusters(
    labels: np.ndarray | None,
    ys: np.ndarray,
    xs: np.ndarray,
    k: int,
    shape: tuple[int, int],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    raw_masks: list[np.ndarray] = []
    prediction_masks: list[np.ndarray] = []
    ensure_matcurvs_import_path()
    from matdeplot.polyline import mask_to_polyline

    height, width = shape
    for cluster in range(k):
        raw = np.zeros((height, width), dtype=bool)
        if labels is not None:
            selected = labels == cluster
            raw[ys[selected], xs[selected]] = True
        raw_masks.append(raw)
        if int(raw.sum()) < 2:
            prediction_masks.append(np.zeros((height, width), dtype=bool))
            continue
        points = [
            (float(x), float(y))
            for x, y in mask_to_polyline(raw.astype(np.uint8))
        ]
        prediction_masks.append(_rasterize(points, (height, width), 5))
    return raw_masks, prediction_masks


def separate_instances(
    prediction: Mapping[str, np.ndarray],
    crop: np.ndarray,
    *,
    k: int,
    foreground_threshold: float,
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Separate foreground pixels into K instances with one candidate method."""
    parameters = dict(candidate.get("parameters") or {})
    method = str(candidate.get("method") or "embedding_kmeans")
    foreground = prediction["foreground_probability"] >= float(foreground_threshold)
    features, ys, xs, color_values = _feature_matrix(
        prediction["embeddings"],
        foreground,
        crop,
        smooth_sigma=float(parameters.get("smooth_sigma") or 0.0),
        color_weight=float(parameters.get("color_weight") or 0.0),
        spatial_weight=float(parameters.get("spatial_weight") or 0.0),
    )
    labels = _cluster_features(features, int(k)) if k > 0 else np.zeros(0, dtype=np.int16)
    if labels is not None and method == "graph_refine":
        labels = _graph_refine_labels(
            features,
            labels,
            ys,
            xs,
            crop.shape[:2],
            k=int(k),
            iterations=int(parameters.get("iterations") or 1),
            pairwise_weight=float(parameters.get("pairwise_weight") or 0.0),
            change_margin=float(parameters.get("change_margin") or 0.0),
            edge_color_weight=float(parameters.get("edge_color_weight") or 0.0),
            edge_color_sigma=float(parameters.get("edge_color_sigma") or 12.0),
            color_values=color_values,
        )
    raw_masks, prediction_masks = _rasterize_clusters(
        labels,
        ys,
        xs,
        int(k),
        crop.shape[:2],
    )
    return {
        "raw_masks": raw_masks,
        "prediction_masks": prediction_masks,
        "labels": labels,
        "ys": ys,
        "xs": xs,
    }


def _instance_detection_metrics(
    truth_masks: Sequence[np.ndarray],
    prediction_masks: Sequence[np.ndarray],
    *,
    iou_threshold: float,
) -> dict[str, Any]:
    truth_count = len(truth_masks)
    prediction_count = len(prediction_masks)
    matched_ious: list[float] = []
    if truth_count and prediction_count:
        iou_matrix = np.asarray(
            [
                [_mask_iou(truth, predicted) for predicted in prediction_masks]
                for truth in truth_masks
            ],
            dtype=np.float64,
        )
        row_indices, column_indices = linear_sum_assignment(-iou_matrix)
        matched_ious = [
            float(iou_matrix[row, column])
            for row, column in zip(row_indices, column_indices)
        ]
    true_positive = sum(value >= float(iou_threshold) for value in matched_ious)
    false_positive = max(0, prediction_count - true_positive)
    false_negative = max(0, truth_count - true_positive)
    precision = _safe_divide(true_positive, prediction_count)
    recall = _safe_divide(true_positive, truth_count)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    denominator = max(1, truth_count)
    return {
        "matched_ious": matched_ious,
        "true_positive": int(true_positive),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "embedding_lr05": float(sum(value >= 0.5 for value in matched_ious) / denominator),
        "embedding_lr06": float(sum(value >= 0.6 for value in matched_ious) / denominator),
        "embedding_lr07": float(sum(value >= 0.7 for value in matched_ious) / denominator),
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "instance_precision": float(precision),
        "instance_recall": float(recall),
        "instance_f1": float(f1),
    }


def _exclusive_truth_masks(
    truth_masks: Sequence[np.ndarray],
) -> list[np.ndarray]:
    if not truth_masks:
        return []
    overlap = np.zeros(truth_masks[0].shape, dtype=np.uint8)
    for mask in truth_masks:
        overlap += mask.astype(np.uint8)
    exclusive = [mask & (overlap == 1) for mask in truth_masks]
    return [item if item.any() else mask for item, mask in zip(exclusive, truth_masks)]


def _false_merge_and_split(
    truth_masks: Sequence[np.ndarray],
    raw_prediction_masks: Sequence[np.ndarray],
    *,
    false_merge_min_fraction: float,
    false_merge_min_pixels: int,
    false_split_min_fraction: float,
    false_split_min_pixels: int,
) -> dict[str, Any]:
    exclusive_truth = _exclusive_truth_masks(truth_masks)
    nonempty_predictions = [mask for mask in raw_prediction_masks if mask.any()]
    merged = 0
    for predicted in nonempty_predictions:
        predicted_area = max(1, int(predicted.sum()))
        supporting_curves = 0
        for truthful in exclusive_truth:
            overlap = int(np.logical_and(predicted, truthful).sum())
            if (
                overlap >= int(false_merge_min_pixels)
                and overlap / predicted_area >= float(false_merge_min_fraction)
            ):
                supporting_curves += 1
        if supporting_curves >= 2:
            merged += 1
    splits = 0
    for truthful in exclusive_truth:
        truthful_area = max(1, int(truthful.sum()))
        supporting_predictions = 0
        for predicted in raw_prediction_masks:
            overlap = int(np.logical_and(predicted, truthful).sum())
            if (
                overlap >= int(false_split_min_pixels)
                and overlap / truthful_area >= float(false_split_min_fraction)
            ):
                supporting_predictions += 1
        if supporting_predictions >= 2:
            splits += 1
    return {
        "false_merge_events": int(merged),
        "false_split_events": int(splits),
        "false_merge_rate": _safe_divide(merged, len(nonempty_predictions)),
        "false_split_rate": _safe_divide(splits, len(truth_masks)),
    }


def _mask_continuity(mask: np.ndarray) -> float:
    total = int(mask.sum())
    if total <= 0:
        return 0.0
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    if component_count <= 1:
        return 0.0
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if component_count > 1 else 0
    return float(largest / total)


def _instance_purity_and_coverage(
    truth_masks: Sequence[np.ndarray],
    raw_prediction_masks: Sequence[np.ndarray],
    labels: np.ndarray | None,
    ys: np.ndarray,
    xs: np.ndarray,
) -> tuple[float, float]:
    if not truth_masks:
        return 0.0, 0.0
    overlap = np.zeros(truth_masks[0].shape, dtype=np.uint8)
    primary = np.full(truth_masks[0].shape, -1, dtype=np.int16)
    for index, mask in enumerate(truth_masks):
        overlap += mask.astype(np.uint8)
        primary[mask & (primary < 0)] = index
    primary[overlap > 1] = -1
    purity = 0.0
    if labels is not None and len(labels):
        truth_at_pixels = primary[ys, xs]
        valid = truth_at_pixels >= 0
        correct = 0
        for cluster in np.unique(labels[valid]):
            selected = labels[valid] == cluster
            if selected.any():
                counts = np.bincount(truth_at_pixels[valid][selected])
                correct += int(counts.max())
        purity = _safe_divide(correct, int(valid.sum()))
    coverage_values = []
    for truthful in truth_masks:
        area = max(1, int(truthful.sum()))
        best = max(
            (
                float(np.logical_and(truthful, predicted).sum() / area)
                for predicted in raw_prediction_masks
            ),
            default=0.0,
        )
        coverage_values.append(best)
    return float(purity), float(np.mean(coverage_values)) if coverage_values else 0.0


def evaluate_separation_panel(
    *,
    prediction: Mapping[str, np.ndarray],
    crop: np.ndarray,
    truth_masks: Sequence[np.ndarray],
    truth_centerlines: Sequence[np.ndarray],
    sample_id: str,
    panel_id: str,
    paper_id: str,
    difficulty_tags: Sequence[str],
    candidate: Mapping[str, Any],
    foreground_threshold: float,
    metric_contract: Mapping[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    separated = separate_instances(
        prediction,
        crop,
        k=len(truth_masks),
        foreground_threshold=foreground_threshold,
        candidate=candidate,
    )
    separation_ms = (time.perf_counter() - started) * 1000.0
    detection = _instance_detection_metrics(
        truth_masks,
        separated["prediction_masks"],
        iou_threshold=float(metric_contract.get("instance_iou_threshold") or 0.5),
    )
    merge_split = _false_merge_and_split(
        truth_masks,
        separated["raw_masks"],
        false_merge_min_fraction=float(
            metric_contract.get("false_merge_min_fraction") or 0.1
        ),
        false_merge_min_pixels=int(
            metric_contract.get("false_merge_min_pixels") or 10
        ),
        false_split_min_fraction=float(
            metric_contract.get("false_split_min_fraction") or 0.2
        ),
        false_split_min_pixels=int(
            metric_contract.get("false_split_min_pixels") or 10
        ),
    )
    continuity_values = [_mask_continuity(mask) for mask in separated["raw_masks"]]
    purity, coverage = _instance_purity_and_coverage(
        truth_masks,
        separated["raw_masks"],
        separated["labels"],
        separated["ys"],
        separated["xs"],
    )
    centerline_target = (
        np.logical_or.reduce(truth_centerlines)
        if truth_centerlines
        else np.zeros(crop.shape[:2], dtype=bool)
    )
    centerline = _centerline_metrics(
        prediction["centerline_probability"],
        centerline_target,
    )
    metrics = {
        **{name: detection[name] for name in (
            "embedding_lr05",
            "embedding_lr06",
            "embedding_lr07",
            "mean_matched_iou",
            "instance_precision",
            "instance_recall",
            "instance_f1",
        )},
        "false_merge_rate": merge_split["false_merge_rate"],
        "false_split_rate": merge_split["false_split_rate"],
        "instance_continuity": float(np.mean(continuity_values)) if continuity_values else 0.0,
        "instance_purity": purity,
        "instance_pixel_coverage": coverage,
        "centerline_f1": float(centerline["centerline_f1"]),
    }
    return {
        "sample_id": sample_id,
        "panel_id": panel_id,
        "paper_id": paper_id,
        "difficulty_tags": list(difficulty_tags),
        "candidate_id": str(candidate["candidate_id"]),
        "curve_count": len(truth_masks),
        "predicted_curve_count": len(separated["prediction_masks"]),
        "true_positive": detection["true_positive"],
        "false_positive": detection["false_positive"],
        "false_negative": detection["false_negative"],
        "false_merge_events": merge_split["false_merge_events"],
        "false_split_events": merge_split["false_split_events"],
        "metrics": metrics,
        "separation_ms": float(separation_ms),
    }


def _mean_metric(rows: Sequence[Mapping[str, Any]], name: str) -> float:
    values = [
        float(row["metrics"][name])
        for row in rows
        if isinstance(row.get("metrics"), Mapping)
        and isinstance(row["metrics"].get(name), (int, float))
        and math.isfinite(float(row["metrics"][name]))
    ]
    return float(np.mean(values)) if values else 0.0


def _latency_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    latency_key: str,
) -> dict[str, float | int]:
    values = [float(row[latency_key]) for row in rows if latency_key in row]
    return {
        "samples": len(values),
        "p50_ms": float(np.percentile(values, 50)) if values else 0.0,
        "p95_ms": float(np.percentile(values, 95)) if values else 0.0,
        "mean_ms": float(np.mean(values)) if values else 0.0,
    }


def summarize_separation_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    summary = {name: _mean_metric(rows, name) for name in METRIC_NAMES}
    true_positive = sum(int(row.get("true_positive") or 0) for row in rows)
    false_positive = sum(int(row.get("false_positive") or 0) for row in rows)
    false_negative = sum(int(row.get("false_negative") or 0) for row in rows)
    denominator = 2 * true_positive + false_positive + false_negative
    summary["instance_f1_micro"] = _safe_divide(2 * true_positive, denominator)
    summary["panel_count"] = len(rows)
    summary["curve_count"] = sum(int(row.get("curve_count") or 0) for row in rows)
    summary["true_positive"] = true_positive
    summary["false_positive"] = false_positive
    summary["false_negative"] = false_negative
    summary["latency_ms"] = {
        "inference": _latency_summary(rows, latency_key="inference_ms"),
        "separation": _latency_summary(rows, latency_key="separation_ms"),
        "total": _latency_summary(rows, latency_key="total_ms"),
    }
    return summary


def _hard_subset_summary(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    buckets: defaultdict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        for tag in row.get("difficulty_tags") or []:
            buckets[str(tag)].append(row)
    result: dict[str, dict[str, Any]] = {}
    for tag, selected in sorted(buckets.items()):
        result[tag] = {
            "samples": len(selected),
            "curves": sum(int(row.get("curve_count") or 0) for row in selected),
            **{
                name: _mean_metric(selected, name)
                for name in (
                    "embedding_lr05",
                    "instance_f1",
                    "mean_matched_iou",
                    "false_merge_rate",
                    "false_split_rate",
                    "instance_continuity",
                )
            },
        }
    return result


@dataclass(frozen=True)
class PanelCase:
    sample_id: str
    panel_id: str
    paper_id: str
    difficulty_tags: tuple[str, ...]
    crop: np.ndarray
    truth_masks: tuple[np.ndarray, ...]
    truth_centerlines: tuple[np.ndarray, ...]


def load_governed_validation_panels(project_root: Path, experiment: Mapping[str, Any]) -> tuple[list[PanelCase], dict[str, Any]]:
    split = str(experiment.get("governance_split") or "val")
    if split == "holdout":
        raise ModelOptimizationError(
            "historical_holdout_not_allowed",
            "historical Stage 4 Holdout cannot be used for WP10.3",
        )
    dataset_dir = project_root / str(experiment["governance_dataset"])
    view = load_governed_dataset(
        dataset_dir,
        "embedding_centerline",
        splits=(split,),
        verify_dataset=True,
    )
    normalized_split = next(iter(view.rows_by_split))
    panels: list[PanelCase] = []
    for row in view.records(normalized_split):
        image_path = view.image_path(row)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ModelOptimizationError(
                "instance_image_unreadable",
                f"cannot read image: {row.get('sample_id')}",
            )
        annotation = read_json(view.normalized_annotation_path(row))
        if not isinstance(annotation, Mapping):
            raise ModelOptimizationError(
                "instance_annotation_invalid",
                f"annotation is not an object: {row.get('sample_id')}",
            )
        crop_rect = _annotation_crop_rect(
            annotation,
            width=image.shape[1],
            height=image.shape[0],
        )
        left, top, right, bottom = crop_rect
        crop = image[top:bottom, left:right]
        truth_masks = tuple(
            _curve_masks(annotation, crop_rect=crop_rect, thickness=5)
        )
        centerlines = tuple(
            _curve_masks(annotation, crop_rect=crop_rect, thickness=1)
        )
        panels.append(
            PanelCase(
                sample_id=str(row["sample_id"]),
                panel_id="panel_1",
                paper_id=str(row.get("paper_id") or ""),
                difficulty_tags=tuple(str(tag) for tag in row.get("difficulty_tags") or []),
                crop=crop,
                truth_masks=truth_masks,
                truth_centerlines=centerlines,
            )
        )
    return panels, view.snapshot()


def load_reference_test_panels(project_root: Path, experiment: Mapping[str, Any]) -> tuple[list[PanelCase], dict[str, Any]]:
    benchmark_root = project_root / str(experiment["independent_benchmark"])
    validation = validate_frozen_benchmark(benchmark_root, project_root=project_root)
    if not validation.get("ok"):
        raise ModelOptimizationError(
            "reference_benchmark_integrity_failed",
            "independent synthetic benchmark failed frozen-integrity validation",
        )
    split = str(experiment.get("independent_benchmark_split") or "test")
    samples = [
        sample
        for sample in load_synthetic_samples(benchmark_root)
        if str(sample.get("split") or "") == split
    ]
    panels: list[PanelCase] = []
    for sample in samples:
        image_path = benchmark_root / str(sample["image_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ModelOptimizationError(
                "reference_image_unreadable",
                f"cannot read reference image: {sample.get('sample_id')}",
            )
        points_by_panel: defaultdict[str, list[list[tuple[float, float]]]] = defaultdict(list)
        for curve in sample.get("xy_pixel_coordinates") or []:
            panel_id = str(curve.get("panel_id") or "panel_1")
            points = [
                (float(point[0]), float(point[1]))
                for point in curve.get("pixel_points") or []
                if isinstance(point, Sequence)
                and not isinstance(point, (str, bytes))
                and len(point) >= 2
            ]
            if len(points) >= 2:
                points_by_panel[panel_id].append(points)
        for axis in sample.get("axis_calibration_ground_truth") or []:
            panel_id = str(axis.get("panel_id") or "panel_1")
            curve_points = points_by_panel.get(panel_id) or []
            if not curve_points:
                continue
            box = axis.get("box")
            if not isinstance(box, Sequence) or len(box) < 4:
                continue
            left = max(0, min(image.shape[1] - 2, int(math.floor(float(box[0])))))
            top = max(0, min(image.shape[0] - 2, int(math.floor(float(box[1])))))
            right = max(left + 2, min(image.shape[1], int(math.ceil(float(box[2])))))
            bottom = max(top + 2, min(image.shape[0], int(math.ceil(float(box[3])))))
            crop = image[top:bottom, left:right]
            local_points = [
                [(x - left, y - top) for x, y in curve]
                for curve in curve_points
            ]
            truth_masks = tuple(
                _rasterize(curve, crop.shape[:2], 5)
                for curve in local_points
            )
            centerlines = tuple(
                _rasterize(curve, crop.shape[:2], 1)
                for curve in local_points
            )
            panels.append(
                PanelCase(
                    sample_id=str(sample["sample_id"]),
                    panel_id=panel_id,
                    paper_id=str(sample["sample_id"]),
                    difficulty_tags=tuple(
                        str(tag) for tag in sample.get("difficulty_tags") or []
                    ),
                    crop=crop,
                    truth_masks=truth_masks,
                    truth_centerlines=centerlines,
                )
            )
    return panels, {
        "benchmark_id": "wp9-independent-reference-v1",
        "split": split,
        "samples": len({panel.sample_id for panel in panels}),
        "panels": len(panels),
        "curves": sum(len(panel.truth_masks) for panel in panels),
        "validation": validation,
        "claim_ceiling": "accuracy_within_generated_domain",
    }


def _sync_device(device_obj: Any) -> None:
    if getattr(device_obj, "type", "") == "cuda":
        import torch

        torch.cuda.synchronize(device_obj)


def evaluate_candidates_on_panels(
    model: Any,
    device_obj: Any,
    panels: Sequence[PanelCase],
    candidates: Sequence[Mapping[str, Any]],
    *,
    image_size: int,
    foreground_threshold: float,
    foreground_mode: str,
    metric_contract: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows_by_candidate: dict[str, list[dict[str, Any]]] = {
        str(candidate["candidate_id"]): [] for candidate in candidates
    }
    inference_latencies: list[float] = []
    for panel in panels:
        _sync_device(device_obj)
        started = time.perf_counter()
        prediction = _infer(
            model,
            panel.crop,
            image_size=int(image_size),
            device=device_obj,
            foreground_mode=foreground_mode,
        )
        _sync_device(device_obj)
        inference_ms = (time.perf_counter() - started) * 1000.0
        inference_latencies.append(inference_ms)
        for candidate in candidates:
            candidate_id = str(candidate["candidate_id"])
            row = evaluate_separation_panel(
                prediction=prediction,
                crop=panel.crop,
                truth_masks=panel.truth_masks,
                truth_centerlines=panel.truth_centerlines,
                sample_id=panel.sample_id,
                panel_id=panel.panel_id,
                paper_id=panel.paper_id,
                difficulty_tags=panel.difficulty_tags,
                candidate=candidate,
                foreground_threshold=foreground_threshold,
                metric_contract=metric_contract,
            )
            row["inference_ms"] = float(inference_ms)
            row["total_ms"] = float(inference_ms + row["separation_ms"])
            rows_by_candidate[candidate_id].append(row)
    inference = {
        "samples": len(inference_latencies),
        "p50_ms": float(np.percentile(inference_latencies, 50))
        if inference_latencies
        else 0.0,
        "p95_ms": float(np.percentile(inference_latencies, 95))
        if inference_latencies
        else 0.0,
        "mean_ms": float(np.mean(inference_latencies))
        if inference_latencies
        else 0.0,
    }
    return rows_by_candidate, inference


def _metric_delta(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    name: str,
) -> float:
    return float(candidate[name]) - float(baseline[name])


def evaluate_selection_gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    baseline_hard_subsets: Mapping[str, Mapping[str, Any]],
    candidate_hard_subsets: Mapping[str, Mapping[str, Any]],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    deltas = {
        "instance_f1": _metric_delta(candidate, baseline, "instance_f1"),
        "embedding_lr05": _metric_delta(candidate, baseline, "embedding_lr05"),
        "mean_matched_iou": _metric_delta(candidate, baseline, "mean_matched_iou"),
        "false_merge_rate": _metric_delta(candidate, baseline, "false_merge_rate"),
        "false_split_rate": _metric_delta(candidate, baseline, "false_split_rate"),
        "instance_continuity": _metric_delta(candidate, baseline, "instance_continuity"),
    }
    if deltas["instance_f1"] < float(gate.get("minimum_instance_f1_gain") or 0.0):
        failures.append("instance_f1_gain_below_threshold")
    if deltas["embedding_lr05"] < -float(gate.get("maximum_embedding_lr05_drop") or 0.0):
        failures.append("embedding_lr05_regressed")
    if deltas["mean_matched_iou"] < -float(gate.get("maximum_matched_iou_drop") or 0.0):
        failures.append("mean_matched_iou_regressed")
    if deltas["false_merge_rate"] > float(gate.get("maximum_false_merge_increase") or 0.0):
        failures.append("false_merge_rate_increased")
    if deltas["false_split_rate"] > float(gate.get("maximum_false_split_increase") or 0.0):
        failures.append("false_split_rate_increased")
    if deltas["instance_continuity"] < -float(gate.get("maximum_continuity_drop") or 0.0):
        failures.append("instance_continuity_regressed")
    hard_subset_deltas: dict[str, dict[str, float]] = {}
    for subset in gate.get("hard_subsets") or []:
        subset_name = str(subset)
        base_subset = baseline_hard_subsets.get(subset_name)
        cand_subset = candidate_hard_subsets.get(subset_name)
        if base_subset is None or cand_subset is None:
            failures.append(f"required_hard_subset_missing:{subset_name}")
            continue
        subset_delta = {
            "embedding_lr05": float(cand_subset["embedding_lr05"])
            - float(base_subset["embedding_lr05"]),
            "instance_f1": float(cand_subset["instance_f1"])
            - float(base_subset["instance_f1"]),
            "false_merge_rate": float(cand_subset["false_merge_rate"])
            - float(base_subset["false_merge_rate"]),
            "false_split_rate": float(cand_subset["false_split_rate"])
            - float(base_subset["false_split_rate"]),
        }
        hard_subset_deltas[subset_name] = subset_delta
        if subset_delta["embedding_lr05"] < -float(
            gate.get("maximum_hard_subset_embedding_lr05_drop") or 0.0
        ):
            failures.append(f"hard_subset_embedding_lr05_regressed:{subset_name}")
        if subset_delta["instance_f1"] < -float(
            gate.get("maximum_hard_subset_instance_f1_drop") or 0.0
        ):
            failures.append(f"hard_subset_instance_f1_regressed:{subset_name}")
        if subset_delta["false_merge_rate"] > float(
            gate.get("maximum_hard_subset_false_merge_increase") or 0.0
        ):
            failures.append(f"hard_subset_false_merge_increased:{subset_name}")
        if subset_delta["false_split_rate"] > float(
            gate.get("maximum_hard_subset_false_split_increase") or 0.0
        ):
            failures.append(f"hard_subset_false_split_increased:{subset_name}")
    baseline_total_p95 = float(baseline["latency_ms"]["total"]["p95_ms"])
    candidate_total_p95 = float(candidate["latency_ms"]["total"]["p95_ms"])
    overhead_ms = candidate_total_p95 - baseline_total_p95
    ratio = candidate_total_p95 / max(1e-9, baseline_total_p95)
    if overhead_ms > float(gate.get("maximum_latency_p95_overhead_ms") or 0.0):
        failures.append("latency_p95_overhead_exceeded")
    if ratio > float(gate.get("maximum_latency_p95_ratio") or 1.0):
        failures.append("latency_p95_ratio_exceeded")
    return {
        "passed": not failures,
        "failures": failures,
        "metric_deltas": deltas,
        "hard_subset_deltas": hard_subset_deltas,
        "latency": {
            "baseline_total_p95_ms": baseline_total_p95,
            "candidate_total_p95_ms": candidate_total_p95,
            "overhead_ms": overhead_ms,
            "ratio": ratio,
        },
    }


def _candidate_summary(
    candidate: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "candidate_id": str(candidate["candidate_id"]),
        "method": str(candidate["method"]),
        "parameters": dict(candidate.get("parameters") or {}),
        "metrics": summarize_separation_rows(rows),
        "hard_subsets": _hard_subset_summary(rows),
    }


def _independent_check(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    deltas = {
        "instance_f1": _metric_delta(candidate, baseline, "instance_f1"),
        "embedding_lr05": _metric_delta(candidate, baseline, "embedding_lr05"),
        "mean_matched_iou": _metric_delta(candidate, baseline, "mean_matched_iou"),
        "false_merge_rate": _metric_delta(candidate, baseline, "false_merge_rate"),
        "false_split_rate": _metric_delta(candidate, baseline, "false_split_rate"),
        "instance_continuity": _metric_delta(candidate, baseline, "instance_continuity"),
    }
    failures: list[str] = []
    if deltas["instance_f1"] < 0.0:
        failures.append("instance_f1_did_not_improve")
    if deltas["embedding_lr05"] < 0.0:
        failures.append("embedding_lr05_dropped")
    if deltas["mean_matched_iou"] < 0.0:
        failures.append("mean_matched_iou_dropped")
    if deltas["false_merge_rate"] > 0.0:
        failures.append("false_merge_rate_increased")
    if deltas["false_split_rate"] > 0.0:
        failures.append("false_split_rate_increased")
    if deltas["instance_continuity"] < 0.0:
        failures.append("instance_continuity_dropped")
    return {
        "passed": not failures,
        "failures": failures,
        "deltas": deltas,
    }


def _source_refs(
    project_root: Path,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    paths = [
        (CONFIG_RELPATH, "experiment_contract"),
        (
            str(config["experiment"]["checkpoint"]),
            "frozen_baseline_checkpoint",
        ),
        (
            str(config["experiment"]["governance_dataset"]) + "/dataset_manifest.json",
            "governed_dataset_manifest",
        ),
        (
            str(config["experiment"]["independent_benchmark"]) + "/freeze.json",
            "independent_benchmark_freeze",
        ),
        (
            "docs/audit/wp10_1_baseline_freeze_20261229T114328Z/"
            "WP10_1_BASELINE_FREEZE.json",
            "wp10_1_baseline_freeze",
        ),
        (
            "docs/audit/wp10_2_optimization_priority_20261229T122322Z/"
            "WP10_2_OPTIMIZATION_PRIORITY.json",
            "wp10_2_priority_basis",
        ),
    ]
    refs = []
    for relative, role in paths:
        path = project_root / relative
        if not path.is_file():
            raise ModelOptimizationError(
                "instance_separation_source_missing",
                f"required source is missing: {relative}",
            )
        refs.append({
            "path": relative,
            "role": role,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return refs


def _validate_pinned_sources(
    project_root: Path,
    config: Mapping[str, Any],
    refs: Sequence[Mapping[str, Any]],
) -> list[str]:
    errors: list[str] = []
    experiment = config["experiment"]
    by_role = {str(item["role"]): item for item in refs}
    checkpoint = by_role.get("frozen_baseline_checkpoint")
    expected_checkpoint = str(experiment.get("checkpoint_sha256") or "")
    if checkpoint and checkpoint.get("sha256") != expected_checkpoint:
        errors.append("checkpoint_sha256_mismatch")
    dataset_manifest = read_json(
        project_root
        / str(experiment.get("governance_dataset") or "")
        / "dataset_manifest.json"
    )
    if dataset_manifest.get("dataset_digest") != experiment.get(
        "governance_dataset_digest"
    ):
        errors.append("governance_dataset_digest_mismatch")
    if dataset_manifest.get("dataset_version") != experiment.get(
        "governance_dataset_version"
    ):
        errors.append("governance_dataset_version_mismatch")
    benchmark_validation = validate_frozen_benchmark(
        project_root / str(experiment.get("independent_benchmark") or ""),
        project_root=project_root,
    )
    if benchmark_validation.get("freeze_sha256") != experiment.get(
        "independent_benchmark_freeze_sha256"
    ):
        errors.append("independent_benchmark_freeze_sha256_mismatch")
    if not benchmark_validation.get("ok"):
        errors.append("independent_benchmark_integrity_failed")
    if experiment.get("allow_historical_stage4_holdout") is not False:
        errors.append("historical_holdout_not_disabled")
    if experiment.get("governance_split") != "val":
        errors.append("governance_split_not_validation")
    return errors


def _build_report_markdown(report: Mapping[str, Any]) -> str:
    validation = report["validation_experiment"]
    baseline = validation["baseline"]["metrics"]
    lines = [
        "# WP10.3 MatCurvs 实例分离受控实验",
        "",
        "## 执行结论",
        "",
        f"- 验证集实验已执行：`{str(report['acceptance']['experiment_executed']).lower()}`。",
        f"- 训练已执行：`{str(report['acceptance']['training_executed']).lower()}`（本轮只评估实例分离后处理，不修改权重）。",
        f"- 历史 Stage 4 Holdout 是否复用：`{str(report['boundary']['historical_stage4_holdout_reused']).lower()}`。",
        f"- 是否允许模型晋级或发布：`{str(report['acceptance']['model_promotion_allowed']).lower()}`。",
        f"- 结论：{report['conclusion']['summary']}",
        "",
        "## 基线与实验设置",
        "",
        f"- 基线检查点 SHA-256：`{report['model']['checkpoint_sha256']}`。",
        f"- 数据：`{report['dataset']['dataset_id']} / {report['dataset']['dataset_version']}`，只使用 `validation`。",
        f"- 验证集规模：{report['dataset']['panels']} 个 panel、{report['dataset']['curves']} 条曲线。",
        "- 指标模式：Oracle-K、pixel 坐标、Hungarian 匹配、IoU@0.5。",
        "- False merge/split 与 continuity 使用显式的阈值和定义，见实验配置与 JSON 契约。",
        "",
        "## 验证集结果",
        "",
        "| 候选 | Instance F1 | LR@0.5 | Matched IoU | False Merge | False Split | Continuity | 门禁 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        f"| baseline_kmeans | {baseline['instance_f1']:.4f} | {baseline['embedding_lr05']:.4f} | {baseline['mean_matched_iou']:.4f} | {baseline['false_merge_rate']:.4f} | {baseline['false_split_rate']:.4f} | {baseline['instance_continuity']:.4f} | baseline |",
    ]
    for candidate in validation["candidates"]:
        metrics = candidate["metrics"]
        gate = candidate["selection_gate"]
        gate_text = "PASS" if gate["passed"] else "FAIL: " + ", ".join(gate["failures"])
        lines.append(
            f"| {candidate['candidate_id']} | {metrics['instance_f1']:.4f} | {metrics['embedding_lr05']:.4f} | {metrics['mean_matched_iou']:.4f} | {metrics['false_merge_rate']:.4f} | {metrics['false_split_rate']:.4f} | {metrics['instance_continuity']:.4f} | {gate_text} |"
        )
    lines.extend([
        "",
        "## 独立合成基准复核",
        "",
        report["conclusion"]["independent_reference_note"],
        "",
    ])
    for item in report["independent_reference"]["candidates"]:
        metrics = item["metrics"]
        lines.append(
            f"- `{item['candidate_id']}`：Instance F1={metrics['instance_f1']:.4f}，LR@0.5={metrics['embedding_lr05']:.4f}，False Merge={metrics['false_merge_rate']:.4f}，False Split={metrics['false_split_rate']:.4f}，Continuity={metrics['instance_continuity']:.4f}。"
        )
    lines.extend([
        "",
        "## 可靠性与边界",
        "",
        "- 这是受控验证集和冻结合成域内的相对比较，不是 Human Gold 准确率。",
        "- 历史曲线跟踪候选即使提高单项指标，只要 False Merge 恶化就不能晋级。",
        "- 本轮不修改生产权重、不启动服务、不创建 Release Manifest。",
        "- WP10.3 到此停止；在其独立证据和人工确认完成前不得自动进入 WP10.4。",
        "",
    ])
    return "\n".join(lines)


def _write_artifacts(
    audit_dir: Path,
    *,
    report: dict[str, Any],
    acceptance: dict[str, Any],
    panel_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if audit_dir.exists() and any(audit_dir.iterdir()):
        raise FileExistsError(f"audit directory is not empty: {audit_dir}")
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(audit_dir / PANEL_ROWS_FILENAME, panel_rows)
    report = dict(report)
    report["content_digest"] = stable_sha256(
        {key: value for key, value in report.items() if key != "content_digest"}
    )
    write_json(audit_dir / RESULT_FILENAME, report)
    acceptance = dict(acceptance)
    acceptance["instance_separation_content_digest"] = report["content_digest"]
    acceptance["verification_errors"] = []
    write_json(audit_dir / ACCEPTANCE_FILENAME, acceptance)
    markdown = _build_report_markdown(report)
    (audit_dir / REPORT_FILENAME).write_text(markdown, encoding="utf-8")
    artifact_paths = [
        PANEL_ROWS_FILENAME,
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
    ]
    manifest = {
        "schema_version": "mat-ai/wp10.3-artifact-manifest/v1",
        "stage": "WP10.3",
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
    for relative in sorted(
        [*artifact_paths, ARTIFACT_MANIFEST_FILENAME]
    ):
        checksum_lines.append(
            f"{sha256_file(audit_dir / relative)}  {relative}"
        )
    (audit_dir / SHA256SUMS_FILENAME).write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    return report


def run_instance_separation_experiment(
    project_root: str | Path,
    audit_dir: str | Path,
    *,
    device: str | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    config = load_instance_separation_contract(root)
    refs = _source_refs(root, config)
    source_errors = _validate_pinned_sources(root, config, refs)
    if source_errors:
        raise ModelOptimizationError(
            "instance_separation_source_mismatch",
            ", ".join(source_errors),
        )
    experiment = dict(config["experiment"])
    metric_contract = dict(config["metric_contract"])
    candidates = [dict(item) for item in config["candidates"]]
    checkpoint = root / str(experiment["checkpoint"])
    model, model_config, checkpoint_sha256, device_obj = _load_model(
        checkpoint,
        device=str(device or experiment.get("device") or "auto"),
    )
    if checkpoint_sha256 != str(experiment["checkpoint_sha256"]):
        raise ModelOptimizationError(
            "instance_separation_checkpoint_mismatch",
            "loaded checkpoint does not match the pinned baseline",
        )
    validation_panels, dataset_snapshot = load_governed_validation_panels(
        root,
        experiment,
    )
    validation_rows_by_candidate, validation_inference = evaluate_candidates_on_panels(
        model,
        device_obj,
        validation_panels,
        candidates,
        image_size=int(experiment["image_size"]),
        foreground_threshold=float(experiment["foreground_threshold"]),
        foreground_mode=str(experiment["foreground_mode"]),
        metric_contract=metric_contract,
    )
    summaries_by_candidate = {
        str(candidate["candidate_id"]): _candidate_summary(
            candidate,
            validation_rows_by_candidate[str(candidate["candidate_id"])],
        )
        for candidate in candidates
    }
    baseline_candidate = next(
        candidate for candidate in candidates
        if str(candidate["candidate_id"]) == "baseline_kmeans"
    )
    baseline_summary = summaries_by_candidate["baseline_kmeans"]
    gate = dict(config["selection_gate"])
    candidate_results: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        if candidate_id == "baseline_kmeans":
            continue
        summary = summaries_by_candidate[candidate_id]
        selection_gate = evaluate_selection_gate(
            baseline_summary["metrics"],
            summary["metrics"],
            baseline_hard_subsets=baseline_summary["hard_subsets"],
            candidate_hard_subsets=summary["hard_subsets"],
            gate=gate,
        )
        enriched = {**summary, "selection_gate": selection_gate}
        candidate_results.append(enriched)
        if selection_gate["passed"]:
            eligible.append(enriched)
    candidate_results.sort(
        key=lambda item: (
            not item["selection_gate"]["passed"],
            -float(item["metrics"]["instance_f1"]),
            -float(item["metrics"]["mean_matched_iou"]),
            float(item["metrics"]["false_merge_rate"]),
            float(item["metrics"]["latency_ms"]["total"]["p95_ms"]),
        )
    )
    provisional_candidate_id = (
        eligible[0]["candidate_id"] if eligible else None
    )
    selected_candidate = (
        next(candidate for candidate in candidates if candidate["candidate_id"] == provisional_candidate_id)
        if provisional_candidate_id
        else baseline_candidate
    )
    confirmatory_candidates = [baseline_candidate]
    if selected_candidate["candidate_id"] != baseline_candidate["candidate_id"]:
        confirmatory_candidates.append(selected_candidate)
    benchmark_panels, benchmark_snapshot = load_reference_test_panels(
        root,
        experiment,
    )
    benchmark_rows_by_candidate, benchmark_inference = evaluate_candidates_on_panels(
        model,
        device_obj,
        benchmark_panels,
        confirmatory_candidates,
        image_size=int(experiment["image_size"]),
        foreground_threshold=float(experiment["foreground_threshold"]),
        foreground_mode=str(experiment["foreground_mode"]),
        metric_contract=metric_contract,
    )
    benchmark_summaries = {
        candidate_id: _candidate_summary(
            next(
                candidate for candidate in confirmatory_candidates
                if candidate["candidate_id"] == candidate_id
            ),
            rows,
        )
        for candidate_id, rows in benchmark_rows_by_candidate.items()
    }
    confirmatory_check = None
    if provisional_candidate_id:
        confirmatory_check = _independent_check(
            benchmark_summaries["baseline_kmeans"]["metrics"],
            benchmark_summaries[provisional_candidate_id]["metrics"],
        )
    candidate_status = "baseline_retained"
    selected_candidate_id: str | None = None
    if provisional_candidate_id and confirmatory_check and confirmatory_check["passed"]:
        selected_candidate_id = provisional_candidate_id
        candidate_status = "provisional_candidate_pending_human_review"
    elif provisional_candidate_id:
        candidate_status = "rejected_after_independent_reference_check"
    conclusion_summary = (
        "没有候选同时通过验证集多项副作用门禁，保留冻结基线。"
        if candidate_status == "baseline_retained"
        else (
            f"`{selected_candidate_id}` 在验证集和独立合成基准中均保持指标方向，"
            "仅列为待人工复核的暂时候选，不允许自动晋级或发布。"
            if candidate_status == "provisional_candidate_pending_human_review"
            else f"`{provisional_candidate_id}` 通过验证集门禁，但未通过独立合成基准复核，因此不选择该候选。"
        )
    )
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        "stage": "WP10.3",
        "generated_at": utc_now_iso(),
        "wp10_3_instance_separation_complete": True,
        "experiment_executed": True,
        "inference_executed": True,
        "training_executed": False,
        "model_weights_modified": False,
        "historical_stage4_holdout_reused": False,
        "historical_reports_overwritten": False,
        "service_started_or_stopped": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "git_write_operations": False,
        "candidate_status": candidate_status,
        "selected_candidate_id": selected_candidate_id,
        "model_promotion_allowed": False,
        "release_ready": False,
        "g7_ready": False,
        "human_gold_evaluation_complete": False,
        "scientific_validation_complete": False,
        "wp10_4_started": False,
        "verification_errors": [],
    }
    boundary = {
        "formal_release": False,
        "historical_stage4_holdout_reused": False,
        "training_executed": False,
        "model_weights_modified": False,
        "production_configuration_modified": False,
        "production_service_modified": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "git_write_operations": False,
        "human_gold_accuracy_claimed": False,
    }
    validation_rows = [
        row
        for candidate in candidates
        for row in validation_rows_by_candidate[str(candidate["candidate_id"])]
    ]
    benchmark_rows = [
        {**row, "dataset_role": "independent_synthetic_test"}
        for candidate_id in benchmark_rows_by_candidate
        for row in benchmark_rows_by_candidate[candidate_id]
    ]
    for row in validation_rows:
        row["dataset_role"] = "governed_validation"
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "WP10.3",
        "status": "experiment_complete",
        "generated_at": utc_now_iso(),
        "sources": refs,
        "model": {
            "checkpoint_path": str(experiment["checkpoint"]),
            "checkpoint_sha256": checkpoint_sha256,
            "model_config": model_config,
            "device": str(device_obj),
        },
        "dataset": {
            "dataset_id": dataset_snapshot["dataset_id"],
            "dataset_version": dataset_snapshot["dataset_version"],
            "dataset_digest": dataset_snapshot["dataset_digest"],
            "usage_snapshot_digest": dataset_snapshot["snapshot_digest"],
            "requested_splits": dataset_snapshot["requested_splits"],
            "panels": len(validation_panels),
            "curves": sum(len(panel.truth_masks) for panel in validation_panels),
            "historical_holdout_used": False,
        },
        "contract": {
            "metric_contract": metric_contract,
            "selection_gate": gate,
            "claim_boundaries": dict(config.get("claim_boundaries") or {}),
            "candidate_registry": candidates,
        },
        "validation_experiment": {
            "baseline": baseline_summary,
            "candidates": candidate_results,
            "inference_latency_ms": validation_inference,
            "selection_basis": "all aggregate and hard-subset side-effect gates must pass before candidate ranking",
        },
        "independent_reference": {
            "benchmark": benchmark_snapshot,
            "inference_latency_ms": benchmark_inference,
            "candidates": [benchmark_summaries[key] for key in benchmark_summaries],
            "confirmatory_check": confirmatory_check,
            "role": "frozen_independent_synthetic_confirmation_not_selection",
        },
        "conclusion": {
            "candidate_status": candidate_status,
            "provisional_validation_candidate_id": provisional_candidate_id,
            "selected_candidate_id": selected_candidate_id,
            "summary": conclusion_summary,
            "independent_reference_note": (
                "独立基准只用于确认验证集候选的指标方向；其结论仅适用于生成器定义的合成域，"
                "不能外推为真实论文全分布或 Human Gold 准确率。"
            ),
        },
        "boundary": boundary,
        "acceptance": acceptance,
    }
    written_report = _write_artifacts(
        destination,
        report=report,
        acceptance=acceptance,
        panel_rows=[*validation_rows, *benchmark_rows],
    )
    return {
        "ok": True,
        "audit_dir": str(destination),
        "content_digest": written_report["content_digest"],
        "candidate_status": candidate_status,
        "provisional_candidate_id": provisional_candidate_id,
        "selected_candidate_id": selected_candidate_id,
        "model_promotion_allowed": False,
        "release_ready": False,
    }


def verify_wp10_3_instance_separation(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    if destination.is_file():
        destination = destination.parent
    errors: list[str] = []
    result_path = destination / RESULT_FILENAME
    acceptance_path = destination / ACCEPTANCE_FILENAME
    checksum_path = destination / SHA256SUMS_FILENAME
    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    for path in (result_path, acceptance_path, checksum_path, manifest_path):
        if not path.is_file():
            errors.append(f"required_file_missing:{path.name}")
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
    report: dict[str, Any] = {}
    acceptance: dict[str, Any] = {}
    if result_path.is_file():
        report = read_json(result_path)
        expected_digest = stable_sha256(
            {key: value for key, value in report.items() if key != "content_digest"}
        )
        if report.get("content_digest") != expected_digest:
            errors.append("result_content_digest_mismatch")
        for source in report.get("sources") or []:
            relative = str(source.get("path") or "")
            target = root / relative
            if not target.is_file():
                errors.append(f"source_missing:{relative}")
            elif sha256_file(target) != source.get("sha256"):
                errors.append(f"source_sha256_mismatch:{relative}")
    if acceptance_path.is_file():
        acceptance = read_json(acceptance_path)
        if acceptance.get("instance_separation_content_digest") != report.get("content_digest"):
            errors.append("acceptance_content_digest_mismatch")
        if acceptance.get("historical_stage4_holdout_reused") is not False:
            errors.append("historical_holdout_reuse_must_be_false")
        if acceptance.get("model_promotion_allowed") is not False:
            errors.append("promotion_must_remain_disabled")
        if acceptance.get("release_ready") is not False:
            errors.append("release_ready_must_remain_false")
        if acceptance.get("wp10_4_started") is not False:
            errors.append("wp10_4_must_remain_not_started")
    return {
        "ok": not errors,
        "errors": errors,
        "checked_artifacts": checked_artifacts,
        "result_sha256": sha256_file(result_path) if result_path.is_file() else None,
    }


def audit_dir_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_3_instance_separation_{stamp}"


def write_wp10_3_instance_separation(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
    *,
    device: str | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(audit_dir).expanduser().resolve()
        if audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = run_instance_separation_experiment(
        root,
        destination,
        device=device,
    )
    verification = verify_wp10_3_instance_separation(root, destination)
    result.update({
        "verification": verification,
        "ok": bool(result.get("ok") and verification.get("ok")),
    })
    return result
