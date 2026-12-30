"""Governed pairwise curve-tracking datasets and trajectory evaluation."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from mcp_servers.curve_tracking_utils import (
    CONNECTION_MODEL_SCHEMA,
    CONNECTION_FEATURE_NAMES,
    connection_features,
    score_connection,
)
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
)
from matcurvs_patch.model_optimization.contracts import (
    EVALUATION_SPLIT_NAMES,
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import (
    GovernedDatasetView,
    load_governed_dataset,
)
from matcurvs_patch.model_optimization.embedding import (
    _annotation_curve_points,
    _annotation_crop_rect,
    _rasterize,
)


@dataclass(frozen=True)
class TrackSegment:
    uid: str
    curve_id: str
    curve_index: int
    chunk_index: int
    points: tuple[tuple[float, float], ...]


def _ordered_points(points: Sequence[Sequence[float]]) -> tuple[tuple[float, float], ...]:
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] < 2:
        return ()
    array = array[:, :2]
    array = array[np.all(np.isfinite(array), axis=1)]
    if len(array) < 2:
        return ()
    array = array[np.argsort(array[:, 0], kind="stable")]
    _, indices = np.unique(array[:, 0], return_index=True)
    array = array[np.sort(indices)]
    return tuple((float(x), float(y)) for x, y in array)


def _split_polyline(
    curve_id: str,
    curve_index: int,
    points: tuple[tuple[float, float], ...],
) -> list[TrackSegment]:
    count = len(points)
    if count < 6:
        return [TrackSegment(curve_id, curve_id, curve_index, 0, points)]
    if count >= 12:
        cuts = [max(3, count // 3), min(count - 3, (2 * count) // 3)]
    else:
        cuts = [count // 2]
    ranges: list[tuple[int, int]] = []
    start = 0
    for cut in cuts:
        if cut - start >= 2 and len(ranges) < 2:
            ranges.append((start, cut))
        start = max(start, cut)
    ranges.append((start, count))
    segments: list[TrackSegment] = []
    for chunk_index, (left, right) in enumerate(ranges):
        chunk = points[left:right]
        if len(chunk) < 2:
            continue
        segments.append(
            TrackSegment(
                uid=f"{curve_id}:chunk_{chunk_index}",
                curve_id=curve_id,
                curve_index=curve_index,
                chunk_index=chunk_index,
                points=chunk,
            )
        )
    return segments


def panel_segments(
    annotation: Mapping[str, Any],
    *,
    crop_rect: tuple[int, int, int, int],
) -> list[TrackSegment]:
    left, top, _, _ = crop_rect
    segments: list[TrackSegment] = []
    for curve_index, raw_points in enumerate(_annotation_curve_points(annotation)):
        local = [
            (float(point[0]) - left, float(point[1]) - top)
            for point in raw_points
        ]
        ordered = _ordered_points(local)
        if len(ordered) < 2:
            continue
        curve_id = f"curve_{curve_index + 1:03d}"
        segments.extend(_split_polyline(curve_id, curve_index, ordered))
    return segments


def _slope(points: Sequence[tuple[float, float]], tail: bool) -> float:
    selected = points[-6:] if tail else points[:6]
    if len(selected) < 2:
        return 0.0
    xs = np.asarray([point[0] for point in selected], dtype=float)
    ys = np.asarray([point[1] for point in selected], dtype=float)
    if float(xs.max() - xs.min()) < 1e-6:
        return 0.0
    return float(np.polyfit(xs, ys, 1)[0])


def _sample_lab(image: np.ndarray, x: float, y: float, radius: int = 4) -> np.ndarray:
    height, width = image.shape[:2]
    cx = int(np.clip(round(x), 0, width - 1))
    cy = int(np.clip(round(y), 0, height - 1))
    patch = image[
        max(0, cy - radius):min(height, cy + radius + 1),
        max(0, cx - radius):min(width, cx + radius + 1),
    ]
    if patch.size == 0:
        return np.asarray([0.0, 128.0, 128.0])
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    median = np.median(lab, axis=0)
    distance = np.linalg.norm(lab - median, axis=1)
    take = max(1, len(distance) // 4)
    selected = np.argsort(distance)[-take:]
    return np.median(lab[selected], axis=0)


def _color_distance(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(first) - np.asarray(second)) / 50.0)


def _pair_sort_key(segment: TrackSegment) -> tuple[float, float, str]:
    """Return a total x-order used to orient fragment pairs deterministically."""
    return (
        float(segment.points[0][0]),
        float(segment.points[-1][0]),
        segment.uid,
    )


def _orient_segments(
    first: TrackSegment,
    second: TrackSegment,
) -> tuple[TrackSegment, TrackSegment]:
    if _pair_sort_key(first) <= _pair_sort_key(second):
        return first, second
    return second, first


def pair_feature_vector(
    first: TrackSegment,
    second: TrackSegment,
    *,
    image: np.ndarray,
    crop_rect: tuple[int, int, int, int],
) -> tuple[TrackSegment, TrackSegment, dict[str, float]]:
    """Orient two segments left-to-right and build connection features."""
    left_segment, right_segment = _orient_segments(first, second)
    left, top, right, bottom = crop_rect
    plot_width = max(2, right - left)
    plot_height = max(2, bottom - top)
    left_end = left_segment.points[-1]
    right_start = right_segment.points[0]
    dx = right_start[0] - left_end[0]
    gap = max(0.0, dx)
    overlap_fraction = 0.0
    if dx < 0:
        left_span = max(1.0, left_segment.points[-1][0] - left_segment.points[0][0])
        right_span = max(1.0, right_segment.points[-1][0] - right_segment.points[0][0])
        overlap_fraction = min(1.0, -dx / min(left_span, right_span))
    velocity = _slope(left_segment.points, tail=True)
    predicted_y = left_end[1] + velocity * gap
    signed_delta = right_start[1] - predicted_y
    slope_error = _slope(right_segment.points, tail=False) - velocity
    first_lab = _sample_lab(
        image,
        left + left_end[0],
        top + left_end[1],
    )
    second_lab = _sample_lab(
        image,
        left + right_start[0],
        top + right_start[1],
    )
    features = connection_features(
        dy=signed_delta,
        gap_px=gap,
        slope_error=slope_error,
        color_delta=_color_distance(first_lab, second_lab),
        width_delta=0.0,
        overlap_fraction=overlap_fraction,
        y_scale=max(4.0, plot_height * 0.12),
        x_scale=max(8.0, plot_width * 0.04),
    )
    return left_segment, right_segment, features


def _crossing(curves: Sequence[tuple[tuple[float, float], ...]]) -> bool:
    for first_index, first in enumerate(curves):
        for second in curves[first_index + 1:]:
            x_left = max(first[0][0], second[0][0])
            x_right = min(first[-1][0], second[-1][0])
            if x_right - x_left < 2.0:
                continue
            xs = np.linspace(x_left, x_right, 16)
            first_y = np.interp(xs, [p[0] for p in first], [p[1] for p in first])
            second_y = np.interp(xs, [p[0] for p in second], [p[1] for p in second])
            delta = first_y - second_y
            if np.any(delta == 0) or np.any(delta[:-1] * delta[1:] < 0):
                return True
    return False


def panel_difficulty_tags(
    curves: Sequence[tuple[tuple[float, float], ...]],
    *,
    width: int,
) -> list[str]:
    tags: list[str] = []
    if len(curves) >= 2:
        tags.append("multi_curve")
    if len(curves) >= 4:
        tags.append("crowded")
    if _crossing(curves):
        tags.append("crossing")
    if any(
        curve[-1][0] - curve[0][0] >= 0.75 * max(1, width)
        for curve in curves
    ):
        tags.append("long_curve")
    return tags


def _panel_context(view: GovernedDatasetView, row: Mapping[str, Any]) -> dict[str, Any]:
    image_path = view.image_path(row)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"image unreadable: {image_path}")
    annotation = read_json(view.normalized_annotation_path(row))
    crop_rect = _annotation_crop_rect(
        annotation,
        width=image.shape[1],
        height=image.shape[0],
    )
    segments = panel_segments(annotation, crop_rect=crop_rect)
    full_curves: list[tuple[tuple[float, float], ...]] = []
    for raw_points in _annotation_curve_points(annotation):
        left, top, _, _ = crop_rect
        points = _ordered_points([
            (float(point[0]) - left, float(point[1]) - top)
            for point in raw_points
        ])
        if len(points) >= 2:
            full_curves.append(points)
    left, top, right, bottom = crop_rect
    local_image = image[top:bottom, left:right]
    local_crop_rect = (0, 0, max(2, right - left), max(2, bottom - top))
    return {
        "row": dict(row),
        "image": local_image,
        # Segment coordinates are crop-local, so pair sampling and geometric
        # scaling must use a crop-local origin.  The source crop remains in
        # provenance for auditability.
        "crop_rect": local_crop_rect,
        "source_crop_rect": crop_rect,
        "segments": segments,
        "curves": full_curves,
        "tags": panel_difficulty_tags(full_curves, width=max(1, right - left)),
    }


def _pair_row(
    row: Mapping[str, Any],
    *,
    split: str,
    left: TrackSegment,
    right: TrackSegment,
    features: Mapping[str, float],
    label: int,
    tags: Sequence[str],
) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    return {
        "sample_id": sample_id,
        "paper_id": str(row.get("paper_id") or row.get("group_id") or ""),
        "split": split,
        "label": int(label),
        "pair_key": f"{sample_id}|{left.uid}|{right.uid}",
        "left_id": left.uid,
        "right_id": right.uid,
        "left_curve_id": left.curve_id,
        "right_curve_id": right.curve_id,
        "features": {
            name: float(features[name])
            for name in CONNECTION_FEATURE_NAMES
        },
        "difficulty_tags": list(tags),
    }


def _panel_pair_rows(
    row: Mapping[str, Any],
    context: Mapping[str, Any],
    *,
    split: str | None = None,
    max_gap_norm: float = 2.0,
) -> list[dict[str, Any]]:
    segments: list[TrackSegment] = context["segments"]
    by_curve: dict[str, list[TrackSegment]] = defaultdict(list)
    for segment in segments:
        by_curve[segment.curve_id].append(segment)
    positive_pairs: set[tuple[str, str]] = set()
    for curve_segments in by_curve.values():
        ordered = sorted(curve_segments, key=lambda item: item.chunk_index)
        for first, second in zip(ordered, ordered[1:]):
            left, right = _orient_segments(first, second)
            positive_pairs.add((left.uid, right.uid))

    resolved_split = str(split or row.get("split") or "")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for first_index, first in enumerate(segments):
        for second in segments[first_index + 1:]:
            left, right, features = pair_feature_vector(
                first,
                second,
                image=context["image"],
                crop_rect=context["crop_rect"],
            )
            key = (left.uid, right.uid)
            if key in seen:
                continue
            seen.add(key)
            if float(features["gap_norm"]) > float(max_gap_norm):
                continue
            rows.append(
                _pair_row(
                    row,
                    split=resolved_split,
                    left=left,
                    right=right,
                    features=features,
                    label=int(key in positive_pairs),
                    tags=context["tags"],
                )
            )
    return rows


def build_panel_pairs(
    view: GovernedDatasetView,
    row: Mapping[str, Any],
    *,
    split: str | None = None,
    max_gap_norm: float = 2.0,
) -> list[dict[str, Any]]:
    """Build the complete, deduplicated continuation graph for one panel.

    The graph is derived solely from governed annotation fragments.  Adjacent
    chunks from the same annotated trajectory receive label 1; every other
    candidate pair (including non-adjacent chunks) receives label 0.  Pair
    metrics are computed on this complete graph, while training may sample a
    bounded number of hard negatives from it.
    """
    context = _panel_context(view, row)
    return _panel_pair_rows(
        row,
        context,
        split=split,
        max_gap_norm=max_gap_norm,
    )


def build_tracking_samples(
    view: GovernedDatasetView,
    *,
    split: str,
    negatives_per_positive: int = 3,
) -> list[dict[str, Any]]:
    """Sample positives and deterministic hard negatives from one governed split."""
    samples: list[dict[str, Any]] = []
    used_negative_pairs: set[str] = set()
    limit = max(0, int(negatives_per_positive))
    for row in view.records(split):
        panel_rows = build_panel_pairs(view, row, split=split)
        positives = [item for item in panel_rows if int(item["label"]) == 1]
        negatives = [item for item in panel_rows if int(item["label"]) == 0]
        for positive in positives:
            samples.append(positive)
            if limit == 0:
                continue
            positive_vector = feature_matrix([positive])[0]
            ordered_negatives = sorted(
                negatives,
                key=lambda item: (
                    float(np.abs(feature_matrix([item])[0] - positive_vector).sum()),
                    str(item["pair_key"]),
                ),
            )
            selected = 0
            for negative in ordered_negatives:
                pair_key = str(negative["pair_key"])
                if pair_key in used_negative_pairs:
                    continue
                used_negative_pairs.add(pair_key)
                samples.append(negative)
                selected += 1
                if selected >= limit:
                    break
    return samples


def feature_matrix(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([
        [float((row.get("features") or {}).get(name) or 0.0) for name in CONNECTION_FEATURE_NAMES]
        for row in rows
    ], dtype=float).reshape((-1, len(CONNECTION_FEATURE_NAMES)))


def score_tracking_rows(
    rows: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any] | None,
) -> np.ndarray:
    return np.asarray([
        score_connection(
            {
                name: float((row.get("features") or {}).get(name) or 0.0)
                for name in CONNECTION_FEATURE_NAMES
            },
            dict(model) if model is not None else None,
        )
        for row in rows
    ], dtype=float)


def pair_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(scores, dtype=float)
    if len(y) == 0:
        return {}
    result = {
        "pair_accuracy": float(accuracy_score(y, p >= float(threshold))),
    }
    if len(np.unique(y)) == 2:
        result["pair_roc_auc"] = float(roc_auc_score(y, p))
        result["pair_average_precision"] = float(average_precision_score(y, p))
    else:
        positive_rate = float(np.mean(y))
        result["pair_roc_auc"] = 0.5
        result["pair_average_precision"] = positive_rate
    return result


def _reconstruct_components(
    context: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any] | None,
    threshold: float,
    max_gap_norm: float = 2.0,
) -> list[list[TrackSegment]]:
    segments: list[TrackSegment] = context["segments"]
    by_uid = {segment.uid: segment for segment in segments}
    panel_rows = [row for row in rows if row.get("sample_id") == context["row"].get("sample_id")]
    candidates: list[tuple[float, str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    if panel_rows:
        for row in panel_rows:
            left_id = str(row.get("left_id") or "")
            right_id = str(row.get("right_id") or "")
            if left_id not in by_uid or right_id not in by_uid or left_id == right_id:
                continue
            left_segment, right_segment = _orient_segments(
                by_uid[left_id],
                by_uid[right_id],
            )
            left_id = left_segment.uid
            right_id = right_segment.uid
            key = (left_id, right_id)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            features = row.get("features") or {}
            if float(features.get("gap_norm") or 0.0) > max_gap_norm:
                continue
            score = score_connection(dict(features), dict(model) if model is not None else None)
            candidates.append((float(score), left_id, right_id))
    else:
        for first_index, first in enumerate(segments):
            for second in segments[first_index + 1:]:
                left_segment, right_segment, features = pair_feature_vector(
                    first,
                    second,
                    image=context["image"],
                    crop_rect=context["crop_rect"],
                )
                key = (left_segment.uid, right_segment.uid)
                if key in seen_edges or features["gap_norm"] > max_gap_norm:
                    continue
                seen_edges.add(key)
                score = score_connection(
                    features,
                    dict(model) if model is not None else None,
                )
                candidates.append((float(score), left_segment.uid, right_segment.uid))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    successor: dict[str, str] = {}
    predecessor: dict[str, str] = {}
    for score, left_id, right_id in candidates:
        if score < threshold or left_id in successor or right_id in predecessor:
            continue
        successor[left_id] = right_id
        predecessor[right_id] = left_id
    visited: set[str] = set()
    components: list[list[TrackSegment]] = []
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
    return components


def _component_polyline(component: Sequence[TrackSegment]) -> tuple[tuple[float, float], ...]:
    ordered = sorted(component, key=lambda item: item.chunk_index)
    points = [point for segment in ordered for point in segment.points]
    return _ordered_points(points)


def evaluate_tracking_panel(
    context: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any] | None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    curves = context["curves"]
    crop = context["image"]
    truth_masks = [_rasterize(curve, crop.shape[:2], 5) for curve in curves]
    components = _reconstruct_components(
        context,
        rows,
        model=model,
        threshold=threshold,
    )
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
        rows_indices, columns = linear_sum_assignment(-matrix)
        matched = [
            float(matrix[row, column])
            for row, column in zip(rows_indices, columns)
        ]
    k = max(1, len(truth_masks))
    merged_components = sum(
        len({segment.curve_id for segment in component}) > 1
        for component in components
    )
    false_merge_rate = merged_components / max(1, len(components))
    curve_components: dict[str, set[int]] = defaultdict(set)
    for index, component in enumerate(components):
        for segment in component:
            curve_components[segment.curve_id].add(index)
    false_split_rate = sum(
        len(curve_components.get(f"curve_{index + 1:03d}", set())) > 1
        for index in range(len(curves))
    ) / k
    continuity: list[float] = []
    for index in range(len(curves)):
        curve_id = f"curve_{index + 1:03d}"
        segment_count = sum(segment.curve_id == curve_id for segment in context["segments"])
        best = max(
            (
                sum(segment.curve_id == curve_id for segment in component)
                for component in components
            ),
            default=0,
        )
        continuity.append(best / max(1, segment_count))
    return {
        "sample_id": context["row"]["sample_id"],
        "paper_id": context["row"].get("paper_id") or "",
        "difficulty_tags": list(context["tags"]),
        "ground_truth_curves": len(curves),
        "predicted_curves": len(components),
        "matched_ious": matched,
        "curve_lr05": sum(value >= 0.5 for value in matched) / k,
        "curve_lr06": sum(value >= 0.6 for value in matched) / k,
        "curve_lr07": sum(value >= 0.7 for value in matched) / k,
        "mean_matched_iou": float(np.mean(matched)) if matched else 0.0,
        "false_merge_rate": float(false_merge_rate),
        "false_split_rate": float(false_split_rate),
        "track_continuity": float(np.mean(continuity)) if continuity else 0.0,
    }


def _tracking_metrics(
    panel_rows: Sequence[Mapping[str, Any]],
    pair_rows: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any] | None,
    threshold: float,
) -> dict[str, Any]:
    scores = score_tracking_rows(pair_rows, model)
    pair_summary = pair_metrics(
        [int(row["label"]) for row in pair_rows],
        scores.tolist(),
        threshold=threshold,
    )
    metrics = {
        "curve_lr05": float(np.mean([row["curve_lr05"] for row in panel_rows])) if panel_rows else 0.0,
        "curve_lr06": float(np.mean([row["curve_lr06"] for row in panel_rows])) if panel_rows else 0.0,
        "curve_lr07": float(np.mean([row["curve_lr07"] for row in panel_rows])) if panel_rows else 0.0,
        "mean_matched_iou": float(np.mean([row["mean_matched_iou"] for row in panel_rows])) if panel_rows else 0.0,
        "false_merge_rate": float(np.mean([row["false_merge_rate"] for row in panel_rows])) if panel_rows else 0.0,
        "false_split_rate": float(np.mean([row["false_split_rate"] for row in panel_rows])) if panel_rows else 0.0,
        "track_continuity": float(np.mean([row["track_continuity"] for row in panel_rows])) if panel_rows else 0.0,
        "pair_roc_auc": pair_summary.get("pair_roc_auc", 0.5),
        "pair_average_precision": pair_summary.get("pair_average_precision", 0.0),
        "pair_accuracy": pair_summary.get("pair_accuracy", 0.0),
        "pair_samples": len(pair_rows),
    }
    return metrics


def _evaluate_tracking_bundle(
    view: GovernedDatasetView,
    *,
    split: str,
    model: Mapping[str, Any] | None,
    threshold: float = 0.5,
    warm_repeat: bool = False,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[float],
    list[float],
]:
    pair_rows: list[dict[str, Any]] = []
    panel_rows: list[dict[str, Any]] = []
    cold: list[float] = []
    warm: list[float] = []
    cached: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for raw_row in view.records(split):
        started = time.perf_counter()
        context = _panel_context(view, raw_row)
        panel_pairs = _panel_pair_rows(raw_row, context, split=split)
        panel_row = evaluate_tracking_panel(
            context,
            panel_pairs,
            model=model,
            threshold=threshold,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        panel_row["cold_latency_ms"] = float(latency_ms)
        cold.append(float(latency_ms))
        pair_rows.extend(panel_pairs)
        panel_rows.append(panel_row)
        cached.append((context, panel_pairs))

    if warm_repeat:
        for context, panel_pairs in cached:
            started = time.perf_counter()
            evaluate_tracking_panel(
                context,
                panel_pairs,
                model=model,
                threshold=threshold,
            )
            warm.append((time.perf_counter() - started) * 1000.0)

    metrics = _tracking_metrics(
        panel_rows,
        pair_rows,
        model=model,
        threshold=threshold,
    )
    return metrics, panel_rows, pair_rows, cold, warm


def evaluate_tracking(
    view: GovernedDatasetView,
    *,
    split: str,
    model: Mapping[str, Any] | None,
    threshold: float = 0.5,
    warm_repeat: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    metrics, panel_rows, pair_rows, _, _ = _evaluate_tracking_bundle(
        view,
        split=split,
        model=model,
        threshold=threshold,
        warm_repeat=warm_repeat,
    )
    return metrics, panel_rows, pair_rows


def hard_subset_metrics(panel_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in panel_rows:
        for tag in row.get("difficulty_tags") or []:
            buckets[str(tag)].append(row)
    result: dict[str, dict[str, float | int]] = {}
    for tag, subset in sorted(buckets.items()):
        result[tag] = {
            "samples": len(subset),
            "curve_lr05": float(np.mean([row["curve_lr05"] for row in subset])),
            "curve_lr06": float(np.mean([row["curve_lr06"] for row in subset])),
            "curve_lr07": float(np.mean([row["curve_lr07"] for row in subset])),
            "mean_matched_iou": float(np.mean([row["mean_matched_iou"] for row in subset])),
            "false_merge_rate": float(np.mean([row["false_merge_rate"] for row in subset])),
            "false_split_rate": float(np.mean([row["false_split_rate"] for row in subset])),
            "track_continuity": float(np.mean([row["track_continuity"] for row in subset])),
        }
    return result


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_governed_connection_model(path: str | Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Load a scorer without runtime ablation flags affecting offline evaluation."""
    model_path = Path(path)
    if not model_path.is_file():
        raise ModelOptimizationError(
            "tracking_model_missing",
            f"connection model does not exist: {model_path}",
        )
    payload = read_json(model_path)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "tracking_model_invalid",
            "connection model must be a JSON object",
        )
    if payload.get("schema_version") != CONNECTION_MODEL_SCHEMA:
        raise ModelOptimizationError(
            "tracking_model_schema_mismatch",
            "connection model has an unexpected schema_version",
        )
    names = payload.get("feature_names")
    weights = payload.get("weights")
    if names is not None and list(names) != list(CONNECTION_FEATURE_NAMES):
        raise ModelOptimizationError(
            "tracking_model_features_mismatch",
            "connection model feature_names do not match the governed contract",
        )
    if not isinstance(weights, list) or len(weights) != len(CONNECTION_FEATURE_NAMES):
        raise ModelOptimizationError(
            "tracking_model_weights_invalid",
            "connection model weights have the wrong shape",
        )
    try:
        parsed_weights = [float(value) for value in weights]
        intercept = float(payload.get("intercept") or 0.0)
    except (TypeError, ValueError) as exc:
        raise ModelOptimizationError(
            "tracking_model_weights_invalid",
            "connection model weights must be finite numbers",
        ) from exc
    if not np.isfinite(intercept) or not all(np.isfinite(value) for value in parsed_weights):
        raise ModelOptimizationError(
            "tracking_model_weights_invalid",
            "connection model weights must be finite numbers",
        )
    metadata = payload.get("metadata")
    model = {
        "schema_version": CONNECTION_MODEL_SCHEMA,
        "feature_names": list(CONNECTION_FEATURE_NAMES),
        "weights": parsed_weights,
        "intercept": intercept,
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }
    return model, sha256_file(model_path), dict(payload)


def _latency_summary(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    array = np.asarray(values, dtype=float)
    return float(np.percentile(array, 50)), float(np.percentile(array, 95))


def evaluate_curve_tracking(
    *,
    dataset_dir: str | Path,
    split: str = "holdout",
    model_path: str | Path | None = None,
    threshold: float = 0.5,
    gpu_integrity: str = "not_checked",
    seed: int = 0,
    command: str = "",
    warm_repeat: bool = False,
    verify_dataset: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate deterministic or governed-learned tracking under one protocol."""
    view = load_governed_dataset(
        dataset_dir,
        "curve_tracking",
        splits=(split,),
        verify_dataset=verify_dataset,
    )
    normalized_split = next(iter(view.rows_by_split))
    if model_path is None:
        model = None
        checkpoint_sha256: str | None = None
        model_payload: dict[str, Any] = {
            "model_id": "deterministic_default",
            "description": "Built-in deterministic connection weights",
        }
        model_tag = "deterministic-default"
    else:
        model, checkpoint_sha256, model_payload = load_governed_connection_model(model_path)
        model_tag = Path(model_path).stem

    metrics, panel_rows, pair_rows, cold, warm = _evaluate_tracking_bundle(
        view,
        split=normalized_split,
        model=model,
        threshold=threshold,
        warm_repeat=warm_repeat,
    )
    evaluation_split = EVALUATION_SPLIT_NAMES[normalized_split]
    hash_tag = checkpoint_sha256[:12] if checkpoint_sha256 else "deterministic"
    evaluation_id = (
        f"curve-tracking-{model_tag}-{hash_tag}-{view.dataset_id}-"
        f"{view.dataset_version}-{evaluation_split}-"
        f"{view.sample_manifest_sha256[:12]}"
    )
    cold_p50, cold_p95 = _latency_summary(cold)
    warm_p50, warm_p95 = _latency_summary(warm)
    panel_metrics = [
        {
            key: row[key]
            for key in (
                "curve_lr05",
                "curve_lr06",
                "curve_lr07",
                "mean_matched_iou",
                "false_merge_rate",
                "false_split_rate",
                "track_continuity",
            )
        }
        for row in panel_rows
    ]
    all_summary = {
        "samples": len(panel_rows),
        **{
            key: float(np.mean([row[key] for row in panel_metrics])) if panel_metrics else 0.0
            for key in (
                "curve_lr05",
                "curve_lr06",
                "curve_lr07",
                "mean_matched_iou",
                "false_merge_rate",
                "false_split_rate",
                "track_continuity",
            )
        },
    }
    hard_subsets = {"all": all_summary, **hard_subset_metrics(panel_rows)}
    total_curves = sum(int(row["ground_truth_curves"]) for row in panel_rows)
    report = {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": evaluation_id,
        "dataset": {
            "id": view.dataset_id,
            "version": view.dataset_version,
            "split": evaluation_split,
            "locked": evaluation_split == "holdout",
            "tuning_allowed": evaluation_split != "holdout",
            "manifest_sha256": view.sample_manifest_sha256,
            "dataset_digest": view.dataset_digest,
            "usage_snapshot_digest": view.snapshot_digest,
            "counts": {
                "panels": len(panel_rows),
                "curves": total_curves,
                "papers": len({
                    str(row.get("paper_id") or "")
                    for row in view.records(normalized_split)
                    if str(row.get("paper_id") or "")
                }),
            },
        },
        "settings": {
            "mode": "oracle_k",
            "coordinate_space": "pixel",
            "scale": "fixed",
            "cache": "cold",
            "seeds": [int(seed)],
            "code_commit": "working-tree",
            "threshold": float(threshold),
            "segmentation_source": "oracle_annotation_fragments",
            "candidate_graph": "all_segment_pairs_gap_norm_le_2.0",
            "model_source": str(Path(model_path).resolve()) if model_path else "deterministic_default",
        },
        "tasks": {
            "curve_tracking": {
                "status": "evaluated",
                "metrics": metrics,
                "threshold": float(threshold),
                "aggregation": {
                    "panel_metrics": "macro_panel_mean",
                    "pair_metrics": "complete_deduplicated_candidate_graph",
                    "curve_matching": "hungarian_polyline_iou",
                },
                "hard_subsets": hard_subsets,
                "metric_note": (
                    "Fragment identities come from governed annotations. "
                    "This isolates trajectory connection from foreground/instance errors."
                ),
            }
        },
        "performance": {
            "gpu_integrity": gpu_integrity,
            "latency_ms": {
                "cold_p50": cold_p50,
                "cold_p95": cold_p95,
                "warm_p50": warm_p50,
                "warm_p95": warm_p95,
            },
        },
        "provenance": {
            "command": command or "evaluate_curve_tracking",
            "generated_at": utc_now_iso(),
            "checkpoint_path": str(Path(model_path).resolve()) if model_path else None,
            "checkpoint_sha256": checkpoint_sha256,
            "model_config": model_payload,
            "dataset_usage_snapshot": view.snapshot(),
        },
    }
    return report, panel_rows, pair_rows, view.snapshot()
