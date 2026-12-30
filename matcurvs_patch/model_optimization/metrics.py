"""Deterministic task metrics shared by governed model evaluations."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from typing import Any

import numpy as np


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def binary_mask_counts(
    prediction: np.ndarray,
    truth: np.ndarray,
) -> dict[str, int]:
    """Return confusion counts and total background pixels for one mask."""
    pred = np.asarray(prediction, dtype=bool)
    target = np.asarray(truth, dtype=bool)
    if pred.shape != target.shape:
        raise ValueError(f"mask shape mismatch: {pred.shape} != {target.shape}")
    true_positive = int(np.logical_and(pred, target).sum())
    false_positive = int(np.logical_and(pred, ~target).sum())
    false_negative = int(np.logical_and(~pred, target).sum())
    true_negative = int(np.logical_and(~pred, ~target).sum())
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "positive": int(target.sum()),
        "predicted_positive": int(pred.sum()),
        "background_pixels": true_negative + false_positive,
    }


def aggregate_binary_mask_counts(
    rows: Iterable[dict[str, int]],
) -> dict[str, int]:
    totals = {
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "true_negative": 0,
        "positive": 0,
        "predicted_positive": 0,
        "background_pixels": 0,
    }
    for row in rows:
        for key in totals:
            totals[key] += int(row.get(key) or 0)
    return totals


def foreground_metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    true_positive = int(counts.get("true_positive") or 0)
    false_positive = int(counts.get("false_positive") or 0)
    false_negative = int(counts.get("false_negative") or 0)
    background_pixels = int(counts.get("background_pixels") or 0)
    union = true_positive + false_positive + false_negative
    precision = _safe_ratio(true_positive, true_positive + false_positive)
    recall = _safe_ratio(true_positive, true_positive + false_negative)
    return {
        "iou": _safe_ratio(true_positive, union),
        "precision": precision,
        "recall": recall,
        "f1": _safe_ratio(2.0 * precision * recall, precision + recall),
        "background_false_positive": _safe_ratio(
            false_positive,
            background_pixels,
        ),
    }


def binary_mask_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
) -> dict[str, float | int]:
    counts = binary_mask_counts(prediction, truth)
    return {**counts, **foreground_metrics_from_counts(counts)}


def thin_line_recall(
    prediction: np.ndarray,
    thin_truth: np.ndarray,
) -> float:
    pred = np.asarray(prediction, dtype=bool)
    target = np.asarray(thin_truth, dtype=bool)
    if pred.shape != target.shape:
        raise ValueError(f"mask shape mismatch: {pred.shape} != {target.shape}")
    total = int(target.sum())
    if total == 0:
        return 0.0
    return float(np.logical_and(pred, target).sum() / total)


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    first = np.asarray(left, dtype=bool)
    second = np.asarray(right, dtype=bool)
    if first.shape != second.shape:
        raise ValueError(f"curve mask shape mismatch: {first.shape} != {second.shape}")
    union = int(np.logical_or(first, second).sum())
    if not union:
        return 0.0
    return float(np.logical_and(first, second).sum() / union)


def matched_curve_ious(
    ground_truth_masks: Sequence[np.ndarray],
    predicted_masks: Sequence[np.ndarray],
) -> list[float]:
    """Hungarian-match predicted masks to GT masks and return matched IoUs."""
    if not ground_truth_masks or not predicted_masks:
        return []
    matrix = np.asarray(
        [
            [_mask_iou(truth, prediction) for prediction in predicted_masks]
            for truth in ground_truth_masks
        ],
        dtype=np.float64,
    )
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("scipy is required for curve matching") from exc
    rows, columns = linear_sum_assignment(-matrix)
    return [float(matrix[row, column]) for row, column in zip(rows, columns)]


def curve_structure_metrics(
    panels: Sequence[dict[str, Any]],
    *,
    thresholds: Sequence[float] = (0.5, 0.6, 0.7),
) -> dict[str, float]:
    """Aggregate Oracle-K curve matching metrics across panels.

    Each panel contains ``matched_ious`` and ``ground_truth_curves``. The
    panel LR value counts a GT curve as recovered when its matched IoU reaches
    the threshold. Curve-weighted LR uses GT curves as the denominator.
    """
    if not panels:
        return {}
    result: dict[str, float] = {}
    for threshold in thresholds:
        tenths = float(threshold) * 10.0
        if abs(tenths - round(tenths)) < 1e-9:
            suffix = f"{int(round(tenths)):02d}"
        else:
            suffix = f"{int(round(float(threshold) * 100)):03d}"
        panel_scores: list[float] = []
        matched_total = 0
        curve_total = 0
        for panel in panels:
            matched = [float(value) for value in panel.get("matched_ious") or []]
            gt_count = int(panel.get("ground_truth_curves") or 0)
            if gt_count <= 0:
                continue
            recovered = sum(value >= threshold for value in matched)
            panel_scores.append(recovered / gt_count)
            matched_total += recovered
            curve_total += gt_count
        result[f"panel_lr{suffix}"] = (
            float(np.mean(panel_scores)) if panel_scores else 0.0
        )
        result[f"curve_weighted_lr{suffix}"] = _safe_ratio(
            matched_total,
            curve_total,
        )
    all_matched = [
        float(value)
        for panel in panels
        for value in panel.get("matched_ious") or []
    ]
    result["mean_matched_iou"] = (
        float(np.mean(all_matched)) if all_matched else 0.0
    )
    return result


def expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    *,
    bins: int = 10,
) -> float:
    if len(confidences) != len(correctness):
        raise ValueError("confidence and correctness lengths differ")
    if not confidences:
        return 0.0
    confidence_array = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    correct_array = np.asarray(correctness, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    error = 0.0
    total = float(len(confidence_array))
    for index in range(int(bins)):
        lower, upper = edges[index], edges[index + 1]
        if index == int(bins) - 1:
            selected = (confidence_array >= lower) & (confidence_array <= upper)
        else:
            selected = (confidence_array >= lower) & (confidence_array < upper)
        count = int(selected.sum())
        if not count:
            continue
        mean_confidence = float(confidence_array[selected].mean())
        accuracy = float(correct_array[selected].mean())
        error += (count / total) * abs(mean_confidence - accuracy)
    return float(error)


def curve_count_metrics(
    truth: Sequence[int],
    predicted: Sequence[int | None],
    *,
    confidences: Sequence[float] | None = None,
) -> dict[str, float]:
    if len(truth) != len(predicted):
        raise ValueError("truth and predicted lengths differ")
    if not truth:
        return {}
    predicted_values = [None if value is None else int(value) for value in predicted]
    abstained = sum(value is None for value in predicted_values)
    observed = [
        (int(target), int(prediction))
        for target, prediction in zip(truth, predicted_values)
        if prediction is not None
    ]
    correct = [target == prediction for target, prediction in observed]
    errors = [abs(target - prediction) for target, prediction in observed]
    result = {
        "exact_k_rate": _safe_ratio(sum(correct), len(truth)),
        "mean_abs_error": (
            float(np.mean(errors)) if errors else float(max(int(target) for target in truth))
        ),
        "within_1_rate": _safe_ratio(
            sum(error <= 1 for error in errors),
            len(truth),
        ),
        "abstention_rate": _safe_ratio(abstained, len(truth)),
    }
    if confidences is not None:
        if len(confidences) != len(truth):
            raise ValueError("confidence and truth lengths differ")
        correctness = [
            prediction is not None and int(target) == int(prediction)
            for target, prediction in zip(truth, predicted_values)
        ]
        result["ece"] = expected_calibration_error(
            [float(value) for value in confidences],
            correctness,
        )
    return result


def binary_classification_metrics(
    truth: Sequence[int | bool],
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    if len(truth) != len(scores):
        raise ValueError("truth and scores lengths differ")
    if not truth:
        return {}
    target = np.asarray([bool(value) for value in truth], dtype=np.int8)
    score = np.asarray(scores, dtype=np.float64)
    prediction = (score >= float(threshold)).astype(np.int8)
    accuracy = float(np.mean(prediction == target))
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError:  # pragma: no cover - dependency guard
        return {"accuracy": accuracy}
    if len(set(target.tolist())) < 2:
        return {"accuracy": accuracy}
    return {
        "accuracy": accuracy,
        "roc_auc": float(roc_auc_score(target, score)),
        "average_precision": float(average_precision_score(target, score)),
    }


def _edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1] + (left_char != right_char),
            ))
        previous = current
    return int(previous[-1])


def ocr_error_rates(
    references: Sequence[str],
    predictions: Sequence[str],
) -> dict[str, float]:
    if len(references) != len(predictions):
        raise ValueError("reference and prediction lengths differ")
    if not references:
        return {"cer": 0.0, "wer": 0.0}
    character_errors = 0
    character_total = 0
    word_errors = 0
    word_total = 0
    for reference, prediction in zip(references, predictions):
        reference_text = str(reference)
        prediction_text = str(prediction)
        character_errors += _edit_distance(reference_text, prediction_text)
        character_total += len(reference_text)
        reference_words = reference_text.split()
        prediction_words = prediction_text.split()
        word_errors += _edit_distance(reference_words, prediction_words)
        word_total += len(reference_words)
    return {
        "cer": _safe_ratio(character_errors, character_total),
        "wer": _safe_ratio(word_errors, word_total),
    }


def coordinate_calibration_metrics(
    errors: Sequence[float],
) -> dict[str, float]:
    values = [abs(float(value)) for value in errors if math.isfinite(float(value))]
    if not values:
        return {"mean_absolute_error": 0.0, "root_mean_square_error": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_absolute_error": float(array.mean()),
        "root_mean_square_error": float(np.sqrt(np.mean(array ** 2))),
    }


def legend_binding_metrics(
    truth: Sequence[str | None],
    predicted: Sequence[str | None],
) -> dict[str, float]:
    if len(truth) != len(predicted):
        raise ValueError("truth and predicted lengths differ")
    if not truth:
        return {
            "binding_coverage": 0.0,
            "binding_accuracy": 0.0,
            "unmatched_rate": 0.0,
        }
    bound = [
        (str(target), str(prediction))
        for target, prediction in zip(truth, predicted)
        if prediction is not None
    ]
    return {
        "binding_coverage": _safe_ratio(len(bound), len(truth)),
        "binding_accuracy": _safe_ratio(
            sum(target == prediction for target, prediction in bound),
            len(bound),
        ),
        "unmatched_rate": _safe_ratio(len(truth) - len(bound), len(truth)),
    }
