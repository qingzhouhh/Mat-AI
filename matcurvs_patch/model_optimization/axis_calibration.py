"""Governed axis detection and coordinate-calibration evaluation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from matcurvs_patch.data_governance.contracts import sha256_file
from matcurvs_patch.model_optimization.contracts import (
    EVALUATION_SPLIT_NAMES,
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import load_governed_dataset


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AXIS_CHECKPOINT = ROOT / "models" / "axisLine.pt"
DEFAULT_OCR_SOCKET = ROOT / "data" / "runtime" / "ocr-paddle.sock"
DEFAULT_OCR_SCRIPT = ROOT / "scripts" / "calibrate_axis_ocr.py"
PLACEHOLDER_TOLERANCE = 1e-3


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_axis_line(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    if len(value) < 4:
        return None
    numbers = [_finite(item) for item in value[:4]]
    if any(item is None for item in numbers):
        return None
    return tuple(float(item) for item in numbers)  # type: ignore[arg-type]


def _axis_entry(
    line: Any,
    axis: str,
    shape: tuple[int, int],
) -> dict[str, Any] | None:
    parsed = _parse_axis_line(line)
    if parsed is None:
        return None
    x0, y0, x1, y1 = parsed
    height, width = shape
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    if axis == "x":
        if dy > max(3.0, 0.15 * max(dx, 1.0)):
            return None
        span = (min(x0, x1), max(x0, x1))
        if span[1] - span[0] < max(4.0, 0.02 * width):
            return None
        position = 0.5 * (y0 + y1)
        dimension = width
    else:
        if dx > max(3.0, 0.15 * max(dy, 1.0)):
            return None
        span = (min(y0, y1), max(y0, y1))
        if span[1] - span[0] < max(4.0, 0.02 * height):
            return None
        position = 0.5 * (x0 + x1)
        dimension = height
    return {
        "line": [x0, y0, x1, y1],
        "span": [span[0], span[1]],
        "position": position,
        "dimension": dimension,
    }


def annotation_axis_geometry(
    annotation: Mapping[str, Any],
    shape: tuple[int, int],
) -> dict[str, Any]:
    """Resolve axis lines and the implied plot box without guessing geometry."""
    source = annotation.get("axis")
    if not isinstance(source, Mapping):
        source = annotation.get("axis_detection")
    if not isinstance(source, Mapping):
        source = {}
    axes = {
        axis: _axis_entry(source.get(f"{axis}_axis_line"), axis, shape)
        for axis in ("x", "y")
    }
    plot_box = None
    if axes["x"] is not None and axes["y"] is not None:
        x_span = axes["x"]["span"]
        y_span = axes["y"]["span"]
        left, right = float(x_span[0]), float(x_span[1])
        top, bottom = float(y_span[0]), float(y_span[1])
        if right > left and bottom > top:
            plot_box = [left, top, right, bottom]
    return {"axes": axes, "plot_box": plot_box, "source": source}


def _parse_tick_item(item: Any, axis: str) -> dict[str, Any] | None:
    value_raw: Any = None
    location: Any = None
    if isinstance(item, Mapping):
        value_raw = item.get("value")
        location = item.get("pixel")
        if location is None:
            location = item.get("location")
        if location is None:
            pixel_x = _finite(item.get("pixel_x"))
            pixel_y = _finite(item.get("pixel_y"))
            if pixel_x is not None and pixel_y is not None:
                location = [pixel_x, pixel_y]
    elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        if len(item) >= 2:
            value_raw = item[0]
            location = item[1]
        elif len(item) == 1:
            value_raw = item[0]
    value = _finite(value_raw)
    if value is None or location is None:
        return None
    pixel: float | None = None
    if isinstance(location, Mapping):
        point = [_finite(location.get("x")), _finite(location.get("y"))]
        if point[0] is not None and point[1] is not None:
            pixel = float(point[0] if axis == "x" else point[1])
    elif isinstance(location, Sequence) and not isinstance(location, (str, bytes)):
        index = 0 if axis == "x" else 1
        if len(location) > index:
            pixel = _finite(location[index])
    else:
        pixel = _finite(location)
    if pixel is None:
        return None
    return {"value": float(value), "pixel": float(pixel)}


def parse_axis_ticks(raw_ticks: Any, axis: str) -> list[dict[str, float]]:
    if not isinstance(raw_ticks, Sequence) or isinstance(raw_ticks, (str, bytes)):
        return []
    ticks = [
        parsed
        for item in raw_ticks
        if (parsed := _parse_tick_item(item, axis)) is not None
    ]
    return sorted(ticks, key=lambda tick: (tick["pixel"], tick["value"]))


def _multiset_close(
    left: Sequence[float],
    right: Sequence[float],
    tolerance: float = PLACEHOLDER_TOLERANCE,
) -> bool:
    if len(left) != len(right) or not left:
        return False
    return all(
        abs(float(a) - float(b)) <= tolerance
        for a, b in zip(sorted(left), sorted(right))
    )


def _longest_monotonic_ticks(
    ticks: Sequence[Mapping[str, Any]],
    *,
    direction: int,
) -> list[Mapping[str, Any]]:
    ordered = sorted(ticks, key=lambda tick: (tick["pixel"], tick["value"]))
    if len(ordered) <= 1:
        return list(ordered)
    values = [float(tick["value"]) for tick in ordered]
    span = max(values) - min(values)
    tolerance = max(1e-9, 1e-6 * max(abs(span), max(abs(value) for value in values), 1.0))
    lengths = [1] * len(ordered)
    previous = [-1] * len(ordered)
    for current in range(len(ordered)):
        for candidate in range(current):
            delta = values[current] - values[candidate]
            monotonic = delta > tolerance if direction > 0 else delta < -tolerance
            if monotonic and lengths[candidate] + 1 > lengths[current]:
                lengths[current] = lengths[candidate] + 1
                previous[current] = candidate
    end = max(range(len(ordered)), key=lambda index: lengths[index])
    indices: list[int] = []
    while end >= 0:
        indices.append(end)
        end = previous[end]
    return [ordered[index] for index in reversed(indices)]


def audit_axis_ticks(
    ticks: Sequence[Mapping[str, Any]],
    axis_line: Sequence[float] | None,
) -> dict[str, Any]:
    """Separate numeric tick truth from pixel-coordinate placeholder endpoints."""
    tick_list = [dict(tick) for tick in ticks]
    values = [float(tick["value"]) for tick in tick_list]
    pixels = [float(tick["pixel"]) for tick in tick_list]
    blocking_reasons: list[str] = []
    if len(ticks) < 2:
        blocking_reasons.append("fewer_than_two_ticks")
    if len({round(value, 6) for value in values}) < 2:
        blocking_reasons.append("degenerate_tick_values")
    if len({round(pixel, 6) for pixel in pixels}) < 2:
        blocking_reasons.append("degenerate_tick_pixels")
    if _multiset_close(values, pixels):
        blocking_reasons.append("tick_values_match_pixel_coordinates")
    parsed_line = _parse_axis_line(axis_line)
    if parsed_line is not None:
        x0, y0, x1, y1 = parsed_line
        endpoints = [x0, x1] if abs(x1 - x0) >= abs(y1 - y0) else [y0, y1]
        if _multiset_close(values, endpoints):
            blocking_reasons.append("tick_values_match_axis_endpoints")

    usable_ticks: list[dict[str, Any]] = []
    excluded_ticks: list[dict[str, Any]] = []
    issues = list(blocking_reasons)
    if not blocking_reasons:
        increasing = _longest_monotonic_ticks(tick_list, direction=1)
        decreasing = _longest_monotonic_ticks(tick_list, direction=-1)
        cleaned = increasing if len(increasing) >= len(decreasing) else decreasing
        chosen_ids = {(float(tick["pixel"]), float(tick["value"])) for tick in cleaned}
        excluded_ticks = [
            dict(tick)
            for tick in tick_list
            if (float(tick["pixel"]), float(tick["value"])) not in chosen_ids
        ]
        if excluded_ticks:
            issues.append("nonmonotonic_tick_outliers_removed")
        if len(cleaned) < 2:
            blocking_reasons.append("fewer_than_two_monotonic_ticks")
            issues = sorted(set(issues + blocking_reasons))
        else:
            usable_ticks = [dict(tick) for tick in cleaned]
    return {
        "usable": not blocking_reasons,
        "issues": sorted(set(issues)),
        "tick_count": len(tick_list),
        "usable_tick_count": len(usable_ticks),
        "usable_ticks": usable_ticks,
        "excluded_ticks": excluded_ticks,
        "partial_endpoint_only": len(usable_ticks) == 2,
    }


def _predicted_axis_geometry(plot_box: Sequence[float] | None, shape: tuple[int, int]) -> dict[str, Any]:
    if not isinstance(plot_box, Sequence) or len(plot_box) < 4:
        return {"axes": {"x": None, "y": None}, "plot_box": None}
    x0, y0, x1, y1 = [float(item) for item in plot_box[:4]]
    height, width = shape
    x0 = max(0.0, min(float(width), x0))
    x1 = max(0.0, min(float(width), x1))
    y0 = max(0.0, min(float(height), y0))
    y1 = max(0.0, min(float(height), y1))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    box = [x0, y0, x1, y1]
    return {
        "axes": {
            "x": _axis_entry([x0, y1, x1, y1], "x", shape),
            "y": _axis_entry([x0, y0, x0, y1], "y", shape),
        },
        "plot_box": box if x1 > x0 and y1 > y0 else None,
    }


def _interval_iou(first: Sequence[float], second: Sequence[float]) -> float:
    intersection = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
    union = max(first[1], second[1]) - min(first[0], second[0])
    return float(intersection / union) if union > 0 else 0.0


def box_iou(first: Sequence[float] | None, second: Sequence[float] | None) -> float:
    if first is None or second is None:
        return 0.0
    x0 = max(float(first[0]), float(second[0]))
    y0 = max(float(first[1]), float(second[1]))
    x1 = min(float(first[2]), float(second[2]))
    y1 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_first = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    area_second = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    union = area_first + area_second - intersection
    return float(intersection / union) if union > 0 else 0.0


def _match_axis_geometry(
    truth: Mapping[str, Any] | None,
    predicted: Mapping[str, Any] | None,
    axis: str,
) -> dict[str, Any]:
    if truth is None:
        return {
            "truth_present": False,
            "prediction_present": predicted is not None,
            "matched": False,
            "span_iou": 0.0,
            "position_error_norm": 0.0,
        }
    if predicted is None:
        return {
            "truth_present": True,
            "prediction_present": False,
            "matched": False,
            "span_iou": 0.0,
            "position_error_norm": 1.0,
        }
    span_iou = _interval_iou(truth["span"], predicted["span"])
    dimension = max(1.0, float(truth["dimension"]))
    position_error = abs(float(predicted["position"]) - float(truth["position"])) / dimension
    tolerance_ratio = max(4.0 / dimension, 0.015)
    matched = span_iou >= 0.5 and position_error <= tolerance_ratio
    return {
        "truth_present": True,
        "prediction_present": True,
        "matched": bool(matched),
        "span_iou": float(span_iou),
        "position_error_norm": float(position_error),
    }


def match_ticks(
    truth_ticks: Sequence[Mapping[str, Any]],
    predicted_ticks: Sequence[Mapping[str, Any]],
    axis_span: float,
) -> dict[str, Any]:
    """Match final mapping ticks while preserving partial-annotation uncertainty."""
    truth = [
        (float(tick["value"]), float(tick["pixel"]))
        for tick in truth_ticks
    ]
    predicted = [
        (float(tick["value"]), float(tick["pixel"]))
        for tick in predicted_ticks
    ]
    if not truth:
        return {
            "truth_count": 0,
            "predicted_count": len(predicted),
            "matched": 0,
            "false_negatives": 0,
            "annotation_safe_false_positives": 0,
            "strict_false_positives": len(predicted),
            "unannotated_in_range": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "strict_f1": 0.0,
            "complete_f1": 0.0,
        }
    truth_values = [item[0] for item in truth]
    value_span = max(truth_values) - min(truth_values)
    value_tolerance = max(1e-6, 0.001 * max(value_span, 1.0))
    pixel_tolerance = max(5.0, 0.015 * max(float(axis_span), 1.0))
    candidates: list[tuple[float, int, int]] = []
    for truth_index, (truth_value, truth_pixel) in enumerate(truth):
        for predicted_index, (predicted_value, predicted_pixel) in enumerate(predicted):
            value_delta = abs(predicted_value - truth_value)
            pixel_delta = abs(predicted_pixel - truth_pixel)
            if value_delta <= value_tolerance and pixel_delta <= pixel_tolerance:
                score = value_delta / value_tolerance + pixel_delta / pixel_tolerance
                candidates.append((score, truth_index, predicted_index))
    used_truth: set[int] = set()
    used_predicted: set[int] = set()
    for _, truth_index, predicted_index in sorted(candidates):
        if truth_index in used_truth or predicted_index in used_predicted:
            continue
        used_truth.add(truth_index)
        used_predicted.add(predicted_index)
    matched = len(used_truth)
    unmatched_predicted = [
        predicted[index]
        for index in range(len(predicted))
        if index not in used_predicted
    ]
    lower = min(truth_values) - value_tolerance
    upper = max(truth_values) + value_tolerance
    unannotated_in_range = sum(
        1 for value, _ in unmatched_predicted if lower <= value <= upper
    )
    strict_false_positives = len(unmatched_predicted)
    annotation_safe_false_positives = strict_false_positives - unannotated_in_range
    false_negatives = len(truth) - matched
    precision_denominator = matched + annotation_safe_false_positives
    precision = matched / precision_denominator if precision_denominator else 0.0
    recall = matched / len(truth)
    f1_denominator = 2 * matched + false_negatives + annotation_safe_false_positives
    f1 = 2 * matched / f1_denominator if f1_denominator else 0.0
    strict_denominator = len(truth) + len(predicted)
    strict_f1 = 2 * matched / strict_denominator if strict_denominator else 0.0
    complete_f1 = strict_f1 if len(truth) >= 3 else 0.0
    return {
        "truth_count": len(truth),
        "predicted_count": len(predicted),
        "matched": matched,
        "false_negatives": false_negatives,
        "annotation_safe_false_positives": annotation_safe_false_positives,
        "strict_false_positives": strict_false_positives,
        "unannotated_in_range": unannotated_in_range,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "strict_f1": float(strict_f1),
        "complete_f1": float(complete_f1),
    }


def _mapping_payload(mapping: Any) -> dict[str, Any]:
    kind = str(getattr(mapping, "kind", "unavailable"))
    coefficients = [float(value) for value in getattr(mapping, "coefficients", (1.0, 0.0))]
    calibrated = bool(getattr(mapping, "calibrated", False)) and kind in {"linear", "log10"}
    ticks = [
        {"pixel": float(tick.pixel), "value": float(tick.value)}
        for tick in getattr(mapping, "ticks", ())
        if calibrated
    ]
    return {
        "kind": kind,
        "coefficients": coefficients,
        "calibrated": calibrated,
        "ticks": ticks,
    }


def _mapping_value(mapping: Mapping[str, Any], pixel: float) -> float | None:
    if not mapping.get("calibrated"):
        return None
    coefficients = list(mapping.get("coefficients") or [])
    if len(coefficients) < 2:
        return None
    value = coefficients[0] * float(pixel) + coefficients[1]
    if mapping.get("kind") == "log10":
        if not math.isfinite(value) or value < -300.0 or value > 300.0:
            return None
        value = 10.0 ** value
    return float(value) if math.isfinite(value) else None


def _calibration_errors(
    mapping: Mapping[str, Any],
    truth_ticks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(truth_ticks) < 2:
        return {
            "evaluated": False,
            "calibrated": bool(mapping.get("calibrated")),
            "errors": [],
            "normalized_errors": [],
        }
    values = [float(tick["value"]) for tick in truth_ticks]
    span = max(values) - min(values)
    if span <= 0 or not mapping.get("calibrated"):
        return {
            "evaluated": False,
            "calibrated": bool(mapping.get("calibrated")),
            "errors": [],
            "normalized_errors": [],
        }
    errors: list[float] = []
    normalized: list[float] = []
    for tick in truth_ticks:
        predicted = _mapping_value(mapping, float(tick["pixel"]))
        if predicted is None:
            continue
        error = abs(predicted - float(tick["value"]))
        errors.append(float(error))
        normalized.append(float(error / span))
    return {
        "evaluated": bool(normalized),
        "calibrated": bool(mapping.get("calibrated")),
        "errors": errors,
        "normalized_errors": normalized,
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def summarize_axis_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    axis_rows: list[tuple[str, Mapping[str, Any]]] = []
    tick_annotation_axes: list[tuple[str, Mapping[str, Any]]] = []
    valid_tick_axes: list[tuple[str, Mapping[str, Any]]] = []
    plot_ious: list[float] = []
    axis_span_ious: list[float] = []
    axis_position_errors: list[float] = []
    for row in rows:
        if row.get("truth_plot_box") is not None:
            plot_ious.append(float(row.get("plot_box_iou") or 0.0))
        for axis in ("x", "y"):
            axis_row = (row.get("axes") or {}).get(axis) or {}
            if axis_row.get("truth_present"):
                axis_rows.append((axis, axis_row))
                axis_span_ious.append(float(axis_row.get("span_iou") or 0.0))
                axis_position_errors.append(float(axis_row.get("position_error_norm") or 0.0))
            tick_audit = axis_row.get("tick_audit") or {}
            if axis_row.get("truth_present") or int(tick_audit.get("tick_count") or 0) > 0:
                tick_annotation_axes.append((axis, axis_row))
            if tick_audit.get("usable"):
                valid_tick_axes.append((axis, axis_row))

    truth_axes = len(axis_rows)
    predicted_axes = sum(1 for _, item in axis_rows if item.get("prediction_present"))
    matched_axes = sum(1 for _, item in axis_rows if item.get("matched"))

    def axis_f1(name: str | None = None) -> float:
        subset = [item for axis, item in axis_rows if name is None or axis == name]
        truth = len(subset)
        predicted = sum(1 for item in subset if item.get("prediction_present"))
        matched = sum(1 for item in subset if item.get("matched"))
        denominator = truth + predicted
        return 2.0 * matched / denominator if denominator else 0.0

    tick_truth_total = sum(
        int((item.get("tick_match") or {}).get("truth_count") or 0)
        for _, item in valid_tick_axes
    )
    tick_predicted_total = sum(
        int((item.get("tick_match") or {}).get("predicted_count") or 0)
        for _, item in valid_tick_axes
    )
    tick_matched = sum(
        int((item.get("tick_match") or {}).get("matched") or 0)
        for _, item in valid_tick_axes
    )
    tick_safe_fp = sum(
        int((item.get("tick_match") or {}).get("annotation_safe_false_positives") or 0)
        for _, item in valid_tick_axes
    )
    tick_unannotated = sum(
        int((item.get("tick_match") or {}).get("unannotated_in_range") or 0)
        for _, item in valid_tick_axes
    )
    tick_f1_denominator = 2 * tick_matched + (tick_truth_total - tick_matched) + tick_safe_fp
    tick_f1 = 2.0 * tick_matched / tick_f1_denominator if tick_f1_denominator else 0.0
    strict_denominator = tick_truth_total + tick_predicted_total
    strict_f1 = 2.0 * tick_matched / strict_denominator if strict_denominator else 0.0
    complete = [
        (axis, item)
        for axis, item in valid_tick_axes
        if int((item.get("tick_match") or {}).get("truth_count") or 0) >= 3
    ]
    complete_truth = sum(
        int((item.get("tick_match") or {}).get("truth_count") or 0)
        for _, item in complete
    )
    complete_predicted = sum(
        int((item.get("tick_match") or {}).get("predicted_count") or 0)
        for _, item in complete
    )
    complete_matched = sum(
        int((item.get("tick_match") or {}).get("matched") or 0)
        for _, item in complete
    )
    complete_denominator = complete_truth + complete_predicted
    complete_f1 = 2.0 * complete_matched / complete_denominator if complete_denominator else 0.0

    def tick_axis_metric(axis_name: str, key: str) -> float:
        subset = [item for axis, item in valid_tick_axes if axis == axis_name]
        truth = sum(int((item.get("tick_match") or {}).get("truth_count") or 0) for item in subset)
        predicted = sum(
            int((item.get("tick_match") or {}).get("predicted_count") or 0) for item in subset
        )
        matched = sum(int((item.get("tick_match") or {}).get("matched") or 0) for item in subset)
        safe_fp = sum(
            int((item.get("tick_match") or {}).get("annotation_safe_false_positives") or 0)
            for item in subset
        )
        if key == "precision":
            denominator = matched + safe_fp
            return matched / denominator if denominator else 0.0
        if key == "recall":
            return matched / truth if truth else 0.0
        denominator = 2 * matched + (truth - matched) + safe_fp
        return 2.0 * matched / denominator if denominator else 0.0

    metrics = {
        "axis_detection_precision": _safe_ratio(matched_axes, predicted_axes),
        "axis_detection_recall": _safe_ratio(matched_axes, truth_axes),
        "axis_detection_f1": axis_f1(),
        "x_axis_detection_f1": axis_f1("x"),
        "y_axis_detection_f1": axis_f1("y"),
        "plot_box_iou": float(np.mean(plot_ious)) if plot_ious else 0.0,
        "plot_box_iou_median": float(np.median(plot_ious)) if plot_ious else 0.0,
        "plot_box_iou_at_0_5_rate": _safe_ratio(sum(value >= 0.5 for value in plot_ious), len(plot_ious)),
        "plot_box_iou_at_0_75_rate": _safe_ratio(sum(value >= 0.75 for value in plot_ious), len(plot_ious)),
        "axis_span_iou_mean": float(np.mean(axis_span_ious)) if axis_span_ious else 0.0,
        "axis_position_error_norm_mean": (
            float(np.mean(axis_position_errors)) if axis_position_errors else 0.0
        ),
        "tick_detection_precision": _safe_ratio(tick_matched, tick_matched + tick_safe_fp),
        "tick_detection_recall": _safe_ratio(tick_matched, tick_truth_total),
        "tick_detection_f1": float(tick_f1),
        "tick_detection_strict_f1": float(strict_f1),
        "tick_detection_complete_f1": float(complete_f1),
        "tick_unannotated_prediction_rate": _safe_ratio(tick_unannotated, tick_predicted_total),
        "tick_truth_coverage": _safe_ratio(
            len(valid_tick_axes), len(tick_annotation_axes)
        ),
        "x_tick_truth_coverage": _safe_ratio(
            sum(axis == "x" for axis, _ in valid_tick_axes),
            sum(axis == "x" for axis, _ in tick_annotation_axes),
        ),
        "y_tick_truth_coverage": _safe_ratio(
            sum(axis == "y" for axis, _ in valid_tick_axes),
            sum(axis == "y" for axis, _ in tick_annotation_axes),
        ),
        "x_tick_detection_precision": tick_axis_metric("x", "precision"),
        "x_tick_detection_recall": tick_axis_metric("x", "recall"),
        "x_tick_detection_f1": tick_axis_metric("x", "f1"),
        "y_tick_detection_precision": tick_axis_metric("y", "precision"),
        "y_tick_detection_recall": tick_axis_metric("y", "recall"),
        "y_tick_detection_f1": tick_axis_metric("y", "f1"),
        "axis_truth_count": float(truth_axes),
        "axis_prediction_count": float(predicted_axes),
        "tick_axis_evaluated_count": float(len(valid_tick_axes)),
        "tick_truth_count": float(tick_truth_total),
        "tick_prediction_count": float(tick_predicted_total),
    }

    coordinate: dict[str, float] = {}
    for axis in ("x", "y"):
        valid_axis_rows = [
            item
            for axis_name, item in valid_tick_axes
            if axis_name == axis
        ]
        calibrated = [
            item
            for item in valid_axis_rows
            if (item.get("calibration") or {}).get("calibrated")
        ]
        normalized: list[float] = []
        raw_errors: list[float] = []
        for item in calibrated:
            errors = (item.get("calibration") or {}).get("normalized_errors") or []
            normalized.extend(float(value) for value in errors)
            raw_errors.extend(
                float(value)
                for value in (item.get("calibration") or {}).get("errors") or []
            )
        coordinate[f"{axis}_axis_calibrated_rate"] = _safe_ratio(
            len(calibrated), len(valid_axis_rows)
        )
        coordinate[f"{axis}_tick_error_mean_norm"] = (
            float(np.mean(normalized)) if normalized else 0.0
        )
        coordinate[f"{axis}_tick_error_median_norm"] = (
            float(np.median(normalized)) if normalized else 0.0
        )
        coordinate[f"{axis}_tick_error_rmse_norm"] = (
            float(np.sqrt(np.mean(np.square(normalized)))) if normalized else 0.0
        )
        coordinate[f"{axis}_tick_error_p90_norm"] = (
            float(np.percentile(normalized, 90)) if normalized else 0.0
        )
        coordinate[f"{axis}_tick_error_mean"] = (
            float(np.mean(raw_errors)) if raw_errors else 0.0
        )
        coordinate[f"{axis}_mapping_evaluated_axes"] = float(len(calibrated))
        coordinate[f"{axis}_tick_error_evaluated_count"] = float(len(normalized))

    return {**metrics, **coordinate}


def _predict_axis_box(
    image_path: Path,
    checkpoint: Path,
    confidence: float,
) -> dict[str, Any]:
    from matcurvs_patch.plottracer_adapter import predict_axis_boxes

    payload = predict_axis_boxes(
        str(image_path),
        str(checkpoint),
        confidence=float(confidence),
        device="cpu",
    )
    boxes = [
        box
        for box in payload.get("boxes") or []
        if isinstance(box, Mapping)
    ]
    if not boxes:
        return {
            "plot_box": None,
            "confidence": None,
            "axis_source": payload.get("axis_source"),
        }
    best = max(
        boxes,
        key=lambda box: float(box.get("confidence") or 0.0),
    )
    return {
        "plot_box": [
            float(best["x1"]),
            float(best["y1"]),
            float(best["x2"]),
            float(best["y2"]),
        ],
        "confidence": float(best.get("confidence") or 0.0),
        "axis_source": payload.get("axis_source"),
    }


def _build_ocr_bridge(
    *,
    service_socket: Path,
    timeout: int,
):
    from matcurvs_patch.official_pipeline import PaddleOCRCalibrationBridge

    python_path = os.environ.get("MATCURVS_PADDLE_PYTHON", "")
    return PaddleOCRCalibrationBridge(
        python_path=python_path,
        script_path=str(DEFAULT_OCR_SCRIPT),
        timeout=int(timeout),
        service_socket=str(service_socket),
    )


def _calibrate_from_box(image: np.ndarray, plot_box: Sequence[float] | None, bridge: Any) -> dict[str, Any]:
    if bridge is None or plot_box is None:
        return {
            "x": {"kind": "unavailable", "coefficients": [1.0, 0.0], "calibrated": False, "ticks": []},
            "y": {"kind": "unavailable", "coefficients": [1.0, 0.0], "calibrated": False, "ticks": []},
        }
    from matdeplot.schema import AxisDetection, Box

    x0, y0, x1, y1 = [float(value) for value in plot_box]
    axes = AxisDetection(
        x_axis=(x0, y1, x1, y1),
        y_axis=(x0, y0, x0, y1),
        plot_box=Box(x1=x0, y1=y0, x2=x1, y2=y1),
    )
    result = bridge.calibrate(image, axes)
    return {
        "x": _mapping_payload(result.x_mapping),
        "y": _mapping_payload(result.y_mapping),
    }


def evaluate_axis_calibration(
    *,
    dataset_dir: str | Path,
    split: str = "holdout",
    axis_checkpoint: str | Path = DEFAULT_AXIS_CHECKPOINT,
    axis_confidence: float = 0.5,
    ocr_service_socket: str | Path = DEFAULT_OCR_SOCKET,
    calibrate: bool = True,
    ocr_timeout: int = 120,
    gpu_integrity: str = "not_checked",
    seed: int = 0,
    command: str = "",
    warm_repeat: bool = False,
    verify_dataset: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    view = load_governed_dataset(
        dataset_dir,
        "axis_calibration",
        splits=(split,),
        verify_dataset=verify_dataset,
    )
    normalized_split = next(iter(view.rows_by_split))
    checkpoint = Path(axis_checkpoint)
    if not checkpoint.is_file():
        raise ModelOptimizationError(
            "axis_checkpoint_missing",
            f"axis checkpoint does not exist: {checkpoint}",
        )
    checkpoint_sha256 = sha256_file(checkpoint)
    socket_path = Path(ocr_service_socket)

    bridge = None
    if calibrate:
        if not socket_path.exists() and not os.environ.get("MATCURVS_PADDLE_PYTHON"):
            raise ModelOptimizationError(
                "ocr_calibration_service_unavailable",
                f"OCR service socket is unavailable: {socket_path}",
            )
        bridge = _build_ocr_bridge(
            service_socket=socket_path,
            timeout=ocr_timeout,
        )

    from matcurvs_patch.plottracer_adapter import warmup_axis_yolo_cpu

    warmup_started = time.perf_counter()
    warmup_axis_yolo_cpu(str(checkpoint))
    model_load_ms = (time.perf_counter() - warmup_started) * 1000.0

    rows: list[dict[str, Any]] = []
    cold_latencies: list[float] = []
    warm_latencies: list[float] = []
    for raw_row in view.records(normalized_split):
        image_path = view.image_path(raw_row)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ModelOptimizationError(
                "axis_evaluation_image_unreadable",
                f"could not read image: {image_path}",
            )
        shape = (int(image.shape[0]), int(image.shape[1]))
        annotation_path = view.normalized_annotation_path(raw_row)
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        truth_geometry = annotation_axis_geometry(annotation, shape)

        started = time.perf_counter()
        prediction = _predict_axis_box(image_path, checkpoint, axis_confidence)
        calibration_payload = _calibrate_from_box(image, prediction.get("plot_box"), bridge)
        cold_latency = (time.perf_counter() - started) * 1000.0
        cold_latencies.append(cold_latency)
        if warm_repeat:
            warm_started = time.perf_counter()
            _predict_axis_box(image_path, checkpoint, axis_confidence)
            _calibrate_from_box(image, prediction.get("plot_box"), bridge)
            warm_latencies.append((time.perf_counter() - warm_started) * 1000.0)

        predicted_geometry = _predicted_axis_geometry(prediction.get("plot_box"), shape)
        axes_payload: dict[str, Any] = {}
        for axis in ("x", "y"):
            truth_axis = truth_geometry["axes"][axis]
            predicted_axis = predicted_geometry["axes"][axis]
            geometry_match = _match_axis_geometry(truth_axis, predicted_axis, axis)
            axis_source = (truth_geometry.get("source") or {}).get(f"{axis}_axis_line")
            raw_truth_ticks = parse_axis_ticks(
                (truth_geometry.get("source") or {}).get(f"{axis}_ticks"),
                axis,
            )
            tick_audit = audit_axis_ticks(raw_truth_ticks, axis_source)
            truth_ticks = list(tick_audit.get("usable_ticks") or [])
            mapping = calibration_payload.get(axis) or {
                "kind": "unavailable",
                "coefficients": [1.0, 0.0],
                "calibrated": False,
                "ticks": [],
            }
            predicted_ticks = parse_axis_ticks(mapping.get("ticks"), axis)
            tick_match = match_ticks(
                truth_ticks,
                predicted_ticks,
                float(truth_axis["span"][1] - truth_axis["span"][0]) if truth_axis else 1.0,
            )
            calibration = _calibration_errors(
                mapping,
                truth_ticks,
            )
            axes_payload[axis] = {
                **geometry_match,
                "truth_axis": truth_axis,
                "predicted_axis": predicted_axis,
                "tick_audit": tick_audit,
                "tick_match": tick_match,
                "mapping_kind": mapping.get("kind"),
                "mapping_calibrated": bool(mapping.get("calibrated")),
                "calibration": calibration,
            }

        truth_box = truth_geometry.get("plot_box")
        predicted_box = predicted_geometry.get("plot_box")
        rows.append({
            "sample_id": str(raw_row["sample_id"]),
            "paper_id": str(raw_row.get("paper_id") or ""),
            "split": normalized_split,
            "frame_size": {"width": shape[1], "height": shape[0]},
            "difficulty_tags": list(raw_row.get("difficulty_tags") or []),
            "truth_plot_box": truth_box,
            "predicted_plot_box": predicted_box,
            "plot_box_iou": box_iou(truth_box, predicted_box),
            "axis_confidence": prediction.get("confidence"),
            "axis_source": prediction.get("axis_source"),
            "axes": axes_payload,
            "cold_latency_ms": cold_latency,
            "warm_latency_ms": warm_latencies[-1] if warm_repeat and warm_latencies else None,
        })

    axis_metrics = summarize_axis_rows(rows)
    coordinate_metric_names = {
        key
        for key in axis_metrics
        if key.endswith(("_calibrated_rate", "_norm", "_rmse_norm", "_p90_norm", "_mean"))
        and key.startswith(("x_", "y_"))
    }
    coordinate_metrics = {
        key: value for key, value in axis_metrics.items() if key in coordinate_metric_names
    }
    for axis in ("x", "y"):
        for key in (
            f"{axis}_mapping_evaluated_axes",
            f"{axis}_tick_error_evaluated_count",
        ):
            coordinate_metrics[key] = axis_metrics[key]
        axis_metrics.pop(key, None)

    data_keys = {
        "axis_truth_count",
        "axis_prediction_count",
        "tick_axis_evaluated_count",
        "tick_truth_count",
        "tick_prediction_count",
    }
    axis_calibration_metrics = {
        key: value
        for key, value in axis_metrics.items()
        if key not in data_keys and key not in coordinate_metrics
    }
    for key in data_keys:
        axis_calibration_metrics[key] = axis_metrics[key]

    excluded_tick_counts = {"x": 0, "y": 0}
    valid_tick_counts = {"x": 0, "y": 0}
    axis_line_counts = {"x": 0, "y": 0}
    for row in rows:
        for axis in ("x", "y"):
            axis_row = row["axes"][axis]
            if axis_row.get("truth_present"):
                axis_line_counts[axis] += 1
            if (axis_row.get("tick_audit") or {}).get("usable"):
                valid_tick_counts[axis] += 1
            elif axis_row.get("truth_present"):
                excluded_tick_counts[axis] += 1

    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for tag in row.get("difficulty_tags") or []:
            buckets.setdefault(str(tag), []).append(row)
    hard_subsets = {"all": summarize_axis_rows(rows)}
    for tag, subset in sorted(buckets.items()):
        hard_subsets[tag] = {"samples": len(subset), **summarize_axis_rows(subset)}

    evaluation_split = EVALUATION_SPLIT_NAMES[normalized_split]
    evaluation_id = (
        f"axis-calibration-axis_yolo-{checkpoint_sha256[:12]}-{view.dataset_id}-"
        f"{view.dataset_version}-{evaluation_split}-{view.sample_manifest_sha256[:12]}"
    )
    latency = {
        "cold_p50": float(np.percentile(cold_latencies, 50)) if cold_latencies else None,
        "cold_p95": float(np.percentile(cold_latencies, 95)) if cold_latencies else None,
        "warm_p50": float(np.percentile(warm_latencies, 50)) if warm_latencies else None,
        "warm_p95": float(np.percentile(warm_latencies, 95)) if warm_latencies else None,
    }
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
                "panels": len(rows),
                "papers": len({row["paper_id"] for row in rows if row["paper_id"]}),
                "truth_axis_lines": sum(axis_line_counts.values()),
                "valid_numeric_tick_axes": sum(valid_tick_counts.values()),
            },
        },
        "settings": {
            "mode": "not_applicable",
            "coordinate_space": "pixel",
            "scale": "native",
            "cache": "isolated",
            "seeds": [int(seed)],
            "code_commit": "working-tree",
            "axis_checkpoint": str(checkpoint.resolve()),
            "axis_checkpoint_sha256": checkpoint_sha256,
            "axis_confidence": float(axis_confidence),
            "axis_device": "cpu",
            "ocr_backend": "paddleocr_persistent_socket" if calibrate else "disabled",
            "ocr_service_socket": str(socket_path) if calibrate else None,
            "model_load_ms": float(model_load_ms),
        },
        "tasks": {
            "axis_calibration": {
                "status": "evaluated",
                "metrics": axis_calibration_metrics,
                "hard_subsets": hard_subsets,
                "coordinate_space": "pixel",
                "metric_unit": "ratio_or_pixel",
                "annotation_audit": {
                    "truth_axis_lines_by_axis": axis_line_counts,
                    "valid_numeric_tick_axes_by_axis": valid_tick_counts,
                    "excluded_untrusted_tick_axes_by_axis": excluded_tick_counts,
                    "policy": (
                        "Ticks whose numeric values equal pixel coordinates or axis-line "
                        "endpoints are treated as upstream placeholders, not physical truth. "
                        "Non-monotonic numeric outliers are removed from the scored tick view "
                        "without modifying the locked dataset. "
                        "Predictions inside an annotated numeric range but absent from a "
                        "partial annotation are not counted as false positives for the main "
                        "tick F1; strict_f1 treats them as false positives."
                    ),
                },
            },
            "coordinate_calibration": {
                "status": "evaluated",
                "metrics": coordinate_metrics,
                "metric_unit": "normalized_value_and_ratio",
                "metric_note": (
                    "Mapping error is measured at annotated physical tick pixels using the "
                    "production OCR mapping and normalized by each axis numeric span. "
                    "Axes without trustworthy numeric tick values are excluded rather than "
                    "filled with pixel-coordinate endpoints."
                ),
            },
        },
        "performance": {
            "gpu_integrity": gpu_integrity,
            "latency_ms": latency,
            "latency_note": (
                "Cold is the first end-to-end Axis YOLO plus OCR calibration call per panel; "
                "warm is a second call when warm_repeat is enabled. Axis YOLO runs on CPU."
            ),
        },
        "provenance": {
            "command": command or "evaluate_axis_calibration",
            "generated_at": utc_now_iso(),
            "checkpoint_path": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha256,
            "ocr_fallback_python_configured": bool(os.environ.get("MATCURVS_PADDLE_PYTHON")),
            "dataset_usage_snapshot": view.snapshot(),
        },
    }
    return report, rows, view.snapshot()
