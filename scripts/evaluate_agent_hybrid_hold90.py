#!/usr/bin/env python3
"""Evaluate the current Agent MatCurvs entrypoint on the locked L1 hold set.

The script calls the same ``extract_curves`` handler used by Agent image
routing twice per panel: once with fully automatic curve count and once with
the human-annotated curve count (oracle K).  Each call receives its own empty
cache namespace so neither run can warm the other.  The report separates
auto-K, axis calibration, legend coverage, pixel curve structure (LR/IoU) and
peaks/QA while retaining the historical oracle-K metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    os.environ.get(
        "MATCURVS_DATA_ROOT",
        str(ROOT / "data" / "matcurvs_l1"),
    )
)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mcp_servers.curve_tracking_utils import (  # noqa: E402
    ABLATION_RULES_ENV,
    EXPERIMENTAL_RULES,
    KNOWN_ABLATION_RULES,
    parse_disabled_rules,
    parse_enabled_experimental_rules,
)


RANGE_ALIGN_GRID_SIZE = 512


def _rasterize(points, shape, thickness=5):
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) < 2:
        return mask.astype(bool)
    arr = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(mask, [arr], False, 1, thickness, cv2.LINE_AA)
    return mask.astype(bool)


def _iou(a, b) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _match(gt, pred):
    if not gt or not pred:
        return [], 0.0
    matrix = np.asarray([[_iou(g, p) for p in pred] for g in gt])
    rows, cols = linear_sum_assignment(-matrix)
    values = [float(matrix[row, col]) for row, col in zip(rows, cols)]
    return values, float(np.mean(values)) if values else 0.0


def _panel_ids(hold_file: Path) -> list[str]:
    return [
        line.strip()
        for line in hold_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _cache_tree_file_count(root: Path) -> int:
    """Count files already present in a cache namespace before an evaluation call."""
    if not root.exists():
        return 0
    return sum(1 for path in root.rglob("*") if path.is_file())


def _semantic_cache_file(root: Path) -> Path:
    return root / "data/matcurvs_outputs/semantic_cache.json"


def _panel_output_id(run_id: str, panel_id: str) -> str:
    """生成不碰撞的评测输出名。

    hold90 中同一张多面板图片会共用前 16 位 SHA 前缀，旧命名会让后半部分
    面板覆盖前一个面板的 extraction.json / overlay。保留短前缀便于人工
    辨认，同时追加完整 ID 的短哈希，保证落盘路径唯一且可稳定复现。
    """
    panel_digest = hashlib.sha1(panel_id.encode("utf-8")).hexdigest()[:10]
    return f"{run_id}_{panel_id[:16]}_{panel_digest}"


def _ground_truth_points(annotation: dict[str, Any]) -> list[list[list[float]]]:
    curves: list[list[list[float]]] = []
    for line in annotation.get("lines", {}).values():
        points = [
            [float(point["pixel"][0]), float(point["pixel"][1])]
            for point in line.get("points", [])
            if isinstance(point, dict)
            and isinstance(point.get("pixel"), (list, tuple))
            and len(point["pixel"]) >= 2
        ]
        if len(points) >= 2:
            curves.append(points)
    return curves


def _ground_truth(annotation: dict[str, Any], shape: tuple[int, int]) -> list:
    masks = []
    for points in _ground_truth_points(annotation):
        masks.append(_rasterize(points, shape))
    return masks


def _prediction_points(result: dict[str, Any]) -> list[list[list[float]]]:
    curves: list[list[list[float]]] = []
    for curve in result.get("curves") or []:
        if not isinstance(curve, dict):
            continue
        raw_points = (
            curve.get("pixel_points")
            or curve.get("pixel_coordinates")
            or curve.get("points")
            or []
        )
        points: list[list[float]] = []
        for point in raw_points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError):
                continue
            if np.isfinite(x) and np.isfinite(y):
                points.append([x, y])
        if len(points) < 2:
            continue
        curves.append(points)
    return curves


def _prediction_masks(result: dict[str, Any], shape: tuple[int, int]) -> list:
    masks = []
    for points in _prediction_points(result):
        masks.append(_rasterize(points, shape))
    return masks


def _coerce_plot_frame(
    candidate: Any,
    shape: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """Convert a plot-frame candidate to source-image pixel coordinates."""
    if not isinstance(candidate, (list, tuple)) or len(candidate) < 4:
        return None
    try:
        values = [float(value) for value in candidate[:4]]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(value) for value in values):
        return None
    height, width = int(shape[0]), int(shape[1])
    if max(abs(value) for value in values) <= 1.5:
        x0, y0, x1, y1 = values
        values = [
            x0 * max(1, width - 1),
            y0 * max(1, height - 1),
            x1 * max(1, width - 1),
            y1 * max(1, height - 1),
        ]
    x0, y0, x1, y1 = values
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    if right - left < 2.0 or bottom - top < 2.0:
        return None
    # Reject coordinates from a different image/PDF page rather than silently
    # producing a meaningless normalized grid.
    if (
        left < -0.35 * width
        or right > 1.35 * width
        or top < -0.35 * height
        or bottom > 1.35 * height
    ):
        return None
    return (left, top, right, bottom)


def _tick_locations(raw_ticks: Any, axis: str) -> list[float]:
    locations: list[float] = []
    for item in raw_ticks or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        location = item[1]
        try:
            if isinstance(location, dict):
                value = float(
                    location.get("pixel_x" if axis == "x" else "pixel_y")
                )
            elif isinstance(location, (list, tuple)) and len(location) >= 2:
                value = float(location[0] if axis == "x" else location[1])
            else:
                value = float(location)
        except (TypeError, ValueError, IndexError):
            continue
        if np.isfinite(value):
            locations.append(value)
    return locations


def _frame_from_annotation(
    annotation: dict[str, Any],
    shape: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """Resolve the annotated plotting rectangle without tick-label padding.

    Annotation tick coordinates are OCR/mark centres and can sit outside the
    plotted rectangle (for example, the y=0 label may be below the x-axis).
    Axis lines are therefore the primary geometry.  Tick locations are used
    only along their own axis when the corresponding line is absent or too
    short to be a real spine.  This keeps the range-aligned metric anchored
    to one stable plotting rectangle instead of arbitrary label margins.
    """
    axis_detection = annotation.get("axis_detection") or {}
    if not isinstance(axis_detection, dict):
        return None
    height, width = int(shape[0]), int(shape[1])

    def parse_line(key: str, *, horizontal: bool) -> tuple[float, float] | None:
        line = axis_detection.get(key)
        if not isinstance(line, (list, tuple)) or len(line) < 4:
            return None
        try:
            x0, y0, x1, y1 = (float(value) for value in line[:4])
        except (TypeError, ValueError):
            return None
        if not all(np.isfinite(value) for value in (x0, y0, x1, y1)):
            return None
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        # A horizontal spine must mostly run in x; a vertical spine must mostly
        # run in y.  This rejects OCR fragments or tiny diagonal artefacts.
        if horizontal and dy > max(3.0, 0.15 * max(dx, 1e-9)):
            return None
        if not horizontal and dx > max(3.0, 0.15 * max(dy, 1e-9)):
            return None
        return (min(x0, x1), max(x0, x1)) if horizontal else (min(y0, y1), max(y0, y1))

    x_ticks: list[float] = []
    y_ticks: list[float] = []
    for axis in ("x", "y"):
        raw_ticks = axis_detection.get(f"{axis}_ticks") or []
        selected = axis_detection.get(f"{axis}_ticks_selected")
        ticks = raw_ticks
        if isinstance(selected, list) and selected:
            ticks = [
                raw_ticks[index]
                for index in selected
                if isinstance(index, int) and 0 <= index < len(raw_ticks)
            ]
        locations = _tick_locations(ticks, axis)
        if axis == "x":
            x_ticks = locations
        else:
            y_ticks = locations

    def plausible_line(
        span: tuple[float, float] | None,
        dimension: int,
        tick_values: list[float],
    ) -> tuple[float, float] | None:
        if span is None:
            return None
        line_span = span[1] - span[0]
        tick_span = (
            max(tick_values) - min(tick_values)
            if len(tick_values) >= 2
            else 0.0
        )
        if line_span < 8.0:
            return None
        # A spine covering at least 5% of the image is plausible on its own;
        # this avoids letting one bad OCR tick invalidate a long clean axis.
        # For small embedded panels, accept a shorter spine only when ticks
        # independently corroborate most of its extent.
        if line_span >= max(8.0, 0.05 * dimension):
            return span
        if tick_span >= 8.0 and line_span >= 0.5 * tick_span:
            return span
        return None

    x_line = plausible_line(
        parse_line("x_axis_line", horizontal=True),
        width,
        x_ticks,
    )
    y_line = plausible_line(
        parse_line("y_axis_line", horizontal=False),
        height,
        y_ticks,
    )
    x_span = x_line
    if x_span is None and len(x_ticks) >= 2:
        x_span = (min(x_ticks), max(x_ticks))
    y_span = y_line
    if y_span is None and len(y_ticks) >= 2:
        y_span = (min(y_ticks), max(y_ticks))
    if x_span is None or y_span is None:
        return None
    return _coerce_plot_frame(
        [x_span[0], y_span[0], x_span[1], y_span[1]],
        shape,
    )


def _resolve_range_alignment_frame(
    annotation: dict[str, Any],
    result: dict[str, Any],
    shape: tuple[int, int],
) -> tuple[tuple[float, float, float, float], str]:
    """Choose one plot frame shared by ground truth and prediction."""
    annotation_frame = _frame_from_annotation(annotation, shape)
    if annotation_frame is not None:
        return annotation_frame, "annotation_axis_detection_xy_lines"

    payload = (
        result.get("result")
        if isinstance(result.get("result"), dict)
        and not result.get("curves")
        else result
    )
    payload = payload if isinstance(payload, dict) else {}
    calibration = payload.get("calibration") if isinstance(
        payload.get("calibration"), dict
    ) else {}
    calibration_axis = calibration.get("axis_detection") if isinstance(
        calibration.get("axis_detection"), dict
    ) else {}
    result_axis = payload.get("axis_detection") if isinstance(
        payload.get("axis_detection"), dict
    ) else {}
    candidates = (
        (
            calibration_axis.get("plot_area"),
            "result_calibration_axis_detection_plot_area",
        ),
        (calibration.get("plot_area"), "result_calibration_plot_area"),
        (result_axis.get("plot_area"), "result_axis_detection_plot_area"),
        (payload.get("plot_area"), "result_plot_area"),
    )
    for candidate, source in candidates:
        frame = _coerce_plot_frame(candidate, shape)
        if frame is not None:
            return frame, source
    height, width = int(shape[0]), int(shape[1])
    return (
        (0.0, 0.0, float(max(1, width - 1)), float(max(1, height - 1))),
        "image_fallback",
    )


def _points_relative_to_frame(
    points: list[list[float]],
    frame: tuple[float, float, float, float],
    *,
    grid_size: int = RANGE_ALIGN_GRID_SIZE,
) -> list[list[float]]:
    left, top, right, bottom = frame
    width = max(1e-9, float(right - left))
    height = max(1e-9, float(bottom - top))
    scale = float(max(1, int(grid_size) - 1))
    return [
        [
            (float(point[0]) - left) / width * scale,
            (float(point[1]) - top) / height * scale,
        ]
        for point in points
    ]


def _range_aligned_evaluation(
    gt_points: list[list[list[float]]],
    pred_points: list[list[list[float]]],
    annotation: dict[str, Any],
    result: dict[str, Any],
    shape: tuple[int, int],
    *,
    grid_size: int = RANGE_ALIGN_GRID_SIZE,
) -> dict[str, Any]:
    """Compare curves after projecting both sets into one plot-frame grid.

    This metric removes the absolute position/margin of the plot inside the
    screenshot by mapping the shared source plot frame to a fixed 512x512
    raster.  It measures curve structure consistency only; it is not a
    physical coordinate-accuracy metric.
    """
    frame, frame_source = _resolve_range_alignment_frame(
        annotation,
        result,
        shape,
    )
    grid_shape = (int(grid_size), int(grid_size))
    gt_masks = [
        _rasterize(_points_relative_to_frame(points, frame, grid_size=grid_size), grid_shape)
        for points in gt_points
    ]
    pred_masks = [
        _rasterize(_points_relative_to_frame(points, frame, grid_size=grid_size), grid_shape)
        for points in pred_points
    ]
    matched, mean_iou = _match(gt_masks, pred_masks)
    matched_counts = {
        "lr05": sum(value >= 0.5 for value in matched),
        "lr06": sum(value >= 0.6 for value in matched),
        "lr07": sum(value >= 0.7 for value in matched),
    }
    n_gt = len(gt_masks)
    return {
        "range_aligned_n_pred": len(pred_masks),
        "range_aligned_matched_ious": matched,
        "range_aligned_matched_counts": matched_counts,
        "range_aligned_lr05": matched_counts["lr05"] / n_gt if n_gt else 0.0,
        "range_aligned_lr06": matched_counts["lr06"] / n_gt if n_gt else 0.0,
        "range_aligned_lr07": matched_counts["lr07"] / n_gt if n_gt else 0.0,
        "range_aligned_mean_matched_iou": mean_iou,
        "range_aligned_frame": [round(float(value), 3) for value in frame],
        "range_aligned_frame_source": frame_source,
        "range_aligned_grid_shape": list(grid_shape),
        "range_aligned_rail_thickness_px": 5,
    }


def _empty_range_aligned_fields() -> dict[str, Any]:
    return {
        "range_aligned_n_pred": 0,
        "range_aligned_matched_ious": [],
        "range_aligned_matched_counts": {"lr05": 0, "lr06": 0, "lr07": 0},
        "range_aligned_lr05": 0.0,
        "range_aligned_lr06": 0.0,
        "range_aligned_lr07": 0.0,
        "range_aligned_mean_matched_iou": 0.0,
        "range_aligned_frame": [],
        "range_aligned_frame_source": "not_evaluated",
    }


def _load_result_calibration(result: dict[str, Any]) -> dict[str, Any]:
    """读取曲线结果里的坐标标定信息；必要时回查本次生成的 extraction.json。"""
    calibration = result.get("calibration")
    if isinstance(calibration, dict) and calibration:
        return calibration
    extraction_file = result.get("extraction_file")
    if not extraction_file and result.get("output_dir"):
        extraction_file = str(Path(str(result["output_dir"])) / "extraction.json")
    if extraction_file:
        path = Path(str(extraction_file))
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                found = payload.get("calibration")
                if isinstance(found, dict):
                    return found
            except (OSError, ValueError, TypeError):
                pass
    return {}


def _mapping_value(mapping: dict[str, Any], pixel: float) -> float | None:
    """把像素坐标代入标定映射，兼容线性轴和 log10 轴。"""
    coefficients = mapping.get("coefficients")
    if not isinstance(coefficients, (list, tuple)) or len(coefficients) < 2:
        return None
    try:
        slope, intercept = float(coefficients[0]), float(coefficients[1])
        if not (np.isfinite(slope) and np.isfinite(intercept)):
            return None
        transformed = slope * float(pixel) + intercept
        value = 10.0 ** transformed if mapping.get("kind") == "log10" else transformed
        return float(value) if np.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _axis_fit_against_annotation(
    annotation: dict[str, Any],
    calibration: dict[str, Any],
    axis: str,
) -> dict[str, Any]:
    """用标注刻度评估当前标定映射的坐标拟合误差。"""
    axis_detection = annotation.get("axis_detection") or {}
    raw_ticks = axis_detection.get(f"{axis}_ticks") or []
    selected = axis_detection.get(f"{axis}_ticks_selected")
    if isinstance(selected, list) and selected:
        ticks = []
        for index in selected:
            if isinstance(index, int) and 0 <= index < len(raw_ticks):
                ticks.append(raw_ticks[index])
    else:
        ticks = list(raw_ticks)
    observations: list[tuple[float, float]] = []
    for item in ticks:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            true_value = float(item[0])
            location = item[1]
            if isinstance(location, dict):
                pixel = float(location.get("pixel_x" if axis == "x" else "pixel_y"))
            elif isinstance(location, (list, tuple)) and location:
                pixel = float(location[0] if axis == "x" else location[1])
            else:
                pixel = float(location)
            if np.isfinite(true_value) and np.isfinite(pixel):
                observations.append((true_value, pixel))
        except (TypeError, ValueError, IndexError):
            continue
    mapping = calibration.get(axis) or {}
    coefficients = mapping.get("coefficients") if isinstance(mapping, dict) else None
    common = {
        "gt_tick_count": len(observations),
        "mapping_present": bool(
            isinstance(coefficients, (list, tuple)) and len(coefficients) >= 2
        ),
        "mapping_kind": mapping.get("kind") if isinstance(mapping, dict) else None,
        "mapping_coefficients": (
            [float(value) for value in coefficients[:2]]
            if isinstance(coefficients, (list, tuple)) and len(coefficients) >= 2
            else None
        ),
    }
    if len(observations) < 2 or not common["mapping_present"]:
        return common
    true_values = [item[0] for item in observations]
    span = max(true_values) - min(true_values)
    if span <= 0:
        return common
    errors = []
    for true_value, pixel in observations:
        predicted = _mapping_value(mapping, pixel)
        if predicted is not None:
            errors.append(abs(predicted - true_value))
    if not errors:
        return common
    normalized = [error / span for error in errors]
    common.update({
        "tick_error_median_abs": float(np.median(errors)),
        "tick_error_mean_norm": float(np.mean(normalized)),
        "tick_error_median_norm": float(np.median(normalized)),
        "tick_error_max_norm": float(np.max(normalized)),
        "fit_evaluated": True,
    })
    return common


def _coordinate_record(
    result: dict[str, Any],
    annotation: dict[str, Any],
) -> dict[str, Any]:
    """提取需要落盘的坐标空间、轴标定和拟合质量字段。"""
    calibration = _load_result_calibration(result)
    x_quality = calibration.get("x_quality") or {}
    y_quality = calibration.get("y_quality") or {}
    diagnostics = calibration.get("diagnostics") or {}
    x_diagnostics = diagnostics.get("x") or {}
    y_diagnostics = diagnostics.get("y") or {}
    provenance = result.get("provenance") or {}
    return {
        "coordinate_space": (
            result.get("coordinate_space")
            or calibration.get("coordinate_space")
        ),
        "x_axis_calibrated": calibration.get("x_axis_calibrated"),
        "y_axis_calibrated": calibration.get("y_axis_calibrated"),
        "ocr_backend": calibration.get("ocr_backend"),
        "calibration_confidence": calibration.get("calibration_confidence"),
        "calibration_method": calibration.get("method"),
        "x_quality_confidence": x_quality.get("confidence"),
        "x_quality_tick_count": x_quality.get("tick_count"),
        "x_quality_residual": x_quality.get("normalized_residual"),
        "x_quality_reasons": x_quality.get("reasons"),
        "y_quality_confidence": y_quality.get("confidence"),
        "y_quality_tick_count": y_quality.get("tick_count"),
        "y_quality_reasons": y_quality.get("reasons"),
        "x_tick_range": calibration.get("x_tick_range"),
        "x_extent_range": calibration.get("x_extent_range"),
        "x_direction": calibration.get("x_direction"),
        "x_endpoint_recovery": calibration.get("x_endpoint_recovery"),
        "synthetic_ticks_used": bool(
            calibration.get("synthetic_ticks_used")
            or x_diagnostics.get("synthetic_ticks_used")
            or y_diagnostics.get("synthetic_ticks_used")
        ),
        "x_selected_method": x_diagnostics.get("selected_method"),
        "y_selected_method": y_diagnostics.get("selected_method"),
        "review_required": result.get("review_required"),
        "degradation_reasons": result.get("degradation_reasons"),
        "semantic_version": provenance.get("semantic_version"),
        "calibration_version": provenance.get("calibration_version"),
        "coordinate_fit_x": _axis_fit_against_annotation(
            annotation,
            calibration,
            "x",
        ),
        "coordinate_fit_y": _axis_fit_against_annotation(
            annotation,
            calibration,
            "y",
        ),
    }


def _legend_record(
    result: dict[str, Any],
    annotation: dict[str, Any],
) -> dict[str, Any]:
    """Collect label observations; hold90 has pixel GT but usually no legend GT."""
    gt_labels: list[str] = []
    for key, line in (annotation.get("lines") or {}).items():
        if not isinstance(line, dict):
            continue
        label = str(line.get("label") or line.get("name") or "").strip()
        if label and not re.fullmatch(r"line[_ -]?\d+", label, re.I):
            gt_labels.append(label)
    for label in annotation.get("labels") or []:
        text = str(label or "").strip()
        if text and text not in gt_labels:
            gt_labels.append(text)
    semantic = result.get("semantic_context") or {}
    if not isinstance(semantic, dict):
        semantic = {}
    predicted_labels = [
        str(item).strip()
        for item in (semantic.get("series_labels") or semantic.get("labels") or [])
        if str(item).strip()
    ]
    bindings = [item for item in semantic.get("series_bindings") or [] if isinstance(item, dict)]
    bound = {
        int(item.get("curve_index"))
        for item in bindings
        if isinstance(item.get("curve_index"), (int, float))
        and int(item.get("curve_index")) >= 1
        and str(item.get("series") or item.get("label") or item.get("raw_text") or "").strip()
    }
    confidences = []
    for item in bindings:
        try:
            confidences.append(float(item.get("binding_confidence") or item.get("confidence")))
        except (TypeError, ValueError):
            continue
    curve_count = len(result.get("curves") or [])
    return {
        "gt_labels": gt_labels,
        "gt_label_count": len(gt_labels),
        "predicted_label_count": len(predicted_labels),
        "binding_count": len(bindings),
        "bound_curve_count": len(bound),
        "binding_coverage": len(bound) / curve_count if curve_count else None,
        "mean_binding_confidence": (
            sum(confidences) / len(confidences) if confidences else None
        ),
    }


def _peak_observation_record(
    result: dict[str, Any],
    annotation: dict[str, Any],
) -> dict[str, Any]:
    peak_analysis = [
        item for item in result.get("peak_analysis") or [] if isinstance(item, dict)
    ]
    peak_count = sum(
        len(item.get("peaks") or [])
        for item in peak_analysis
        if isinstance(item.get("peaks"), list)
    )
    annotation_peaks = annotation.get("peaks") or annotation.get("qa") or []
    return {
        "peak_output_available": bool(peak_analysis),
        "peak_analysis_series_count": len(peak_analysis),
        "detected_peak_count": peak_count,
        "annotation_qa_or_peak_count": len(annotation_peaks),
        "annotation_qa_or_peak_available": bool(annotation_peaks),
    }


def _tracking_rule_activity_record(result: dict[str, Any]) -> dict[str, Any]:
    """Collect rule-trigger evidence alongside the accuracy metrics.

    An ablation profile can be numerically identical to the current profile
    for two very different reasons: the rule had no gain, or the Hold90 route
    never exercised that rule.  Recording explicit trigger counts prevents a
    dormant Rietveld-only rule from being misreported as a validated general
    improvement.
    """
    curves = [
        curve for curve in (result.get("curves") or [])
        if isinstance(curve, dict)
    ]
    assignment_methods: dict[str, int] = {}
    ablation_paths: dict[str, int] = {}
    occlusion_bridge_curves = 0
    occlusion_bridges = 0
    tangent_repair_curves = 0
    tangent_repairs = 0
    endpoint_recovery_curves = 0
    endpoint_recovery_applied_curves = 0
    steep_densification_checked_curves = 0
    steep_densification_applied_curves = 0
    steep_segment_gaps_checked = 0
    steep_segment_gaps_densified = 0
    steep_segment_inserted_points = 0
    connection_model_curves = 0
    global_cluster_assignment_curves = 0
    shared_assignment_curves = 0
    for curve in curves:
        bridges = [
            item for item in (curve.get("occlusion_bridges") or [])
            if isinstance(item, dict)
        ]
        repairs = [
            item for item in (curve.get("tangent_identity_repairs") or [])
            if isinstance(item, dict)
        ]
        if bridges:
            occlusion_bridge_curves += 1
            occlusion_bridges += len(bridges)
        if repairs:
            tangent_repair_curves += 1
            tangent_repairs += len(repairs)
        endpoint = curve.get("endpoint_recovery")
        if isinstance(endpoint, dict) and endpoint:
            endpoint_recovery_curves += 1
            applied = any(
                bool((endpoint.get(side) or {}).get("applied"))
                for side in ("front", "back")
                if isinstance(endpoint.get(side), dict)
            )
            if applied:
                endpoint_recovery_applied_curves += 1
        steep = curve.get("steep_segment_densification")
        if isinstance(steep, dict) and steep:
            steep_densification_checked_curves += 1
            if steep.get("applied"):
                steep_densification_applied_curves += 1
            steep_segment_gaps_checked += int(
                steep.get("gaps_checked") or 0
            )
            steep_segment_gaps_densified += int(
                steep.get("gaps_densified") or 0
            )
            steep_segment_inserted_points += int(
                steep.get("inserted_points") or 0
            )
        assignment = curve.get("tracking_assignment")
        if isinstance(assignment, dict) and assignment:
            method = str(assignment.get("method") or "unknown")
            assignment_methods[method] = assignment_methods.get(method, 0) + 1
            if method == "hungarian_velocity_with_shared_crossing":
                global_cluster_assignment_curves += 1
            if assignment.get("shared_assignment_used"):
                shared_assignment_curves += 1
            ablation = str(assignment.get("ablation_path") or "").strip()
            if ablation:
                ablation_paths[ablation] = ablation_paths.get(ablation, 0) + 1
            if assignment.get("connection_model_used"):
                connection_model_curves += 1
    return {
        "schema_version": "mat-ai/tracking-rule-activity/v1",
        "curves": len(curves),
        "occlusion_bridge_curves": occlusion_bridge_curves,
        "occlusion_bridges": occlusion_bridges,
        "tangent_repair_curves": tangent_repair_curves,
        "tangent_repairs": tangent_repairs,
        "endpoint_recovery_curves": endpoint_recovery_curves,
        "endpoint_recovery_applied_curves": endpoint_recovery_applied_curves,
        "steep_densification_checked_curves": steep_densification_checked_curves,
        "steep_densification_applied_curves": steep_densification_applied_curves,
        "steep_segment_gaps_checked": steep_segment_gaps_checked,
        "steep_segment_gaps_densified": steep_segment_gaps_densified,
        "steep_segment_inserted_points": steep_segment_inserted_points,
        "connection_model_curves": connection_model_curves,
        "global_cluster_assignment_curves": global_cluster_assignment_curves,
        "shared_assignment_curves": shared_assignment_curves,
        "assignment_methods": dict(sorted(assignment_methods.items())),
        "ablation_paths": dict(sorted(ablation_paths.items())),
    }


def _tracking_rule_activity_summary(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate rule-trigger evidence over successful Hold90 panels."""
    fields = (
        "curves",
        "occlusion_bridge_curves",
        "occlusion_bridges",
        "tangent_repair_curves",
        "tangent_repairs",
        "endpoint_recovery_curves",
        "endpoint_recovery_applied_curves",
        "steep_densification_checked_curves",
        "steep_densification_applied_curves",
        "steep_segment_gaps_checked",
        "steep_segment_gaps_densified",
        "steep_segment_inserted_points",
        "connection_model_curves",
        "global_cluster_assignment_curves",
        "shared_assignment_curves",
    )
    totals = {field: 0 for field in fields}
    assignment_methods: dict[str, int] = {}
    ablation_paths: dict[str, int] = {}
    panels_with_activity = 0
    for record in records:
        if not isinstance(record, dict) or record.get("error"):
            continue
        activity = record.get("tracking_rule_activity")
        if not isinstance(activity, dict):
            continue
        for field in fields:
            try:
                totals[field] += int(activity.get(field) or 0)
            except (TypeError, ValueError):
                continue
        for target, key in (
            (assignment_methods, "assignment_methods"),
            (ablation_paths, "ablation_paths"),
        ):
            values = activity.get(key)
            if not isinstance(values, dict):
                continue
            for name, count in values.items():
                try:
                    target[str(name)] = target.get(str(name), 0) + int(count)
                except (TypeError, ValueError):
                    continue
        active = any(
            int(activity.get(field) or 0) > 0
            for field in (
                "occlusion_bridges",
                "tangent_repairs",
                "endpoint_recovery_applied_curves",
                "steep_segment_gaps_densified",
                "connection_model_curves",
                "global_cluster_assignment_curves",
            )
        ) or bool(activity.get("ablation_paths"))
        panels_with_activity += int(active)
    return {
        "schema_version": "mat-ai/tracking-rule-activity-summary/v1",
        "panels_with_activity": panels_with_activity,
        **totals,
        "assignment_methods": dict(sorted(assignment_methods.items())),
        "ablation_paths": dict(sorted(ablation_paths.items())),
        "note": (
            "Counts describe rule execution on the evaluated routes, not "
            "correctness. A zero count means the rule was not exercised."
        ),
    }


def _auto_k_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    runs = [
        record.get("auto_k_run")
        for record in records
        if isinstance(record.get("auto_k_run"), dict)
    ]
    if not runs:
        return {
            "status": "not_applicable",
            "metrics": {
                "panels_evaluated": 0,
                "oracle_k_panels": sum(record.get("n_gt") is not None for record in records),
            },
            "limitations": ["本次运行以 --no-auto-k 跳过自动曲线数评估；oracle-K 结果不能冒充自动 K。"],
        }
    evaluated = [item for item in runs if item.get("n_gt") is not None]
    exact = sum(bool(item.get("exact_count")) for item in evaluated)
    errors = [int(item.get("abs_count_error") or 0) for item in evaluated]
    successful = sum(not item.get("error") for item in evaluated)
    arbiter_sources: dict[str, int] = {}
    resolution_sources: dict[str, int] = {}
    arbiter_overrides = 0
    for item in evaluated:
        arbiter_source = str(item.get("auto_k_arbiter_source") or "")
        if arbiter_source:
            arbiter_sources[arbiter_source] = (
                arbiter_sources.get(arbiter_source, 0) + 1
            )
        resolution_source = str(item.get("count_resolution_source") or "")
        if resolution_source:
            resolution_sources[resolution_source] = (
                resolution_sources.get(resolution_source, 0) + 1
            )
            if resolution_source == "evidence_arbitrated_auto_k":
                arbiter_overrides += 1
    # ##20261220 qing.zhou [PROJECT-ONLY] [EVALUATION] [BUGFIX]
    # ``semantic_cache_hit`` can be true inside one extract_curves call because
    # the semantic preflight writes the isolated namespace and a later stage
    # reads that same fresh result back.  That is request-local reuse, not a
    # warm-cache hit.  Count only old trajectory cache hits or a namespace that
    # already contained files before the call.  Keep the request-local count in
    # the report so the behavior remains visible and auditable.
    trajectory_cache_hits = sum(
        bool(item.get("trajectory_cache_hit")) for item in evaluated
    )
    preexisting_cache_panels = sum(
        int(item.get("preexisting_cache_file_count") or 0) > 0
        for item in evaluated
    )
    cache_hits = trajectory_cache_hits + preexisting_cache_panels
    request_local_semantic_reuses = sum(
        bool(item.get("semantic_cache_hit")) for item in evaluated
    )
    isolated_namespaces_verified = sum(
        bool(item.get("cold_cache_namespace_verified")) for item in evaluated
    )
    total_gt = sum(int(item.get("n_gt") or 0) for item in evaluated)
    range_matched = {
        key: sum(
            int((item.get("range_aligned_matched_counts") or {}).get(key, 0))
            for item in evaluated
        )
        for key in ("lr05", "lr06", "lr07")
    }
    return {
        "status": "evaluated" if evaluated else "unavailable",
        "metrics": {
            "panels_evaluated": len(evaluated),
            "panels_successful": successful,
            "exact_count": exact,
            "panel_accuracy": exact / len(evaluated) if evaluated else None,
            "mean_abs_count_error": sum(errors) / len(errors) if errors else None,
            "arbiter_evaluated_panels": sum(arbiter_sources.values()),
            "arbiter_sources": dict(sorted(arbiter_sources.items())),
            "resolution_sources": dict(sorted(resolution_sources.items())),
            "arbiter_overrides": arbiter_overrides,
            "cache_hit_panels": cache_hits,
            "trajectory_cache_hits": trajectory_cache_hits,
            "preexisting_cache_panels": preexisting_cache_panels,
            "request_local_semantic_reuses": request_local_semantic_reuses,
            "isolated_cache_namespaces_verified": isolated_namespaces_verified,
            "cold_cache_verified": (
                bool(evaluated)
                and cache_hits == 0
                and isolated_namespaces_verified == len(evaluated)
            ),
            "range_aligned_lr05": (
                sum(float(item.get("range_aligned_lr05") or 0.0) for item in evaluated)
                / len(evaluated)
                if evaluated else 0.0
            ),
            "range_aligned_lr06": (
                sum(float(item.get("range_aligned_lr06") or 0.0) for item in evaluated)
                / len(evaluated)
                if evaluated else 0.0
            ),
            "range_aligned_lr07": (
                sum(float(item.get("range_aligned_lr07") or 0.0) for item in evaluated)
                / len(evaluated)
                if evaluated else 0.0
            ),
            "range_aligned_curve_weighted_lr05": (
                range_matched["lr05"] / total_gt if total_gt else 0.0
            ),
            "range_aligned_curve_weighted_lr06": (
                range_matched["lr06"] / total_gt if total_gt else 0.0
            ),
            "range_aligned_curve_weighted_lr07": (
                range_matched["lr07"] / total_gt if total_gt else 0.0
            ),
            "range_aligned_mean_matched_iou": (
                sum(
                    float(item.get("range_aligned_mean_matched_iou") or 0.0)
                    for item in evaluated
                )
                / len(evaluated)
                if evaluated else 0.0
            ),
            "mode": "automatic_curve_count_without_oracle_hint",
        },
        "limitations": [
            "自动 K 与 oracle-K 分 Namespace 冷启动执行；semantic_cache_hit 若为 true 且 preexisting_cache_panels=0，表示同一请求内复用刚生成的语义结果，不是历史缓存。",
        ],
    }


def _five_segment_summary(
    records: list[dict[str, Any]],
    total_panels: int,
) -> dict[str, Any]:
    coordinate_records = [record for record in records if not record.get("error")]
    axis_fit_x = [
        (record.get("coordinate_fit_x") or {})
        for record in coordinate_records
        if (record.get("coordinate_fit_x") or {}).get("fit_evaluated")
    ]
    x_tick_errors = [
        float(item["tick_error_median_norm"])
        for item in axis_fit_x
        if isinstance(item.get("tick_error_median_norm"), (int, float))
    ]
    x_calibrated = [item for item in coordinate_records if item.get("x_axis_calibrated") is not None]
    legend_items = [record for record in records if isinstance(record, dict)]
    legend_gt_available = any(int(record.get("legend_gt_label_count") or 0) > 0 for record in legend_items)
    coverages = [
        float(record["legend_binding_coverage"])
        for record in legend_items
        if isinstance(record.get("legend_binding_coverage"), (int, float))
    ]
    binding_confidences = [
        float(record["legend_mean_binding_confidence"])
        for record in legend_items
        if isinstance(record.get("legend_mean_binding_confidence"), (int, float))
    ]
    peak_items = [record for record in records if isinstance(record, dict)]
    peak_output_panels = sum(bool(record.get("peak_output_available")) for record in peak_items)
    detected_peaks = sum(int(record.get("detected_peak_count") or 0) for record in peak_items)
    qa_gt_available = any(bool(record.get("annotation_qa_or_peak_available")) for record in peak_items)
    valid = coordinate_records
    exact_count = sum(bool(record.get("exact_count")) for record in valid)
    curve_gt = sum(int(record.get("n_gt") or 0) for record in valid)
    matched_lr05 = sum(
        int((record.get("matched_counts") or {}).get("lr05", 0)) for record in valid
    )
    range_matched_lr05 = sum(
        int((record.get("range_aligned_matched_counts") or {}).get("lr05", 0))
        for record in valid
    )
    return {
        "schema_version": "materials-agent/five-segment-summary/v1",
        "auto_k": _auto_k_summary(records),
        "axis_calibration": {
            "status": "evaluated" if coordinate_records else "unavailable",
            "metrics": {
                "panels_evaluated": len(coordinate_records),
                "x_axis_calibrated": sum(bool(item.get("x_axis_calibrated")) for item in x_calibrated),
                "y_axis_calibrated": sum(bool(item.get("y_axis_calibrated")) for item in coordinate_records),
                "x_tick_gt_panels": len(axis_fit_x),
                "x_tick_error_mean_norm": (
                    sum(x_tick_errors) / len(x_tick_errors) if x_tick_errors else None
                ),
                "x_tick_error_median_norm": (
                    float(np.median(x_tick_errors)) if x_tick_errors else None
                ),
                "synthetic_tick_panels": sum(bool(item.get("synthetic_ticks_used")) for item in coordinate_records),
            },
            "limitations": ["轴误差使用人工标注 tick 与返回标定映射比对；缺少 tick 的 panel 不计入误差。"],
        },
        "legend_binding": {
            "status": "evaluated" if legend_gt_available else "not_applicable",
            "metrics": {
                "panels_with_binding": sum(
                    int(record.get("legend_binding_count") or 0) > 0 for record in legend_items
                ),
                "mean_binding_coverage": sum(coverages) / len(coverages) if coverages else None,
                "mean_binding_confidence": (
                    sum(binding_confidences) / len(binding_confidences)
                    if binding_confidences else None
                ),
                "legend_ground_truth_available": legend_gt_available,
            },
            "limitations": [
                "hold90 标注文件只有像素轨迹与轴刻度，没有图例人工 GT；可报告覆盖率，不能计算标签准确率。",
            ],
        },
        "curve_structure": {
            "status": "evaluated" if valid else "unavailable",
            "metrics": {
                "pixel_ground_truth": True,
                "oracle_k_panels_valid": len(valid),
                "oracle_k_exact_count": exact_count,
                "oracle_k_exact_count_rate": exact_count / total_panels if total_panels else None,
                "oracle_k_curve_weighted_lr05": matched_lr05 / curve_gt if curve_gt else None,
                "oracle_k_range_aligned_curve_weighted_lr05": (
                    range_matched_lr05 / curve_gt if curve_gt else None
                ),
                "oracle_k_range_aligned_lr05": (
                    sum(float(record.get("range_aligned_lr05") or 0.0) for record in valid)
                    / total_panels
                    if total_panels else None
                ),
                "oracle_k_range_aligned_lr06": (
                    sum(float(record.get("range_aligned_lr06") or 0.0) for record in valid)
                    / total_panels
                    if total_panels else None
                ),
                "oracle_k_range_aligned_lr07": (
                    sum(float(record.get("range_aligned_lr07") or 0.0) for record in valid)
                    / total_panels
                    if total_panels else None
                ),
                "oracle_k_range_aligned_mean_matched_iou": (
                    sum(
                        float(record.get("range_aligned_mean_matched_iou") or 0.0)
                        for record in valid
                    )
                    / total_panels
                    if total_panels else None
                ),
                "range_aligned_frame_breakdown": _range_aligned_frame_breakdown(valid),
                "pixel_trajectory_cache_hits": sum(
                    bool(record.get("trajectory_cache_hit")) for record in valid
                ),
                "oracle_preexisting_cache_panels": sum(
                    int(record.get("oracle_preexisting_cache_file_count") or 0) > 0
                    for record in valid
                ),
                "oracle_isolated_cache_namespaces_verified": sum(
                    bool(record.get("oracle_cold_cache_namespace_verified"))
                    for record in valid
                ),
                "oracle_request_local_semantic_reuses": sum(
                    bool(record.get("semantic_cache_hit")) for record in valid
                ),
            },
            "limitations": [
                "曲线结构保留两套口径：native 为原图像素栅格，range-aligned 为共同图框映射到 512×512 后的结构一致性；后者不等同于物理坐标精度。自动 K 指标单独列在第一段。"
            ],
        },
        "peaks_qa": {
            "status": "evaluated" if qa_gt_available else "not_applicable",
            "metrics": {
                "panels_with_peak_output": peak_output_panels,
                "detected_peak_count_total": detected_peaks,
                "annotation_qa_or_peak_available": qa_gt_available,
            },
            "limitations": ["hold90 当前标注未提供峰位或 QA 数值 GT，因此只报告峰输出存在性，不计算伪峰值准确率。"],
        },
    }


def _range_aligned_frame_breakdown(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Summarize range-aligned metrics by provenance of the shared frame.

    Annotation-axis frames are the strongest comparison geometry.  Panels
    without annotated axes fall back to the predicted plot area or full image,
    so keeping them separate prevents an aggregate number from hiding weaker
    frame provenance.
    """
    groups: dict[str, list[dict[str, Any]]] = {
        "annotation_axis_frame": [],
        "prediction_frame_fallback": [],
        "image_fallback": [],
    }
    for record in records:
        if not isinstance(record, dict) or record.get("error"):
            continue
        source = str(record.get("range_aligned_frame_source") or "")
        if source.startswith("annotation_"):
            groups["annotation_axis_frame"].append(record)
        elif source.startswith("result_"):
            groups["prediction_frame_fallback"].append(record)
        elif source:
            groups["image_fallback"].append(record)
    summary: dict[str, dict[str, Any]] = {}
    for name, group in groups.items():
        if not group:
            summary[name] = {
                "panels": 0,
                "curves_gt": 0,
                "lr05": None,
                "lr06": None,
                "lr07": None,
                "curve_weighted_lr05": None,
                "curve_weighted_lr06": None,
                "curve_weighted_lr07": None,
                "mean_matched_iou": None,
            }
            continue
        n_panels = len(group)
        gt_total = sum(int(item.get("n_gt") or 0) for item in group)
        matched_total = {
            key: sum(
                int((item.get("range_aligned_matched_counts") or {}).get(key, 0))
                for item in group
            )
            for key in ("lr05", "lr06", "lr07")
        }
        summary[name] = {
            "panels": n_panels,
            "curves_gt": gt_total,
            "lr05": (
                sum(float(item.get("range_aligned_lr05") or 0.0) for item in group)
                / n_panels
            ),
            "lr06": (
                sum(float(item.get("range_aligned_lr06") or 0.0) for item in group)
                / n_panels
            ),
            "lr07": (
                sum(float(item.get("range_aligned_lr07") or 0.0) for item in group)
                / n_panels
            ),
            "curve_weighted_lr05": matched_total["lr05"] / gt_total if gt_total else None,
            "curve_weighted_lr06": matched_total["lr06"] / gt_total if gt_total else None,
            "curve_weighted_lr07": matched_total["lr07"] / gt_total if gt_total else None,
            "mean_matched_iou": (
                sum(
                    float(item.get("range_aligned_mean_matched_iou") or 0.0)
                    for item in group
                )
                / n_panels
            ),
        }
    return summary


def _metrics(records: list[dict[str, Any]], total_panels: int) -> dict[str, Any]:
    valid = [record for record in records if not record.get("error")]
    gt_curves = sum(int(record.get("n_gt") or 0) for record in valid)
    matched_thresholds = {
        key: sum(record.get("matched_counts", {}).get(key, 0) for record in valid)
        for key in ("lr05", "lr06", "lr07")
    }
    range_matched_thresholds = {
        key: sum(
            (record.get("range_aligned_matched_counts") or {}).get(key, 0)
            for record in valid
        )
        for key in ("lr05", "lr06", "lr07")
    }
    total_gt_all = sum(
        int(record.get("n_gt") or 0)
        for record in records
        if record.get("n_gt") is not None
    )
    return {
        "panels_expected": total_panels,
        "panels_valid": len(valid),
        "errors": total_panels - len(valid),
        "curves_gt": total_gt_all,
        "lr05": (
            sum(float(record.get("lr05") or 0.0) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "lr06": (
            sum(float(record.get("lr06") or 0.0) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "lr07": (
            sum(float(record.get("lr07") or 0.0) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "curve_weighted_lr05": (
            matched_thresholds["lr05"] / total_gt_all
            if total_gt_all else 0.0
        ),
        "curve_weighted_lr06": (
            matched_thresholds["lr06"] / total_gt_all
            if total_gt_all else 0.0
        ),
        "curve_weighted_lr07": (
            matched_thresholds["lr07"] / total_gt_all
            if total_gt_all else 0.0
        ),
        "mean_matched_iou": (
            sum(float(record.get("mean_matched_iou") or 0.0) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "range_aligned_lr05": (
            sum(float(record.get("range_aligned_lr05") or 0.0) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "range_aligned_lr06": (
            sum(float(record.get("range_aligned_lr06") or 0.0) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "range_aligned_lr07": (
            sum(float(record.get("range_aligned_lr07") or 0.0) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "range_aligned_curve_weighted_lr05": (
            range_matched_thresholds["lr05"] / total_gt_all
            if total_gt_all else 0.0
        ),
        "range_aligned_curve_weighted_lr06": (
            range_matched_thresholds["lr06"] / total_gt_all
            if total_gt_all else 0.0
        ),
        "range_aligned_curve_weighted_lr07": (
            range_matched_thresholds["lr07"] / total_gt_all
            if total_gt_all else 0.0
        ),
        "range_aligned_mean_matched_iou": (
            sum(
                float(record.get("range_aligned_mean_matched_iou") or 0.0)
                for record in valid
            )
            / total_panels
            if total_panels else 0.0
        ),
        "range_aligned_frame_breakdown": _range_aligned_frame_breakdown(valid),
        "exact_count_accuracy": (
            sum(bool(record.get("exact_count")) for record in valid)
            / total_panels
            if total_panels else 0.0
        ),
        "median_panel_latency_seconds": (
            float(np.median([
                float(record.get("latency_seconds") or 0.0)
                for record in valid
            ]))
            if valid else 0.0
        ),
        "mean_panel_latency_seconds": (
            float(np.mean([
                float(record.get("latency_seconds") or 0.0)
                for record in valid
            ]))
            if valid else 0.0
        ),
        "tracking_rule_activity": _tracking_rule_activity_summary(valid),
        "five_segment_summary": _five_segment_summary(records, total_panels),
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--hold",
        type=Path,
        default=DATA_ROOT / "leakage_clean_hold.txt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--panel-id",
        action="append",
        default=[],
        help="evaluate only these full panel IDs; repeat for several panels",
    )
    parser.add_argument(
        "--pixel-only",
        action="store_true",
        help=(
            "skip physical-axis OCR for the LR run; pixel trajectories and "
            "family postprocessing remain unchanged"
        ),
    )
    parser.add_argument(
        "--no-auto-k",
        action="store_true",
        help=(
            "skip the separate automatic curve-count run; the report then "
            "marks auto-K as not_applicable and keeps only oracle-K metrics"
        ),
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="evaluate panel_ids[shard-index::shard-count]",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--disable-rule",
        action="append",
        default=[],
        choices=sorted(KNOWN_ABLATION_RULES),
        help=(
            "disable one named MatCurvs rule for a controlled ablation; "
            "may be repeated"
        ),
    )
    parser.add_argument(
        "--merge-inputs",
        type=Path,
        nargs="+",
        help="merge completed shard JSON files before writing --output",
    )
    args = parser.parse_args()
    disabled_rules = parse_disabled_rules()
    disabled_rules.update(args.disable_rule or [])
    if disabled_rules:
        os.environ[ABLATION_RULES_ENV] = ",".join(sorted(disabled_rules))
    else:
        os.environ.pop(ABLATION_RULES_ENV, None)
    experimental_rules = parse_enabled_experimental_rules()
    enabled_rules = sorted(
        rule
        for rule in KNOWN_ABLATION_RULES
        if rule not in disabled_rules
        and (rule not in EXPERIMENTAL_RULES or rule in experimental_rules)
    )
    ablation_metadata = {
        "disabled_rules": sorted(disabled_rules),
        "experimental_enabled_rules": sorted(experimental_rules),
        "enabled_rules": enabled_rules,
    }

    if args.merge_inputs:
        records_by_id: dict[str, dict[str, Any]] = {}
        input_manifests = set()
        for input_path in args.merge_inputs:
            payload = json.loads(input_path.read_text(encoding="utf-8"))
            input_manifests.add(str(payload.get("panel_manifest") or ""))
            for record in payload.get("results") or []:
                panel_id = str(record.get("image_id") or "")
                if not panel_id:
                    continue
                # Later inputs override earlier records with the same ID. This
                # lets a serial retry replace a resource-contention failure
                # without re-running the entire benchmark.
                records_by_id[panel_id] = record
        merged_records = list(records_by_id.values())
        expected_ids = _panel_ids(args.hold)
        merged_records.sort(
            key=lambda record: expected_ids.index(record["image_id"])
            if record.get("image_id") in expected_ids else len(expected_ids)
        )
        merged_metrics = _metrics(merged_records, len(expected_ids))
        merged_payload = {
            "schema_version": "1.0",
            "name": "Current Agent extract_curves + auto-K + oracle-K",
            "run_id": args.run_id or "agent_hybrid_hold90_merged",
            "panel_manifest": str(args.hold),
            "data_root": str(args.data_root),
            "coordinate_policy": "native=top-left image pixels; range_aligned=common plot frame on 512x512 grid; isolated cold auto-K and oracle-K",
            "pixel_only": bool(args.pixel_only),
            "ablation": ablation_metadata,
            "scoring": {
                "rail_thickness_px": 5,
                "matching": "Hungarian on raster curve IoU",
                "native_metric": "original image pixel raster; preserves absolute plot position and margins",
                "range_aligned_metric": "GT and prediction projected through one common plot frame to a 512x512 grid; structure consistency only, not physical coordinate accuracy",
                "panel_aggregation": "missing/error panels contribute zero",
                "cache_policy": "separate empty MATCURVS_CACHE_ROOT per panel and per mode",
            },
            "merge_inputs": [str(path) for path in args.merge_inputs],
            "metrics": merged_metrics,
            "five_segment_summary": merged_metrics["five_segment_summary"],
            "results": merged_records,
        }
        _atomic_json(args.output, merged_payload)
        print(json.dumps(merged_payload["metrics"], ensure_ascii=False, indent=2))
        return

    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be in [0, shard-count)")

    panel_ids = _panel_ids(args.hold)
    if args.panel_id:
        requested = set(args.panel_id)
        missing = sorted(requested - set(panel_ids))
        if missing:
            parser.error(f"unknown panel IDs: {missing}")
        panel_ids = [panel_id for panel_id in panel_ids if panel_id in requested]
    if args.shard_count > 1:
        panel_ids = panel_ids[args.shard_index::args.shard_count]
    if args.limit > 0:
        panel_ids = panel_ids[: args.limit]
    run_id = args.run_id or (
        "agent_hybrid_hold90_" + time.strftime("%Y%m%d_%H%M%S")
    )
    cache_root = args.output.parent / f"{run_id}_cold_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    # This is consumed by MatCurvs MCP cache paths. The production service does
    # not set it, so live requests keep using the normal shared caches.
    os.environ["MATCURVS_CACHE_ROOT"] = str(cache_root)

    from mcp_servers.matcurvs_tool import extract_curves

    records_by_id: dict[str, dict[str, Any]] = {}
    previous = {}
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        records_by_id = {
            str(record["image_id"]): record
            for record in previous.get("results", [])
            if record.get("image_id") and not record.get("error")
        }

    records = [
        records_by_id[panel_id]
        for panel_id in panel_ids
        if panel_id in records_by_id
    ]
    evaluated_ids = set(records_by_id)
    started = time.perf_counter()

    for panel_index, panel_id in enumerate(panel_ids, start=1):
        if panel_id in evaluated_ids:
            continue
        image_path = args.data_root / "images" / f"{panel_id}.jpg"
        annotation_path = args.data_root / "annotations" / f"{panel_id}.json"
        image = cv2.imread(str(image_path))
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        if image is None:
            raise FileNotFoundError(image_path)
        height, width = image.shape[:2]
        gt_points = _ground_truth_points(annotation)
        gt_masks = [_rasterize(points, (height, width)) for points in gt_points]
        n_gt = len(gt_masks)
        panel_started = time.perf_counter()
        record: dict[str, Any] = {
            "image_id": panel_id,
            "n_gt": n_gt,
            "requested_curve_count": n_gt,
            "auto_k_run": None,
        }
        auto_run: dict[str, Any] | None = None
        try:
            # ##20261220 qing.zhou [PROJECT-ONLY] [EVALUATION]
            # Automatic-K and oracle-K deliberately use separate empty cache
            # namespaces.  Otherwise the first call could warm semantic or
            # trajectory caches for the second and make oracle-K look cheaper.
            if not args.no_auto_k:
                panel_cache_token = f"{panel_id}_{uuid.uuid4().hex[:8]}"
                auto_cache_root = cache_root / "auto_k" / panel_cache_token
                auto_cache_root.mkdir(parents=True, exist_ok=True)
                auto_preexisting_cache_files = _cache_tree_file_count(auto_cache_root)
                os.environ["MATCURVS_CACHE_ROOT"] = str(auto_cache_root)
                auto_started = time.perf_counter()
                try:
                    auto_payload = extract_curves(
                        str(image_path),
                        curve_count=None,
                        pixel_only=args.pixel_only,
                        output_id="auto_" + _panel_output_id(run_id, panel_id),
                    )
                    auto_tool_result = auto_payload.get("result") or {}
                    auto_cache_written = _semantic_cache_file(auto_cache_root).is_file()
                    auto_pred_points = _prediction_points(auto_tool_result)
                    auto_masks = _prediction_masks(auto_tool_result, (height, width))
                    auto_matched, auto_mean_iou = _match(gt_masks, auto_masks)
                    auto_matched_counts = {
                        key: sum(value >= threshold for value in auto_matched)
                        for key, threshold in (
                            ("lr05", 0.5),
                            ("lr06", 0.6),
                            ("lr07", 0.7),
                        )
                    }
                    auto_range_aligned = _range_aligned_evaluation(
                        gt_points,
                        auto_pred_points,
                        annotation,
                        auto_tool_result,
                        (height, width),
                    )
                    auto_params = (
                        auto_payload.get("params")
                        if isinstance(auto_payload.get("params"), dict)
                        else {}
                    )
                    auto_resolution = (
                        auto_params.get("count_resolution")
                        if isinstance(auto_params.get("count_resolution"), dict)
                        else {}
                    )
                    auto_arbiter = (
                        auto_resolution.get("auto_k_arbiter")
                        if isinstance(auto_resolution.get("auto_k_arbiter"), dict)
                        else {}
                    )
                    auto_run = {
                        "n_gt": n_gt,
                        "n_pred": len(auto_masks),
                        "exact_count": len(auto_masks) == n_gt,
                        "abs_count_error": abs(len(auto_masks) - n_gt),
                        "lr05": auto_matched_counts["lr05"] / n_gt if n_gt else 0.0,
                        "lr06": auto_matched_counts["lr06"] / n_gt if n_gt else 0.0,
                        "lr07": auto_matched_counts["lr07"] / n_gt if n_gt else 0.0,
                        "mean_matched_iou": auto_mean_iou,
                        "matched_counts": auto_matched_counts,
                        "requested_curve_count": (
                            (auto_payload.get("params") or {}).get("curve_count")
                            if isinstance(auto_payload.get("params"), dict)
                            else None
                        ),
                        "count_source": auto_tool_result.get("count_source"),
                        "count_resolution_source": auto_resolution.get("source"),
                        "auto_k_arbiter_source": auto_arbiter.get("source"),
                        "auto_k_arbiter_selected": auto_arbiter.get("selected"),
                        "auto_k_arbiter_evidence_sources": [
                            str(item.get("source") or "unknown")
                            for item in (auto_arbiter.get("evidence") or [])
                            if isinstance(item, dict)
                        ],
                        "source": auto_payload.get("source"),
                        "tool_status": auto_payload.get("status"),
                        "tracking_rule_activity": _tracking_rule_activity_record(
                            auto_tool_result
                        ),
                        "trajectory_cache_hit": bool(
                            auto_tool_result.get("trajectory_cache_hit")
                        ),
                        "semantic_cache_hit": bool(
                            (auto_tool_result.get("semantic_context") or {}).get("cache_hit")
                        ),
                        "semantic_cache_hit_scope": (
                            "within_request"
                            if (auto_tool_result.get("semantic_context") or {}).get("cache_hit")
                            else None
                        ),
                        "preexisting_cache_file_count": auto_preexisting_cache_files,
                        "semantic_cache_written_to_namespace": auto_cache_written,
                        "cold_cache_namespace_verified": bool(
                            auto_preexisting_cache_files == 0
                            and auto_cache_written
                        ),
                        "cold_cache_root": str(auto_cache_root),
                        "latency_seconds": round(
                            time.perf_counter() - auto_started,
                            3,
                        ),
                        **auto_range_aligned,
                    }
                    if auto_tool_result.get("error"):
                        auto_run["error"] = str(auto_tool_result["error"])
                except Exception as exc:
                    auto_run = {
                        "n_gt": n_gt,
                        "n_pred": 0,
                        "exact_count": False,
                        "abs_count_error": n_gt,
                        "lr05": 0.0,
                        "lr06": 0.0,
                        "lr07": 0.0,
                        "mean_matched_iou": 0.0,
                        "matched_counts": {"lr05": 0, "lr06": 0, "lr07": 0},
                        "preexisting_cache_file_count": auto_preexisting_cache_files,
                        "cold_cache_namespace_verified": False,
                        "cold_cache_root": str(auto_cache_root),
                        "latency_seconds": round(
                            time.perf_counter() - auto_started,
                            3,
                        ),
                        **_empty_range_aligned_fields(),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                record["auto_k_run"] = auto_run

            oracle_cache_token = f"{panel_id}_{uuid.uuid4().hex[:8]}"
            oracle_cache_root = cache_root / "oracle_k" / oracle_cache_token
            oracle_cache_root.mkdir(parents=True, exist_ok=True)
            oracle_preexisting_cache_files = _cache_tree_file_count(oracle_cache_root)
            os.environ["MATCURVS_CACHE_ROOT"] = str(oracle_cache_root)
            tool_result = extract_curves(
                str(image_path),
                curve_count=n_gt,
                pixel_only=args.pixel_only,
                output_id=_panel_output_id(run_id, panel_id),
            )
            result = tool_result.get("result") or {}
            oracle_cache_written = _semantic_cache_file(oracle_cache_root).is_file()
            pred_points = _prediction_points(result)
            pred_masks = _prediction_masks(result, (height, width))
            matched, mean_iou = _match(gt_masks, pred_masks)
            matched_counts = {
                key: sum(value >= threshold for value in matched)
                for key, threshold in (
                    ("lr05", 0.5),
                    ("lr06", 0.6),
                    ("lr07", 0.7),
                )
            }
            range_aligned = _range_aligned_evaluation(
                gt_points,
                pred_points,
                annotation,
                result,
                (height, width),
            )
            legend_record = _legend_record(result, annotation)
            peak_record = _peak_observation_record(result, annotation)
            record.update({
                "n_pred": len(pred_masks),
                "exact_count": len(pred_masks) == n_gt,
                "matched_ious": matched,
                "matched_counts": matched_counts,
                "lr05": matched_counts["lr05"] / n_gt if n_gt else 0.0,
                "lr06": matched_counts["lr06"] / n_gt if n_gt else 0.0,
                "lr07": matched_counts["lr07"] / n_gt if n_gt else 0.0,
                "mean_matched_iou": mean_iou,
                **range_aligned,
                "tool_status": tool_result.get("status"),
                "source": tool_result.get("source"),
                "caveat": tool_result.get("caveat"),
                "attempts": tool_result.get("attempts"),
                "fallback_tool": result.get("fallback_tool"),
                "plottracer_mode": result.get("plottracer_mode"),
                "axis_source": (
                    (result.get("axis_detection") or {}).get("axis_source")
                    or (
                        "annotation-like automatic axis"
                        if result.get("plottracer_mode") == "automatic_axis"
                        else None
                    )
                ),
                "axis_cpu_fallback": (
                    (result.get("axis_detection") or {}).get(
                        "axis_cpu_fallback"
                    )
                ),
                "instance_router_selected": (
                    (result.get("instance_router") or {}).get("selected")
                ),
                "instance_router_status": (
                    (result.get("instance_router") or {}).get("status")
                ),
                "instance_router_error_type": (
                    str(
                        (result.get("instance_router") or {}).get("error")
                        or ""
                    ).split(":", 1)[0]
                    or None
                ),
                "curve_quality_passed": (
                    (result.get("curve_quality") or {}).get("passed")
                ),
                "curve_count_guard": result.get("curve_count_guard"),
                "evidence_fusion": result.get("evidence_fusion"),
                "evidence_fusion_seconds": (
                    (result.get("stage_timings") or {}).get(
                        "evidence_fusion_seconds"
                    )
                ),
                "trajectory_cache_hit": bool(
                    result.get("trajectory_cache_hit")
                ),
                "semantic_cache_hit": (
                    (result.get("semantic_context") or {}).get("cache_hit")
                ),
                "semantic_cache_hit_scope": (
                    "within_request"
                    if (result.get("semantic_context") or {}).get("cache_hit")
                    else None
                ),
                "oracle_preexisting_cache_file_count": oracle_preexisting_cache_files,
                "oracle_semantic_cache_written_to_namespace": oracle_cache_written,
                "oracle_cold_cache_namespace_verified": bool(
                    oracle_preexisting_cache_files == 0
                    and oracle_cache_written
                ),
                "analysis_contract_passed": (
                    (result.get("analysis_contract") or {}).get("passed")
                ),
                "oracle_cold_cache_root": str(oracle_cache_root),
                "legend_gt_label_count": legend_record["gt_label_count"],
                "legend_predicted_label_count": legend_record["predicted_label_count"],
                "legend_binding_count": legend_record["binding_count"],
                "legend_bound_curve_count": legend_record["bound_curve_count"],
                "legend_binding_coverage": legend_record["binding_coverage"],
                "legend_mean_binding_confidence": legend_record["mean_binding_confidence"],
                "peak_output_available": peak_record["peak_output_available"],
                "peak_analysis_series_count": peak_record["peak_analysis_series_count"],
                "detected_peak_count": peak_record["detected_peak_count"],
                "annotation_qa_or_peak_available": peak_record["annotation_qa_or_peak_available"],
                "tracking_rule_activity": _tracking_rule_activity_record(result),
                **_coordinate_record(result, annotation),
                "latency_seconds": round(
                    time.perf_counter() - panel_started,
                    3,
                ),
            })
            if result.get("error"):
                record["error"] = str(result["error"])
        except Exception as exc:
            record["auto_k_run"] = auto_run
            record.update({
                "n_pred": 0,
                "exact_count": False,
                "lr05": 0.0,
                "lr06": 0.0,
                "lr07": 0.0,
                "mean_matched_iou": 0.0,
                **_empty_range_aligned_fields(),
                "error": f"{type(exc).__name__}: {exc}",
                "latency_seconds": round(
                    time.perf_counter() - panel_started,
                    3,
                ),
            })
        records.append(record)
        records_by_id[panel_id] = record
        evaluated_ids.add(panel_id)
        checkpoint_metrics = _metrics(records, len(panel_ids))
        payload = {
            "schema_version": "1.0",
            "name": "Current Agent extract_curves + auto-K + oracle-K",
            "run_id": run_id,
            "shard": {
                "index": args.shard_index,
                "count": args.shard_count,
            },
            "panel_manifest": str(args.hold),
            "data_root": str(args.data_root),
            "cache_root": str(cache_root),
            "coordinate_policy": "native=top-left image pixels; range_aligned=common plot frame on 512x512 grid; isolated cold auto-K and oracle-K",
            "pixel_only": bool(args.pixel_only),
            "ablation": ablation_metadata,
            "scoring": {
                "rail_thickness_px": 5,
                "matching": "Hungarian on raster curve IoU",
                "native_metric": "original image pixel raster; preserves absolute plot position and margins",
                "range_aligned_metric": "GT and prediction projected through one common plot frame to a 512x512 grid; structure consistency only, not physical coordinate accuracy",
                "panel_aggregation": "missing/error panels contribute zero",
                "cache_policy": "separate empty MATCURVS_CACHE_ROOT per panel and per mode",
            },
            "metrics": checkpoint_metrics,
            "five_segment_summary": checkpoint_metrics["five_segment_summary"],
            "results": records,
        }
        _atomic_json(args.output, payload)
        if panel_index % 5 == 0 or panel_index == len(panel_ids):
            print(
                f"[{panel_index}/{len(panel_ids)}] "
                f"{panel_id[:12]} "
                f"LR0.5={record['lr05']:.3f} "
                f"K={record.get('n_pred')}/{n_gt} "
                f"{record.get('source')} "
                f"{record.get('latency_seconds')}s",
                flush=True,
            )

    final_metrics = _metrics(records, len(panel_ids))
    final_payload = {
        "schema_version": "1.0",
        "name": "Current Agent extract_curves + auto-K + oracle-K",
        "run_id": run_id,
        "shard": {
            "index": args.shard_index,
            "count": args.shard_count,
        },
        "panel_manifest": str(args.hold),
        "data_root": str(args.data_root),
        "cache_root": str(cache_root),
        "coordinate_policy": "native=top-left image pixels; range_aligned=common plot frame on 512x512 grid; isolated cold auto-K and oracle-K",
        "pixel_only": bool(args.pixel_only),
        "ablation": ablation_metadata,
        "scoring": {
            "rail_thickness_px": 5,
            "matching": "Hungarian on raster curve IoU",
            "native_metric": "original image pixel raster; preserves absolute plot position and margins",
            "range_aligned_metric": "GT and prediction projected through one common plot frame to a 512x512 grid; structure consistency only, not physical coordinate accuracy",
            "panel_aggregation": "missing/error panels contribute zero",
            "cache_policy": "separate empty MATCURVS_CACHE_ROOT per panel and per mode",
        },
        "metrics": final_metrics,
        "five_segment_summary": final_metrics["five_segment_summary"],
        "wall_seconds": round(time.perf_counter() - started, 3),
        "results": records,
    }
    _atomic_json(args.output, final_payload)
    print(json.dumps(final_payload["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
