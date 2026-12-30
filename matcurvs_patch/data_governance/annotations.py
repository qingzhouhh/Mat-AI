"""Convert heterogeneous curve annotations into one auditable schema."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from matcurvs_patch.data_governance.contracts import ANNOTATION_SCHEMA


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _point(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x = _finite_number(value[0])
    y = _finite_number(value[1])
    if x is None or y is None:
        return None
    return [x, y]


def _points(value: Any) -> list[list[float]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    output: list[list[float]] = []
    for item in value:
        point = _point(item)
        if point is not None:
            output.append(point)
    return output


def _line_points(
    line: Mapping[str, Any],
    *,
    extract_real: bool,
) -> tuple[list[list[float]], list[list[float]]]:
    pixel_points: list[list[float]] = []
    real_points: list[list[float]] = []
    for item in line.get("points") or []:
        if not isinstance(item, Mapping):
            continue
        pixel = _point(item.get("pixel"))
        real = _point(item.get("real"))
        if pixel is not None:
            pixel_points.append(pixel)
        if extract_real and real is not None:
            real_points.append(real)
    return pixel_points, real_points


def _bbox(points: list[list[float]]) -> list[float] | None:
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _curve_issues(
    pixel_points: list[list[float]],
    *,
    width: int | None,
    height: int | None,
) -> dict[str, Any]:
    issues: list[str] = []
    outside = 0
    jumps = 0
    if len(pixel_points) < 2:
        issues.append("too_few_points")
    elif len(pixel_points) < 8:
        issues.append("short_trace_review")
    if width and height:
        for x, y in pixel_points:
            if x < 0 or y < 0 or x >= width or y >= height:
                outside += 1
        if outside:
            issues.append("points_outside_image")
    if len(pixel_points) >= 2:
        jump_limit = 0.35 * max(width or 0, height or 0, 1)
        for previous, current in zip(pixel_points, pixel_points[1:]):
            if math.hypot(current[0] - previous[0], current[1] - previous[1]) > jump_limit:
                jumps += 1
        if jumps:
            issues.append("large_point_jump_review")
    return {
        "issues": issues,
        "outside_image_points": outside,
        "large_jump_count": jumps,
        "usable": len(pixel_points) >= 2 and outside == 0,
    }


def detect_annotation_format(annotation: Mapping[str, Any]) -> str:
    if annotation.get("schema_version") == "mat-ai/synthetic-chart/v1":
        return "synthetic"
    if isinstance(annotation.get("lines"), Mapping):
        return "matcurvs_l1"
    if isinstance(annotation.get("curves"), list):
        return "generic_curves"
    return "unknown"


def normalize_annotation(
    annotation: Mapping[str, Any],
    *,
    image_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Normalize L1, extraction, and synthetic annotations without guessing labels."""
    width, height = image_size if image_size else (None, None)
    source_format = detect_annotation_format(annotation)
    raw_curves: list[tuple[str | None, Mapping[str, Any]]] = []
    if source_format == "matcurvs_l1":
        for label, line in annotation.get("lines", {}).items():
            if isinstance(line, Mapping):
                raw_curves.append((str(label), line))
    elif source_format in {"generic_curves", "synthetic"}:
        for index, curve in enumerate(annotation.get("curves") or [], start=1):
            if isinstance(curve, Mapping):
                raw_curves.append((
                    str(curve.get("label") or curve.get("curve_id") or index),
                    curve,
                ))

    curves: list[dict[str, Any]] = []
    for curve_index, (label, curve) in enumerate(raw_curves, start=1):
        if "points" in curve and isinstance(curve.get("points"), list):
            pixel_points, real_points = _line_points(curve, extract_real=True)
        else:
            pixel_points = _points(
                curve.get("pixel_points")
                or curve.get("points_pixel")
                or curve.get("points")
            )
            real_points = _points(
                curve.get("real_points")
                or curve.get("points_real")
            )
        x_real_y_pixel = _points(curve.get("x_real_y_pixel_points"))
        checks = _curve_issues(
            pixel_points,
            width=width,
            height=height,
        )
        curves.append({
            "curve_id": f"curve_{curve_index:03d}",
            "source_curve_id": curve.get("curve_id"),
            "label": str(
                curve.get("label")
                or label
                or curve.get("curve_id")
                or curve_index
            ),
            "pixel_points": pixel_points,
            "real_points": real_points,
            "x_real_y_pixel_points": x_real_y_pixel,
            "point_count": len(pixel_points),
            "real_point_count": len(real_points),
            "bbox": _bbox(pixel_points),
            "style": str(curve.get("style") or "solid"),
            "color_bgr": (
                list(curve.get("color_bgr"))
                if isinstance(curve.get("color_bgr"), list)
                else None
            ),
            "mask_path": curve.get("mask_path"),
            "centerline_path": curve.get("centerline_path"),
            "panel_id": curve.get("panel_id"),
            "line_width": curve.get("line_width"),
            "visible_index_ranges": (
                curve.get("visible_index_ranges")
                if isinstance(curve.get("visible_index_ranges"), list)
                else []
            ),
            "break_ranges": (
                curve.get("break_ranges")
                if isinstance(curve.get("break_ranges"), list)
                else []
            ),
            "occlusion_ranges": (
                curve.get("occlusion_ranges")
                if isinstance(curve.get("occlusion_ranges"), list)
                else []
            ),
            **checks,
        })

    axis_source = annotation.get("axis_detection")
    if not isinstance(axis_source, Mapping):
        axis_source = annotation.get("axis") if isinstance(annotation.get("axis"), Mapping) else {}
    axis = {
        "x_axis_line": axis_source.get("x_axis_line"),
        "y_axis_line": axis_source.get("y_axis_line"),
        "x_ticks": axis_source.get("x_ticks") or [],
        "y_ticks": axis_source.get("y_ticks") or [],
        "mapping_ready": bool(axis_source.get("mapping_ready")),
        "axis_range": annotation.get("axis_range")
        if isinstance(annotation.get("axis_range"), Mapping)
        else axis_source.get("axis_range"),
        "scale": axis_source.get("scale") or annotation.get("scale"),
        "plot_boxes": axis_source.get("plot_boxes")
        if isinstance(axis_source.get("plot_boxes"), list)
        else [],
        "plot_axes": axis_source.get("plot_axes")
        if isinstance(axis_source.get("plot_axes"), list)
        else [],
        "x_scale": axis_source.get("x_scale") or annotation.get("x_scale"),
        "y_scale": axis_source.get("y_scale") or annotation.get("y_scale"),
    }

    labels: set[str] = set()
    if curves:
        labels.add("instance")
        if any(curve["pixel_points"] for curve in curves):
            labels.update({"foreground", "trajectory"})
        if any(curve["real_points"] for curve in curves):
            labels.add("real_coordinates")
    if axis["mapping_ready"] or axis["x_ticks"] or axis["y_ticks"]:
        labels.add("calibration")
    if annotation.get("legend"):
        labels.add("legend")
    if annotation.get("ocr") or annotation.get("text_boxes"):
        labels.add("ocr")
    if len(axis["plot_boxes"]) > 1 or len(axis["plot_axes"]) > 1:
        labels.add("multi_panel")
    styles = {curve["style"].lower() for curve in curves}
    if "dashed" in styles:
        labels.add("dashed")
    if "dotted" in styles:
        labels.add("dotted")
    if any(curve["occlusion_ranges"] for curve in curves):
        labels.add("occluded")

    issues: list[str] = []
    if not curves:
        issues.append("no_curves")
    if source_format == "unknown":
        issues.append("unknown_annotation_format")
    for curve in curves:
        for issue in curve["issues"]:
            issues.append(f"{curve['curve_id']}:{issue}")

    viable_curves = sum(1 for curve in curves if curve["usable"])
    version = {
        "matcurvs_l1": "matcurvs_l1-lines-v1",
        "generic_curves": "generic-curves-v1",
        "synthetic": "synthetic-chart-v1",
        "unknown": "unknown-v0",
    }[source_format]
    return {
        "schema_version": ANNOTATION_SCHEMA,
        "source_format": source_format,
        "annotation_version": version,
        "frame_size": {"width": width, "height": height},
        "curve_count": len(curves),
        "viable_curve_count": viable_curves,
        "curves": curves,
        "axis": axis,
        "legend": annotation.get("legend") if isinstance(annotation.get("legend"), list) else [],
        "foreground_mask_path": annotation.get("foreground_mask_path"),
        "instance_overlap_pixels": int(annotation.get("instance_overlap_pixels") or 0),
        "generation_params": (
            dict(annotation.get("generation_params"))
            if isinstance(annotation.get("generation_params"), Mapping)
            else None
        ),
        "difficulty_tags": sorted({
            str(tag)
            for tag in annotation.get("difficulty_tags", [])
            if isinstance(tag, str) and tag
        }),
        "task_labels": sorted(labels),
        "issues": issues,
        "usable": viable_curves > 0,
    }
