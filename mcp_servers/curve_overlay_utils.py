"""Pure coordinate helpers shared by curve extraction and PDF overlays.

This module deliberately has no model, MCP, or OCR imports.  Both MatCurvs and
the PDF document server use it so the same curve cannot be drawn with two
different coordinate conventions depending on which entrypoint produced it.
"""
from __future__ import annotations

import math
from typing import Any, Iterable


_OVERLAY_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 165, 255),
    (255, 190, 0),
    (0, 220, 0),
    (220, 0, 220),
    (255, 210, 0),
    (0, 80, 255),
    (180, 230, 60),
    (30, 180, 240),
)

_OVERLAY_BY_CLASS: dict[str, tuple[int, int, int]] = {
    # Keep chromatic identity close to the source curve while increasing
    # saturation; black/gray traces receive a contrasting colour so a true
    # extraction does not disappear underneath the source ink.
    "red": (0, 0, 255),
    "blue": (255, 90, 0),
    "cyan": (255, 220, 0),
    "green": (0, 200, 0),
    "orange": (0, 140, 255),
    "purple": (210, 0, 210),
    "yellow": (0, 215, 255),
    "black": (255, 190, 0),
    "gray": (220, 60, 220),
}


def overlay_palette(index: int) -> tuple[int, int, int]:
    return _OVERLAY_PALETTE[index % len(_OVERLAY_PALETTE)]


def overlay_color(index: int, color_class: str | None = None) -> tuple[int, int, int]:
    key = str(color_class or "").strip().lower()
    return _OVERLAY_BY_CLASS.get(key, overlay_palette(index)) if key else overlay_palette(index)


def overlay_colors_for_classes(
    color_classes: list[str],
) -> list[tuple[int, int, int]]:
    output: list[tuple[int, int, int]] = []
    used: set[tuple[int, int, int]] = set()
    for index, color_class in enumerate(color_classes):
        candidate = overlay_color(index, color_class or None)
        if candidate in used:
            for offset in range(len(_OVERLAY_PALETTE)):
                alternate = overlay_palette(index + offset)
                if alternate not in used:
                    candidate = alternate
                    break
        output.append(candidate)
        used.add(candidate)
    return output


def _finite_pair(point: Any) -> list[float] | None:
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return None
    try:
        x = float(point[0])
        y = float(point[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return [x, y]


def curve_pixel_points(curve: dict[str, Any]) -> list[list[float]]:
    """Return a canonical list of finite pixel-space points from any engine."""
    if not isinstance(curve, dict):
        return []
    output: list[list[float]] = []
    for key in ("pixel_points", "pixel_coordinates", "points"):
        raw = curve.get(key)
        if not isinstance(raw, (list, tuple)) or not raw:
            continue
        for point in raw:
            pair = _finite_pair(point)
            if pair is not None:
                output.append(pair)
        if output:
            break
    return output


def inverse_axis_pixel(mapping: dict[str, Any], value: float) -> float | None:
    """Invert a linear or log10 axis mapping from value back to source pixels."""
    if not isinstance(mapping, dict):
        return None
    coefficients = mapping.get("coefficients")
    if not isinstance(coefficients, (list, tuple)) or len(coefficients) < 2:
        return None
    try:
        slope = float(coefficients[0])
        intercept = float(coefficients[1])
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in (slope, intercept, numeric)):
        return None
    if abs(slope) < 1e-12:
        return None
    target = math.log10(numeric) if mapping.get("kind") == "log10" else numeric
    if not math.isfinite(target) or (mapping.get("kind") == "log10" and numeric <= 0):
        return None
    pixel = (target - intercept) / slope
    return float(pixel) if math.isfinite(pixel) else None


def _looks_normalized(points: Iterable[list[float]]) -> bool:
    values = [value for point in points for value in point[:2]]
    if not values:
        return False
    return min(values) >= -0.05 and max(values) <= 1.10


def curve_overlay_pixel_points(
    curve: dict[str, Any],
    image_shape: tuple[int, int],
    *,
    plot_frame: tuple[float, float, float, float] | None = None,
    calibration: dict[str, Any] | None = None,
) -> tuple[list[list[float]], str]:
    """Resolve one curve to source-image pixels for overlay rendering.

    Pixel-native fields are always preferred.  Normalized-only curves are
    projected into the shared source plot frame.  Real-coordinate curves are
    mapped back only when the calibration coefficients can be inverted; an
    uncalibrated real curve is skipped rather than drawn in the wrong place.
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    pixel = curve_pixel_points(curve)
    space = str(
        (curve or {}).get("coordinate_space") or ""
    ).strip().lower()
    if pixel:
        if (
            space in {"normalized_manual", "normalized_pixel", "normalized"}
            and _looks_normalized(pixel)
        ):
            frame = plot_frame or (0.0, 0.0, float(width - 1), float(height - 1))
            x0, y0, x1, y1 = (float(value) for value in frame)
            return (
                [
                    [x0 + point[0] * (x1 - x0), y0 + point[1] * (y1 - y0)]
                    for point in pixel
                ],
                "normalized_to_plot_frame",
            )
        return pixel, "pixel_native"

    real_raw = curve.get("x_real_y_pixel_points") or curve.get("real_points") or []
    real = [
        pair
        for raw in real_raw
        if (pair := _finite_pair(raw)) is not None
    ]
    if not real:
        return [], "unavailable"
    calibration = calibration if isinstance(calibration, dict) else {}
    x_mapping = calibration.get("x") if isinstance(calibration.get("x"), dict) else {}
    y_mapping = calibration.get("y") if isinstance(calibration.get("y"), dict) else {}
    if curve.get("x_real_y_pixel_points") or space == "x_real_y_pixel":
        mapped: list[list[float]] = []
        for point in real:
            pixel_x = inverse_axis_pixel(x_mapping, point[0])
            if pixel_x is None:
                return [], "real_curve_inverse_calibration_unavailable"
            mapped.append([pixel_x, point[1]])
        return mapped, "real_x_to_pixel"
    if space == "real" or curve.get("real_points"):
        mapped = []
        for point in real:
            pixel_x = inverse_axis_pixel(x_mapping, point[0])
            pixel_y = inverse_axis_pixel(y_mapping, point[1])
            if pixel_x is None or pixel_y is None:
                return [], "real_curve_inverse_calibration_unavailable"
            mapped.append([pixel_x, pixel_y])
        return mapped, "real_xy_to_pixel"
    return real, "assumed_pixel"
