"""Ridge-based fiber segmentation and orientation statistics for SEM/TEM images.

##20261220 qing.zhou [PROJECT-ONLY] [SCIENTIFIC-ANALYSIS]
Official MatCurvs has no micrograph fibers path.  This module uses a
multiscale Frangi ridge response, Otsu thresholding and connected-component
geometry.  Results are two-dimensional image statistics and require a verified
scale bar for physical units.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


SCHEMA_VERSION = "materials-agent/micrograph-fibers/v1"


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"d10": None, "d50": None, "d90": None, "mean": None}
    array = np.asarray(values, dtype=float)
    return {
        "d10": round(float(np.percentile(array, 10)), 6),
        "d50": round(float(np.percentile(array, 50)), 6),
        "d90": round(float(np.percentile(array, 90)), 6),
        "mean": round(float(array.mean()), 6),
    }


def _orientation_summary(angles_deg: list[float]) -> dict[str, Any]:
    if not angles_deg:
        return {
            "mean_angle_deg_mod180": None,
            "alignment_R": 0.0,
            "histogram_deg": {},
        }
    doubled = np.deg2rad(np.asarray(angles_deg, dtype=float) * 2.0)
    x = float(np.cos(doubled).mean())
    y = float(np.sin(doubled).mean())
    mean_angle = (math.degrees(math.atan2(y, x)) / 2.0) % 180.0
    alignment = math.sqrt(x * x + y * y)
    histogram = {f"{start}-{start + 30}": 0 for start in range(0, 180, 30)}
    for angle in angles_deg:
        normalized = float(angle) % 180.0
        bucket = int(normalized // 30) * 30
        histogram[f"{bucket}-{bucket + 30}"] += 1
    return {
        "mean_angle_deg_mod180": round(mean_angle, 3),
        "alignment_R": round(alignment, 6),
        "histogram_deg": histogram,
    }


def analyze_fibers(
    gray: np.ndarray,
    *,
    pixels_per_um: float | None = None,
    polarity: str = "auto",
    min_length_px: float = 12.0,
    min_aspect_ratio: float = 2.5,
) -> dict[str, Any]:
    """Detect elongated fiber-like structures and summarize length/orientation."""
    from skimage.filters import frangi, gaussian, threshold_otsu
    from skimage.measure import label, regionprops

    image = np.asarray(gray, dtype=float)
    if image.ndim != 2 or image.size < 256:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "fiber analysis needs a 2-D grayscale image of at least 16×16 pixels",
        }
    minimum, maximum = float(image.min()), float(image.max())
    normalized = (
        (image - minimum) / (maximum - minimum)
        if maximum > minimum else np.zeros_like(image)
    )
    requested_polarity = str(polarity or "auto").strip().lower()
    if requested_polarity not in {"auto", "bright", "dark"}:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "fiber_polarity must be auto, bright or dark",
        }
    border = np.concatenate([
        normalized[0, :], normalized[-1, :],
        normalized[:, 0], normalized[:, -1],
    ])
    if requested_polarity == "auto":
        # Fibers tend to occupy the darker interior when the border is brighter.
        selected_polarity = "dark" if float(np.median(border)) > float(normalized.mean()) else "bright"
    else:
        selected_polarity = requested_polarity
    # A light sub-pixel smoothing suppresses the two parallel ridges that a
    # multiscale Hessian filter can otherwise produce on the opposite edges of
    # one thick bright fiber.
    smoothed = gaussian(normalized, sigma=0.8, preserve_range=True)
    black_ridges = selected_polarity == "dark"
    response = frangi(
        smoothed,
        sigmas=(1.0, 1.5, 2.5, 3.5),
        black_ridges=black_ridges,
        cval=float(np.median(normalized)),
    )
    response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
    if float(response.max()) <= float(response.min()):
        threshold = 0.0
    else:
        threshold = float(threshold_otsu(response))
    mask = response > threshold
    min_object_size = max(4, int(math.floor(float(min_length_px) * 0.5)))
    labels = label(mask, connectivity=2)
    height, width = image.shape[:2]
    lengths_px: list[float] = []
    widths_px: list[float] = []
    orientations: list[float] = []
    aspect_ratios: list[float] = []
    truncated = 0
    for region in regionprops(labels):
        if float(region.area) < min_object_size:
            continue
        major = float(region.axis_major_length)
        minor = float(region.axis_minor_length)
        if major < float(min_length_px) or minor <= 1e-9:
            continue
        aspect = major / minor
        if aspect < float(min_aspect_ratio):
            continue
        min_row, min_col, max_row, max_col = region.bbox
        if min_row <= 0 or min_col <= 0 or max_row >= height or max_col >= width:
            truncated += 1
        angle_deg = math.degrees(float(region.orientation)) % 180.0
        lengths_px.append(major)
        widths_px.append(minor)
        orientations.append(angle_deg)
        aspect_ratios.append(aspect)

    calibrated = bool(pixels_per_um and float(pixels_per_um) > 0)
    physical = None
    if calibrated:
        scale = float(pixels_per_um)
        length_um = [value / scale for value in lengths_px]
        width_um = [value / scale for value in widths_px]
        physical = {
            "fiber_length_um": _summary(length_um),
            "fiber_width_um": _summary(width_um),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok" if calibrated else "degraded",
        "method": "frangi_ridge_otsu_regionprops",
        "polarity_requested": requested_polarity,
        "polarity_used": selected_polarity,
        "polarity_is_auto_heuristic": requested_polarity == "auto",
        "fiber_count": len(lengths_px),
        "truncated_fiber_count": truncated,
        "truncated_fraction": round(truncated / len(lengths_px), 6) if lengths_px else 0.0,
        "fiber_length_px": _summary(lengths_px),
        "fiber_width_px": _summary(widths_px),
        "fiber_aspect_ratio": _summary(aspect_ratios),
        "fiber_orientation_deg": _orientation_summary(orientations),
        "physical_metrics": physical,
        "assumptions": [
            "纤维由多尺度 Frangi 脊响应和 Otsu 阈值近似分割",
            "长度/宽度取二维椭圆等效主轴/短轴，不等同于真实三维长径",
        ],
        "limitations": [
            "交叉、重叠和图像边界截断会影响计数与长度/取向统计",
            "明暗极性可由调用者显式指定；auto 极性是基于边缘/整体亮度差的启发式",
            "物理单位仅在获得可靠比例尺后输出",
        ],
        "review_required": not calibrated or (len(lengths_px) == 0),
    }
