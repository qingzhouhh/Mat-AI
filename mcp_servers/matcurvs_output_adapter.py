"""Output normalization helpers extracted from ``matcurvs_tool``.

The functions here shape OCR labels and exported curve coordinates for the
Agent/UI without touching model state or the extraction pipeline itself.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np


EXPORTED_PIXEL_COORDINATE_DECIMALS = 2


def normalize_material_label(text: str) -> str:
    """Normalize common OCR subscript and punctuation errors."""
    value = re.sub(r"^[☆◇□\s—–-]+", "", str(text or "").strip())
    value = value.replace("$", "")
    value = re.sub(r"\\(?:mathrm|text|ce)\s*\{([^{}]*)\}", r"\1", value)
    # Collapse duplicated ASCII digits after a Unicode subscript before
    # converting all subscripts to ASCII (for example ZrO₂2 -> ZrO22 -> ZrO2).
    for subscript, digit in zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"):
        value = value.replace(subscript + digit, subscript)
    value = value.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    value = re.sub(r"_?\{(\d+)\}", r"\1", value)
    value = re.sub(r"(?<=[A-Za-z])_(\d+)", r"\1", value)
    value = value.replace("{", "").replace("}", "")
    value = re.sub(
        r"(?<![A-Za-z0-9])Mn2Mo3O(?=$|\s|@|/)",
        "Mn2Mo3O8",
        value,
    )
    value = value.replace("TiO,", "TiO2")
    value = value.replace("SnO,", "SnO2")
    value = re.sub(r"\bAI(?=\d|O\b)", "Al", value)
    value = re.sub(r"\bAI₂(?=O)", "Al2", value)
    value = re.sub(r"\b(\d+)\s*cycles?\b", r"\1 cycle", value, flags=re.IGNORECASE)
    value = re.sub(r"\bGNRS\b", "GNRs", value, flags=re.IGNORECASE)
    value = re.sub(r"\bTi2\b", "TiO2", value)
    value = value.strip(" ,;，；:：")
    tokens = value.split()
    if len(tokens) > 1:
        deduplicated: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            key = token.casefold().strip(" ,;，；:：")
            if key and key not in seen:
                seen.add(key)
                deduplicated.append(token)
        value = " ".join(deduplicated)
    return value.strip(" ,;，；:：")


def stabilize_exported_pixel_coordinates(
    data: dict[str, Any],
    *,
    decimals: int = EXPORTED_PIXEL_COORDINATE_DECIMALS,
) -> dict[str, Any]:
    """Quantize final raster points without touching calibrated coordinates."""
    for curve in data.get("curves") or []:
        if not isinstance(curve, dict):
            continue
        source = (
            curve.get("pixel_points")
            or curve.get("pixel_coordinates")
            or curve.get("points")
            or []
        )
        quantized: list[list[float]] = []
        for point in source:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            quantized.append([round(x, decimals), round(y, decimals)])
        if not quantized:
            continue
        for key in ("pixel_points", "pixel_coordinates", "points"):
            if isinstance(curve.get(key), list):
                curve[key] = [list(point) for point in quantized]
    return data


def curve_pixel_points(curve: dict[str, Any]) -> list[list[float]]:
    """Return finite raster points across the field names used by all engines."""
    raw_points: Any = []
    for key in ("pixel_points", "pixel_coordinates", "points"):
        value = curve.get(key)
        if isinstance(value, (list, tuple)) and value:
            raw_points = value
            break
    output: list[list[float]] = []
    for point in raw_points or []:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            output.append([x, y])
    return output


def summarize_curve_list(
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize curve points so physical x and raster y never mix."""
    output = []
    for curve in curves[:20]:
        if not isinstance(curve, dict):
            continue
        pixel_points = curve_pixel_points(curve)
        real_points = [
            [float(point[0]), float(point[1])]
            for point in curve.get("real_points", [])
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        coupled_points = [
            [float(point[0]), float(point[1])]
            for point in curve.get("x_real_y_pixel_points", [])
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        space = (
            str(curve.get("coordinate_space") or "")
            or str(calibration.get("coordinate_space") or "")
            or ("real" if real_points else "pixel")
        )
        if space == "real":
            material_points = real_points or pixel_points
        elif space == "x_real_y_pixel":
            material_points = coupled_points or [
                [
                    float(real_points[index][0]),
                    float(pixel_points[index][1]),
                ]
                for index in range(
                    min(len(real_points), len(pixel_points))
                )
            ]
            if not material_points and real_points:
                # Legacy cold-path output stored [x_real, -pixel_y] while
                # declaring x_real_y_pixel. Recover the raster y instead of
                # dropping every coordinate.
                material_points = [
                    [float(point[0]), abs(float(point[1]))]
                    for point in real_points
                    if isinstance(point, (list, tuple)) and len(point) >= 2
                ]
        else:
            material_points = pixel_points
        output.append({
            "stats": {
                "n": len(material_points),
                "x_min": min((p[0] for p in material_points), default=None),
                "x_max": max((p[0] for p in material_points), default=None),
                "y_min": min((p[1] for p in material_points), default=None),
                "y_max": max((p[1] for p in material_points), default=None),
            },
            "confidence": curve.get("confidence"),
            "label": curve.get("label"),
            "panel": curve.get("panel"),
            "coordinate_space": space,
            "real_points": (
                [] if space == "x_real_y_pixel" else real_points
            ),
            "x_real_y_pixel_points": (
                material_points if space == "x_real_y_pixel" else []
            ),
            "pixel_points": pixel_points,
            **{
                key: curve[key]
                for key in (
                    "color_class",
                    "color_family",
                    "legend_color_class",
                    "color_group_id",
                    "track_method",
                    "trace_kind",
                    "sample_mode",
                    "marker_count",
                    "segmentation_path",
                    "marker_diameter_px",
                    "marker_geometry",
                    "hollow_marker_evidence",
                    "median_y",
                    "x_span_px",
                    "observations",
                    "data_coverage",
                    "role_binding",
                    "merged_sparse_spectral_peaks",
                    "merged_same_source_noisy_traces",
                    "teleport_repair",
                    "endpoint_artifacts_trimmed",
                    "tracking_assignment",
                    "endpoint_recovery",
                    "steep_segment_densification",
                    "occlusion_bridges",
                    "occlusion_bridge_count",
                    "tangent_identity_repairs",
                )
                if curve.get(key) is not None
            },
        })
    return output


__all__ = [
    "EXPORTED_PIXEL_COORDINATE_DECIMALS",
    "curve_pixel_points",
    "normalize_material_label",
    "stabilize_exported_pixel_coordinates",
    "summarize_curve_list",
]
