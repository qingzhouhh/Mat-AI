"""Shared curve endpoint and multi-track geometry utilities.

The routines here are deterministic and independent from Flask/FastAPI, MCP
transport and model loading.  MatCurvs calls them from the lite tracking path;
tests and offline audits can call them directly.
"""
from __future__ import annotations

import heapq
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from matcurvs_patch.runtime.model_runtime import load_json_model


ENDPOINT_RECOVERY_SCHEMA = "matcurvs/endpoint-recovery/v1"
TRACK_ASSIGNMENT_SCHEMA = "matcurvs/track-assignment/v1"
CONNECTION_MODEL_SCHEMA = "matcurvs/curve-connection-scorer/v1"
OCCLUSION_BRIDGE_SCHEMA = "matcurvs/occlusion-bridge/v1"
TANGENT_REPAIR_SCHEMA = "matcurvs/tangent-identity-repair/v1"
CURVE_COUNT_ARBITER_SCHEMA = "matcurvs/curve-count-arbiter/v1"
LABEL_ASSIGNMENT_SCHEMA = "matcurvs/label-assignment/v1"
STEEP_SEGMENT_DENSIFICATION_SCHEMA = (
    "matcurvs/steep-segment-densification/v1"
)
SHORT_SPAN_CURVE_FILTER_SCHEMA = "matcurvs/short-span-curve-filter/v1"
ABLATION_RULES_ENV = "MATCURVS_DISABLE_RULES"
EXPERIMENTAL_RULES_ENV = "MATCURVS_ENABLE_EXPERIMENTAL_RULES"
SHORT_SPAN_CURVE_FILTER_RULE = "short_span_curve_filter"
SHORT_SPAN_CURVE_FILTER_THRESHOLD = 0.45
SHORT_SPAN_CURVE_FILTER_PROTECTED_FIGURE_KINDS = frozenset({
    # EIS can contain a genuine small arc beside a large arc; XPS deconvolution
    # components are physical fitting components and may be intentionally narrow.
    "energy_curve",
    "eis_spectrum",
    "xps_deconvolution",
})
EXPERIMENTAL_RULES = frozenset({
    "steep_segment_densification",
    SHORT_SPAN_CURVE_FILTER_RULE,
})
KNOWN_ABLATION_RULES = frozenset({
    "endpoint_recovery",
    "connection_scorer",
    "global_cluster_assignment",
    "occlusion_bridging",
    "tangent_identity",
    "auto_k_arbiter",
    "label_hungarian",
    "steep_segment_densification",
})
CONNECTION_FEATURE_NAMES = (
    "bias",
    "dy_norm",
    "direction_mismatch",
    "gap_norm",
    "curvature_mismatch",
    "color_delta_norm",
    "width_delta_norm",
    "overlap_fraction",
)
DEFAULT_CONNECTION_WEIGHTS = (
    2.6,
    -2.0,
    -2.5,
    -0.8,
    -1.6,
    -0.9,
    -0.6,
    0.4,
)

_STEEP_SEGMENT_HUE_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "red": ((0, 18), (162, 179)),
    "orange": ((4, 36),),
    "yellow": ((18, 50),),
    "green": ((28, 100),),
    "cyan": ((75, 126),),
    "blue": ((90, 160),),
    "purple": ((120, 179),),
}
_STEEP_SEGMENT_DEFAULTS: dict[str, Any] = {
    "min_dy": 8,
    "max_dx": 10,
    "corridor": 6,
    "outside_cost": 9.0,
    "line_penalty": 0.12,
    "center_weight": 0.10,
    "min_inside": 0.65,
    "min_endpoint_support": 4,
    "min_dev": 1.1,
    "max_len_factor": 1.65,
    "eps": 0.9,
    "max_points": 32,
    "max_dy_fraction": 0.85,
    "max_dy_floor": 24,
    "neutral_min_dy": 12,
}
_STEEP_SEGMENT_NEUTRAL_COLORS = frozenset({"black", "gray", "grey", "unknown"})


def parse_disabled_rules(raw: str | None = None) -> set[str]:
    """Parse comma/semicolon-separated rule names used for controlled ablations."""
    value = os.environ.get(ABLATION_RULES_ENV, "") if raw is None else raw
    disabled: set[str] = set()
    for token in str(value or "").replace(";", ",").replace(" ", ",").split(","):
        name = token.strip().lower().replace("-", "_")
        if not name:
            continue
        if name == "all":
            disabled.update(KNOWN_ABLATION_RULES)
            continue
        if name in KNOWN_ABLATION_RULES:
            disabled.add(name)
    return disabled


def parse_enabled_experimental_rules(raw: str | None = None) -> set[str]:
    """Parse explicit opt-ins for experimental rules.

    Experimental rules stay off unless their canonical name is listed in
    ``MATCURVS_ENABLE_EXPERIMENTAL_RULES``.  ``all`` is accepted for isolated
    experiments, while unknown names are ignored during a deliberate ablation
    or canary run.
    """
    value = os.environ.get(EXPERIMENTAL_RULES_ENV, "") if raw is None else raw
    enabled: set[str] = set()
    for token in str(value or "").replace(";", ",").replace(" ", ",").split(","):
        name = token.strip().lower().replace("-", "_")
        if not name:
            continue
        if name == "all":
            enabled.update(EXPERIMENTAL_RULES)
            continue
        if name in EXPERIMENTAL_RULES:
            enabled.add(name)
    return enabled


def matcurvs_rule_disable_reason(name: str) -> str | None:
    """Return why a rule is disabled, or ``None`` when it is active."""
    normalized = str(name or "").strip().lower().replace("-", "_")
    if normalized in parse_disabled_rules():
        return "ablation_disabled"
    if (
        normalized in EXPERIMENTAL_RULES
        and normalized not in parse_enabled_experimental_rules()
    ):
        return "experimental_disabled"
    return None


def matcurvs_rule_enabled(name: str) -> bool:
    """Return whether a production or explicitly opted-in rule is active."""
    return matcurvs_rule_disable_reason(name) is None


def curve_pixel_points(curve: Mapping[str, Any]) -> list[list[float]]:
    """Return finite pixel points using the same fields as MatCurvs payloads."""
    raw_candidates = (
        curve.get("pixel_points"),
        curve.get("pixel_coordinates"),
        curve.get("points"),
    )
    for raw_points in raw_candidates:
        if raw_points is None or isinstance(raw_points, (str, bytes)):
            continue
        points: list[list[float]] = []
        try:
            iterator = iter(raw_points)
        except TypeError:
            continue
        for point in iterator:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError):
                continue
            if np.isfinite(x) and np.isfinite(y):
                points.append([x, y])
        if len(points) >= 2:
            return points
    return []


def curve_horizontal_span_fraction(
    curve: Mapping[str, Any],
    *,
    plot_width: float,
) -> float | None:
    """Measure a curve's horizontal coverage relative to a plot frame."""
    try:
        width = float(plot_width)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(width) or width <= 0:
        return None
    points = curve_pixel_points(curve)
    if len(points) < 2:
        return None
    xs = np.asarray([point[0] for point in points], dtype=float)
    fraction = float(np.ptp(xs)) / width
    return fraction if np.isfinite(fraction) else None


def short_span_curve_filter_applicable(figure_kind: str) -> bool:
    """Return whether the opt-in span rule is valid for this scientific figure."""
    normalized = str(figure_kind or "").strip().lower()
    return normalized not in SHORT_SPAN_CURVE_FILTER_PROTECTED_FIGURE_KINDS


def filter_short_span_curves(
    curves: Sequence[Mapping[str, Any]],
    *,
    plot_width: float,
    min_span_fraction: float,
) -> dict[str, Any]:
    """Reject candidate curves whose horizontal coverage is too small.

    This is an experimental post-filter.  It never removes a single curve,
    preserves unknown geometry, and keeps the widest candidate if every curve
    is below the threshold.  Callers choose when the rule is safe to enable.
    """
    threshold = float(min_span_fraction)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("min_span_fraction must be between 0 and 1")
    original = list(curves)
    evaluated = [
        {
            "index": index,
            "curve": curve,
            "span_fraction": curve_horizontal_span_fraction(
                curve,
                plot_width=plot_width,
            ),
        }
        for index, curve in enumerate(original)
    ]
    kept: list[Mapping[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    if len(original) <= 1:
        kept = original
    else:
        for item in evaluated:
            span_fraction = item["span_fraction"]
            if span_fraction is None or span_fraction >= threshold:
                kept.append(item["curve"])
            else:
                rejected.append({
                    "reason": "short_horizontal_span",
                    "curve_index": int(item["index"]),
                    "span_fraction": round(float(span_fraction), 6),
                    "min_span_fraction": round(threshold, 6),
                })
        if not kept and evaluated:
            winner = max(
                evaluated,
                key=lambda item: (
                    -1.0
                    if item["span_fraction"] is None
                    else float(item["span_fraction"]),
                    -int(item["index"]),
                ),
            )
            kept = [winner["curve"]]
            rejected = [
                item for item in rejected
                if int(item["curve_index"]) != int(winner["index"])
            ]
    return {
        "schema_version": SHORT_SPAN_CURVE_FILTER_SCHEMA,
        "curves": kept,
        "rejected": rejected,
        "policy": {
            "name": "short_horizontal_span",
            "min_span_fraction": round(threshold, 6),
            "original_count": len(original),
            "kept_count": len(kept),
            "rejected_count": len(rejected),
            "preserved_unknown_geometry": sum(
                item["span_fraction"] is None for item in evaluated
            ),
        },
    }


def steep_segment_densification_audit(
    reason: str,
    *,
    color_class: str = "unknown",
) -> dict[str, Any]:
    """Create the stable audit payload used when densification is skipped."""
    return {
        "schema_version": STEEP_SEGMENT_DENSIFICATION_SCHEMA,
        "applied": False,
        "gaps_checked": 0,
        "gaps_densified": 0,
        "inserted_points": 0,
        "reason": str(reason or "not_run"),
        "color_class": str(color_class or "unknown").strip().lower(),
    }


def _steep_segment_normalize_points(
    points: list[list[float]] | np.ndarray | None,
) -> tuple[list[list[float]], bool]:
    if points is None:
        return [], False
    try:
        source = list(points)
    except TypeError:
        return [], False
    normalized: list[list[float]] = []
    valid = True
    for point in source:
        if not isinstance(point, (list, tuple, np.ndarray)) or len(point) < 2:
            valid = False
            continue
        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            valid = False
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            valid = False
            continue
        normalized.append([x, y])
    return normalized, valid and len(normalized) == len(source)


def build_color_class_evidence_mask(
    image: np.ndarray | None,
    color_class: str,
    points: list[list[float]] | np.ndarray | None,
    *,
    hue_scale: float = 1.0,
) -> np.ndarray:
    """Build a same-colour evidence mask for one traced curve.

    Coloured curves use the validated HSV family.  Black/grey curves use a
    neutral-ink mask, while ``unknown`` estimates a hue from samples already on
    the traced curve so it does not hard-code an image-specific palette.
    """
    if image is None or getattr(image, "ndim", 0) < 2:
        return np.zeros((0, 0), dtype=bool)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    cls = str(color_class or "unknown").strip().lower().replace("-", "_")
    if cls == "grey":
        cls = "gray"
    if cls in {"black", "gray"}:
        upper_value = 205 if cls == "black" else 238
        return (saturation < 48) & (value < upper_value) & (value > 15)
    if cls in _STEEP_SEGMENT_HUE_RANGES:
        hue_mask = np.zeros(hue.shape, dtype=bool)
        for low, high in _STEEP_SEGMENT_HUE_RANGES[cls]:
            hue_mask |= (hue >= low) & (hue <= high)
        chroma = (
            image.max(axis=2).astype(np.int16)
            - image.min(axis=2).astype(np.int16)
        )
        return (
            hue_mask
            & (saturation >= 22.0 * float(hue_scale))
            & (value < 252)
            & (value >= 18)
            & (chroma >= 10)
        )

    height, width = hue.shape
    normalized, _ = _steep_segment_normalize_points(points)
    hues: list[int] = []
    neutral = 0
    total = 0
    step = max(1, len(normalized) // 24)
    for px, py in normalized[::step][:24]:
        x, y = int(round(px)), int(round(py))
        patch = hsv[
            max(0, y - 2) : min(height, y + 3),
            max(0, x - 2) : min(width, x + 3),
        ]
        if patch.size == 0:
            continue
        flat = patch.reshape(-1, 3)
        good = flat[(flat[:, 2] > 18) & (flat[:, 2] < 252)]
        if len(good) == 0:
            continue
        total += len(good)
        saturated = good[good[:, 1] >= 25]
        if len(saturated) >= max(2, len(good) // 3):
            hues.extend(saturated[:, 0].tolist())
        else:
            neutral += len(good)
    if hues and len(hues) >= max(6, total // 5):
        median_hue = float(np.median(hues))
        circular_distance = np.minimum(
            np.abs(hue.astype(float) - median_hue),
            180.0 - np.abs(hue.astype(float) - median_hue),
        )
        return (
            (circular_distance <= 28)
            & (saturation >= 20)
            & (value < 252)
            & (value >= 18)
        )
    if neutral >= 8:
        return (saturation < 55) & (value < 215) & (value > 15)
    return np.zeros(hue.shape, dtype=bool)


def steep_segment_gap_candidate(
    points: list[list[float]] | np.ndarray | None,
    color_class: str,
) -> bool:
    """Return whether adjacent points contain a steep gap worth inspecting."""
    normalized, valid = _steep_segment_normalize_points(points)
    if not valid or len(normalized) < 8:
        return False
    color_name = str(color_class or "unknown").strip().lower().replace("-", "_")
    if color_name == "grey":
        color_name = "gray"
    min_dy = int(_STEEP_SEGMENT_DEFAULTS["min_dy"])
    if color_name in _STEEP_SEGMENT_NEUTRAL_COLORS:
        min_dy = int(_STEEP_SEGMENT_DEFAULTS["neutral_min_dy"])
    max_dx = int(_STEEP_SEGMENT_DEFAULTS["max_dx"])
    for index in range(len(normalized) - 1):
        dx = abs(normalized[index + 1][0] - normalized[index][0])
        dy = abs(normalized[index + 1][1] - normalized[index][1])
        if dx <= max_dx and dy >= min_dy and dy >= 1.5 * max(dx, 1.0):
            return True
    return False


def _rdp_simplify_polyline(
    points: list[list[float]],
    *,
    epsilon: float,
) -> list[list[float]]:
    """Iterative Ramer-Douglas-Peucker simplification for long pixel paths."""
    if len(points) <= 2:
        return [list(point) for point in points]
    array = np.asarray(points, dtype=float)
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        segment_start = array[start]
        segment_end = array[end]
        segment = segment_end - segment_start
        denominator = max(1e-9, float(np.hypot(segment[0], segment[1])))
        subset = array[start + 1 : end]
        distances = np.abs(
            segment[0] * (segment_start[1] - subset[:, 1])
            - (segment_start[0] - subset[:, 0]) * segment[1]
        ) / denominator
        relative_index = int(np.argmax(distances))
        if float(distances[relative_index]) <= float(epsilon):
            continue
        split = start + 1 + relative_index
        keep.add(split)
        stack.append((start, split))
        stack.append((split, end))
    return [list(points[index]) for index in sorted(keep)]


def _steep_segment_mask_blocked_boxes(
    mask: np.ndarray,
    blocked_boxes: list[Any] | tuple[Any, ...] | None,
) -> np.ndarray:
    if not blocked_boxes:
        return mask
    output = mask.copy()
    height, width = output.shape
    for box in blocked_boxes:
        if not isinstance(box, (list, tuple, np.ndarray)) or len(box) < 4:
            continue
        try:
            x0, y0, x1, y1 = (float(box[index]) for index in range(4))
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            continue
        left = max(0, int(math.floor(min(x0, x1))))
        right = min(width - 1, int(math.ceil(max(x0, x1))))
        top = max(0, int(math.floor(min(y0, y1))))
        bottom = min(height - 1, int(math.ceil(max(y0, y1))))
        if right >= left and bottom >= top:
            output[top : bottom + 1, left : right + 1] = False
    return output


def densify_steep_track_segments(
    points: list[list[float]] | np.ndarray | None,
    image: np.ndarray | None,
    *,
    color_class: str,
    plot_frame: tuple[float, float, float, float] | list[float],
    blocked_boxes: list[Any] | tuple[Any, ...] | None = None,
    evidence_mask: np.ndarray | None = None,
    center_distance: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Recover a conservative pixel path across steep same-curve gaps.

    A gap between two adjacent exported trace points can skip a sharp peak or
    trough when a column-based tracer jumps several rows.  Linear interpolation
    invents unsupported pixels, so this rule only inserts points when the same
    colour class forms a connected path between the two endpoints.  The path is
    constrained to the plot frame, moves monotonically toward the destination
    row, stays close to the chord/corridor, and is simplified before export.
    """
    normalized, valid = _steep_segment_normalize_points(points)
    color_name = str(color_class or "unknown").strip().lower().replace("-", "_")
    if color_name == "grey":
        color_name = "gray"
    disabled_reason = matcurvs_rule_disable_reason("steep_segment_densification")
    if disabled_reason is not None:
        return normalized, steep_segment_densification_audit(
            disabled_reason,
            color_class=color_name,
        )
    if not valid:
        return normalized, steep_segment_densification_audit(
            "invalid_points",
            color_class=color_name,
        )
    if len(normalized) < 8:
        return normalized, steep_segment_densification_audit(
            "curve_too_short",
            color_class=color_name,
        )
    if image is None or getattr(image, "ndim", 0) < 2:
        return normalized, steep_segment_densification_audit(
            "image_unavailable",
            color_class=color_name,
        )

    cfg = dict(_STEEP_SEGMENT_DEFAULTS)
    if isinstance(config, dict):
        cfg.update(config)
    # Most curves contain no steep adjacent gap.  Avoid building a full-image
    # colour mask and distance transform for those curves; the frame-dependent
    # upper bound is still checked below once the mask exists for real work.
    if not steep_segment_gap_candidate(normalized, color_name):
        return normalized, steep_segment_densification_audit(
            "no_steep_gap",
            color_class=color_name,
        )
    if evidence_mask is None:
        mask = build_color_class_evidence_mask(
            image,
            color_name,
            normalized,
            hue_scale=float(cfg.get("hue_scale", 1.0)),
        )
    else:
        mask = np.asarray(evidence_mask)
        if mask.ndim != 2 or mask.shape != image.shape[:2]:
            return normalized, steep_segment_densification_audit(
                "invalid_evidence_mask",
                color_class=color_name,
            )
        mask = mask.astype(bool, copy=False)
    mask = _steep_segment_mask_blocked_boxes(mask, blocked_boxes)
    if not np.any(mask):
        return normalized, steep_segment_densification_audit(
            "empty_colour_evidence",
            color_class=color_name,
        )

    try:
        frame_values = [float(plot_frame[index]) for index in range(4)]
    except (TypeError, ValueError, IndexError):
        return normalized, steep_segment_densification_audit(
            "invalid_plot_frame",
            color_class=color_name,
        )
    if not all(math.isfinite(value) for value in frame_values):
        return normalized, steep_segment_densification_audit(
            "invalid_plot_frame",
            color_class=color_name,
        )
    x0f, y0f, x1f, y1f = frame_values
    if x1f < x0f:
        x0f, x1f = x1f, x0f
    if y1f < y0f:
        y0f, y1f = y1f, y0f
    height, width = mask.shape
    inner_left = max(0, int(math.floor(x0f)) + 3)
    inner_right = min(width - 1, int(math.ceil(x1f)) - 3)
    inner_top = max(0, int(math.floor(y0f)) + 3)
    inner_bottom = min(height - 1, int(math.ceil(y1f)) - 3)
    if inner_right <= inner_left or inner_bottom <= inner_top:
        return normalized, steep_segment_densification_audit(
            "plot_frame_too_small",
            color_class=color_name,
        )

    plot_height = max(1.0, float(inner_bottom - inner_top))
    raw_max_dy = cfg.get("max_dy")
    if isinstance(raw_max_dy, (int, float)) and math.isfinite(float(raw_max_dy)):
        max_dy = max(1, int(round(float(raw_max_dy))))
    else:
        max_dy = max(
            int(cfg.get("max_dy_floor", 24)),
            int(round(plot_height * float(cfg.get("max_dy_fraction", 0.85)))),
        )
    min_dy = int(cfg.get("min_dy", 8))
    if color_name in _STEEP_SEGMENT_NEUTRAL_COLORS:
        min_dy = int(cfg.get("neutral_min_dy", 12))
    max_dx = int(cfg.get("max_dx", 10))
    corridor = max(1, int(cfg.get("corridor", 6)))
    outside_cost = max(1.0, float(cfg.get("outside_cost", 9.0)))
    line_penalty = max(0.0, float(cfg.get("line_penalty", 0.12)))
    center_weight = max(0.0, float(cfg.get("center_weight", 0.10)))
    min_inside = float(np.clip(float(cfg.get("min_inside", 0.65)), 0.0, 1.0))
    min_endpoint_support = max(
        0,
        int(cfg.get("min_endpoint_support", 4)),
    )
    min_deviation = max(0.0, float(cfg.get("min_dev", 1.1)))
    max_length_factor = max(1.0, float(cfg.get("max_len_factor", 1.65)))
    epsilon = max(0.0, float(cfg.get("eps", 0.9)))
    max_points = max(0, int(cfg.get("max_points", 32)))

    if center_weight > 0.0:
        if (
            isinstance(center_distance, np.ndarray)
            and center_distance.shape == mask.shape
        ):
            distance_transform = center_distance
        else:
            distance_transform = cv2.distanceTransform(
                mask.astype(np.uint8),
                cv2.DIST_L2,
                3,
            )
    else:
        distance_transform = None

    work: list[list[float]] = []
    gaps_checked = 0
    gaps_densified = 0
    inserted_total = 0
    for index in range(len(normalized) - 1):
        start_point = np.asarray(normalized[index], dtype=float)
        end_point = np.asarray(normalized[index + 1], dtype=float)
        work.append([float(start_point[0]), float(start_point[1])])
        dx = abs(float(end_point[0] - start_point[0]))
        dy = abs(float(end_point[1] - start_point[1]))
        if not (
            dx <= max_dx
            and min_dy <= dy <= max_dy
            and dy >= 1.5 * max(dx, 1.0)
        ):
            continue
        gaps_checked += 1
        ax, ay = int(round(start_point[0])), int(round(start_point[1]))
        bx, by = int(round(end_point[0])), int(round(end_point[1]))
        xlo = max(inner_left, min(ax, bx) - corridor)
        xhi = min(inner_right, max(ax, bx) + corridor)
        ylo = max(inner_top, min(ay, by) - 2)
        yhi = min(inner_bottom, max(ay, by) + 2)
        if xlo > xhi or ylo > yhi:
            continue

        def nearest_evidence(px: int, py: int) -> tuple[int, int] | None:
            best: tuple[int, int, int] | None = None
            for yy in range(max(ylo, py - 3), min(yhi, py + 3) + 1):
                for xx in range(max(xlo, px - 3), min(xhi, px + 3) + 1):
                    if not mask[yy, xx]:
                        continue
                    distance_sq = (xx - px) ** 2 + (yy - py) ** 2
                    if best is None or distance_sq < best[0]:
                        best = (distance_sq, xx, yy)
            if best is None or best[0] > 9:
                return None
            return best[1], best[2]

        source = nearest_evidence(ax, ay)
        target = nearest_evidence(bx, by)
        if source is None or target is None:
            continue
        if min_endpoint_support:
            sx, sy = source
            tx, ty = target
            support_source = int(
                mask[
                    max(ylo, sy - 3) : min(yhi, sy + 3) + 1,
                    max(xlo, sx - 3) : min(xhi, sx + 3) + 1,
                ].sum()
            )
            support_target = int(
                mask[
                    max(ylo, ty - 3) : min(yhi, ty + 3) + 1,
                    max(xlo, tx - 3) : min(xhi, tx + 3) + 1,
                ].sum()
            )
            if min(support_source, support_target) < min_endpoint_support:
                continue

        source_node = (source[1], source[0])
        target_node = (target[1], target[0])
        direction_y = 0 if target_node[0] == source_node[0] else (
            1 if target_node[0] > source_node[0] else -1
        )
        distances: dict[tuple[int, int], float] = {source_node: 0.0}
        previous: dict[tuple[int, int], tuple[int, int]] = {}
        queue: list[tuple[float, int, int]] = [
            (0.0, source_node[0], source_node[1])
        ]
        found = False
        while queue:
            cost_so_far, y, x = heapq.heappop(queue)
            if cost_so_far > distances.get((y, x), float("inf")) + 1e-9:
                continue
            if (y, x) == target_node:
                found = True
                break
            for delta_x in (-1, 0, 1):
                for delta_y in (-1, 0, 1):
                    if delta_x == 0 and delta_y == 0:
                        continue
                    nx = x + delta_x
                    ny = y + delta_y
                    if not (xlo <= nx <= xhi and ylo <= ny <= yhi):
                        continue
                    if direction_y > 0 and (delta_y < 0 or ny > target_node[0]):
                        continue
                    if direction_y < 0 and (delta_y > 0 or ny < target_node[0]):
                        continue
                    if direction_y == 0 and (delta_y != 0 or ny != target_node[0]):
                        continue
                    step = math.hypot(delta_x, delta_y)
                    if mask[ny, nx]:
                        fraction = (
                            0.0
                            if end_point[1] == start_point[1]
                            else (ny - start_point[1])
                            / (end_point[1] - start_point[1])
                        )
                        interpolated_x = start_point[0] + (
                            end_point[0] - start_point[0]
                        ) * max(0.0, min(1.0, fraction))
                        center_cost = 0.0
                        if distance_transform is not None:
                            center_cost = (
                                center_weight
                                * max(0.0, 2.5 - float(distance_transform[ny, nx]))
                                / 2.5
                            )
                        move_cost = step * (
                            1.0
                            + line_penalty * abs(nx - interpolated_x)
                            + center_cost
                        )
                    else:
                        move_cost = step * outside_cost
                    next_cost = cost_so_far + move_cost
                    if next_cost < distances.get((ny, nx), float("inf")):
                        distances[(ny, nx)] = next_cost
                        previous[(ny, nx)] = (y, x)
                        heapq.heappush(queue, (next_cost, ny, nx))
        if not found:
            continue
        path: list[list[float]] = []
        cursor = target_node
        while True:
            path.append([float(cursor[1]), float(cursor[0])])
            if cursor == source_node:
                break
            cursor = previous[cursor]
        path.reverse()
        inside = sum(bool(mask[int(y), int(x)]) for x, y in path)
        inside_ratio = inside / max(1, len(path))
        straight_length = math.hypot(
            end_point[0] - start_point[0],
            end_point[1] - start_point[1],
        )
        path_length = sum(
            math.hypot(
                path[step + 1][0] - path[step][0],
                path[step + 1][1] - path[step][1],
            )
            for step in range(len(path) - 1)
        )
        path_array = np.asarray(path, dtype=float)
        chord = end_point - start_point
        chord_length = max(1e-9, float(np.hypot(chord[0], chord[1])))
        deviation = (
            float(
                np.max(
                    np.abs(
                        chord[0] * (start_point[1] - path_array[:, 1])
                        - (start_point[0] - path_array[:, 0]) * chord[1]
                    )
                )
                / chord_length
            )
            if len(path_array)
            else 0.0
        )
        if (
            inside_ratio < min_inside
            or path_length
            > max(
                straight_length * max_length_factor,
                straight_length + 30.0,
            )
            or deviation < min_deviation
        ):
            continue
        inner = _rdp_simplify_polyline(path[1:-1], epsilon=epsilon)
        if not inner or max_points <= 0:
            continue
        if len(inner) > max_points:
            selected_indices = np.linspace(
                0,
                len(inner) - 1,
                max_points,
            ).round().astype(int)
            inner = [
                inner[index]
                for index in sorted(set(selected_indices.tolist()))
            ]
        work.extend(inner)
        gaps_densified += 1
        inserted_total += len(inner)
    work.append([float(normalized[-1][0]), float(normalized[-1][1])])
    reason = (
        "same_colour_evidence_path"
        if gaps_densified
        else "no_verified_same_colour_path"
        if gaps_checked
        else "no_steep_gap"
    )
    return work, {
        "schema_version": STEEP_SEGMENT_DENSIFICATION_SCHEMA,
        "applied": bool(gaps_densified),
        "gaps_checked": gaps_checked,
        "gaps_densified": gaps_densified,
        "inserted_points": inserted_total,
        "reason": reason,
        "color_class": color_name,
        "min_dy_px": min_dy,
        "max_dy_px": max_dy,
    }


def _empty_endpoint_report() -> dict[str, Any]:
    return {
        "schema_version": ENDPOINT_RECOVERY_SCHEMA,
        "front": {
            "applied": False,
            "recovered_px": 0,
            "confidence": 0.0,
            "reason": "not_needed",
        },
        "back": {
            "applied": False,
            "recovered_px": 0,
            "confidence": 0.0,
            "reason": "not_needed",
        },
    }


def _local_endpoint_slope(points: np.ndarray, *, front: bool) -> float:
    """Robust one-pixel slope from a short smooth neighbourhood of an endpoint."""
    if len(points) < 3:
        return 0.0
    window = points[:12] if front else points[-12:]
    if len(window) < 3:
        return 0.0
    dx = np.diff(window[:, 0])
    dy = np.diff(window[:, 1])
    valid = np.abs(dx) >= 0.5
    if not np.any(valid):
        return 0.0
    slopes = dy[valid] / dx[valid]
    # Reject one-pixel outliers and vertical peak walls from skewing prediction.
    slopes = slopes[np.isfinite(slopes)]
    if len(slopes) == 0:
        return 0.0
    return float(np.median(np.clip(slopes, -2.5, 2.5)))


def _mask_column_clusters(
    mask_column: np.ndarray,
    *,
    top: int,
    bottom: int,
    max_gap: int = 2,
) -> list[tuple[float, int, int]]:
    """Return ``(median_y, y0, y1)`` clusters in one vertical mask column."""
    ys = np.flatnonzero(mask_column[top : bottom + 1]) + top
    if len(ys) == 0:
        return []
    groups = np.split(ys, np.where(np.diff(ys) > max_gap)[0] + 1)
    clusters: list[tuple[float, int, int]] = []
    for group in groups:
        if len(group) == 0:
            continue
        y0 = int(group[0])
        y1 = int(group[-1])
        clusters.append((float(np.median(group)), y0, y1))
    return clusters


def recover_curve_endpoints(
    image: np.ndarray,
    mask: np.ndarray,
    frame: tuple[int, int, int, int],
    points: list[list[float]] | np.ndarray,
    *,
    max_gap_px: int | None = None,
    min_span_ratio: float = 0.30,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Recover short truncated starts/ends using same-colour mask evidence.

    The function only extends **outside** the existing endpoint with short,
    locally continuous evidence from the same colour-group mask.  It does not
    force a curve to the frame boundary, does not cross a long gap, and does not
    extend through a column dominated by a vertical axis rule.  Every accepted
    extension is written into the returned audit object.
    """
    source = np.asarray(points if points is not None else [], dtype=float)
    report = _empty_endpoint_report()
    if not matcurvs_rule_enabled("endpoint_recovery"):
        report["front"]["reason"] = "ablation_disabled"
        report["back"]["reason"] = "ablation_disabled"
        if source.ndim != 2 or source.shape[1] < 2:
            return [], report
        return [[float(x), float(y)] for x, y in source[:, :2]], report
    if source.ndim != 2 or len(source) < 8 or source.shape[1] < 2:
        return [[float(x), float(y)] for x, y in source.reshape(-1, 2)], report

    order = np.argsort(source[:, 0], kind="stable")
    source = source[order]
    # Keep unique finite x positions; the dense interpolation happens later.
    finite = np.all(np.isfinite(source[:, :2]), axis=1)
    source = source[finite]
    if len(source) < 8:
        return [[float(x), float(y)] for x, y in source], report
    _, unique_index = np.unique(source[:, 0], return_index=True)
    source = source[np.sort(unique_index)]

    x0, y0, x1, y1 = (int(round(float(value))) for value in frame)
    plot_width = max(1.0, float(x1 - x0))
    plot_height = max(1.0, float(y1 - y0))
    if float(np.ptp(source[:, 0])) < plot_width * float(min_span_ratio):
        report["front"]["reason"] = "curve_too_short"
        report["back"]["reason"] = "curve_too_short"
        return [[float(x), float(y)] for x, y in source], report
    if image is None or mask is None or mask.ndim != 2:
        return [[float(x), float(y)] for x, y in source], report

    image_height, image_width = mask.shape[:2]
    inner_left = min(image_width - 1, max(0, x0 + 3))
    inner_right = max(0, min(image_width - 1, x1 - 3))
    inner_top = min(image_height - 1, max(0, y0 + 3))
    inner_bottom = max(0, min(image_height - 1, y1 - 2))
    if inner_right <= inner_left or inner_bottom <= inner_top:
        return [[float(x), float(y)] for x, y in source], report

    allowed_gap = int(
        max_gap_px
        if max_gap_px is not None
        else max(4, min(int(round(plot_width * 0.028)), 12))
    )
    allowed_gap = max(1, allowed_gap)
    base_tolerance = max(4.0, min(12.0, plot_height * 0.030))
    gap_budget = 2 if allowed_gap >= 6 else 1
    max_slope = max(1.25, 2.5 * plot_height / plot_width)

    def extend_one_side(
        work: np.ndarray,
        *,
        front: bool,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        audit = {
            "applied": False,
            "recovered_px": 0,
            "confidence": 0.0,
            "reason": "no_same_colour_continuation",
        }
        edge_x = float(work[0, 0] if front else work[-1, 0])
        edge_y = float(work[0, 1] if front else work[-1, 1])
        boundary_x = inner_left if front else inner_right
        distance_to_boundary = edge_x - boundary_x if front else boundary_x - edge_x
        if distance_to_boundary <= 0.25:
            audit["reason"] = "already_at_plot_boundary"
            return work, audit

        slope = float(
            np.clip(_local_endpoint_slope(work, front=front), -max_slope, max_slope)
        )
        direction = -1 if front else 1
        recovered: list[tuple[int, float]] = []
        misses = 0
        attempted = 0
        column_limit = int(round(boundary_x))
        for step in range(1, allowed_gap + 1):
            column_x = int(round(edge_x + direction * step))
            if front and column_x < column_limit:
                break
            if not front and column_x > column_limit:
                break
            if not (0 <= column_x < image_width):
                break
            attempted += 1
            predicted_y = edge_y + slope * direction * step
            if not (inner_top <= predicted_y <= inner_bottom):
                break
            tolerance = base_tolerance + 0.03 * step
            total_column_ink = int(
                np.count_nonzero(mask[inner_top : inner_bottom + 1, column_x])
            )
            # A long vertical rule/grid line is a structural barrier.  Do not
            # skip over it and re-acquire a curve on the far side.
            if total_column_ink > max(12, int(plot_height * 0.28)):
                audit["reason"] = "vertical_axis_barrier"
                break
            clusters = _mask_column_clusters(
                mask[:, column_x],
                top=inner_top,
                bottom=inner_bottom,
            )
            candidates = [
                item
                for item in clusters
                if abs(item[0] - predicted_y) <= tolerance
            ]
            if not candidates:
                misses += 1
                if misses > gap_budget:
                    break
                continue
            # Two equally plausible clusters make endpoint identity ambiguous;
            # stop rather than guessing through a crossing or annotation.
            candidates.sort(key=lambda item: abs(item[0] - predicted_y))
            if (
                len(candidates) >= 2
                and abs(candidates[1][0] - predicted_y)
                <= max(2.0, 0.55 * tolerance)
            ):
                break
            chosen_y, group_y0, group_y1 = candidates[0]
            run_height = float(group_y1 - group_y0 + 1)
            # A tall vertical run at the frame edge is an axis/grid line, not a
            # sloped curve continuation.
            if (
                abs(slope) < 0.55
                and (
                    run_height > max(10.0, plot_height * 0.16)
                    or total_column_ink > max(12, int(plot_height * 0.28))
                )
            ):
                break
            recovered.append((column_x, float(chosen_y)))
            misses = 0

        near_boundary = distance_to_boundary <= 2.0
        minimum_points = 1 if near_boundary else 2
        if len(recovered) < minimum_points:
            return work, audit
        # Reject a weak isolated extension at an interior endpoint.
        if not near_boundary and len(recovered) / max(1, attempted) < 0.25:
            audit["reason"] = "weak_continuation_density"
            return work, audit
        recovered.sort(key=lambda item: item[0])
        additions = np.asarray(recovered, dtype=float)
        combined = (
            np.vstack((additions, work))
            if front
            else np.vstack((work, additions))
        )
        audit.update({
            "applied": True,
            "recovered_px": int(len(recovered)),
            "confidence": round(
                float(np.clip(0.60 + 0.08 * len(recovered), 0.60, 0.94)),
                4,
            ),
            "reason": "same_colour_local_continuation",
            "slope": round(slope, 4),
        })
        return combined, audit

    extended, front_audit = extend_one_side(source, front=True)
    extended, back_audit = extend_one_side(extended, front=False)
    report["front"] = front_audit
    report["back"] = back_audit
    return [[float(x), float(y)] for x, y in extended], report


def _track_points(track: dict[str, Any]) -> np.ndarray:
    raw = track.get("pixel_points") if isinstance(track, dict) else None
    try:
        points = np.asarray(raw if raw is not None else [], dtype=float)
    except (TypeError, ValueError):
        return np.zeros((0, 2), dtype=float)
    if points.ndim != 2 or points.shape[1] < 2:
        return np.zeros((0, 2), dtype=float)
    points = points[:, :2]
    return points[np.all(np.isfinite(points), axis=1)]


def _sorted_unique_points(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 2), dtype=float)
    order = np.argsort(points[:, 0], kind="stable")
    points = points[order]
    _, unique_index = np.unique(points[:, 0], return_index=True)
    return points[np.sort(unique_index)]


def _local_line_fit(points: np.ndarray, *, side: str, limit: int = 18) -> tuple[float, float]:
    """Return ``slope, intercept`` from one endpoint neighbourhood."""
    if len(points) < 2:
        return 0.0, float(points[-1, 1]) if len(points) else 0.0
    window = points[-limit:] if side == "back" else points[:limit]
    if len(window) < 2 or float(np.ptp(window[:, 0])) < 1.0:
        return 0.0, float(np.median(window[:, 1]))
    # Endpoint neighbourhoods are intentionally short, so an L1-style median
    # slope is more robust than an unweighted least-squares fit around peaks.
    dx = np.diff(window[:, 0])
    dy = np.diff(window[:, 1])
    valid = np.abs(dx) >= 0.5
    slopes = dy[valid] / dx[valid] if np.any(valid) else np.asarray([0.0])
    slopes = slopes[np.isfinite(slopes)]
    slope = float(np.median(slopes)) if len(slopes) else 0.0
    anchor_x = float(window[-1, 0] if side == "back" else window[0, 0])
    anchor_y = float(np.median(window[-min(4, len(window)):, 1]) if side == "back" else np.median(window[: min(4, len(window)), 1]))
    intercept = anchor_y - slope * anchor_x
    return slope, intercept


def merge_occluded_track_segments(
    tracks: list[dict[str, Any]],
    *,
    frame: tuple[int, int, int, int],
    max_gap_px: int | None = None,
    max_gap_fraction: float = 0.16,
    min_points: int = 4,
) -> list[dict[str, Any]]:
    """Join same-colour fragments separated by a long text/legend occlusion.

    A merge is accepted only when the right fragment's first few observations
    continue the left fragment's extrapolated endpoint, their local slopes are
    compatible, and no third active track occupies the same corridor.  The
    missing columns are linearly interpolated and recorded explicitly in
    ``occlusion_bridges``; they are not presented as raw observations.
    """
    if not matcurvs_rule_enabled("occlusion_bridging"):
        return [dict(track) for track in tracks]
    x0, _y0, x1, y1 = (int(round(float(value))) for value in frame)
    plot_width = max(1.0, float(x1 - x0))
    plot_height = max(1.0, float(y1 - _y0))
    allowed_gap = int(
        max_gap_px
        if max_gap_px is not None
        else max(12, int(round(plot_width * max(0.02, float(max_gap_fraction)))))
    )
    work: list[dict[str, Any]] = []
    for track in tracks:
        points = _sorted_unique_points(_track_points(track))
        if len(points) < min_points:
            continue
        copied = dict(track)
        copied["pixel_points"] = points.tolist()
        work.append(copied)
    if len(work) < 2:
        return work

    def _corridor_evidence(
        candidate: np.ndarray,
        *,
        left_x: float,
        right_x: float,
        slope: float,
        intercept: float,
        tolerance: float,
    ) -> bool:
        if len(candidate) == 0:
            return False
        selected = candidate[
            (candidate[:, 0] >= left_x - tolerance)
            & (candidate[:, 0] <= right_x + tolerance)
        ]
        if len(selected) == 0:
            return False
        predicted = slope * selected[:, 0] + intercept
        return bool(np.any(np.abs(selected[:, 1] - predicted) <= tolerance))

    while True:
        candidates: list[tuple[float, int, int, dict[str, Any]]] = []
        for first_index, first in enumerate(work):
            first_points = _sorted_unique_points(_track_points(first))
            if len(first_points) < 3:
                continue
            first_end_x = float(first_points[-1, 0])
            first_slope, first_intercept = _local_line_fit(first_points, side="back")
            for second_index, second in enumerate(work):
                if first_index == second_index:
                    continue
                second_points = _sorted_unique_points(_track_points(second))
                if len(second_points) < 3:
                    continue
                second_start_x = float(second_points[0, 0])
                gap = second_start_x - first_end_x
                if gap <= 1.0 or gap > float(allowed_gap):
                    continue
                horizon = min(8, len(second_points))
                tail = second_points[:horizon]
                predicted = first_slope * tail[:, 0] + first_intercept
                residual = float(np.median(np.abs(predicted - tail[:, 1])))
                tolerance = max(4.0, plot_height * 0.025) + min(18.0, gap * 0.075)
                if residual > tolerance:
                    continue
                second_slope, _ = _local_line_fit(second_points, side="front")
                slope_tolerance = max(0.75, 0.75 * max(abs(first_slope), abs(second_slope)))
                slope_delta = abs(second_slope - first_slope)
                if slope_delta > slope_tolerance and residual > tolerance * 0.55:
                    continue
                ambiguous = False
                for third_index, third in enumerate(work):
                    if third_index in {first_index, second_index}:
                        continue
                    third_points = _track_points(third)
                    if _corridor_evidence(
                        third_points,
                        left_x=first_end_x,
                        right_x=second_start_x,
                        slope=first_slope,
                        intercept=first_intercept,
                        tolerance=tolerance,
                    ):
                        ambiguous = True
                        break
                if ambiguous:
                    continue
                cost = residual + 0.16 * slope_delta + 0.035 * gap
                candidates.append((cost, first_index, second_index, {
                    "left_x": first_end_x,
                    "right_x": second_start_x,
                    "gap_px": round(gap, 3),
                    "residual_px": round(residual, 4),
                    "slope_delta": round(slope_delta, 5),
                    "confidence": round(float(np.clip(1.0 - residual / max(1.0, tolerance * 2.0), 0.55, 0.96)), 4),
                }))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0])
        _cost, left_index, right_index, audit = candidates[0]
        left = work[left_index]
        right = work[right_index]
        left_points = _sorted_unique_points(_track_points(left))
        right_points = _sorted_unique_points(_track_points(right))
        bridge_left = float(left_points[-1, 0])
        bridge_right = float(right_points[0, 0])
        gap_columns = np.arange(int(np.floor(bridge_left)) + 1, int(np.ceil(bridge_right)), dtype=float)
        gap_columns = gap_columns[(gap_columns > bridge_left + 0.25) & (gap_columns < bridge_right - 0.25)]
        bridge_points: list[list[float]] = []
        if len(gap_columns):
            bridge_y = np.interp(
                gap_columns,
                [bridge_left, bridge_right],
                [float(left_points[-1, 1]), float(right_points[0, 1])],
            )
            bridge_points = np.column_stack((gap_columns, bridge_y)).astype(float).tolist()
        merged_points = np.asarray(
            left_points.tolist() + bridge_points + right_points.tolist(),
            dtype=float,
        )
        merged_points = _sorted_unique_points(merged_points)
        merged = dict(left)
        merged["pixel_points"] = merged_points.tolist()
        merged["x_span_px"] = float(np.ptp(merged_points[:, 0]))
        merged["observations"] = int(left.get("observations") or len(left_points)) + int(
            right.get("observations") or len(right_points)
        )
        merged["occlusion_bridges"] = [
            *list(left.get("occlusion_bridges") or []),
            *list(right.get("occlusion_bridges") or []),
            {
                "schema_version": OCCLUSION_BRIDGE_SCHEMA,
                **audit,
                "interpolated_points": int(len(bridge_points)),
                "merged_track_labels": [
                    str(left.get("label") or ""),
                    str(right.get("label") or ""),
                ],
            },
        ]
        merged["occlusion_bridge_count"] = len(merged["occlusion_bridges"])
        work[left_index] = merged
        work.pop(right_index)
    return work


def _linear_prediction(slope: float, intercept: float, xs: np.ndarray) -> np.ndarray:
    return slope * np.asarray(xs, dtype=float) + intercept


def resolve_tangent_identity_switches(
    tracks: list[dict[str, Any]],
    *,
    frame: tuple[int, int, int, int],
    min_overlap_points: int = 3,
    lookahead: int = 8,
) -> list[dict[str, Any]]:
    """Repair identity swaps after a tangent/crossing overlap window.

    The streaming matcher already prefers velocity continuity at the instant a
    merged cluster splits.  A short post-split branch exchange can still happen
    when both the position and instantaneous velocity are nearly tied.  This
    pass evaluates a window of post-split points against each track's
    pre-overlap linear continuation and swaps the tails only on a clear cost
    margin.
    """
    if not matcurvs_rule_enabled("tangent_identity"):
        return [dict(track) for track in tracks]
    x0, y0, x1, y1 = (int(round(float(value))) for value in frame)
    plot_width = max(1.0, float(x1 - x0))
    plot_height = max(1.0, float(y1 - y0))
    copies: list[dict[str, Any]] = []
    for track in tracks:
        item = dict(track)
        item["pixel_points"] = _sorted_unique_points(_track_points(track)).tolist()
        copies.append(item)
    if len(copies) < 2:
        return copies
    tolerance = max(2.2, plot_height * 0.012)
    margin_px = max(2.0, plot_height * 0.015)
    for first_index in range(len(copies)):
        for second_index in range(first_index + 1, len(copies)):
            first_points = _sorted_unique_points(_track_points(copies[first_index]))
            second_points = _sorted_unique_points(_track_points(copies[second_index]))
            if len(first_points) < 8 or len(second_points) < 8:
                continue
            common_x = np.intersect1d(first_points[:, 0], second_points[:, 0])
            if len(common_x) < min_overlap_points + lookahead + 5:
                continue
            first_y = np.interp(common_x, first_points[:, 0], first_points[:, 1])
            second_y = np.interp(common_x, second_points[:, 0], second_points[:, 1])
            near = np.abs(first_y - second_y) <= tolerance
            if not np.any(near):
                continue
            edges = np.flatnonzero(np.diff(np.r_[False, near, False]))
            runs = [(int(edges[index]), int(edges[index + 1])) for index in range(0, len(edges), 2)]
            swapped_any = False
            for run_start, run_end in runs:
                if run_end - run_start < min_overlap_points:
                    continue
                if run_start < 5 or run_end + lookahead > len(common_x):
                    continue
                same_domain = abs(float(first_points[-1, 0]) - float(second_points[-1, 0])) <= max(
                    5.0, plot_width * 0.035
                )
                if not same_domain:
                    continue
                pre_start = max(0, run_start - 12)
                pre_x = common_x[pre_start:run_start]
                if len(pre_x) < 4:
                    continue
                first_slope, first_intercept = np.polyfit(
                    pre_x,
                    first_y[pre_start:run_start],
                    1,
                )
                second_slope, second_intercept = np.polyfit(
                    pre_x,
                    second_y[pre_start:run_start],
                    1,
                )
                switch_index = run_end - 1
                post_x = common_x[switch_index + 1 : switch_index + 1 + lookahead]
                if len(post_x) < max(3, lookahead // 2):
                    continue
                post_first = first_y[switch_index + 1 : switch_index + 1 + len(post_x)]
                post_second = second_y[switch_index + 1 : switch_index + 1 + len(post_x)]
                pred_first = _linear_prediction(first_slope, first_intercept, post_x)
                pred_second = _linear_prediction(second_slope, second_intercept, post_x)
                current_cost = float(
                    np.mean(np.abs(pred_first - post_first))
                    + np.mean(np.abs(pred_second - post_second))
                )
                swapped_cost = float(
                    np.mean(np.abs(pred_first - post_second))
                    + np.mean(np.abs(pred_second - post_first))
                )
                cost_gain = current_cost - swapped_cost
                if cost_gain < margin_px:
                    continue
                switch_x = float(common_x[switch_index])
                # A swap requires the two tails to be genuinely different;
                # otherwise the "repair" is just noise around an overlap.
                if float(np.median(np.abs(post_first - post_second))) < margin_px:
                    continue
                tail_mask_first = first_points[:, 0] > switch_x
                tail_mask_second = second_points[:, 0] > switch_x
                tail_x_first = first_points[tail_mask_first, 0]
                tail_x_second = second_points[tail_mask_second, 0]
                if len(tail_x_first) < 3 or len(tail_x_second) < 3:
                    continue
                original_first = first_points.copy()
                original_second = second_points.copy()
                new_first_tail = np.interp(
                    tail_x_first,
                    original_second[:, 0],
                    original_second[:, 1],
                )
                new_second_tail = np.interp(
                    tail_x_second,
                    original_first[:, 0],
                    original_first[:, 1],
                )
                first_points[tail_mask_first, 1] = new_first_tail
                second_points[tail_mask_second, 1] = new_second_tail
                copies[first_index]["pixel_points"] = first_points.tolist()
                copies[second_index]["pixel_points"] = second_points.tolist()
                copies[first_index].setdefault("tangent_identity_repairs", []).append({
                    "schema_version": TANGENT_REPAIR_SCHEMA,
                    "switch_x": round(switch_x, 3),
                    "cost_gain_px": round(cost_gain, 4),
                    "overlap_points": int(run_end - run_start),
                })
                copies[second_index].setdefault("tangent_identity_repairs", []).append({
                    "schema_version": TANGENT_REPAIR_SCHEMA,
                    "switch_x": round(switch_x, 3),
                    "cost_gain_px": round(cost_gain, 4),
                    "overlap_points": int(run_end - run_start),
                })
                swapped_any = True
                # A single tangent/crossing event is repaired at a time; the
                # common-y cache above is intentionally not reused after a swap.
                break
            if swapped_any:
                copies[first_index]["x_span_px"] = float(np.ptp(first_points[:, 0]))
                copies[second_index]["x_span_px"] = float(np.ptp(second_points[:, 0]))
    return copies


def color_distance(first: Any, second: Any) -> float:
    """Normalised opponent-colour distance (0 same, up to 2 different)."""
    if first is None or second is None:
        return 0.0
    try:
        a = np.asarray(first, dtype=float)
        b = np.asarray(second, dtype=float)
        if a.shape != (3,) or b.shape != (3,):
            return 0.0
        vector_a = a[1:3] - 128.0
        vector_b = b[1:3] - 128.0
        chroma_a = float(np.linalg.norm(vector_a))
        chroma_b = float(np.linalg.norm(vector_b))
        # Black/grey traces share one neutral colour group in MatCurvs.  Their
        # L difference must not be interpreted as a different curve colour.
        if chroma_a <= 20.0 and chroma_b <= 20.0:
            return 0.0
        if chroma_a <= 20.0 or chroma_b <= 20.0:
            return 0.75
        cosine = float(np.clip(np.dot(vector_a, vector_b) / (chroma_a * chroma_b), -1.0, 1.0))
        hue_distance = 1.0 - cosine
        chroma_distance = abs(chroma_a - chroma_b) / max(20.0, max(chroma_a, chroma_b))
        return float(np.clip(0.85 * hue_distance + 0.15 * chroma_distance, 0.0, 2.0))
    except (TypeError, ValueError):
        return 0.0


_lab_distance = color_distance


def sample_cluster_labs(
    image: np.ndarray,
    mask: np.ndarray,
    column_x: int,
    clusters: list[float],
    *,
    radius: int = 2,
) -> list[list[float] | None]:
    """Sample one Lab colour per vertical cluster on a curve mask column.

    Only pixels that belong to the active colour mask are sampled, so a dark
    axis or a differently coloured crossing curve next to the candidate cannot
    overwrite the continuation colour.  Missing/ambiguous samples remain
    ``None`` and contribute zero colour evidence in the scorer.
    """
    if image is None or mask is None or image.ndim != 3 or mask.ndim != 2:
        return [None for _ in clusters]
    height, width = mask.shape[:2]
    labs: list[list[float] | None] = []
    x = int(column_x)
    if not 0 <= x < width:
        return [None for _ in clusters]
    x0 = max(0, x - radius)
    x1 = min(width, x + radius + 1)
    for candidate_y in clusters:
        y = int(round(float(candidate_y)))
        y0 = max(0, y - radius)
        y1 = min(height, y + radius + 1)
        patch_mask = mask[y0:y1, x0:x1] > 0
        patch_bgr = image[y0:y1, x0:x1]
        if not patch_mask.any() or patch_bgr.size == 0:
            labs.append(None)
            continue
        pixels = patch_bgr[patch_mask].reshape(-1, 3)
        if len(pixels) == 0:
            labs.append(None)
            continue
        median_bgr = np.median(pixels.astype(float), axis=0)
        lab = cv2.cvtColor(
            np.rint(np.clip(median_bgr, 0, 255)).astype(np.uint8).reshape(1, 1, 3),
            cv2.COLOR_BGR2LAB,
        ).reshape(3)
        labs.append([float(value) for value in lab])
    return labs


def connection_features(
    *,
    dy: float,
    gap_px: float,
    slope_error: float,
    color_delta: float = 0.0,
    width_delta: float = 0.0,
    overlap_fraction: float = 0.0,
    y_scale: float = 100.0,
    x_scale: float = 100.0,
    slope_scale: float = 2.0,
) -> dict[str, float]:
    """Build scale-normalised pairwise continuation features."""
    dy_norm = min(4.0, abs(float(dy)) / max(1.0, float(y_scale)))
    gap_norm = min(4.0, max(0.0, float(gap_px)) / max(1.0, float(x_scale)))
    slope_mag = abs(float(slope_error))
    direction_mismatch = min(2.0, abs(float(dy)) / max(1.0, float(y_scale))) if slope_mag > 1.25 else 0.0
    return {
        "bias": 1.0,
        "dy_norm": float(dy_norm),
        "direction_mismatch": float(direction_mismatch),
        "gap_norm": float(gap_norm),
        "curvature_mismatch": float(min(2.0, slope_mag / max(0.25, float(slope_scale)))),
        "color_delta_norm": float(min(2.0, max(0.0, float(color_delta)))),
        "width_delta_norm": float(min(2.0, abs(float(width_delta)))),
        "overlap_fraction": float(np.clip(float(overlap_fraction), 0.0, 1.0)),
    }


def load_connection_model(path: str | Path | None) -> dict[str, Any] | None:
    if not matcurvs_rule_enabled("connection_scorer"):
        return None
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_file():
        return None
    try:
        payload, _ = load_json_model(
            candidate,
            model_id="curve-connection-scorer-v1",
        )
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    schema = payload.get("schema_version")
    if schema is not None and str(schema) != CONNECTION_MODEL_SCHEMA:
        return None
    weights = payload.get("weights")
    names = payload.get("feature_names")
    if not isinstance(weights, list) or len(weights) != len(CONNECTION_FEATURE_NAMES):
        return None
    if isinstance(names, list) and list(names) != list(CONNECTION_FEATURE_NAMES):
        return None
    try:
        parsed = [float(value) for value in weights]
        intercept = float(payload.get("intercept") or 0.0)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(intercept) or not all(np.isfinite(value) for value in parsed):
        return None
    return {
        "schema_version": CONNECTION_MODEL_SCHEMA,
        "feature_names": list(CONNECTION_FEATURE_NAMES),
        "weights": parsed,
        "intercept": intercept,
        "metadata": payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {},
    }


def score_connection(
    features: dict[str, float],
    model: dict[str, Any] | None = None,
) -> float:
    """Return a 0–1 continuation score from handcrafted or trained weights."""
    if model is not None:
        weights = [float(value) for value in model.get("weights") or []]
        intercept = float(model.get("intercept") or 0.0)
    else:
        weights = list(DEFAULT_CONNECTION_WEIGHTS)
        intercept = 0.0
    if len(weights) != len(CONNECTION_FEATURE_NAMES):
        weights = list(DEFAULT_CONNECTION_WEIGHTS)
    elif not all(np.isfinite(value) for value in weights) or not np.isfinite(intercept):
        weights = list(DEFAULT_CONNECTION_WEIGHTS)
        intercept = 0.0
    vector = np.asarray(
        [float(features.get(name) or 0.0) for name in CONNECTION_FEATURE_NAMES],
        dtype=float,
    )
    logit = intercept + float(np.dot(np.asarray(weights, dtype=float), vector))
    if not np.isfinite(logit):
        return 0.5
    logit = float(np.clip(logit, -30.0, 30.0))
    return float(1.0 / (1.0 + np.exp(-logit)))


def default_connection_model() -> dict[str, Any]:
    return {
        "schema_version": CONNECTION_MODEL_SCHEMA,
        "feature_names": list(CONNECTION_FEATURE_NAMES),
        "weights": list(DEFAULT_CONNECTION_WEIGHTS),
        "intercept": 0.0,
        "metadata": {"source": "deterministic_default"},
    }


def _solve_track_cluster_assignment(
    costs: np.ndarray,
    *,
    unmatched_track_costs: np.ndarray,
    unmatched_cluster_costs: np.ndarray,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian matching with explicit unmatched dummies."""
    track_count, cluster_count = costs.shape
    size = track_count + cluster_count
    matrix = np.full((size, size), 1.0e9, dtype=float)
    if track_count and cluster_count:
        matrix[:track_count, :cluster_count] = costs
    for track_index in range(track_count):
        matrix[track_index, cluster_count + track_index] = float(
            unmatched_track_costs[track_index]
        )
    for cluster_index in range(cluster_count):
        matrix[track_count + cluster_index, cluster_index] = float(
            unmatched_cluster_costs[cluster_index]
        )
    if track_count and cluster_count:
        matrix[track_count:, cluster_count:] = 0.0
    rows, columns = linear_sum_assignment(matrix)
    assignments: list[tuple[int, int]] = []
    unmatched_tracks = list(range(track_count))
    unmatched_clusters = list(range(cluster_count))
    for row, column in zip(rows.tolist(), columns.tolist()):
        if row < track_count and column < cluster_count:
            if matrix[row, column] < 1.0e8:
                assignments.append((row, column))
                if row in unmatched_tracks:
                    unmatched_tracks.remove(row)
                if column in unmatched_clusters:
                    unmatched_clusters.remove(column)
    return assignments, unmatched_tracks, unmatched_clusters


def assign_clusters_to_tracks(
    active: list[dict[str, Any]],
    clusters: list[float],
    *,
    column_x: int,
    plot_width: int,
    plot_height: int,
    max_jump: float,
    peak_jump: float,
    single_role_group: bool,
    candidate_labs: list[Any] | None = None,
    model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Globally match one column's clusters to active curve identities.

    A Hungarian assignment preserves pre-crossing velocity predictions better
    than greedy nearest-neighbour pairing.  When two identities meet on one
    merged cluster at a crossing, both are allowed to share that cluster for a
    short ambiguous window instead of one identity being dropped.  Colour is
    only a tie-breaker outside the one-cluster ambiguity; inside a crossing it
    is frozen because anti-aliased hue mixing is not trustworthy.
    """
    track_count = len(active)
    cluster_count = len(clusters)
    if track_count == 0 or cluster_count == 0:
        return {
            "schema_version": TRACK_ASSIGNMENT_SCHEMA,
            "method": "none",
            "assignments": [],
            "shared": [],
            "unmatched_tracks": list(range(track_count)),
            "unmatched_clusters": list(range(cluster_count)),
            "ambiguous_overlap": False,
            "model_used": bool(model),
        }
    y_scale = max(4.0, float(plot_height) * 0.12)
    x_scale = max(8.0, float(plot_width) * 0.04)
    ambiguous_overlap = bool(track_count > 1 and cluster_count <= 1)
    costs = np.full((track_count, cluster_count), 1.0e9, dtype=float)
    feasible = np.zeros((track_count, cluster_count), dtype=bool)
    # Feasible continuations should normally win over "start a new track" or
    # "drop the track"; otherwise a sharp peak can fragment a real trace even
    # though it is within the physical jump threshold.
    unmatched_scale = 2.0
    base_threshold = float(peak_jump if single_role_group else max_jump)
    unmatched_cost = max(2.0, base_threshold * unmatched_scale)
    track_unmatched = np.full(track_count, unmatched_cost, dtype=float)
    cluster_unmatched = np.full(cluster_count, unmatched_cost, dtype=float)
    predictions: list[float] = []
    for track_index, track in enumerate(active):
        gap = max(1, int(column_x) - int(track.get("last_x", column_x - 1)))
        velocity = float(track.get("velocity") or 0.0)
        predicted = float(track.get("last_y") or 0.0) + 0.45 * velocity * min(gap, 3)
        predictions.append(predicted)
        track_color = track.get("color_lab")
        for cluster_index, candidate_y in enumerate(clusters):
            raw_delta = float(candidate_y) - float(track.get("last_y") or 0.0)
            signed_delta = float(candidate_y) - predicted
            delta = abs(signed_delta)
            threshold = base_threshold
            if (
                signed_delta < -float(max_jump) * 0.65
                and signed_delta >= -float(peak_jump)
            ):
                threshold = float(peak_jump)
            if delta > threshold:
                continue
            feasible[track_index, cluster_index] = True
            instant_velocity = raw_delta / max(1.0, float(gap))
            slope_error = instant_velocity - velocity
            color_delta = 0.0
            if not ambiguous_overlap and candidate_labs and cluster_index < len(candidate_labs):
                color_delta = _lab_distance(track_color, candidate_labs[cluster_index])
            features = connection_features(
                dy=candidate_y - predicted,
                gap_px=gap,
                slope_error=slope_error,
                color_delta=color_delta,
                y_scale=y_scale,
                x_scale=x_scale,
            )
            quality_cost = (1.0 - score_connection(features, model)) * max(
                2.0, float(plot_height) * 0.055
            )
            # Keep geometry dominant; colour/model terms break near-ties.
            costs[track_index, cluster_index] = (
                delta
                + 0.15 * abs(slope_error)
                + 0.45 * quality_cost
            )

    if not matcurvs_rule_enabled("global_cluster_assignment"):
        # Controlled legacy path for ablations: greedy one-to-one matching in
        # active-track order. It intentionally has no crossing-sharing pass.
        assignments: list[tuple[int, int]] = []
        used_clusters: set[int] = set()
        for track_index in range(track_count):
            options = [
                cluster_index
                for cluster_index in range(cluster_count)
                if cluster_index not in used_clusters
                and feasible[track_index, cluster_index]
                and float(costs[track_index, cluster_index]) <= unmatched_cost
            ]
            if not options:
                continue
            chosen = min(
                options,
                key=lambda cluster_index: (
                    float(costs[track_index, cluster_index]),
                    cluster_index,
                ),
            )
            assignments.append((track_index, chosen))
            used_clusters.add(chosen)
        return {
            "schema_version": TRACK_ASSIGNMENT_SCHEMA,
            "method": "greedy_cluster_assignment",
            "assignments": assignments,
            "shared": [],
            "unmatched_tracks": [
                index for index in range(track_count)
                if index not in {item[0] for item in assignments}
            ],
            "unmatched_clusters": [
                index for index in range(cluster_count)
                if index not in used_clusters
            ],
            "ambiguous_overlap": ambiguous_overlap,
            "model_used": False,
            "ablation_path": "greedy_cluster_assignment",
        }

    assignments, unmatched_tracks, unmatched_clusters = _solve_track_cluster_assignment(
        costs,
        unmatched_track_costs=track_unmatched,
        unmatched_cluster_costs=cluster_unmatched,
    )

    # Share a single merged cluster at a curve crossing.  A track is eligible
    # when its geometrically predicted continuation was feasible for that
    # column, even if the Hungarian assignment chose another identity for the
    # sole merged cluster.  The identities keep their own velocity state, so
    # they naturally separate when two clusters reappear; no new provisional
    # track is spawned from the merged sample.
    shared: list[tuple[int, int]] = []
    assigned_clusters = {cluster for _, cluster in assignments}
    if cluster_count == 1:
        for track_index in list(unmatched_tracks):
            if feasible[track_index, 0]:
                shared.append((track_index, 0))
                unmatched_tracks.remove(track_index)
    else:
        # A genuine crossing can also coincide with a tiny annotation/noise
        # cluster.  Allow sharing only the nearest assigned cluster when the
        # track was feasible for it and the residual is near-ambiguous.
        share_tolerance = max(4.0, float(plot_height) * 0.030)
        for track_index in list(unmatched_tracks):
            closest: tuple[float, int] | None = None
            for cluster_index in sorted(assigned_clusters):
                if not feasible[track_index, cluster_index]:
                    continue
                distance = abs(float(clusters[cluster_index]) - predictions[track_index])
                if (
                    distance <= share_tolerance
                    and (closest is None or distance < closest[0])
                ):
                    closest = (distance, cluster_index)
            if closest is None:
                continue
            shared.append((track_index, closest[1]))
            unmatched_tracks.remove(track_index)

    return {
        "schema_version": TRACK_ASSIGNMENT_SCHEMA,
        "method": "hungarian_velocity_with_shared_crossing",
        "assignments": assignments,
        "shared": shared,
        "unmatched_tracks": unmatched_tracks,
        "unmatched_clusters": unmatched_clusters,
        "ambiguous_overlap": ambiguous_overlap,
        "model_used": bool(model),
    }


def assign_labels_to_curves(
    costs: np.ndarray,
    feasible: np.ndarray,
    *,
    unmatched_cost: float | None = None,
) -> dict[str, Any]:
    """One-to-one Hungarian assignment of OCR labels to curve candidates."""
    matrix = np.asarray(costs, dtype=float)
    allowed = np.asarray(feasible, dtype=bool)
    if matrix.ndim != 2 or allowed.shape != matrix.shape:
        return {
            "schema_version": LABEL_ASSIGNMENT_SCHEMA,
            "assignments": [],
            "unmatched_labels": [],
            "unmatched_curves": [],
        }
    label_count, curve_count = matrix.shape
    if label_count == 0 or curve_count == 0:
        return {
            "schema_version": LABEL_ASSIGNMENT_SCHEMA,
            "assignments": [],
            "unmatched_labels": list(range(label_count)),
            "unmatched_curves": list(range(curve_count)),
        }
    valid_costs = matrix[allowed & np.isfinite(matrix)]
    maximum = float(np.max(valid_costs)) if len(valid_costs) else 1.0
    fallback_unmatched = max(2.0, maximum + 4.0)
    unmatched = float(
        unmatched_cost
        if unmatched_cost is not None and np.isfinite(unmatched_cost)
        else fallback_unmatched
    )
    if not matcurvs_rule_enabled("label_hungarian"):
        assignments: list[tuple[int, int]] = []
        used_curves: set[int] = set()
        unmatched_labels: list[int] = []
        for label_index in range(label_count):
            options = [
                curve_index
                for curve_index in range(curve_count)
                if curve_index not in used_curves
                and allowed[label_index, curve_index]
                and np.isfinite(matrix[label_index, curve_index])
            ]
            if not options:
                unmatched_labels.append(label_index)
                continue
            chosen = min(
                options,
                key=lambda curve_index: (
                    float(matrix[label_index, curve_index]),
                    curve_index,
                ),
            )
            if float(matrix[label_index, chosen]) > unmatched:
                unmatched_labels.append(label_index)
                continue
            assignments.append((label_index, chosen))
            used_curves.add(chosen)
        return {
            "schema_version": LABEL_ASSIGNMENT_SCHEMA,
            "assignments": assignments,
            "unmatched_labels": unmatched_labels,
            "unmatched_curves": [
                index for index in range(curve_count) if index not in used_curves
            ],
            "ablation_path": "greedy_label_assignment",
        }
    solve_costs = np.where(allowed & np.isfinite(matrix), matrix, 1.0e9)
    assignments, unmatched_labels, unmatched_curves = _solve_track_cluster_assignment(
        solve_costs,
        unmatched_track_costs=np.full(label_count, unmatched, dtype=float),
        unmatched_cluster_costs=np.full(curve_count, unmatched, dtype=float),
    )
    return {
        "schema_version": LABEL_ASSIGNMENT_SCHEMA,
        "assignments": assignments,
        "unmatched_labels": unmatched_labels,
        "unmatched_curves": unmatched_curves,
    }


_COUNT_SOURCE_WEIGHTS = {
    "independent_lite_tracks": 3.0,
    "xps_survey_rule": 2.4,
    "legend_ocr": 1.45,
    "cv_hue": 1.35,
    "structural_capacity": 1.05,
}


def arbitrate_curve_count_candidates(
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select one automatic-K value from independent pixel and semantic evidence.

    Pixel tracks remain the primary signal, mirroring the existing production
    contract.  A different K replaces it only when at least two independent
    sources agree and the score margin is clear.  This prevents a single noisy
    OCR legend from overruling clean trajectory extraction while still letting
    strong OCR + colour consensus correct an under/over-counted pixel pass.
    """
    cleaned: list[dict[str, Any]] = []
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        try:
            count = int(item.get("count"))
        except (TypeError, ValueError):
            continue
        if count < 1:
            continue
        source = str(item.get("source") or "unknown")
        try:
            confidence = float(item.get("confidence"))
        except (TypeError, ValueError):
            confidence = 0.0
        if not np.isfinite(confidence):
            confidence = 0.0
        confidence = float(np.clip(confidence, 0.0, 1.0))
        weight = float(_COUNT_SOURCE_WEIGHTS.get(source, 1.0))
        cleaned.append({
            "source": source,
            "count": count,
            "confidence": round(confidence, 4),
            "effective_weight": round(weight * max(0.25, confidence), 4),
        })
    if not cleaned:
        return {
            "schema_version": CURVE_COUNT_ARBITER_SCHEMA,
            "selected": None,
            "source": "no_evidence",
            "scores": {},
            "margin": 0.0,
            "review_required": True,
            "evidence": [],
        }

    if not matcurvs_rule_enabled("auto_k_arbiter"):
        primary = next(
            (
                item for item in cleaned
                if item.get("source") == "independent_lite_tracks"
            ),
            cleaned[0],
        )
        return {
            "schema_version": CURVE_COUNT_ARBITER_SCHEMA,
            "selected": int(primary["count"]),
            "best_candidate": int(primary["count"]),
            "source": "ablation_primary_only",
            "scores": {str(int(primary["count"])): float(primary["effective_weight"])},
            "selected_score": float(primary["effective_weight"]),
            "margin": 0.0,
            "sources_exact_at_best": [str(primary.get("source") or "unknown")],
            "review_required": True,
            "evidence": cleaned,
        }

    candidate_values = sorted({
        max(1, int(item["count"]) + delta)
        for item in cleaned
        for delta in (-1, 0, 1)
    })

    def support(delta: int) -> float:
        delta = abs(int(delta))
        if delta == 0:
            return 1.0
        if delta == 1:
            return 0.34
        if delta == 2:
            return 0.07
        return 0.0

    scores: dict[int, float] = {}
    for candidate in candidate_values:
        scores[candidate] = round(
            sum(
                float(item["effective_weight"]) * support(candidate - int(item["count"]))
                for item in cleaned
            ),
            5,
        )
    ranked = sorted(scores.items(), key=lambda item: (item[1], item[0]), reverse=True)
    best_count, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    sources_at_best = {
        item["source"]
        for item in cleaned
        if int(item["count"]) == int(best_count)
    }
    primary_evidence = next(
        (item for item in cleaned if item["source"] == "independent_lite_tracks"),
        None,
    )
    selected = int(best_count)
    selection_rule = "highest_weighted_evidence"
    if primary_evidence is not None:
        primary_count = int(primary_evidence["count"])
        primary_score = float(scores.get(primary_count, 0.0))
        non_primary_support = {
            item["source"]
            for item in cleaned
            if item["source"] != "independent_lite_tracks"
            and abs(int(item["count"]) - int(best_count)) <= 1
        }
        consensus_override = bool(
            selected != primary_count
            and len(non_primary_support) >= 2
            and float(best_score) - primary_score >= 0.25
            and (abs(selected - primary_count) <= 1 or float(best_score) - primary_score >= 0.55)
        )
        if not consensus_override:
            selected = primary_count
            selection_rule = (
                "independent_primary_retained"
                if best_count != primary_count
                else "independent_primary_confirmed"
            )
        else:
            selection_rule = "multi_source_consensus_override"
    best_selected_score = float(scores.get(selected, 0.0))
    other_scores = [
        float(score)
        for candidate, score in scores.items()
        if candidate != selected
    ]
    margin = best_selected_score - max(other_scores, default=0.0)
    return {
        "schema_version": CURVE_COUNT_ARBITER_SCHEMA,
        "selected": int(selected),
        "best_candidate": int(best_count),
        "source": selection_rule,
        "scores": {str(key): value for key, value in sorted(scores.items())},
        "selected_score": round(best_selected_score, 5),
        "margin": round(float(margin), 5),
        "sources_exact_at_best": sorted(sources_at_best),
        "review_required": bool(margin < 0.20),
        "evidence": cleaned,
    }


def default_connection_model_path() -> Path | None:
    raw = os.environ.get("MATCURVS_CONNECTION_SCORER", "").strip()
    return Path(raw) if raw else None
