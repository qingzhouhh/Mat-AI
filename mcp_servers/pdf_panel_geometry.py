"""Deterministic geometry helpers for compound scientific figures.

The official PDF path uses a learned subfigure detector.  The local fallback
still needs to split common compound figures, including figures that place two
independent charts inside one visually continuous panel or place a chart below
a schematic.  This module implements that fallback without file-name rules:

1. detect long horizontal/vertical dark rules with local-contrast morphology;
2. pair intersecting rules into candidate plot frames;
3. score each frame by plot-like whitespace, colour fill and tick evidence;
4. remove outer containers that wrap multiple independent frames; and
5. expand surviving plot frames into non-overlapping panel crops.

It is intentionally pure OpenCV/NumPy so PDF routing does not depend on a model
or the MatCurvs worker.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


Rect = tuple[float, float, float, float]


def _merge_parallel_segments(
    segments: list[dict[str, float]],
    *,
    horizontal: bool,
    tolerance: float,
) -> list[dict[str, float]]:
    """Merge duplicate Hough/morphology fragments of the same axis rule."""
    ordered = sorted(
        segments,
        key=(lambda item: (item["y"], item["x0"]))
        if horizontal
        else (lambda item: (item["x"], item["y0"])),
    )
    merged: list[dict[str, float]] = []
    for segment in ordered:
        merged_into = None
        for index, current in enumerate(merged):
            if horizontal:
                coordinate_gap = abs(segment["y"] - current["y"])
                overlap = min(segment["x1"], current["x1"]) - max(
                    segment["x0"], current["x0"]
                )
                short_span = min(
                    segment["x1"] - segment["x0"],
                    current["x1"] - current["x0"],
                )
            else:
                coordinate_gap = abs(segment["x"] - current["x"])
                overlap = min(segment["y1"], current["y1"]) - max(
                    segment["y0"], current["y0"]
                )
                short_span = min(
                    segment["y1"] - segment["y0"],
                    current["y1"] - current["y0"],
                )
            if coordinate_gap <= tolerance and overlap >= 0.55 * max(1.0, short_span):
                merged_into = index
                break
        if merged_into is None:
            merged.append(dict(segment))
            continue
        current = merged[merged_into]
        if horizontal:
            current["x0"] = min(current["x0"], segment["x0"])
            current["x1"] = max(current["x1"], segment["x1"])
            current["y"] = 0.5 * (current["y"] + segment["y"])
        else:
            current["y0"] = min(current["y0"], segment["y0"])
            current["y1"] = max(current["y1"], segment["y1"])
            current["x"] = 0.5 * (current["x"] + segment["x"])
        current["contrast"] = max(current["contrast"], segment["contrast"])
    return merged


def _detect_axis_segments(
    image: np.ndarray,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Detect long axis-like horizontal and vertical rules."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (0, 0), 9)
    contrast = blur.astype(np.int16) - gray.astype(np.int16)
    # Locally dark strokes catch black/grey axes on white or lightly coloured
    # backgrounds without letting broad image regions dominate morphology.
    dark_mask = ((contrast >= 13) & (gray <= 238)).astype(np.uint8) * 255
    min_line = max(28, int(min(height, width) * 0.055))
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (min_line, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line))
    horizontal_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel_h)
    vertical_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel_v)
    max_thickness = max(7, int(min(height, width) * 0.008))

    def extract(mask: np.ndarray, *, horizontal: bool) -> list[dict[str, float]]:
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        found: list[dict[str, float]] = []
        for x, y, w, h, _area in stats[1:count]:
            if horizontal:
                if w < min_line or h > max_thickness:
                    continue
                local_gray = gray[y : y + h, x : x + w]
                local_contrast = contrast[y : y + h, x : x + w]
                med_gray = float(np.median(local_gray))
                med_contrast = float(np.median(local_contrast))
                if med_gray > 228 or med_contrast < 11:
                    continue
                found.append({
                    "x0": float(x),
                    "x1": float(x + w - 1),
                    "y": float(y + (h - 1) / 2.0),
                    "gray": med_gray,
                    "contrast": med_contrast,
                })
            else:
                if h < min_line or w > max_thickness:
                    continue
                local_gray = gray[y : y + h, x : x + w]
                local_contrast = contrast[y : y + h, x : x + w]
                med_gray = float(np.median(local_gray))
                med_contrast = float(np.median(local_contrast))
                if med_gray > 228 or med_contrast < 11:
                    continue
                found.append({
                    "x": float(x + (w - 1) / 2.0),
                    "y0": float(y),
                    "y1": float(y + h - 1),
                    "gray": med_gray,
                    "contrast": med_contrast,
                })
        return found

    tolerance = max(4.0, min(height, width) * 0.006)
    horizontal = _merge_parallel_segments(
        extract(horizontal_mask, horizontal=True),
        horizontal=True,
        tolerance=tolerance,
    )
    vertical = _merge_parallel_segments(
        extract(vertical_mask, horizontal=False),
        horizontal=False,
        tolerance=tolerance,
    )
    return horizontal, vertical


def _candidate_rectangles(
    horizontal: list[dict[str, float]],
    vertical: list[dict[str, float]],
    *,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Combine axis rules into full-box and L-shaped candidate plot frames."""
    tolerance = max(7.0, min(width, height) * 0.008)
    min_width = max(44.0, width * 0.065)
    min_height = max(34.0, height * 0.055)
    candidates: list[dict[str, Any]] = []

    # Full plot boxes: top+bottom horizontal spines and two vertical spines.
    for left_index, first in enumerate(horizontal):
        for second in horizontal[left_index + 1 :]:
            top, bottom = sorted(
                (first, second),
                key=lambda item: float(item["y"]),
            )
            y0, y1 = float(top["y"]), float(bottom["y"])
            if y1 - y0 < min_height:
                continue
            x_left = max(float(top["x0"]), float(bottom["x0"]))
            x_right = min(float(top["x1"]), float(bottom["x1"]))
            if x_right - x_left < min_width:
                continue
            left_spines = [
                item
                for item in vertical
                if abs(float(item["x"]) - x_left) <= tolerance
                and float(item["y0"]) <= y0 + tolerance
                and float(item["y1"]) >= y1 - tolerance
            ]
            right_spines = [
                item
                for item in vertical
                if abs(float(item["x"]) - x_right) <= tolerance
                and float(item["y0"]) <= y0 + tolerance
                and float(item["y1"]) >= y1 - tolerance
            ]
            if not left_spines or not right_spines:
                continue
            left_x = min(float(item["x"]) for item in left_spines)
            right_x = max(float(item["x"]) for item in right_spines)
            candidates.append({
                "rect": (left_x, y0, right_x, y1),
                "kind": "full_box",
                "axis_contrast": 0.5 * (
                    float(top["contrast"]) + float(bottom["contrast"])
                ),
            })

    # L-shaped axes are common when top/right spines are omitted.
    for spine in vertical:
        vx = float(spine["x"])
        vy0, vy1 = float(spine["y0"]), float(spine["y1"])
        for rule in horizontal:
            hy = float(rule["y"])
            hx0, hx1 = float(rule["x0"]), float(rule["x1"])
            if abs(hx0 - vx) <= tolerance and abs(hy - vy1) <= tolerance:
                candidates.append({
                    "rect": (vx, vy0, hx1, hy),
                    "kind": "bottom_left_l",
                    "axis_contrast": float(rule["contrast"]),
                })
            elif abs(hx0 - vx) <= tolerance and abs(hy - vy0) <= tolerance:
                candidates.append({
                    "rect": (vx, hy, hx1, vy1),
                    "kind": "top_left_l",
                    "axis_contrast": float(rule["contrast"]),
                })
            elif abs(hx1 - vx) <= tolerance and abs(hy - vy1) <= tolerance:
                candidates.append({
                    "rect": (hx0, vy0, vx, hy),
                    "kind": "bottom_right_l",
                    "axis_contrast": float(rule["contrast"]),
                })
    return candidates


def _tick_evidence(
    gray: np.ndarray,
    rect: Rect,
) -> float:
    """Cheap count of short perpendicular marks on the visible x/y axes.

    The value is only a ranking feature.  Plots without drawn tick marks can
    still survive through whitespace/colour evidence and expected-count
    fallback, while filled schematic boxes receive no tick bonus.
    """
    height, width = gray.shape[:2]
    x0, y0, x1, y1 = rect
    left = max(0, int(round(x0)))
    right = min(width - 1, int(round(x1)))
    top = max(0, int(round(y0)))
    bottom = min(height - 1, int(round(y1)))
    if right - left < 8 or bottom - top < 8:
        return 0.0
    dark = gray < 185
    tick_count = 0
    # X-axis ticks usually protrude a few pixels below the bottom rule.
    band_y0 = bottom + 1
    band_y1 = min(height, bottom + max(8, int((bottom - top) * 0.055) + 2))
    if band_y1 > band_y0:
        counts = dark[band_y0:band_y1, left : right + 1].sum(axis=0)
        active = counts >= 2
        starts = int(np.count_nonzero(active & ~np.roll(active, 1)))
        tick_count += min(starts, 16)
    # Y-axis ticks protrude left of the left rule.
    band_x0 = max(0, left - max(8, int((right - left) * 0.03) - 2))
    band_x1 = max(0, left - 1)
    if band_x1 > band_x0:
        counts = dark[top : bottom + 1, band_x0 : band_x1 + 1].sum(axis=1)
        active = counts >= 2
        starts = int(np.count_nonzero(active & ~np.roll(active, 1)))
        tick_count += min(starts, 16)
    return float(np.clip((tick_count - 1) / 8.0, 0.0, 1.0))


def _score_plot_rect(
    image: np.ndarray,
    rect: Rect,
    *,
    axis_contrast: float,
) -> dict[str, Any]:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = rect
    left = max(0, int(np.floor(x0)))
    top = max(0, int(np.floor(y0)))
    right = min(width, int(np.ceil(x1)) + 1)
    bottom = min(height, int(np.ceil(y1)) + 1)
    if right - left < 12 or bottom - top < 12:
        return {}
    roi = image[top:bottom, left:right]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_ratio = float((gray >= 220).mean())
    dark_ratio = float((gray < 100).mean())
    saturated_fill = float(
        ((hsv[:, :, 1] >= 45) & (hsv[:, :, 2] < 248)).mean()
    )
    if dark_ratio > 0.62:
        return {}
    tick_score = _tick_evidence(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        rect,
    )
    # Normalize around the observed ranges of scientific plots versus filled
    # schematic panels.  The score is not a probability and only ranks frames
    # within the same figure.
    white_score = float(np.clip((white_ratio - 0.35) / 0.50, 0.0, 1.0))
    fill_score = 1.0 - float(np.clip(saturated_fill / 0.30, 0.0, 1.0))
    ink_score = 1.0 - float(np.clip(dark_ratio / 0.18, 0.0, 1.0))
    contrast_score = float(np.clip((axis_contrast - 10.0) / 90.0, 0.0, 1.0))
    score = (
        0.44 * white_score
        + 0.22 * fill_score
        + 0.12 * ink_score
        + 0.14 * tick_score
        + 0.08 * contrast_score
    )
    return {
        "plot_score": float(score),
        "white_ratio": round(white_ratio, 4),
        "dark_ratio": round(dark_ratio, 4),
        "saturated_fill": round(saturated_fill, 4),
        "tick_score": round(tick_score, 4),
        "axis_contrast": round(float(axis_contrast), 2),
    }


def _rect_iou(first: Rect, second: Rect) -> float:
    ix0 = max(first[0], second[0])
    iy0 = max(first[1], second[1])
    ix1 = min(first[2], second[2])
    iy1 = min(first[3], second[3])
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return float(intersection / max(1e-9, area_first + area_second - intersection))


def _containment(parent: Rect, child: Rect) -> float:
    ix0 = max(parent[0], child[0])
    iy0 = max(parent[1], child[1])
    ix1 = min(parent[2], child[2])
    iy1 = min(parent[3], child[3])
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    child_area = max(0.0, child[2] - child[0]) * max(0.0, child[3] - child[1])
    return float(intersection / max(1e-9, child_area))


def _remove_container_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop outer illustration boxes while retaining the plots they wrap."""
    if len(frames) < 2:
        return frames
    height = max(
        float(value)
        for frame in frames
        for value in (frame["rect"][1], frame["rect"][3])
    )
    width = max(
        float(value)
        for frame in frames
        for value in (frame["rect"][0], frame["rect"][2])
    )
    edge_tolerance = max(7.0, min(height, width) * 0.008)

    def shares_opposite_edges(parent: Rect, child: Rect) -> bool:
        same_x = (
            abs(parent[0] - child[0]) <= edge_tolerance
            and abs(parent[2] - child[2]) <= edge_tolerance
        )
        same_y = (
            abs(parent[1] - child[1]) <= edge_tolerance
            and abs(parent[3] - child[3]) <= edge_tolerance
        )
        return same_x or same_y

    kept: list[dict[str, Any]] = []
    for index, frame in enumerate(frames):
        parent = frame["rect"]
        parent_area = max(1.0, (parent[2] - parent[0]) * (parent[3] - parent[1]))
        children: list[dict[str, Any]] = []
        for other_index, other in enumerate(frames):
            if index == other_index:
                continue
            child = other["rect"]
            child_area = max(1.0, (child[2] - child[0]) * (child[3] - child[1]))
            if (
                _containment(parent, child) >= 0.78
                and child_area >= 0.04 * parent_area
                and child_area <= 0.80 * parent_area
            ):
                children.append(other)
        if not children:
            kept.append(frame)
            continue
        # Axis grids inside one chart often form light sub-rectangles.  Only a
        # contained frame with its own tick evidence, comparable plot quality,
        # or dominant extent is allowed to classify the parent as a container.
        relevant_children = [
            child
            for child in children
            if float(child.get("tick_score") or 0.0) >= 0.25
            or float(child.get("plot_score") or 0.0)
            >= float(frame.get("plot_score") or 0.0) - 0.06
        ]
        # Sub-rectangles that reuse the parent's exact x or y extents are grid
        # cells or shared-axis subdivisions, not evidence that the enclosing
        # plot is an illustration container.  Keeping the parent here is what
        # prevents a gridded plot from being shredded into horizontal strips.
        container_children = [
            child
            for child in relevant_children
            if not shares_opposite_edges(parent, child["rect"])
        ]
        # A parent containing one dominant chart plus headings/schematics is a
        # container, not the chart itself.
        dominant_child = any(
            (child["rect"][2] - child["rect"][0])
            >= 0.72 * (parent[2] - parent[0])
            and (child["rect"][3] - child["rect"][1])
            >= 0.40 * (parent[3] - parent[1])
            for child in container_children
        )
        disjoint_pair = False
        for left in range(len(container_children)):
            for right in range(left + 1, len(container_children)):
                if _rect_iou(
                    container_children[left]["rect"],
                    container_children[right]["rect"],
                ) < 0.20:
                    disjoint_pair = True
                    break
            if disjoint_pair:
                break
        if dominant_child or (len(container_children) >= 2 and disjoint_pair):
            continue
        kept.append(frame)

    # Remove grid/sub-frame cells that survived inside a stronger plot frame.
    filtered: list[dict[str, Any]] = []
    for index, frame in enumerate(kept):
        child_rect = frame["rect"]
        child_area = max(1.0, (child_rect[2] - child_rect[0]) * (child_rect[3] - child_rect[1]))
        is_grid_cell = False
        for other_index, other in enumerate(kept):
            if index == other_index:
                continue
            parent_rect = other["rect"]
            parent_area = max(1.0, (parent_rect[2] - parent_rect[0]) * (parent_rect[3] - parent_rect[1]))
            if (
                _containment(parent_rect, child_rect) < 0.88
                or child_area >= 0.78 * parent_area
            ):
                continue
            shares_edges = shares_opposite_edges(parent_rect, child_rect)
            weak_axes = (
                float(other.get("tick_score") or 0.0) >= 0.25
                and float(frame.get("tick_score") or 0.0) < 0.20
            )
            if shares_edges or weak_axes:
                is_grid_cell = True
                break
        if not is_grid_cell:
            filtered.append(frame)
    return filtered


def _expand_frame_to_panel(
    rect: Rect,
    shape: tuple[int, int],
) -> Rect:
    height, width = int(shape[0]), int(shape[1])
    x0, y0, x1, y1 = rect
    frame_width = max(1.0, x1 - x0)
    frame_height = max(1.0, y1 - y0)
    # Left/bottom padding carries tick labels and panel letters; right/top stays
    # tighter to avoid swallowing neighbouring panels.
    left_pad = max(14.0, min(frame_width * 0.28, width * 0.11))
    right_pad = max(10.0, min(frame_width * 0.07, width * 0.05))
    top_pad = max(10.0, min(frame_height * 0.10, height * 0.07))
    bottom_pad = max(20.0, min(frame_height * 0.22, height * 0.11))
    return (
        max(0.0, x0 - left_pad),
        max(0.0, y0 - top_pad),
        min(float(width - 1), x1 + right_pad),
        min(float(height - 1), y1 + bottom_pad),
    )


def _resolve_expanded_overlaps(
    frames: list[dict[str, Any]],
    expanded: list[Rect],
) -> list[Rect]:
    """Split padding at the midpoint between genuinely disjoint source plots."""
    result = [list(rect) for rect in expanded]
    for left_index in range(len(frames)):
        first = frames[left_index]["rect"]
        for right_index in range(left_index + 1, len(frames)):
            second = frames[right_index]["rect"]
            if first[2] <= second[0] or second[2] <= first[0]:
                # Side-by-side when their vertical intervals overlap.
                if min(first[3], second[3]) > max(first[1], second[1]):
                    ordered = (
                        (left_index, right_index)
                        if first[2] <= second[0]
                        else (right_index, left_index)
                    )
                    left_i, right_i = ordered
                    left_source = frames[left_i]["rect"]
                    right_source = frames[right_i]["rect"]
                    midpoint = 0.5 * (left_source[2] + right_source[0])
                    result[left_i][2] = min(result[left_i][2], midpoint)
                    result[right_i][0] = max(result[right_i][0], midpoint)
            if first[3] <= second[1] or second[3] <= first[1]:
                # Stacked when their horizontal intervals overlap.
                if min(first[2], second[2]) > max(first[0], second[0]):
                    ordered = (
                        (left_index, right_index)
                        if first[3] <= second[1]
                        else (right_index, left_index)
                    )
                    top_i, bottom_i = ordered
                    top_source = frames[top_i]["rect"]
                    bottom_source = frames[bottom_i]["rect"]
                    midpoint = 0.5 * (top_source[3] + bottom_source[1])
                    result[top_i][3] = min(result[top_i][3], midpoint)
                    result[bottom_i][1] = max(result[bottom_i][1], midpoint)
    return [tuple(rect) for rect in result]


def detect_plot_frames(image: np.ndarray) -> list[dict[str, Any]]:
    """Return scored, de-duplicated candidate plot frames in image pixels."""
    if image is None or image.size == 0:
        return []
    height, width = image.shape[:2]
    horizontal, vertical = _detect_axis_segments(image)
    raw = _candidate_rectangles(
        horizontal,
        vertical,
        width=width,
        height=height,
    )
    min_width = max(38.0, width * 0.055)
    min_height = max(30.0, height * 0.05)
    scored: list[dict[str, Any]] = []
    for candidate in raw:
        rect = tuple(float(value) for value in candidate["rect"])
        frame_width = rect[2] - rect[0]
        frame_height = rect[3] - rect[1]
        if frame_width < min_width or frame_height < min_height:
            continue
        aspect = frame_width / max(1.0, frame_height)
        if not 0.32 <= aspect <= 6.5:
            continue
        metrics = _score_plot_rect(
            image,
            rect,
            axis_contrast=float(candidate.get("axis_contrast") or 0.0),
        )
        if not metrics:
            continue
        scored.append({
            "rect": rect,
            "kind": str(candidate.get("kind") or "axis_frame"),
            **metrics,
        })
    if not scored:
        return []
    scored.sort(key=lambda item: float(item["plot_score"]), reverse=True)
    deduped: list[dict[str, Any]] = []
    for item in scored:
        if any(_rect_iou(item["rect"], kept["rect"]) >= 0.82 for kept in deduped):
            continue
        deduped.append(item)
    return _remove_container_frames(deduped)


def select_plot_panel_boxes(
    image: np.ndarray,
    *,
    expected_panels: int | None = None,
    max_panels: int = 24,
) -> tuple[list[tuple[int, int, int, int]], dict[str, Any]]:
    """Select plot-like panel crops for a compound figure.

    The expected panel count is used only as a fallback floor.  It never forces
    a schematic box to be accepted when stronger plot frames exist, and it never
    drops a second genuine chart that shares one caption panel label.
    """
    frames = detect_plot_frames(image)
    diagnostics: dict[str, Any] = {
        "method": "axis_instance_graph_v1",
        "candidate_frame_count": len(frames),
        "selected_frame_count": 0,
        "expected_panels": expected_panels,
        "score_cutoff": None,
    }
    if not frames:
        return [], diagnostics
    top_score = float(frames[0]["plot_score"])
    cutoff = max(0.60, top_score - 0.18)
    selected = [item for item in frames if float(item["plot_score"]) >= cutoff]
    floor = min(
        len(frames),
        max(1, int(expected_panels)) if expected_panels else 1,
    )
    if len(selected) < floor:
        selected = frames[:floor]
    selected = selected[:max(1, int(max_panels))]
    diagnostics["score_cutoff"] = round(cutoff, 4)
    diagnostics["selected_frame_count"] = len(selected)
    diagnostics["frames"] = [
        {
            "rect": [round(float(value), 2) for value in item["rect"]],
            "plot_score": round(float(item["plot_score"]), 4),
            "kind": item.get("kind"),
            "tick_score": item.get("tick_score"),
        }
        for item in selected
    ]
    expanded = [
        _expand_frame_to_panel(item["rect"], image.shape[:2])
        for item in selected
    ]
    resolved = _resolve_expanded_overlaps(selected, expanded)
    height, width = image.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in resolved:
        left = max(0, min(width - 1, int(round(x0))))
        top = max(0, min(height - 1, int(round(y0))))
        right = max(left + 1, min(width, int(round(x1)) + 1))
        bottom = max(top + 1, min(height, int(round(y1)) + 1))
        boxes.append((left, top, right, bottom))
    boxes.sort(key=lambda box: (box[1], box[0]))
    return boxes, diagnostics


def select_plot_panel_boxes_from_path(
    image_path: str,
    *,
    expected_panels: int | None = None,
    max_panels: int = 24,
) -> tuple[list[tuple[int, int, int, int]], dict[str, Any]]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return [], {
            "method": "axis_instance_graph_v1",
            "candidate_frame_count": 0,
            "selected_frame_count": 0,
            "reason": "image_unreadable",
        }
    return select_plot_panel_boxes(
        image,
        expected_panels=expected_panels,
        max_panels=max_panels,
    )
