"""Deterministic synthetic chart generation with pixel-aligned labels."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

import cv2
import numpy as np

from matcurvs_patch.data_governance.annotations import normalize_annotation
from matcurvs_patch.data_governance.contracts import (
    SYNTHETIC_DATASET_SCHEMA,
    SYNTHETIC_GENERATOR_VERSION,
    SYNTHETIC_SCHEMA,
    compact_json_document_text,
    iter_jsonl,
    read_json,
    sha256_bytes,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.data_governance.manifest import derive_difficulty_tags


SCENARIOS = (
    "single_curve_linear",
    "multi_curve_linear",
    "same_color_crossing",
    "long_occlusion",
    "short_breaks",
    "dashed_multicolor",
    "dotted_log_axis",
    "dense_legend",
    "dark_background_thick_lines",
    "low_resolution",
    "multi_panel",
    "noisy_crowded",
)

LIGHT_PALETTES = (
    ((200, 70, 40), (45, 125, 210), (40, 155, 80), (180, 60, 170), (30, 165, 175), (170, 105, 30)),
    ((45, 95, 220), (190, 70, 150), (50, 150, 85), (200, 120, 35), (130, 75, 185), (25, 155, 170)),
    ((30, 115, 205), (185, 75, 55), (120, 75, 180), (45, 155, 90), (200, 140, 30), (175, 60, 130)),
)

DARK_PALETTES = (
    ((70, 170, 255), (95, 225, 110), (70, 110, 255), (245, 210, 75), (230, 105, 210), (255, 150, 80)),
    ((80, 210, 245), (120, 235, 145), (100, 150, 255), (250, 185, 95), (235, 120, 190), (170, 210, 90)),
    ((110, 195, 255), (105, 230, 205), (125, 135, 250), (240, 220, 85), (215, 125, 235), (255, 165, 110)),
)


def _sample_seed(seed: int, sample_id: str) -> int:
    payload = f"{int(seed)}:{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _encode_png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("failed to encode synthetic PNG")
    return encoded.tobytes()


def _write_png(path: Path, image: np.ndarray) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _encode_png(image)
    path.write_bytes(payload)
    return sha256_bytes(payload), len(payload)


def _ranges_from_flags(flags: list[bool]) -> list[list[int]]:
    ranges: list[list[int]] = []
    start: int | None = None
    for index, visible in enumerate(flags):
        if visible and start is None:
            start = index
        elif not visible and start is not None:
            ranges.append([start, index - 1])
            start = None
    if start is not None:
        ranges.append([start, len(flags) - 1])
    return ranges


def _range_mask(length: int, ranges: list[list[int]]) -> list[bool]:
    mask = [True] * length
    for start, end in ranges:
        for index in range(max(0, start), min(length, end + 1)):
            mask[index] = False
    return mask


def _curve_y_normalized(
    scenario: str,
    curve_index: int,
    curve_count: int,
    t: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    if scenario == "close_parallel_curves":
        offset = 0.38 + 0.085 * curve_index
        return np.clip(offset + 0.014 * np.sin(math.tau * t + curve_index), 0.08, 0.92)
    if scenario == "semi_transparent_overlap":
        offset = 0.36 + 0.075 * curve_index
        return np.clip(
            offset + 0.055 * np.sin(2.0 * math.tau * t + 0.7 * curve_index),
            0.08,
            0.92,
        )
    if scenario == "anomalous_chart":
        offset = 0.27 + 0.34 * curve_index
        return np.clip(
            offset + 0.10 * np.sin(1.3 * math.tau * t + curve_index),
            0.08,
            0.92,
        )
    if scenario == "same_color_crossing":
        if curve_index % 2 == 0:
            return np.clip(0.23 + 0.50 * t, 0.08, 0.92)
        return np.clip(0.76 - 0.50 * t, 0.08, 0.92)
    base = 0.16 + 0.68 * ((curve_index + 0.5) / max(1, curve_count))
    amplitude = 0.075 + rng.random() * 0.10
    cycles = 0.7 + rng.random() * 1.25
    phase = rng.random() * math.tau
    slope = (rng.random() - 0.5) * 0.16
    values = base + amplitude * np.sin(cycles * math.tau * t + phase)
    values += slope * (t - 0.5)
    if scenario == "short_breaks":
        values += 0.035 * np.sin(4.0 * math.tau * t + curve_index)
    return np.clip(values, 0.08, 0.92)


def _style_flags(style: str, length: int) -> list[bool]:
    if style == "dashed":
        return [((index // 10) % 2 == 0) for index in range(length)]
    if style == "dotted":
        return [((index % 7) < 2) for index in range(length)]
    return [True] * length


def _polyline_segments(
    points: list[list[float]],
    ranges: list[list[int]],
) -> list[list[list[float]]]:
    segments: list[list[list[float]]] = []
    last_index = len(points) - 1
    for start, end in ranges:
        start = max(0, min(last_index, int(start)))
        end = max(start, min(last_index, int(end)))
        if end > start:
            segments.append(points[start : end + 1])
    return segments


def _draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.38,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def _scenario_config(
    scenario: str,
    rng: random.Random,
    *,
    width_override: int | None,
    height_override: int | None,
) -> dict[str, Any]:
    curve_count = 3
    styles: list[str] | None = None
    same_color = False
    crossing = False
    log_axis = False
    dense_legend = False
    dark_background = False
    thick_lines = False
    multi_panel = False
    long_occlusion = False
    short_breaks = False
    noisy = False
    low_resolution = False
    close_parallel = False
    transparency_alpha: int | None = None
    anomalous = False

    if scenario == "single_curve_linear":
        curve_count = 1
    elif scenario == "multi_curve_linear":
        curve_count = rng.randint(2, 5)
    elif scenario == "same_color_crossing":
        curve_count = 2
        same_color = True
        crossing = True
    elif scenario == "long_occlusion":
        curve_count = rng.randint(2, 4)
        long_occlusion = True
    elif scenario == "short_breaks":
        curve_count = rng.randint(2, 4)
        short_breaks = True
    elif scenario == "dashed_multicolor":
        curve_count = rng.randint(3, 6)
        styles = [
            rng.choice(("dashed", "dashed", "solid"))
            for _ in range(curve_count)
        ]
        styles[0] = "dashed"
    elif scenario == "dotted_log_axis":
        curve_count = rng.randint(2, 4)
        styles = [
            rng.choice(("dotted", "dotted", "solid"))
            for _ in range(curve_count)
        ]
        styles[0] = "dotted"
        log_axis = True
    elif scenario == "dense_legend":
        curve_count = rng.randint(6, 8)
        dense_legend = True
    elif scenario == "dark_background_thick_lines":
        curve_count = rng.randint(2, 4)
        dark_background = True
        thick_lines = True
    elif scenario == "low_resolution":
        curve_count = rng.randint(1, 3)
        low_resolution = True
    elif scenario == "multi_panel":
        curve_count = rng.choice((2, 3)) * len(("left", "right"))
        multi_panel = True
    elif scenario == "noisy_crowded":
        curve_count = rng.randint(6, 9)
        noisy = True
        dense_legend = True
    elif scenario == "close_parallel_curves":
        curve_count = 3
        close_parallel = True
    elif scenario == "semi_transparent_overlap":
        curve_count = 3
        close_parallel = True
        transparency_alpha = 150
    elif scenario == "anomalous_chart":
        curve_count = 2
        anomalous = True
        noisy = True

    if styles is None:
        styles = ["solid"] * curve_count

    if width_override is not None:
        width = int(width_override)
    elif low_resolution:
        width = rng.choice((180, 200, 220, 240, 260))
    elif multi_panel:
        width = rng.choice((720, 760, 800, 840, 880))
    else:
        width = rng.choice((560, 600, 640, 680, 720))

    if height_override is not None:
        height = int(height_override)
    elif low_resolution:
        height = rng.choice((130, 140, 150, 160, 170))
    elif multi_panel:
        height = rng.choice((380, 420, 460, 500))
    else:
        height = rng.choice((380, 420, 460, 500))

    return {
        "scenario": scenario,
        "width": int(width),
        "height": int(height),
        "curve_count": int(curve_count),
        "styles": styles,
        "same_color": same_color,
        "crossing": crossing,
        "log_axis": log_axis,
        "dense_legend": dense_legend,
        "dark_background": dark_background,
        "thick_lines": thick_lines,
        "multi_panel": multi_panel,
        "long_occlusion": long_occlusion,
        "short_breaks": short_breaks,
        "noisy": noisy,
        "low_resolution": low_resolution,
        "close_parallel": close_parallel,
        "transparency_alpha": transparency_alpha,
        "anomalous": anomalous,
        "variant": rng.randrange(1_000_000),
    }


def _plot_boxes(config: dict[str, Any]) -> list[list[int]]:
    width = int(config["width"])
    height = int(config["height"])
    if config["multi_panel"]:
        gap = 26
        middle = width // 2
        return [
            [42, 36, middle - gap // 2, height - 58],
            [middle + gap // 2, 36, width - 24, height - 58],
        ]
    margin_x = 18 if config["low_resolution"] else 32
    margin_top = 16 if config["low_resolution"] else 28
    margin_bottom = 32 if config["low_resolution"] else 58
    return [[62 if not config["low_resolution"] else 38, margin_top, width - margin_x, height - margin_bottom]]


def _axis_for_panel(
    panel_id: str,
    box: list[int],
    *,
    log_axis: bool,
) -> dict[str, Any]:
    x0, y0, x1, y1 = [int(value) for value in box]
    x_values = [1.0, 10.0, 100.0, 1000.0] if log_axis else [
        round(float(index), 3) for index in np.linspace(0.0, 10.0, 6)
    ]
    y_values = [round(float(index * 20), 3) for index in range(6)]
    x_positions = np.linspace(x0, x1, len(x_values))
    y_positions = np.linspace(y1, y0, len(y_values))
    return {
        "panel_id": panel_id,
        "box": [x0, y0, x1, y1],
        "x_axis_line": [x0, y1, x1, y1],
        "y_axis_line": [x0, y0, x0, y1],
        "x_ticks": [
            [float(value), [round(float(x), 2), float(y1)]]
            for value, x in zip(x_values, x_positions)
        ],
        "y_ticks": [
            [float(value), [float(x0), round(float(y), 2)]]
            for value, y in zip(y_values, y_positions)
        ],
        "x_range": [float(min(x_values)), float(max(x_values))],
        "y_range": [float(min(y_values)), float(max(y_values))],
        "x_scale": "log10" if log_axis else "linear",
        "y_scale": "linear",
    }


def _real_x(t: np.ndarray, *, log_axis: bool) -> np.ndarray:
    if log_axis:
        return 10.0 ** (3.0 * t)
    return 10.0 * t


def _render_chart(
    *,
    sample_index: int,
    sample_id: str,
    shard_id: str,
    config: dict[str, Any],
    output_dir: Path,
    rng: random.Random,
    generation_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    width = int(config["width"])
    height = int(config["height"])
    if config["dark_background"]:
        background, panel_background, axis_color, grid_color, text_color = rng.choice((
            ((24, 27, 32), (34, 38, 45), (205, 205, 205), (55, 59, 68), (230, 230, 230)),
            ((18, 28, 34), (28, 40, 48), (210, 215, 220), (49, 66, 76), (235, 238, 240)),
            ((32, 26, 24), (44, 37, 34), (215, 208, 200), (69, 58, 54), (238, 232, 225)),
        ))
        palette = rng.choice(DARK_PALETTES)
    else:
        background, panel_background, axis_color, grid_color, text_color = rng.choice((
            ((255, 255, 255), (252, 252, 252), (30, 30, 30), (225, 228, 232), (25, 25, 25)),
            ((250, 250, 247), (255, 255, 252), (35, 35, 32), (228, 229, 222), (28, 28, 26)),
            ((248, 251, 255), (253, 254, 255), (28, 34, 42), (222, 229, 238), (22, 28, 36)),
        ))
        palette = rng.choice(LIGHT_PALETTES)

    image = np.full((height, width, 3), background, dtype=np.uint8)
    boxes = _plot_boxes(config)
    for box in boxes:
        x0, y0, x1, y1 = box
        cv2.rectangle(image, (x0, y0), (x1, y1), panel_background, -1)
        grid_step = max(24, (y1 - y0) // 4)
        for y in range(y0 + grid_step, y1, grid_step):
            cv2.line(image, (x0 + 1, y), (x1 - 1, y), grid_color, 1, cv2.LINE_8)

    if config["noisy"]:
        noise_count = max(35, (width * height) // 3500)
        for _ in range(noise_count):
            box = boxes[rng.randrange(len(boxes))]
            px = rng.randint(box[0] + 2, max(box[0] + 2, box[2] - 2))
            py = rng.randint(box[1] + 2, max(box[1] + 2, box[3] - 2))
            shade = rng.randint(85, 210) if not config["dark_background"] else rng.randint(55, 130)
            cv2.circle(image, (px, py), 1, (shade, shade, shade), -1, cv2.LINE_8)

    axis_definitions = [
        _axis_for_panel(f"panel_{index + 1}", box, log_axis=bool(config["log_axis"]))
        for index, box in enumerate(boxes)
    ]
    for axis in axis_definitions:
        x0, y0, x1, y1 = axis["box"]
        cv2.line(image, (x0, y1), (x1, y1), axis_color, 2, cv2.LINE_8)
        cv2.line(image, (x0, y0), (x0, y1), axis_color, 2, cv2.LINE_8)
        for tick_value, tick_point in axis["x_ticks"]:
            tx, ty = int(round(tick_point[0])), int(round(tick_point[1]))
            cv2.line(image, (tx, ty), (tx, min(height - 2, ty + 5)), axis_color, 1, cv2.LINE_8)
            if not config["anomalous"] and (
                tick_value in (axis["x_range"][0], axis["x_range"][1])
                or len(axis["x_ticks"]) <= 4
            ):
                _draw_text(image, f"{tick_value:g}", (tx - 8, ty + 18), text_color, 0.34)
        for tick_value, tick_point in axis["y_ticks"]:
            tx, ty = int(round(tick_point[0])), int(round(tick_point[1]))
            cv2.line(image, (max(0, tx - 5), ty), (tx, ty), axis_color, 1, cv2.LINE_8)
            if not config["anomalous"] and tick_value in (axis["y_range"][0], axis["y_range"][1]):
                _draw_text(image, f"{tick_value:g}", (max(1, tx - 28), ty + 4), text_color, 0.33)

    curve_count = int(config["curve_count"])
    curve_records: list[dict[str, Any]] = []
    masks: list[np.ndarray] = []
    centerlines: list[np.ndarray] = []
    occluder_boxes: list[list[int]] = []
    occlusion_records: list[dict[str, Any]] = []

    for curve_index in range(curve_count):
        panel_index = curve_index % len(boxes) if config["multi_panel"] else 0
        panel_id = f"panel_{panel_index + 1}"
        axis = axis_definitions[panel_index]
        x0, y0, x1, y1 = axis["box"]
        line_width = rng.randint(5, 7) if config["thick_lines"] else rng.randint(2, 4)
        if config["low_resolution"]:
            line_width = 2
        point_count = 36 if config["low_resolution"] else rng.randint(64, 92)
        t = np.linspace(0.0, 1.0, point_count)
        y_normalized = _curve_y_normalized(
            str(config["scenario"]),
            curve_index,
            curve_count,
            t,
            rng,
        )
        if config["same_color"] and curve_index >= 2:
            y_normalized = _curve_y_normalized(
                str(config["scenario"]),
                curve_index,
                2,
                t,
                rng,
            )
        x_pixels = x0 + t * (x1 - x0)
        y_pixels = y0 + y_normalized * (y1 - y0)
        pixel_points = [
            [round(float(x), 3), round(float(y), 3)]
            for x, y in zip(x_pixels, y_pixels)
        ]
        real_x_values = _real_x(t, log_axis=bool(config["log_axis"]))
        real_y_values = 100.0 * (1.0 - y_normalized)
        real_points = [
            [round(float(x), 6), round(float(y), 6)]
            for x, y in zip(real_x_values, real_y_values)
        ]
        x_real_y_pixel_points = [
            [round(float(x), 6), round(float(y), 3)]
            for x, y in zip(real_x_values, y_pixels)
        ]

        style = str(config["styles"][curve_index % len(config["styles"])])
        visible = _style_flags(style, point_count)
        break_ranges: list[list[int]] = []
        if config["short_breaks"] and curve_index % 2 == 0:
            break_ranges = [
                [round(0.27 * (point_count - 1)), round(0.32 * (point_count - 1))],
                [round(0.64 * (point_count - 1)), round(0.68 * (point_count - 1))],
            ]
            break_mask = _range_mask(point_count, break_ranges)
            visible = [left and right for left, right in zip(visible, break_mask)]

        curve_occlusion_ranges: list[dict[str, Any]] = []
        if config["long_occlusion"]:
            start = round(0.38 * (point_count - 1))
            end = round(0.69 * (point_count - 1))
            visible = [
                flag and not (start <= index <= end)
                for index, flag in enumerate(visible)
            ]
            occlusion = {
                "start_index": int(start),
                "end_index": int(end),
                "x_range": [x0 + 0.38 * (x1 - x0), x0 + 0.69 * (x1 - x0)],
                "reason": "long_occluder",
            }
            curve_occlusion_ranges.append(occlusion)
        visible_ranges = _ranges_from_flags(visible)

        color_index = 0 if config["same_color"] else curve_index % len(palette)
        color = palette[color_index]
        alpha = int(config["transparency_alpha"] or 255)
        mask = np.zeros((height, width), dtype=np.uint8)
        centerline = np.zeros((height, width), dtype=np.uint8)
        for segment in _polyline_segments(pixel_points, visible_ranges):
            array = np.rint(np.asarray(segment)).astype(np.int32).reshape((-1, 1, 2))
            if alpha < 255:
                overlay = image.copy()
                cv2.polylines(overlay, [array], False, color, line_width, cv2.LINE_8)
                image[:] = cv2.addWeighted(
                    overlay,
                    alpha / 255.0,
                    image,
                    1.0 - alpha / 255.0,
                    0.0,
                )
            else:
                cv2.polylines(image, [array], False, color, line_width, cv2.LINE_8)
            cv2.polylines(mask, [array], False, 255, line_width, cv2.LINE_8)
            cv2.polylines(centerline, [array], False, 255, 1, cv2.LINE_8)
        masks.append(mask)
        centerlines.append(centerline)

        mask_relpath = (
            f"masks/{shard_id}/{sample_id}/curve_{curve_index + 1:03d}.png"
        )
        center_relpath = (
            f"centerlines/{shard_id}/{sample_id}/curve_{curve_index + 1:03d}.png"
        )
        curve_record = {
            "curve_id": f"curve_{curve_index + 1:03d}",
            "label": f"C{curve_index + 1}",
            "panel_id": panel_id,
            "pixel_points": pixel_points,
            "real_points": real_points,
            "x_real_y_pixel_points": x_real_y_pixel_points,
            "visible_index_ranges": visible_ranges,
            "break_ranges": break_ranges,
            "occlusion_ranges": curve_occlusion_ranges,
            "style": style,
            "line_width": int(line_width),
            "color_bgr": [int(value) for value in color],
            "mask_path": mask_relpath,
            "centerline_path": center_relpath,
        }
        if alpha < 255:
            curve_record["line_alpha"] = alpha
        curve_records.append(curve_record)

    if config["long_occlusion"]:
        box = boxes[0]
        x0, y0, x1, y1 = box
        occluder = [
            int(round(x0 + 0.38 * (x1 - x0))),
            int(round(y0 + 0.08 * (y1 - y0))),
            int(round(x0 + 0.69 * (x1 - x0))),
            int(round(y0 + 0.92 * (y1 - y0))),
        ]
        occluder_boxes.append(occluder)
        occlusion_records.append({
            "box": occluder,
            "reason": "long_occluder",
            "curve_ids": [curve["curve_id"] for curve in curve_records],
        })

    legend_entries: list[dict[str, Any]] = []
    legend_mask = np.zeros((height, width), dtype=np.uint8)
    if curve_count >= 2 or config["dense_legend"]:
        panel_ids = [f"panel_{index + 1}" for index in range(len(boxes))]
        for panel_index, panel_id in enumerate(panel_ids):
            panel_curves = [
                curve for curve in curve_records
                if curve["panel_id"] == panel_id
            ]
            if not panel_curves:
                continue
            x0, y0, x1, y1 = boxes[panel_index]
            if x1 - x0 < 48 or y1 - y0 < 30:
                continue
            panel_dense = len(panel_curves) >= 4
            legend_width = min(
                178 if panel_dense else 132,
                max(24, x1 - x0 - 8),
            )
            row_height = 16 if panel_dense else 19
            legend_height = min(
                12 + row_height * len(panel_curves),
                max(28, y1 - y0 - 8),
            )
            lx0 = x1 - legend_width - 6
            ly0 = y0 + 6
            lx1 = x1 - 6
            ly1 = min(y1 - 5, ly0 + legend_height)
            legend_box = [lx0, ly0, lx1, ly1]
            legend_fill = (
                (250, 250, 250)
                if not config["dark_background"]
                else (48, 52, 58)
            )
            legend_border = (
                (90, 90, 90)
                if not config["dark_background"]
                else (165, 165, 165)
            )
            cv2.rectangle(image, (lx0, ly0), (lx1, ly1), legend_fill, -1, cv2.LINE_8)
            cv2.rectangle(image, (lx0, ly0), (lx1, ly1), legend_border, 1, cv2.LINE_8)
            cv2.rectangle(legend_mask, (lx0, ly0), (lx1, ly1), 255, -1, cv2.LINE_8)
            for index, curve in enumerate(panel_curves):
                row_y = ly0 + 15 + index * row_height
                if row_y >= ly1 - 1:
                    break
                swatch = [lx0 + 5, row_y - 5, lx0 + 25, row_y + 3]
                cv2.line(
                    image,
                    (swatch[0], row_y),
                    (swatch[2], row_y),
                    tuple(curve["color_bgr"]),
                    2,
                    cv2.LINE_8,
                )
                _draw_text(
                    image,
                    f"{curve['label']} {curve['curve_id']}",
                    (lx0 + 30, row_y + 3),
                    text_color,
                    0.31,
                )
                legend_entries.append({
                    "curve_id": curve["curve_id"],
                    "label": curve["label"],
                    "panel_id": panel_id,
                    "legend_box": list(legend_box),
                    "swatch_box": swatch,
                    "color_bgr": curve["color_bgr"],
                })

    hidden_mask = legend_mask.copy()
    for occluder in occluder_boxes:
        fill = (205, 208, 216) if not config["dark_background"] else (72, 76, 84)
        border = (120, 124, 132) if not config["dark_background"] else (130, 135, 145)
        cv2.rectangle(image, (occluder[0], occluder[1]), (occluder[2], occluder[3]), fill, -1, cv2.LINE_8)
        cv2.rectangle(image, (occluder[0], occluder[1]), (occluder[2], occluder[3]), border, 2, cv2.LINE_8)
        cv2.rectangle(hidden_mask, (occluder[0], occluder[1]), (occluder[2], occluder[3]), 255, -1, cv2.LINE_8)

    visible_keep = cv2.bitwise_not(hidden_mask)
    for index, (mask, centerline) in enumerate(zip(masks, centerlines)):
        masks[index] = cv2.bitwise_and(mask, visible_keep)
        centerlines[index] = cv2.bitwise_and(centerline, visible_keep)

    foreground = np.zeros((height, width), dtype=np.uint8)
    overlap = np.zeros((height, width), dtype=np.uint8)
    for mask in masks:
        foreground = cv2.bitwise_or(foreground, mask)
        overlap += (mask > 0).astype(np.uint8)
    overlap_pixels = int((overlap > 1).sum())
    foreground_path = f"masks/{shard_id}/{sample_id}/foreground.png"
    output_bytes = 0

    for curve, mask, centerline in zip(curve_records, masks, centerlines):
        _, mask_bytes = _write_png(output_dir / curve["mask_path"], mask)
        _, center_bytes = _write_png(
            output_dir / curve["centerline_path"],
            centerline,
        )
        output_bytes += mask_bytes + center_bytes
    _, foreground_bytes = _write_png(output_dir / foreground_path, foreground)
    output_bytes += foreground_bytes

    image_relpath = f"images/{shard_id}/{sample_id}.png"
    image_path = output_dir / image_relpath
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_bytes = _encode_png(image)
    image_path.write_bytes(image_bytes)
    image_sha256 = sha256_bytes(image_bytes)
    output_bytes += len(image_bytes)

    first_axis = axis_definitions[0]
    difficulty_tags = {
        str(tag)
        for tag in (() if not config["same_color"] else ("same_color",))
    }
    if config["crossing"]:
        difficulty_tags.add("crossing")
    if config["long_occlusion"]:
        difficulty_tags.update({"occluded", "long_occlusion"})
    if config["short_breaks"]:
        difficulty_tags.add("broken_curve")
    if "dashed" in config["styles"]:
        difficulty_tags.add("dashed")
    if "dotted" in config["styles"]:
        difficulty_tags.add("dotted")
    if config["log_axis"]:
        difficulty_tags.add("log_axis")
    if config["multi_panel"]:
        difficulty_tags.add("multi_panel")
    if config["dense_legend"]:
        difficulty_tags.add("dense_legend")
    if config["noisy"]:
        difficulty_tags.add("high_noise")
    if config["low_resolution"]:
        difficulty_tags.add("low_resolution")
    if config["dark_background"]:
        difficulty_tags.add("dark_background")
    if config["thick_lines"]:
        difficulty_tags.add("thick_lines")
    if config.get("close_parallel"):
        difficulty_tags.add("close_parallel")
    if config.get("transparency_alpha") is not None:
        difficulty_tags.add("semi_transparent")
    if config.get("anomalous"):
        difficulty_tags.add("anomalous_chart")
    if curve_count >= 5:
        difficulty_tags.add("crowded")

    generation_params = {
        "generator": SYNTHETIC_GENERATOR_VERSION,
        "seed": int(generation_seed),
        "sample_seed": _sample_seed(generation_seed, sample_id),
        "sample_index": int(sample_index),
        "shard_id": shard_id,
        "scenario": str(config["scenario"]),
        "variant": int(config["variant"]),
        "image_size": [width, height],
        "curve_count": curve_count,
        "background_bgr": [int(value) for value in background],
        "palette_bgr": [[int(value) for value in color] for color in palette],
        "difficulty_tags": sorted(difficulty_tags),
    }
    if config.get("close_parallel"):
        generation_params["close_parallel"] = True
    if config.get("transparency_alpha") is not None:
        generation_params["transparency_alpha"] = int(config["transparency_alpha"])
    if config.get("anomalous"):
        generation_params["anomalous"] = True
    raw_annotation = {
        "schema_version": SYNTHETIC_SCHEMA,
        "image_size": [width, height],
        "curves": curve_records,
        "axis_detection": {
            "x_axis_line": first_axis["x_axis_line"],
            "y_axis_line": first_axis["y_axis_line"],
            "x_ticks": first_axis["x_ticks"],
            "y_ticks": first_axis["y_ticks"],
            "mapping_ready": not config.get("anomalous", False),
            "scale": "log" if config["log_axis"] else "linear",
            "x_scale": "log10" if config["log_axis"] else "linear",
            "y_scale": "linear",
            "plot_boxes": boxes,
            "plot_axes": axis_definitions,
            "axis_range": {
                "x_min": first_axis["x_range"][0],
                "x_max": first_axis["x_range"][1],
                "y_min": first_axis["y_range"][0],
                "y_max": first_axis["y_range"][1],
            },
        },
        "legend": legend_entries,
        "occluders": occlusion_records,
        "foreground_mask_path": foreground_path,
        "instance_overlap_pixels": overlap_pixels,
        "difficulty_tags": sorted(difficulty_tags),
        "generation_params": generation_params,
    }
    normalized = normalize_annotation(
        raw_annotation,
        image_size=(width, height),
    )
    normalized["image_sha256"] = image_sha256
    normalized["difficulty_tags"] = sorted(
        set(normalized.get("difficulty_tags") or []) | difficulty_tags
    )
    # Re-run structural tags on the normalized document and retain generator tags.
    normalized["difficulty_tags"] = sorted(
        set(normalized["difficulty_tags"])
        | set(derive_difficulty_tags(normalized, width=width, height=height))
    )

    annotation_relpath = f"annotations/{shard_id}/{sample_id}.json"
    annotation_text = compact_json_document_text(normalized)
    annotation_path = output_dir / annotation_relpath
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(annotation_text, encoding="utf-8")
    annotation_bytes = annotation_text.encode("utf-8")
    annotation_sha256 = sha256_bytes(annotation_bytes)
    output_bytes += len(annotation_bytes)

    manifest_row = {
        "schema_version": SYNTHETIC_SCHEMA,
        "sample_index": int(sample_index),
        "sample_id": sample_id,
        "shard_id": shard_id,
        "scenario": str(config["scenario"]),
        "image_path": image_relpath,
        "image_sha256": image_sha256,
        "image_width": width,
        "image_height": height,
        "annotation_path": annotation_relpath,
        "annotation_sha256": annotation_sha256,
        "foreground_mask_path": foreground_path,
        "curve_count": curve_count,
        "output_bytes": int(output_bytes),
        "overlap_pixels": int(overlap_pixels),
        "legend_entries": len(legend_entries),
        "difficulty_tags": normalized["difficulty_tags"],
        "task_labels": normalized["task_labels"],
        "generation_params": generation_params,
    }
    return manifest_row, {
        "curve_count": curve_count,
        "overlap_pixels": overlap_pixels,
        "output_bytes": int(output_bytes),
        "difficulty_tags": normalized["difficulty_tags"],
    }


def _validate_generation_arguments(
    *,
    sample_count: int,
    width: int | None,
    height: int | None,
    shard_size: int,
    max_disk_fraction: float,
) -> None:
    if sample_count < 1:
        raise ValueError("sample_count must be at least 1")
    if width is not None and width < 120:
        raise ValueError("width must be at least 120 pixels")
    if height is not None and height < 100:
        raise ValueError("height must be at least 100 pixels")
    if shard_size < 1 or shard_size > 100_000:
        raise ValueError("shard_size must be in [1, 100000]")
    if not 0.0 < max_disk_fraction <= 1.0:
        raise ValueError("max_disk_fraction must be in (0, 1]")
    includes_multi_panel = sample_count >= SCENARIOS.index("multi_panel") + 1
    if includes_multi_panel and width is not None and width < 360:
        raise ValueError("multi_panel samples require width >= 360 pixels")
    if includes_multi_panel and height is not None and height < 220:
        raise ValueError("multi_panel samples require height >= 220 pixels")


def _sample_spec(
    index: int,
    *,
    seed: int,
    shard_size: int,
) -> tuple[str, str, str]:
    shard_index = index // shard_size
    scenario = SCENARIOS[index % len(SCENARIOS)]
    sample_id = f"synthetic_{index + 1:07d}_{scenario}"
    return sample_id, scenario, f"shard_{shard_index:05d}"


def _nearest_existing_path(path: Path) -> Path:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return probe


def _estimate_sample_bytes(
    *,
    width: int,
    height: int,
    curve_count: int,
) -> int:
    area_ratio = (width * height) / (640 * 440)
    spatial_factor = max(0.35, area_ratio ** 0.65)
    estimated = 22_000 * spatial_factor + 20_500 * curve_count
    return int(estimated * 1.25)


def plan_synthetic_dataset(
    *,
    sample_count: int,
    seed: int = 42,
    width: int | None = None,
    height: int | None = None,
    shard_size: int = 1000,
    output_dir: str | Path | None = None,
    max_disk_fraction: float = 0.85,
) -> dict[str, Any]:
    """Estimate curves, files, shards, and storage before generating."""
    _validate_generation_arguments(
        sample_count=sample_count,
        width=width,
        height=height,
        shard_size=shard_size,
        max_disk_fraction=max_disk_fraction,
    )
    scenario_counts: Counter[str] = Counter()
    estimated_bytes = 0
    curve_count = 0
    data_file_count = 0
    for index in range(sample_count):
        sample_id, scenario, _ = _sample_spec(
            index,
            seed=seed,
            shard_size=shard_size,
        )
        rng = random.Random(_sample_seed(seed, sample_id))
        config = _scenario_config(
            scenario,
            rng,
            width_override=width,
            height_override=height,
        )
        curves_for_sample = int(config["curve_count"])
        scenario_counts[scenario] += 1
        curve_count += curves_for_sample
        data_file_count += 3 + 2 * curves_for_sample
        estimated_bytes += _estimate_sample_bytes(
            width=int(config["width"]),
            height=int(config["height"]),
            curve_count=curves_for_sample,
        )
    shard_count = math.ceil(sample_count / shard_size)
    estimated_bytes = int(estimated_bytes * 1.03) + shard_count * 2_000
    total_file_count = data_file_count + shard_count + 3
    plan: dict[str, Any] = {
        "ok": True,
        "dry_run": True,
        "sample_count": sample_count,
        "curve_count": curve_count,
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "scenario_coverage": sorted(scenario_counts),
        "data_file_count": data_file_count,
        "total_file_count": total_file_count,
        "shard_size": shard_size,
        "shard_count": shard_count,
        "estimated_output_bytes": estimated_bytes,
        "estimated_output_gib": round(estimated_bytes / 1024 ** 3, 6),
        "width_override": width,
        "height_override": height,
        "seed": int(seed),
    }
    if output_dir is not None:
        output = Path(output_dir).resolve()
        usage = shutil.disk_usage(_nearest_existing_path(output))
        allowed_bytes = int(usage.free * max_disk_fraction)
        plan.update({
            "output_dir": str(output),
            "free_bytes": int(usage.free),
            "free_gib": round(usage.free / 1024 ** 3, 6),
            "max_disk_fraction": float(max_disk_fraction),
            "allowed_bytes": allowed_bytes,
            "allowed_gib": round(allowed_bytes / 1024 ** 3, 6),
            "disk_ok": estimated_bytes <= allowed_bytes,
        })
    return plan


def _generate_chart_task(task: tuple[Any, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    output_dir, index, sample_id, shard_id, scenario, seed, width, height = task
    cv2.setNumThreads(1)
    rng = random.Random(_sample_seed(seed, sample_id))
    config = _scenario_config(
        scenario,
        rng,
        width_override=width,
        height_override=height,
    )
    return _render_chart(
        sample_index=index,
        sample_id=sample_id,
        shard_id=shard_id,
        config=config,
        output_dir=Path(output_dir),
        rng=rng,
        generation_seed=seed,
    )


def _safe_output_asset(output: Path, relative_path: Any) -> Path | None:
    if not isinstance(relative_path, str) or not relative_path:
        return None
    candidate = (output / relative_path).resolve()
    try:
        candidate.relative_to(output)
    except ValueError:
        return None
    return candidate


def _resumable_shard_rows(
    *,
    output: Path,
    shard_manifest_path: Path,
    expected_sample_ids: list[str],
    expected_indices: list[int],
    expected_shard_id: str,
    seed: int,
    width: int | None,
    height: int | None,
) -> list[dict[str, Any]] | None:
    if not shard_manifest_path.is_file():
        return None
    try:
        rows = list(iter_jsonl(shard_manifest_path))
    except (OSError, ValueError):
        return None
    if [str(row.get("sample_id") or "") for row in rows] != expected_sample_ids:
        return None
    for row, expected_index in zip(rows, expected_indices):
        if row.get("sample_index") != expected_index:
            return None
        if row.get("shard_id") != expected_shard_id:
            return None
        generation_params = row.get("generation_params")
        if not isinstance(generation_params, Mapping):
            return None
        if generation_params.get("generator") != SYNTHETIC_GENERATOR_VERSION:
            return None
        if generation_params.get("seed") != int(seed):
            return None
        if width is not None and row.get("image_width") != int(width):
            return None
        if height is not None and row.get("image_height") != int(height):
            return None
        required_paths = [
            row.get("image_path"),
            row.get("annotation_path"),
            row.get("foreground_mask_path"),
        ]
        if _coerce_int(row.get("output_bytes")) is None:
            return None
        actual_paths: list[Path] = []
        for relative_path in required_paths:
            asset = _safe_output_asset(output, relative_path)
            if asset is None or not asset.is_file():
                return None
            actual_paths.append(asset)
        if sha256_file(actual_paths[0]) != row.get("image_sha256"):
            return None
        annotation_asset = actual_paths[1]
        if sha256_file(annotation_asset) != row.get("annotation_sha256"):
            return None
        try:
            annotation = read_json(annotation_asset)
        except (OSError, ValueError):
            return None
        curves = annotation.get("curves") if isinstance(annotation, dict) else None
        if not isinstance(curves, list):
            return None
        for curve in curves:
            if not isinstance(curve, dict):
                return None
            for key in ("mask_path", "centerline_path"):
                asset = _safe_output_asset(output, curve.get(key))
                if asset is None or not asset.is_file():
                    return None
                actual_paths.append(asset)
        if sum(path.stat().st_size for path in actual_paths) != int(row["output_bytes"]):
            return None
    return rows


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 0 else None


def _resumable_shards(
    output: Path,
    *,
    sample_count: int,
    shard_size: int,
    seed: int,
    width: int | None,
    height: int | None,
) -> dict[str, list[dict[str, Any]]]:
    """Return only complete shards that exactly match the current layout."""
    shard_manifest_dir = output / "manifest_shards"
    if not shard_manifest_dir.is_dir():
        return {}
    reusable: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, sample_count, shard_size):
        end = min(sample_count, start + shard_size)
        shard_index = start // shard_size
        shard_id = f"shard_{shard_index:05d}"
        expected_ids: list[str] = []
        expected_indices: list[int] = []
        for index in range(start, end):
            sample_id, _, _ = _sample_spec(
                index,
                seed=seed,
                shard_size=shard_size,
            )
            expected_ids.append(sample_id)
            expected_indices.append(index)
        rows = _resumable_shard_rows(
            output=output,
            shard_manifest_path=shard_manifest_dir / f"{shard_id}.jsonl",
            expected_sample_ids=expected_ids,
            expected_indices=expected_indices,
            expected_shard_id=shard_id,
            seed=seed,
            width=width,
            height=height,
        )
        if rows is not None:
            reusable[shard_id] = rows
    return reusable


def _choose_workers(requested: int, sample_count: int) -> int:
    if requested < 0:
        raise ValueError("workers must be non-negative")
    if requested == 0:
        if sample_count < 200:
            return 1
        return max(1, min(8, os.cpu_count() or 1, sample_count // 200))
    return max(1, min(requested, sample_count, 128))


def generate_synthetic_dataset(
    output_dir: str | Path,
    *,
    sample_count: int = len(SCENARIOS),
    seed: int = 42,
    width: int | None = None,
    height: int | None = None,
    workers: int = 1,
    shard_size: int = 1000,
    resume: bool = False,
    dry_run: bool = False,
    max_disk_fraction: float = 0.85,
    progress: Any = None,
) -> dict[str, Any]:
    """Generate a reproducible dataset using sharded, streaming output."""
    started = time.monotonic()
    _validate_generation_arguments(
        sample_count=sample_count,
        width=width,
        height=height,
        shard_size=shard_size,
        max_disk_fraction=max_disk_fraction,
    )
    output = Path(output_dir).resolve()
    plan = plan_synthetic_dataset(
        sample_count=sample_count,
        seed=seed,
        width=width,
        height=height,
        shard_size=shard_size,
        output_dir=output,
        max_disk_fraction=max_disk_fraction,
    )
    if dry_run:
        return plan

    resumable_shards = (
        _resumable_shards(
            output,
            sample_count=sample_count,
            shard_size=shard_size,
            seed=seed,
            width=width,
            height=height,
        )
        if resume
        else {}
    )
    existing_payload_bytes = sum(
        int(row["output_bytes"])
        for rows in resumable_shards.values()
        for row in rows
    )
    required_incremental_bytes = max(
        0,
        int(plan["estimated_output_bytes"]) - existing_payload_bytes,
    )
    if required_incremental_bytes > int(plan["allowed_bytes"]):
        raise RuntimeError(
            "insufficient disk for synthetic generation: "
            f"required {required_incremental_bytes / 1024 ** 3:.3f} GiB, "
            f"allowed {plan['allowed_bytes'] / 1024 ** 3:.3f} GiB; "
            "increase max_disk_fraction, change output, or reduce sample_count"
        )

    workers_used = _choose_workers(workers, sample_count)
    output.mkdir(parents=True, exist_ok=True)
    shard_manifest_dir = output / "manifest_shards"
    shard_manifest_dir.mkdir(parents=True, exist_ok=True)
    executor: ProcessPoolExecutor | None = None
    resumed_shards = 0
    resumed_samples = 0
    completed = 0
    scenario_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    curve_total = 0
    overlap_pixels = 0
    data_file_count = 0
    data_output_bytes = 0
    shard_paths: list[Path] = []

    try:
        for start in range(0, sample_count, shard_size):
            end = min(sample_count, start + shard_size)
            shard_index = start // shard_size
            shard_id = f"shard_{shard_index:05d}"
            shard_manifest_path = shard_manifest_dir / f"{shard_id}.jsonl"
            tasks: list[tuple[Any, ...]] = []
            expected_ids: list[str] = []
            expected_indices: list[int] = []
            for index in range(start, end):
                sample_id, scenario, _ = _sample_spec(
                    index,
                    seed=seed,
                    shard_size=shard_size,
                )
                expected_ids.append(sample_id)
                expected_indices.append(index)
                tasks.append((
                    str(output),
                    index,
                    sample_id,
                    shard_id,
                    scenario,
                    int(seed),
                    width,
                    height,
                ))

            rows = resumable_shards.get(shard_id) if resume else None
            shard_resumed = rows is not None
            if rows is None:
                if workers_used > 1:
                    if executor is None:
                        executor = ProcessPoolExecutor(max_workers=workers_used)
                    chunksize = max(1, min(16, len(tasks) // (workers_used * 4) or 1))
                    results = executor.map(
                        _generate_chart_task,
                        tasks,
                        chunksize=chunksize,
                    )
                else:
                    results = map(_generate_chart_task, tasks)
                rows = []
                for row, _details in results:
                    rows.append(row)
                write_jsonl(shard_manifest_path, rows)
            else:
                resumed_shards += 1
                resumed_samples += len(rows)

            shard_paths.append(shard_manifest_path)
            for row in rows:
                scenario_counts[str(row["scenario"])] += 1
                tag_counts.update(row.get("difficulty_tags") or [])
                row_curves = int(row["curve_count"])
                curve_total += row_curves
                data_file_count += 3 + 2 * row_curves
                data_output_bytes += int(row["output_bytes"])
                overlap_pixels += int(row.get("overlap_pixels") or 0)
            completed += len(rows)
            if callable(progress):
                progress({
                    "completed": completed,
                    "total": sample_count,
                    "shard_id": shard_id,
                    "resumed": shard_resumed,
                    "percent": round(completed * 100.0 / sample_count, 2),
                })
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    manifest_path = output / "manifest.jsonl"

    def merged_rows():
        for path in shard_paths:
            yield from iter_jsonl(path)

    write_jsonl(manifest_path, merged_rows())
    manifest_sha256 = sha256_bytes(manifest_path.read_bytes())
    shard_manifest_bytes = sum(path.stat().st_size for path in shard_paths)
    payload_bytes = (
        data_output_bytes + shard_manifest_bytes + manifest_path.stat().st_size
    )
    scenario_counts_dict = dict(sorted(scenario_counts.items()))
    difficulty_tag_counts = dict(sorted(tag_counts.items()))
    core = {
        "schema_version": SYNTHETIC_DATASET_SCHEMA,
        "generator_version": SYNTHETIC_GENERATOR_VERSION,
        "seed": int(seed),
        "sample_count": sample_count,
        "curve_count": curve_total,
        "scenario_counts": scenario_counts_dict,
        "scenario_coverage": sorted(scenario_counts_dict),
        "difficulty_tag_counts": difficulty_tag_counts,
        "shard_size": int(shard_size),
        "shard_count": len(shard_paths),
        "storage_layout": "index_sharded",
        "data_file_count": data_file_count,
        "payload_bytes": payload_bytes,
        "estimated_output_bytes": int(plan["estimated_output_bytes"]),
        "manifest_file": "manifest.jsonl",
        "manifest_shards": "manifest_shards/",
        "manifest_sha256": manifest_sha256,
        "files": {
            "images": "images/<shard>/",
            "annotations": "annotations/<shard>/",
            "foreground_masks": "masks/<shard>/<sample_id>/foreground.png",
            "centerlines": "centerlines/<shard>/<sample_id>/",
            "shard_manifests": "manifest_shards/",
        },
    }
    dataset_manifest = dict(core)
    dataset_manifest["dataset_digest"] = stable_sha256(core)
    dataset_manifest_path = output / "dataset_manifest.json"
    write_json(dataset_manifest_path, dataset_manifest)
    report = {
        "schema_version": SYNTHETIC_DATASET_SCHEMA,
        "dataset_digest": dataset_manifest["dataset_digest"],
        "counts": {
            "samples": sample_count,
            "curves": curve_total,
            "scenarios": len(scenario_counts_dict),
            "overlap_pixels": overlap_pixels,
            "data_files": data_file_count,
            "shards": len(shard_paths),
        },
        "storage": {
            "payload_bytes": payload_bytes,
            "payload_gib": round(payload_bytes / 1024 ** 3, 6),
            "average_bytes_per_sample": (
                round(payload_bytes / sample_count, 3) if sample_count else 0.0
            ),
            "estimated_output_bytes": int(plan["estimated_output_bytes"]),
        },
        "scenario_counts": scenario_counts_dict,
        "difficulty_tag_counts": difficulty_tag_counts,
    }
    write_json(output / "dataset_report.json", report)
    return {
        "ok": True,
        "output_dir": str(output),
        "dataset_digest": dataset_manifest["dataset_digest"],
        "sample_count": sample_count,
        "curve_count": curve_total,
        "scenario_counts": scenario_counts_dict,
        "difficulty_tag_counts": difficulty_tag_counts,
        "manifest_sha256": manifest_sha256,
        "shard_size": int(shard_size),
        "shard_count": len(shard_paths),
        "data_file_count": data_file_count,
        "estimated_output_bytes": int(plan["estimated_output_bytes"]),
        "payload_bytes": payload_bytes,
        "workers_used": workers_used,
        "resumed_shards": resumed_shards,
        "resumed_samples": resumed_samples,
        "elapsed_seconds": round(time.monotonic() - started, 4),
    }
