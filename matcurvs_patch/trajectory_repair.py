"""Experimental trajectory cleanup for fragmented curve polylines."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _median_filter(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.asarray([
        np.median(padded[index:index + window])
        for index in range(len(values))
    ])


def repair_points(
    points: list[list[float]] | list[tuple[float, float]],
    *,
    max_gap_ratio: float = 0.03,
    smooth_window: int = 3,
) -> list[list[float]]:
    """Fill small x gaps and smooth isolated spikes for x-monotonic tracks."""
    if len(points) < 2:
        return [list(map(float, point)) for point in points]
    values = np.asarray(points, dtype=np.float32)
    if np.any(np.diff(values[:, 0]) < -1e-6):
        return values.tolist()
    x_span = float(values[:, 0].max() - values[:, 0].min())
    if x_span <= 0:
        return values.tolist()
    max_gap = max(1.0, x_span * float(max_gap_ratio))
    repaired = [values[0].copy()]
    for current in values[1:]:
        previous = repaired[-1]
        gap = float(current[0] - previous[0])
        if previous[0] == current[0]:
            previous[1] = (previous[1] + current[1]) / 2
            continue
        if max_gap < gap <= max_gap * 4:
            count = max(2, int(math.ceil(gap / max_gap)))
            for step in range(1, count):
                fraction = step / count
                repaired.append(np.asarray([
                    previous[0] + gap * fraction,
                    previous[1] + (current[1] - previous[1]) * fraction,
                ], dtype=np.float32))
        repaired.append(current.copy())
    array = np.asarray(repaired, dtype=np.float32)
    array[:, 1] = _median_filter(
        array[:, 1], max(1, int(smooth_window))
    )
    return array.tolist()


def trajectory_quality(points: list[list[float]]) -> dict[str, float]:
    array = np.asarray(points, dtype=np.float32)
    if len(array) < 2:
        return {
            "points": float(len(array)),
            "x_span": 0.0,
            "max_gap": 0.0,
            "mean_step": 0.0,
            "roughness": 0.0,
        }
    gaps = np.diff(array[:, 0])
    steps = np.linalg.norm(np.diff(array, axis=0), axis=1)
    second = np.diff(array[:, 1], n=2) if len(array) >= 3 else np.asarray([0.0])
    return {
        "points": float(len(array)),
        "x_span": float(np.ptp(array[:, 0])),
        "max_gap": float(np.max(gaps)) if len(gaps) else 0.0,
        "mean_step": float(np.mean(steps)) if len(steps) else 0.0,
        "roughness": float(np.mean(np.abs(second))) if len(second) else 0.0,
    }


def repair_curves(
    curves: list[dict[str, Any]],
    *,
    max_gap_ratio: float = 0.03,
    smooth_window: int = 3,
) -> list[dict[str, Any]]:
    output = []
    for curve in curves:
        repaired = dict(curve)
        points = repaired.get("pixel_points") or repaired.get("points") or []
        cleaned = repair_points(
            points,
            max_gap_ratio=max_gap_ratio,
            smooth_window=smooth_window,
        )
        repaired["pixel_points"] = cleaned
        repaired["points"] = cleaned
        repaired["trajectory_quality_before"] = trajectory_quality(points)
        repaired["trajectory_quality_after"] = trajectory_quality(cleaned)
        output.append(repaired)
    return output
