"""Training-free identity repair for x-monotonic curve polylines."""
# ##20261212 qing.zhou [EXPERIMENTAL]
# crossing repair 是负结果/候选工具，不默认进入运行时。
from __future__ import annotations

import copy
import itertools
from typing import Any

import numpy as np


def _points(curve: dict[str, Any]) -> np.ndarray:
    values = curve.get("pixel_points") or curve.get("points") or []
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float32)
    array = array[:, :2]
    order = np.argsort(array[:, 0], kind="stable")
    return array[order]


def _crossings(first: np.ndarray, second: np.ndarray) -> list[float]:
    """Return sampled x positions where two x-monotonic curves change order."""
    if len(first) < 3 or len(second) < 3:
        return []
    left = max(float(first[:, 0].min()), float(second[:, 0].min()))
    right = min(float(first[:, 0].max()), float(second[:, 0].max()))
    if right <= left:
        return []
    samples = np.linspace(left, right, 512, dtype=np.float32)
    delta = np.interp(samples, first[:, 0], first[:, 1]) - np.interp(
        samples, second[:, 0], second[:, 1]
    )
    exact = np.flatnonzero(np.abs(delta) < 0.35)
    changes = np.flatnonzero(np.signbit(delta[:-1]) != np.signbit(delta[1:]))
    candidates = np.sort(np.unique(np.concatenate([exact, changes, changes + 1])))
    positions: list[float] = []
    for index in candidates.tolist():
        x_value = float(samples[index])
        if positions and abs(x_value - positions[-1]) < 1e-3 * max(1.0, right - left):
            continue
        positions.append(x_value)
    return positions


def _local_slope(points: np.ndarray, anchor_x: float, side: str) -> float:
    if side == "left":
        local = points[points[:, 0] <= anchor_x][-7:]
    else:
        local = points[points[:, 0] > anchor_x][:7]
    if len(local) < 2:
        return 0.0
    span = float(local[-1, 0] - local[0, 0])
    if abs(span) < 1e-6:
        return 0.0
    return float((local[-1, 1] - local[0, 1]) / span)


def _join_cost(
    first: np.ndarray,
    second: np.ndarray,
    x_value: float,
) -> float:
    if len(first) < 3 or len(second) < 3:
        return float("inf")
    first_slope = _local_slope(first, x_value, "left")
    second_slope = _local_slope(second, x_value, "right")
    normalized_slope_error = abs(first_slope - second_slope) / (
        1.0 + abs(first_slope) + abs(second_slope)
    )
    left_y = float(np.interp(x_value, first[:, 0], first[:, 1]))
    right_y = float(np.interp(x_value, second[:, 0], second[:, 1]))
    return float(normalized_slope_error + abs(left_y - right_y) / 16.0)


def _split(points: np.ndarray, x_value: float) -> tuple[np.ndarray, np.ndarray]:
    return points[points[:, 0] <= x_value], points[points[:, 0] > x_value]


def crossing_repair_curves(
    curves: list[dict[str, Any]],
    *,
    switch_ratio: float = 0.72,
    max_swaps: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Swap curve tails at a crossing only when tangent continuity improves.

    The operation is deliberately conservative. A normal physical crossing is
    left untouched when each curve continues smoothly through the junction;
    a tail swap is applied only when both reconnected pairs have materially
    lower tangent/offset cost.
    """
    output = [copy.deepcopy(curve) for curve in curves]
    arrays = [_points(curve) for curve in output]
    events = []
    for index, other in itertools.combinations(range(len(arrays)), 2):
        for x_value in _crossings(arrays[index], arrays[other]):
            events.append((x_value, index, other))
    events.sort()

    swaps = []
    processed: set[tuple[int, int, int]] = set()
    for x_value, index, other in events:
        if len(swaps) >= max(1, int(max_swaps)):
            break
        key = (index, other, int(round(x_value)))
        if key in processed:
            continue
        processed.add(key)
        first_left, first_right = _split(arrays[index], x_value)
        second_left, second_right = _split(arrays[other], x_value)
        if min(len(first_left), len(first_right), len(second_left), len(second_right)) < 3:
            continue
        keep = _join_cost(first_left, first_right, x_value) + _join_cost(
            second_left, second_right, x_value
        )
        swap = _join_cost(first_left, second_right, x_value) + _join_cost(
            second_left, first_right, x_value
        )
        if not np.isfinite(keep + swap) or swap >= keep * float(switch_ratio):
            continue
        arrays[index] = np.vstack([first_left, second_right])
        arrays[other] = np.vstack([second_left, first_right])
        swaps.append({
            "x": float(x_value),
            "first": int(index),
            "second": int(other),
            "keep_cost": float(keep),
            "swap_cost": float(swap),
        })

    for index, array in enumerate(arrays):
        cleaned = [[float(x), float(y)] for x, y in array]
        output[index]["pixel_points"] = cleaned
        output[index]["points"] = cleaned
        output[index]["crossing_repair_applied"] = len(swaps) > 0
    metadata = {
        "candidate_crossings": len(events),
        "swaps_applied": len(swaps),
        "swap_details": swaps,
    }
    return output, metadata
