"""Training-free curve separation and trajectory recovery from foreground probability."""
# ##20261212 qing.zhou [OFFICIAL-DIFF] [HARD-PATH]
# 项目新增图/轨迹分离，用于替代单一 LAB-XY KMeans 的失败样本。
from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize


def _median_trace(mask: np.ndarray) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for x in range(mask.shape[1]):
        ys = np.flatnonzero(mask[:, x])
        if ys.size:
            points.append((float(x), float(np.median(ys))))
    return points


def _top_trace(mask: np.ndarray) -> list[tuple[float, float]]:
    """Take the upper skeleton envelope, preserving steep upward peaks."""

    points: list[tuple[float, float]] = []
    for x in range(mask.shape[1]):
        ys = np.flatnonzero(mask[:, x])
        if ys.size:
            points.append((float(x), float(ys.min())))
    return points


def _longest_skeleton_path(mask: np.ndarray) -> list[tuple[float, float]]:
    """Follow an ordered path through a skeleton, including steep XRD peaks."""

    ys, xs = np.nonzero(mask)
    nodes = set(zip(ys.tolist(), xs.tolist()))
    if not nodes:
        return []

    def neighbors(node: tuple[int, int]):
        y, x = node
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                candidate = (y + dy, x + dx)
                if candidate in nodes:
                    yield candidate

    def farthest(start: tuple[int, int]):
        queue = deque([start])
        distance = {start: 0}
        parent = {start: None}
        while queue:
            node = queue.popleft()
            for candidate in neighbors(node):
                if candidate in distance:
                    continue
                distance[candidate] = distance[node] + 1
                parent[candidate] = node
                queue.append(candidate)
        end = max(distance, key=distance.get)
        return end, parent

    start = next(iter(nodes))
    endpoint, _ = farthest(start)
    opposite, parent = farthest(endpoint)
    path = []
    current = opposite
    while current is not None:
        path.append((float(current[1]), float(current[0])))
        current = parent[current]
    path.reverse()
    return path


def component_traces(
    probability: np.ndarray,
    n_curves: int,
    threshold: float = 0.4,
    min_span_ratio: float = 0.16,
    close_ratio: float = 0.025,
) -> list[list[tuple[float, float]]]:
    """Split foreground connected components without color clustering."""

    binary = probability >= float(threshold)
    if not binary.any():
        return []
    height, width = binary.shape
    kernel_width = max(3, int(width * float(close_ratio)) | 1)
    bridged = cv2.morphologyEx(
        binary.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3)),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (bridged > 0).astype(np.uint8), connectivity=8
    )
    candidates: list[tuple[float, np.ndarray]] = []
    for index in range(1, count):
        x, y, component_width, component_height, area = stats[index]
        if area < 25 or component_width < width * float(min_span_ratio):
            continue
        mask = skeletonize(labels == index).astype(np.uint8)
        trace = _top_trace(mask)
        if len(trace) < max(8, int(width * 0.08)):
            continue
        score = float(component_width) * np.sqrt(float(area))
        candidates.append((score, mask))
    candidates.sort(key=lambda item: item[0], reverse=True)

    traces = []
    for _, mask in candidates[: max(1, int(n_curves))]:
        traces.append(_median_trace(mask))
    return traces


def _dp_path(cost: np.ndarray, max_step: int, jump_penalty: float) -> np.ndarray | None:
    height, width = cost.shape
    if width == 0 or height == 0:
        return None
    max_step = max(1, min(int(max_step), height - 1))
    accumulated = cost[:, 0].astype(np.float32).copy()
    back = np.zeros((width, height), dtype=np.int16)
    offsets = np.arange(-max_step, max_step + 1, dtype=np.int16)
    for x in range(1, width):
        next_cost = np.full(height, np.inf, dtype=np.float32)
        next_back = np.zeros(height, dtype=np.int16)
        for y in range(height):
            previous = y + offsets
            valid = (previous >= 0) & (previous < height)
            if not valid.any():
                continue
            previous = previous[valid]
            transition = accumulated[previous] + float(jump_penalty) * np.abs(offsets[valid])
            best = int(np.argmin(transition))
            next_cost[y] = transition[best] + cost[y, x]
            next_back[y] = previous[best]
        accumulated = next_cost
        back[x] = next_back
    end_y = int(np.argmin(accumulated))
    path = np.empty(width, dtype=np.int16)
    path[-1] = end_y
    for x in range(width - 1, 0, -1):
        path[x - 1] = back[x, path[x]]
    return path


def dp_traces(
    probability: np.ndarray,
    n_curves: int,
    threshold: float = 0.4,
    max_step: int = 4,
    jump_penalty: float = 0.12,
    suppress_radius: int = 2,
    min_mean_probability: float = 0.10,
) -> list[list[tuple[float, float]]]:
    """Recover K ordered left-to-right tracks with sequential DP suppression."""

    working = probability.astype(np.float32).copy()
    if working.size == 0:
        return []
    height, width = working.shape
    # Downsample wide crops for bounded DP cost. This also suppresses isolated
    # antialiasing noise without losing the low-frequency trajectory.
    target_width = min(320, width)
    if target_width < width:
        target_height = max(24, int(round(height * target_width / width)))
        working = cv2.resize(
            working, (target_width, target_height), interpolation=cv2.INTER_AREA
        )
    emission = 1.0 - np.clip(working, 0.0, 1.0)
    traces: list[list[tuple[float, float]]] = []
    for _ in range(max(1, int(n_curves))):
        path = _dp_path(emission, max_step=max_step, jump_penalty=jump_penalty)
        if path is None:
            break
        sampled = working[path, np.arange(working.shape[1])]
        if float(np.mean(sampled)) < float(min_mean_probability):
            break
        scale_x = width / working.shape[1]
        scale_y = height / working.shape[0]
        traces.append(
            [
                (float(x) * scale_x, float(y) * scale_y)
                for x, y in enumerate(path.tolist())
            ]
        )
        for x, y in enumerate(path.tolist()):
            y0 = max(0, y - int(suppress_radius))
            y1 = min(working.shape[0], y + int(suppress_radius) + 1)
            working[y0:y1, x] = 0.0
        emission = 1.0 - np.clip(working, 0.0, 1.0)
    return traces


def mutual_dp_traces(
    probability: np.ndarray,
    n_curves: int,
    threshold: float = 0.4,
    max_step: int = 4,
    jump_penalty: float = 0.12,
    suppress_radius: int = 2,
    overlap_penalty: float = 0.22,
    iterations: int = 3,
    sharing_threshold: float = 0.70,
    shared_penalty_ratio: float = 0.25,
    max_probability_loss: float = 0.05,
    min_mean_probability: float = 0.10,
) -> list[list[tuple[float, float]]]:
    """Coordinate-descent multi-track DP with mutual pixel occupancy cost.

    K paths are initialized sequentially, then each path is re-optimized while
    the other K-1 paths remain fixed. Strong foreground evidence can still win
    through a crossing; arbitrary parallel stealing is penalized.
    """

    working = probability.astype(np.float32).copy()
    if working.size == 0:
        return []
    height, width = working.shape
    target_width = min(320, width)
    if target_width < width:
        target_height = max(24, int(round(height * target_width / width)))
        working = cv2.resize(
            working,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
    working = np.clip(working, 0.0, 1.0)
    initial_suppressed = working.copy()
    paths: list[np.ndarray] = []
    for _ in range(max(1, int(n_curves))):
        emission = 1.0 - initial_suppressed
        path = _dp_path(
            emission,
            max_step=max_step,
            jump_penalty=jump_penalty,
        )
        if path is None:
            break
        sampled = working[path, np.arange(working.shape[1])]
        if float(np.mean(sampled)) < float(min_mean_probability):
            break
        paths.append(path)
        for x, y in enumerate(path.tolist()):
            y0 = max(0, y - int(suppress_radius))
            y1 = min(working.shape[0], y + int(suppress_radius) + 1)
            initial_suppressed[y0:y1, x] = 0.0

    for _ in range(max(0, int(iterations))):
        changed = False
        for index in range(len(paths)):
            occupancy = np.zeros_like(working, dtype=np.float32)
            for other_index, other_path in enumerate(paths):
                if other_index == index:
                    continue
                for x, y in enumerate(other_path.tolist()):
                    y0 = max(0, y - int(suppress_radius))
                    y1 = min(working.shape[0], y + int(suppress_radius) + 1)
                    occupancy[y0:y1, x] += 1.0
            penalty_map = np.full_like(
                working,
                float(overlap_penalty),
            )
            penalty_map[working >= float(sharing_threshold)] *= float(
                shared_penalty_ratio
            )
            emission = (
                1.0
                - working
                + penalty_map * np.clip(occupancy, 0.0, 2.0)
            )
            candidate = _dp_path(
                emission,
                max_step=max_step,
                jump_penalty=jump_penalty,
            )
            if candidate is None:
                continue
            candidate_score = float(np.mean(
                working[candidate, np.arange(working.shape[1])]
            ))
            current_score = float(np.mean(
                working[paths[index], np.arange(working.shape[1])]
            ))
            candidate_joint = float(np.mean(
                emission[candidate, np.arange(working.shape[1])]
            ))
            current_joint = float(np.mean(
                emission[paths[index], np.arange(working.shape[1])]
            ))
            if (
                candidate_score >= current_score - float(max_probability_loss)
                and candidate_joint + 1e-6 < current_joint
            ):
                if not np.array_equal(candidate, paths[index]):
                    changed = True
                paths[index] = candidate
        if not changed:
            break

    scale_x = width / working.shape[1]
    scale_y = height / working.shape[0]
    traces = []
    for path in paths:
        trace = [
            (float(x) * scale_x, float(y) * scale_y)
            for x, y in enumerate(path.tolist())
        ]
        traces.append(trace)
    return traces


def trace_curves(
    probability: np.ndarray,
    n_curves: int,
    method: str = "dp",
    threshold: float = 0.4,
    max_step: int = 4,
    jump_penalty: float = 0.12,
) -> list[dict[str, Any]]:
    """Return MatCurvs-like pixel polylines for independent evaluators."""

    if method == "components":
        traces = component_traces(probability, n_curves, threshold=threshold)
    elif method == "dp":
        traces = dp_traces(
            probability,
            n_curves,
            threshold=threshold,
            max_step=max_step,
            jump_penalty=jump_penalty,
        )
    elif method == "hybrid":
        traces = component_traces(probability, n_curves, threshold=threshold)
        if len(traces) < n_curves:
            traces.extend(
                dp_traces(
                    probability,
                    n_curves - len(traces),
                    threshold=threshold,
                    max_step=max_step,
                    jump_penalty=jump_penalty,
                )
            )
    elif method == "mutual":
        traces = mutual_dp_traces(
            probability,
            n_curves,
            threshold=threshold,
            max_step=max_step,
            jump_penalty=jump_penalty,
        )
    else:
        raise ValueError(f"unsupported trace method: {method}")
    return [
        {
            "curve_index": index,
            "pixel_points": [[float(x), float(y)] for x, y in trace],
            "real_points": [],
            "confidence": 0.0,
            "source": f"foreground_{method}",
        }
        for index, trace in enumerate(traces)
        if len(trace) >= 8
    ]
