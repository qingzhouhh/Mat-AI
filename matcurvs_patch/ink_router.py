"""Inference-time routing between baseline and instance curve candidates."""
# ##20261213 qing.zhou [OFFICIAL-DIFF] [PROMOTION-GATED]
# 只在验证集阈值和独立 hold gate 通过后才允许切换 instance candidate；
# fallback 仍必须记录实际 source。
from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def _rasterize(
    curves: Sequence[Sequence[Sequence[float]]],
    shape: tuple[int, int],
    origin: tuple[int, int],
) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    x0, y0 = origin
    for curve in curves:
        points = np.asarray([
            [float(point[0]) - x0, float(point[1]) - y0]
            for point in curve
            if len(point) >= 2
        ], dtype=float)
        if len(points) < 2:
            continue
        cv2.polylines(
            mask,
            [np.rint(points).astype(np.int32).reshape((-1, 1, 2))],
            False,
            1,
            5,
            cv2.LINE_AA,
        )
    return mask.astype(bool)


def candidate_ink_score(
    image: np.ndarray,
    curves: Sequence[Sequence[Sequence[float]]],
    plot_box: Sequence[int],
) -> dict[str, float]:
    x0, y0, x1, y1 = [int(value) for value in plot_box]
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1]
    ink = (gray < 150) | (saturation > 80)
    ink[:3] = False
    ink[-3:] = False
    ink[:, :3] = False
    ink[:, -3:] = False
    prediction = _rasterize(curves, crop.shape[:2], (x0, y0))
    if not ink.any() or not prediction.any():
        return {
            "precision": 0.0,
            "recall": 0.0,
            "score": 0.0,
        }
    distance_to_ink = distance_transform_edt(~ink)
    distance_to_prediction = distance_transform_edt(~prediction)
    precision = float((distance_to_ink[prediction] <= 2.0).mean())
    recall = float((distance_to_prediction[ink] <= 2.0).mean())
    return {
        "precision": precision,
        "recall": recall,
        "score": precision * precision * recall,
    }


def _curve_points(curves: Iterable[dict]) -> list[list[list[float]]]:
    return [
        curve.get("pixel_points") or curve.get("points") or []
        for curve in curves
    ]


def route_instance_candidate(
    image: np.ndarray,
    plot_box: Sequence[int],
    baseline_curves: Sequence[dict],
    instance_curves: Sequence[dict],
    score_margin: float = 0.27,
    min_instance_precision: float = 0.45,
) -> dict:
    baseline = candidate_ink_score(
        image,
        _curve_points(baseline_curves),
        plot_box,
    )
    instance = candidate_ink_score(
        image,
        _curve_points(instance_curves),
        plot_box,
    )
    delta = instance["score"] - baseline["score"]
    use_instance = (
        delta >= float(score_margin)
        and instance["precision"] >= float(min_instance_precision)
    )
    return {
        "selected": "instance" if use_instance else "baseline",
        "score_margin": float(score_margin),
        "min_instance_precision": float(min_instance_precision),
        "baseline": baseline,
        "instance": instance,
        "score_delta": delta,
        "plot_box": [int(value) for value in plot_box],
    }
