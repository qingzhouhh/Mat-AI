"""Deterministic CV estimate of chart curve count."""
# ##20261211 qing.zhou [OFFICIAL-DIFF] [FALLBACK]
# 独立 legend/long-span/color 计数信号，只做仲裁和 fallback，不能覆盖可靠的
# VLM 计数。
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path

ensure_matcurvs_import_path()

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AXIS_CHECKPOINT = os.environ.get(
    "MATCURVS_AXIS_CHECKPOINT",
    str(ROOT / "models" / "axisLine.pt"),
)
DEFAULT_LEGEND_CHECKPOINT = os.environ.get(
    "MATCURVS_LEGEND_CHECKPOINT",
    str(ROOT / "models" / "legend.pt"),
)


def _axis_box(image, image_path: Path, axis_checkpoint: Path) -> tuple[int, int, int, int]:
    from matdeplot.detectors import axes_are_valid, detect_axes
    from matcurvs_patch.inference_runtime import MODEL_INFERENCE_LOCK

    try:
        # 与 foreground 推理共用进程级锁，避免同进程并发占用 CUDA context。
        with MODEL_INFERENCE_LOCK:
            # axisLine.pt 很小且只做确定性矩形检测；固定 CPU，避免其少量
            # CUDA 张量把大模型的显存段钉在驱动中无法完整回收。
            axes = detect_axes(
                image_path,
                axis_checkpoint,
                confidence=0.5,
                device="cpu",
            )
        if axes_are_valid(axes) and axes.plot_box is not None:
            box = axes.plot_box
            return (
                max(0, int(round(box.x1))),
                max(0, int(round(box.y1))),
                min(image.shape[1], int(round(box.x2))),
                min(image.shape[0], int(round(box.y2))),
            )
    except Exception:
        pass
    from matcurvs_patch.lite_engine import detect_plot_area

    return detect_plot_area(image)


def _groups(values: list[int], gap: int = 3) -> int:
    count = 0
    previous = None
    for value in sorted(values):
        if previous is None or value - previous > gap:
            count += 1
        previous = value
    return count


def legend_key_count(
    image_path: Path,
    legend_checkpoint: Path,
) -> dict:
    from matdeplot.detectors import detect_legends

    try:
        boxes = detect_legends(
            image_path,
            legend_checkpoint,
            confidence=0.25,
            device="cpu",
        )
    except Exception as exc:
        return {"count": None, "reason": f"{type(exc).__name__}: {exc}"}
    if not boxes:
        return {"count": 0, "boxes": 0}
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return {"count": None, "reason": "image_unreadable"}
    rows = []
    evidence = []
    for box in boxes:
        x0 = max(0, int(round(box.x1)))
        y0 = max(0, int(round(box.y1)))
        x1 = min(image.shape[1], int(round(box.x2)))
        y1 = min(image.shape[0], int(round(box.y2)))
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ink = ((hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 35)) | (gray < 105)
        key_width = max(40, int(crop.shape[1] * 0.28))
        key_ink = np.zeros_like(ink)
        key_ink[:, :key_width] = ink[:, :key_width]
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            key_ink.astype(np.uint8),
            connectivity=8,
        )
        local_rows = []
        for index in range(1, count):
            _, _, width, height, area = stats[index]
            if area < 6:
                continue
            aspect = width / max(1.0, float(height))
            line_key = width >= 7 and height <= 8 and aspect >= 1.2
            marker_key = (
                3 <= width <= 16
                and 3 <= height <= 16
                and area >= 8
                and centroids[index][0] < key_width * 0.82
            )
            if line_key or marker_key:
                local_rows.append(int(round(centroids[index][1])))
        evidence.append({
            "box": [x0, y0, x1, y1],
            "key_rows": len(set(local_rows)),
        })
        rows.extend(y0 + value for value in local_rows)
    return {
        "count": _groups(rows, gap=4) if rows else 0,
        "boxes": len(boxes),
        "rows": len(rows),
        "evidence": evidence,
    }


def trace_signals(
    image: np.ndarray,
    plot_box: tuple[int, int, int, int],
) -> dict:
    x0, y0, x1, y1 = plot_box
    inset_x = max(3, int((x1 - x0) * 0.035))
    inset_y = max(3, int((y1 - y0) * 0.035))
    x0 += inset_x
    x1 -= inset_x
    y0 += inset_y
    y1 -= inset_y
    crop = image[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if crop.size == 0:
        return {"long_span": 0, "color_clusters": 0}
    height, width = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    colored = (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 35)
    dark = gray < 175
    ink = (colored | dark).astype(np.uint8)
    close_width = max(3, int(width * 0.015) | 1)
    ink = cv2.morphologyEx(
        ink,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_width, 3)),
    )

    # Count long connected components after removing thin grid-like rules.
    vertical = cv2.morphologyEx(
        ink,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, max(5, int(height * 0.10))),
        ),
    )
    horizontal = cv2.morphologyEx(
        ink,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(7, int(width * 0.10)), 1),
        ),
    )
    cleaned = cv2.subtract(ink, cv2.bitwise_or(vertical, horizontal))
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        cleaned,
        connectivity=8,
    )
    long_components = []
    for index in range(1, count):
        _, _, component_width, component_height, area = stats[index]
        if (
            component_width >= width * 0.28
            and area >= max(18, int(width * height * 0.00015))
            and component_width >= component_height * 0.8
        ):
            long_components.append({
                "width": int(component_width),
                "height": int(component_height),
                "area": int(area),
            })

    # Estimate distinct chromatic clusters. Hue bins merged before counting.
    hsv_pixels = hsv[colored]
    color_clusters = 0
    hue_bins = []
    if len(hsv_pixels) >= 30:
        hue = hsv_pixels[:, 0]
        counts = np.bincount(hue, minlength=180)
        active = counts >= max(12, int(len(hue) * 0.015))
        hue_bins = np.flatnonzero(active).tolist()
        color_clusters = _groups(hue_bins, gap=3)
    return {
        "long_span": len(long_components),
        "color_clusters": int(color_clusters),
        "long_components": long_components[:12],
        "hue_bins": hue_bins[:30],
    }


def estimate_curve_count(
    image_path: str,
    axis_checkpoint: str = DEFAULT_AXIS_CHECKPOINT,
    legend_checkpoint: str = DEFAULT_LEGEND_CHECKPOINT,
) -> dict:
    path = Path(image_path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    plot_box = _axis_box(image, path, Path(axis_checkpoint))
    legend = legend_key_count(path, Path(legend_checkpoint))
    traces = trace_signals(image, plot_box)
    candidates = [
        value for value in (
            legend.get("count"),
            traces.get("long_span"),
            traces.get("color_clusters"),
        )
        if isinstance(value, int) and value >= 1
    ]
    if not candidates:
        estimate = 1
        confidence = 0.1
    elif isinstance(legend.get("count"), int) and legend["count"] >= 1:
        legend_count = int(legend["count"])
        trace_candidates = [
            value for value in (
                traces.get("long_span"),
                traces.get("color_clusters"),
            )
            if isinstance(value, int) and value >= 1
        ]
        support = sum(
            abs(value - legend_count) <= 1
            for value in trace_candidates
        )
        if support:
            estimate = legend_count
        elif trace_candidates:
            estimate = int(np.median(trace_candidates))
        else:
            estimate = legend_count
        agreement = support / max(1, len(trace_candidates))
        confidence = 0.42 + 0.45 * agreement
    elif traces["long_span"] >= 1:
        estimate = int(traces["long_span"])
        agreement = (
            1.0
            if traces["color_clusters"] == 0
            else 1.0 - min(
                1.0,
                abs(traces["color_clusters"] - estimate)
                / max(1, estimate, traces["color_clusters"]),
            )
        )
        confidence = 0.35 + 0.40 * agreement
    else:
        estimate = int(traces["color_clusters"])
        confidence = 0.30
    return {
        "curve_count": max(1, int(estimate)),
        "confidence": round(float(min(0.95, confidence)), 4),
        "plot_box": [int(value) for value in plot_box],
        "legend": legend,
        "trace": traces,
        "source": "cv_legend_long_span_hue",
    }
