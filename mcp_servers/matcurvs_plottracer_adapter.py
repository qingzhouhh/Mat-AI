"""Plottracer input adapter helpers extracted from ``matcurvs_tool``.

The helpers detect optional legend exclusion boxes and marker-key hints.  They
read local images only and return bounded adapter metadata for the main
MatCurvs extraction pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def plottracer_legend_masks(
    image_path: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Detect legend boxes for Plottracer's native exclusion mask."""
    if not cfg.get("use_legend_mask", True):
        return {
            "enabled": False,
            "boxes": [],
            "status": "disabled",
        }
    source = Path(image_path)
    if source.suffix.lower() not in {
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
    }:
        return {
            "enabled": True,
            "boxes": [],
            "status": "not_applicable_vector",
        }
    checkpoint = Path(str(cfg.get("legend_checkpoint", "")))
    if not checkpoint.is_file():
        return {
            "enabled": True,
            "boxes": [],
            "status": "checkpoint_missing",
            "checkpoint": str(checkpoint),
        }
    try:
        from matdeplot.detectors import detect_legends

        # legend.pt only excludes an optional legend region; keep it on CPU
        # so it cannot contend with the main VLM for CUDA memory.
        boxes = detect_legends(
            source,
            checkpoint,
            confidence=float(cfg.get("legend_mask_confidence", 0.3)),
            device="cpu",
        )
        return {
            "enabled": True,
            "boxes": [
                [float(box.x1), float(box.y1), float(box.x2), float(box.y2)]
                for box in boxes
            ],
            "status": "ok",
            "checkpoint": str(checkpoint),
            "confidence": float(cfg.get("legend_mask_confidence", 0.3)),
        }
    except Exception as exc:
        return {
            "enabled": True,
            "boxes": [],
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "checkpoint": str(checkpoint),
        }


def plottracer_marker_hints(
    image_path: str,
    legend_boxes: list[list[float]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Find colored marker-key centres inside detected legend boxes."""
    if not cfg.get("use_marker_hints", False):
        return {
            "enabled": False,
            "hints": [],
            "status": "disabled",
        }
    if not legend_boxes:
        return {
            "enabled": True,
            "hints": [],
            "status": "no_legend_boxes",
        }
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return {
            "enabled": True,
            "hints": [],
            "status": "image_unreadable",
        }
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    candidates = []
    for box_index, box in enumerate(legend_boxes):
        x0, y0, x1, y1 = [
            int(round(float(value))) for value in box
        ]
        x0 = max(0, min(width - 1, x0))
        y0 = max(0, min(height - 1, y0))
        x1 = max(x0 + 1, min(width, x1))
        y1 = max(y0 + 1, min(height, y1))
        saturation = hsv[y0:y1, x0:x1, 1]
        value = hsv[y0:y1, x0:x1, 2]
        mask = (
            (saturation >= 55) & (value >= 35)
        ).astype(np.uint8)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
        for component in range(1, count):
            local_x, local_y, box_width, box_height, area = [
                int(item) for item in stats[component]
            ]
            if area < 5 or box_width < 2 or box_height < 2:
                continue
            if box_width > 0.8 * (x1 - x0):
                continue
            coordinates = np.argwhere(labels == component)
            if not len(coordinates):
                continue
            yy = coordinates[:, 0]
            xx = coordinates[:, 1]
            hint_x = float(centroids[component][0])
            hint_y = float(centroids[component][1])
            confidence = 0.45
            if box_width > max(5, 2.2 * box_height):
                thickness = np.bincount(xx, minlength=box_width)
                peak = int(np.argmax(thickness))
                baseline = float(np.median(thickness))
                if thickness[peak] < max(2.0, baseline + 1.0):
                    continue
                selected_y = yy[np.abs(xx - peak) <= 1]
                if len(selected_y):
                    hint_y = float(np.median(selected_y))
                hint_x = float(peak)
                confidence = min(
                    0.95,
                    0.55 + 0.08 * float(thickness[peak] - baseline),
                )
            elif area <= 500:
                confidence = min(0.9, 0.5 + area / 1000.0)
            else:
                continue
            candidates.append({
                "x": x0 + hint_x,
                "y": y0 + hint_y,
                "confidence": round(confidence, 4),
                "area": area,
                "legend_box_index": box_index,
            })

    row_gap = max(4.0, (width + height) * 0.004)
    grouped = []
    for candidate in sorted(candidates, key=lambda item: item["y"]):
        target = next(
            (
                group for group in grouped
                if abs(group["y"] - candidate["y"]) <= row_gap
            ),
            None,
        )
        if target is None:
            grouped.append(candidate)
        elif candidate["confidence"] > target["confidence"]:
            grouped[grouped.index(target)] = candidate
    grouped.sort(key=lambda item: item["y"])
    max_hints = max(1, min(20, int(cfg.get("marker_hint_max", 20))))
    hints = grouped[:max_hints]
    return {
        "enabled": True,
        "hints": [
            [round(item["x"], 4), round(item["y"], 4)]
            for item in hints
        ],
        "candidates": hints,
        "status": "ok" if hints else "no_colored_markers",
    }


__all__ = ["plottracer_legend_masks", "plottracer_marker_hints"]
