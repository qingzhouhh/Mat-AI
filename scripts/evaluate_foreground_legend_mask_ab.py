#!/usr/bin/env python3
"""Compare local foreground extraction with and without Legend YOLO masks."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.foreground_engine import extract as foreground_extract
from mcp_servers.matcurvs_tool import _load_cfg


def _rasterize(points, shape, thickness=5):
    image = np.zeros(shape[:2], np.uint8)
    if len(points) >= 2:
        array = (
            np.rint(np.asarray(points, dtype=float))
            .astype(np.int32)
            .reshape((-1, 1, 2))
        )
        cv2.polylines(
            image,
            [array],
            False,
            1,
            thickness,
            cv2.LINE_AA,
        )
    return image.astype(bool)


def _iou(left, right):
    union = np.logical_or(left, right).sum()
    return (
        float(np.logical_and(left, right).sum() / union)
        if union else 0.0
    )


def _lr(gt_masks, curves, shape):
    predicted = [
        _rasterize(curve.get("pixel_points", []), shape)
        for curve in curves
    ]
    if not gt_masks or not predicted:
        return {
            "lr05": 0.0,
            "mean_iou": 0.0,
        }
    matrix = np.asarray([
        [_iou(gt, prediction) for prediction in predicted]
        for gt in gt_masks
    ])
    gt_indices, pred_indices = linear_sum_assignment(-matrix)
    matched = [
        float(matrix[gt_index, pred_index])
        for gt_index, pred_index in zip(gt_indices, pred_indices)
    ]
    return {
        "lr05": sum(value >= 0.5 for value in matched) / len(gt_masks),
        "mean_iou": float(np.mean(matched)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l1"
        ),
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT
        / "training_runs/l1_foreground_20261210/split.json",
    )
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = _load_cfg()
    from matdeplot.detectors import detect_legends

    ids = [
        str(value)
        for value in json.loads(
            args.split_file.read_text(encoding="utf-8")
        )[args.split_key]
    ]
    if args.limit:
        ids = ids[: args.limit]

    rows = []
    for image_id in ids:
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        boxes = detect_legends(
            image_path,
            Path(str(cfg["legend_checkpoint"])),
            confidence=float(cfg.get("legend_mask_confidence", 0.3)),
        )
        if not boxes:
            continue
        mask_boxes = [
            [box.x1, box.y1, box.x2, box.y2]
            for box in boxes
        ]
        annotation = json.loads(
            (
                args.data_root / "annotations" / f"{image_id}.json"
            ).read_text(encoding="utf-8")
        )
        curves = [
            [
                [float(point["pixel"][0]), float(point["pixel"][1])]
                for point in line.get("points", [])
                if "pixel" in point
            ]
            for line in annotation.get("lines", {}).values()
        ]
        curves = [curve for curve in curves if len(curve) >= 2]
        image = cv2.imread(str(image_path))
        gt_masks = [
            _rasterize(curve, image.shape) for curve in curves
        ]

        variants = {}
        for name, exclude_boxes in (
            ("baseline", None),
            ("legend_mask", mask_boxes),
        ):
            started = time.perf_counter()
            try:
                extracted = foreground_extract(
                    str(image_path),
                    checkpoint=str(cfg["foreground_checkpoint"]),
                    n_curves=len(curves),
                    threshold=float(cfg.get("foreground_threshold", 0.25)),
                    spatial_weight=float(
                        cfg.get("foreground_spatial_weight", 0.5)
                    ),
                    separation_mode=str(
                        cfg.get("separation_mode", "adaptive")
                    ),
                    exclude_boxes=exclude_boxes,
                )
                variants[name] = {
                    "status": "ok",
                    **_lr(gt_masks, extracted["curves"], image.shape),
                    "route": extracted["metadata"]["separation_route"],
                    "elapsed_seconds": round(
                        time.perf_counter() - started,
                        4,
                    ),
                }
            except Exception as exc:
                variants[name] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "lr05": 0.0,
                    "mean_iou": 0.0,
                    "elapsed_seconds": round(
                        time.perf_counter() - started,
                        4,
                    ),
                }
        rows.append({
            "image_id": image_id,
            "n_gt": len(curves),
            "legend_boxes": mask_boxes,
            **variants,
        })
        print(json.dumps({
            "image_id": image_id,
            "baseline_lr05": rows[-1]["baseline"]["lr05"],
            "masked_lr05": rows[-1]["legend_mask"]["lr05"],
        }, ensure_ascii=False), flush=True)

    summary = {
        "panels": len(rows),
        "baseline_lr05": float(np.mean([
            row["baseline"]["lr05"] for row in rows
        ])),
        "legend_mask_lr05": float(np.mean([
            row["legend_mask"]["lr05"] for row in rows
        ])),
        "baseline_errors": sum(
            row["baseline"]["status"] != "ok" for row in rows
        ),
        "legend_mask_errors": sum(
            row["legend_mask"]["status"] != "ok" for row in rows
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
