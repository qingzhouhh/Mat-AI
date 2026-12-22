#!/usr/bin/env python3
"""Compare sequential and mutual-exclusion trajectory recovery on L1 val20."""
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
sys.path.insert(0, str(ROOT))

from matcurvs_patch.curve_tracer import trace_curves
from matcurvs_patch.foreground_engine import (
    _load_model,
    _predict,
)
from matcurvs_patch.lite_engine import detect_plot_area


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
    predictions = [
        _rasterize(curve.get("pixel_points", []), shape)
        for curve in curves
    ]
    thin = [
        _rasterize(curve.get("pixel_points", []), shape, thickness=1)
        for curve in curves
    ]
    overlap_pixels = 0
    total_pixels = 0
    for index, first in enumerate(thin):
        total_pixels += int(first.sum())
        for second in thin[index + 1:]:
            overlap_pixels += int(np.logical_and(first, second).sum())
    if not gt_masks or not predictions:
        return {
            "lr05": 0.0,
            "mean_iou": 0.0,
            "predicted_curves": len(predictions),
            "path_overlap_ratio": 0.0,
        }
    matrix = np.asarray([
        [_iou(target, prediction) for prediction in predictions]
        for target in gt_masks
    ])
    rows, columns = linear_sum_assignment(-matrix)
    matched = [
        float(matrix[row, column])
        for row, column in zip(rows, columns)
    ]
    return {
        "lr05": sum(value >= 0.5 for value in matched) / len(gt_masks),
        "mean_iou": float(np.mean(matched)),
        "predicted_curves": len(predictions),
        "path_overlap_ratio": (
            overlap_pixels / total_pixels if total_pixels else 0.0
        ),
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
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT
        / "training_runs/l1_foreground_20261210/"
        "mask2foremer_l1_q12_d3_h256_best.pt",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--thresholds", default="0.25,0.35,0.45")
    parser.add_argument(
        "--methods",
        default="components,dp,hybrid,mutual",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    ids = [str(value) for value in split[args.split_key]]
    if args.limit:
        ids = ids[: args.limit]
    methods = [value.strip() for value in args.methods.split(",") if value.strip()]
    thresholds = [float(value) for value in args.thresholds.split(",")]
    model, config = _load_model(args.checkpoint)

    rows = []
    summaries = {}
    for image_id in ids:
        image_path = args.data_root / "images" / f"{image_id}.jpg"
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
        if image is None:
            raise FileNotFoundError(image_path)
        x0, y0, x1, y1 = detect_plot_area(image)
        crop = image[y0:y1, x0:x1]
        probability, _ = _predict(
            model,
            crop,
            image_size=640,
            threshold=0.25,
            inference_head=str(config.get("inference_head", "query")),
        )
        gt_masks = [_rasterize(curve, image.shape) for curve in curves]
        row = {"image_id": image_id, "n_gt": len(curves)}
        for threshold in thresholds:
            for method in methods:
                started = time.perf_counter()
                traced = trace_curves(
                    probability,
                    len(curves),
                    method=method,
                    threshold=threshold,
                )
                global_curves = []
                for curve in traced:
                    global_curves.append({
                        **curve,
                        "pixel_points": [
                            [point[0] + x0, point[1] + y0]
                            for point in curve["pixel_points"]
                        ],
                    })
                key = f"{method}@{threshold:.2f}"
                row[key] = {
                    **_lr(gt_masks, global_curves, image.shape),
                    "elapsed_seconds": round(
                        time.perf_counter() - started,
                        4,
                    ),
                }
        rows.append(row)
        print(json.dumps({
            "image_id": image_id,
            "n_gt": len(curves),
            **{
                key: value["lr05"]
                for key, value in row.items()
                if "@" in key
            },
        }, ensure_ascii=False), flush=True)

    for threshold in thresholds:
        for method in methods:
            key = f"{method}@{threshold:.2f}"
            summaries[key] = {
                "method": method,
                "threshold": threshold,
                "lr05": float(np.mean([
                    row[key]["lr05"] for row in rows
                ])),
                "mean_iou": float(np.mean([
                    row[key]["mean_iou"] for row in rows
                ])),
                "mean_elapsed_seconds": float(np.mean([
                    row[key]["elapsed_seconds"] for row in rows
                ])),
                "mean_path_overlap_ratio": float(np.mean([
                    row[key]["path_overlap_ratio"] for row in rows
                ])),
            }
    payload = {
        "panels": len(rows),
        "summaries": summaries,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
