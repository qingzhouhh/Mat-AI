#!/usr/bin/env python3
"""Compare Plottracer with and without Legend-YOLO exclusion masks."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.plottracer_adapter import (
    axis_yolo_reference,
    extract_with_plottracer,
    plot_area_reference,
    should_remove_grid,
)
from mcp_servers.matcurvs_tool import _load_cfg, _plottracer_quality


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
            "lr06": 0.0,
            "lr07": 0.0,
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
        "lr06": sum(value >= 0.6 for value in matched) / len(gt_masks),
        "lr07": sum(value >= 0.7 for value in matched) / len(gt_masks),
        "mean_iou": float(np.mean(matched)),
    }


def _run(
    image_path: Path,
    curves: list[list[list[float]]],
    n_curves: int,
    mask_boxes: list[list[float]],
    binary: str,
    timeout: int,
):
    started = time.perf_counter()
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    gt_masks = [
        _rasterize(curve, image.shape) for curve in curves
    ]

    def run_variant(boxes):
        mode = "automatic_axis"
        try:
            extracted = extract_with_plottracer(
                str(image_path),
                n_curves=n_curves,
                binary=binary,
                timeout=timeout,
                mask_boxes=boxes,
            )
            quality = _plottracer_quality(
                str(image_path),
                extracted,
                n_curves,
            )
            if not quality["passed"]:
                raise RuntimeError(
                    "quality: " + ", ".join(quality["reasons"])
                )
        except Exception:
            try:
                reference = axis_yolo_reference(str(image_path))
                mode = "axis_yolo_normalized"
                extracted = extract_with_plottracer(
                    str(image_path),
                    n_curves=n_curves,
                    binary=binary,
                    timeout=timeout,
                    reference_points=reference["reference_points"],
                    locations=reference["locations"],
                    mask_boxes=boxes,
                )
            except Exception:
                reference = plot_area_reference(str(image_path))
                mode = "plot_area_normalized"
                grid = should_remove_grid(
                    str(image_path),
                    reference["plot_area"],
                )
                extracted = extract_with_plottracer(
                    str(image_path),
                    n_curves=n_curves,
                    binary=binary,
                    timeout=timeout,
                    reference_points=reference["reference_points"],
                    locations=reference["locations"],
                    mask_boxes=boxes,
                    extra_args=(
                        ["--remove-grid"] if grid["remove_grid"] else None
                    ),
                )
        return {
            "status": "ok",
            "mode": mode,
            **_lr(
                gt_masks,
                extracted["curves"],
                image.shape,
            ),
            "n_curves": len(extracted["curves"]),
            "point_counts": [
                len(curve.get("pixel_points", []))
                for curve in extracted["curves"]
            ],
        }

    output = {}
    for name, boxes in (
        ("baseline", None),
        ("legend_mask", mask_boxes),
    ):
        try:
            output[name] = run_variant(boxes)
        except Exception as exc:
            output[name] = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "lr05": 0.0,
                "lr06": 0.0,
                "lr07": 0.0,
                "mean_iou": 0.0,
                "n_curves": 0,
            }
    return {
        "image_id": image_path.stem,
        "n_gt": n_curves,
        "legend_boxes": mask_boxes,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        **{
            key: value
            for name, metrics in output.items()
            for key, value in (
                (f"{name}", metrics),
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument(
        "--only-with-legend",
        action="store_true",
        help="Evaluate only panels where Legend YOLO found a box",
    )
    parser.add_argument("--confidence", type=float, default=0.3)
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
    legend_by_id = {}
    legend_checkpoint = Path(str(cfg["legend_checkpoint"]))
    for image_id in ids:
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        boxes = detect_legends(
            image_path,
            legend_checkpoint,
            confidence=args.confidence,
        )
        legend_by_id[image_id] = [
            [box.x1, box.y1, box.x2, box.y2]
            for box in boxes
        ]
    if args.only_with_legend:
        ids = [
            image_id for image_id in ids
            if legend_by_id[image_id]
        ]
    jobs = []
    for image_id in ids:
        annotation = json.loads(
            (
                args.data_root
                / "annotations"
                / f"{image_id}.json"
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
        jobs.append((
            args.data_root / "images" / f"{image_id}.jpg",
            curves,
            len(curves),
            legend_by_id[image_id],
        ))
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(
                _run,
                image_path,
                curves,
                n_curves,
                boxes,
                str(cfg["plottracer_bin"]),
                args.timeout,
            )
            for image_path, curves, n_curves, boxes in jobs
        ]
        for future in as_completed(futures):
            rows.append(future.result())
            print(json.dumps({
                "image_id": rows[-1]["image_id"],
                "legend_boxes": len(rows[-1]["legend_boxes"]),
                "base_lr05": rows[-1]["baseline"]["lr05"],
                "masked_lr05": rows[-1]["legend_mask"]["lr05"],
            }, ensure_ascii=False), flush=True)
    rows.sort(key=lambda row: row["image_id"])
    summary = {
        "panels": len(rows),
        "panels_with_legend": sum(bool(row["legend_boxes"]) for row in rows),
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
