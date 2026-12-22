#!/usr/bin/env python3
"""Evaluate the external LineFormer checkpoint on fixed L1 validation panels."""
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
DEFAULT_LINEFORMER = Path("/root/autodl-tmp/mat-ai/tools/LineFormer")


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


def _lr(gt_masks, predicted_points, shape):
    predicted = [
        _rasterize(points, shape) for points in predicted_points
    ]
    if not gt_masks or not predicted:
        return {
            "lr05": 0.0,
            "mean_iou": 0.0,
            "predicted_curves": len(predicted),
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
        "predicted_curves": len(predicted),
    }


def _mask_points(mask, line_utils, infer):
    binary = np.asarray(mask, dtype=np.uint8) * 255
    x_range = line_utils.get_xrange(binary)
    if x_range is None:
        return []
    points = line_utils.get_kp(
        binary,
        interval=10,
        x_range=x_range,
        get_num_lines=False,
        get_center=True,
    )
    points = infer.interpolate(points, inter_type="linear")
    return [[float(point["x"]), float(point["y"])] for point in points]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineformer-root", type=Path, default=DEFAULT_LINEFORMER)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/"
            "lineformer_battery_hf/lineformer_battery_iter_5000.pth"
        ),
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l1/images"
        ),
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l1/annotations"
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.lineformer_root))
    import infer
    import line_utils
    from mmcv import Config
    from mmdet.apis import inference_detector, init_detector

    config = Config.fromfile(
        str(args.lineformer_root / "lineformer_swin_t_config.py")
    )
    config.model.backbone.init_cfg = None
    config.model.pop("pretrained", None)
    model = init_detector(
        config,
        str(args.checkpoint),
        device=args.device,
    )

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    ids = [str(image_id) for image_id in split[args.split_key]]
    if args.limit:
        ids = ids[: args.limit]

    rows = []
    for image_id in ids:
        image_path = args.images / f"{image_id}.jpg"
        annotation = json.loads(
            (
                args.annotations / f"{image_id}.json"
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
        gt_masks = [
            _rasterize(curve, image.shape) for curve in curves
        ]

        started = time.perf_counter()
        result = inference_detector(model, image)
        boxes = np.asarray(result[0][0])
        masks = list(result[1][0])
        ranked = sorted(
            zip(masks, boxes[:, 4].tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        ranked = [
            (mask, score)
            for mask, score in ranked
            if score >= args.score_threshold
        ]
        variants = {}
        for name, selected in (
            ("natural", ranked),
            ("forced_k", ranked[: len(curves)]),
        ):
            predicted = [
                points
                for points in (
                    _mask_points(mask, line_utils, infer)
                    for mask, _ in selected
                )
                if len(points) >= 2
            ]
            variants[name] = _lr(
                gt_masks,
                predicted,
                image.shape,
            )
            variants[name]["scores"] = [
                round(float(score), 4) for _, score in selected
            ]
        row = {
            "image_id": image_id,
            "gt_curves": len(curves),
            "elapsed_seconds": round(
                time.perf_counter() - started,
                4,
            ),
            **variants,
        }
        rows.append(row)
        print(json.dumps({
            "image_id": image_id,
            "gt_curves": len(curves),
            "natural_lr05": row["natural"]["lr05"],
            "natural_k": row["natural"]["predicted_curves"],
            "forced_lr05": row["forced_k"]["lr05"],
            "forced_k": row["forced_k"]["predicted_curves"],
        }, ensure_ascii=False), flush=True)

    summary = {
        "model": "LineFormer Mask2Former/Swin-T",
        "checkpoint": str(args.checkpoint),
        "checkpoint_note": (
            "Battery-finetuned external line checkpoint; "
            "not the original iter_3000 checkpoint"
        ),
        "panels": len(rows),
        "natural_lr05": float(np.mean([
            row["natural"]["lr05"] for row in rows
        ])),
        "forced_k_lr05": float(np.mean([
            row["forced_k"]["lr05"] for row in rows
        ])),
        "natural_mean_iou": float(np.mean([
            row["natural"]["mean_iou"] for row in rows
        ])),
        "forced_k_mean_iou": float(np.mean([
            row["forced_k"]["mean_iou"] for row in rows
        ])),
        "mean_elapsed_seconds": float(np.mean([
            row["elapsed_seconds"] for row in rows
        ])),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items()
        if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
