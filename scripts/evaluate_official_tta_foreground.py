#!/usr/bin/env python3
"""Evaluate official TTA foreground + v4 separation as a fixed candidate."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_ROOT = Path("/root/for_SICCAS/Mat-AI/matcurvs")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_ROOT / "src"))

from matdeplot.config import load_paper_config  # noqa: E402
from matdeplot.detectors import (  # noqa: E402
    build_valid_region,
    detect_axes_with_fallback,
    detect_legends,
)
from matdeplot.foreground import get_line_prob_multiscale  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from matdeplot.separation import prepare_pixel_mask, separate_curves  # noqa: E402
from matcurvs_patch.official_pipeline import _local_axis_fallback  # noqa: E402
from scripts.evaluate_l1_foreground import _match, _rasterize  # noqa: E402


def _ids(path: Path, key: str) -> list[str]:
    if path.suffix.lower() == ".json":
        return [str(value) for value in json.loads(path.read_text())[key]]
    return [
        line.strip() for line in path.read_text().splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-key", default="hold")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--axis-checkpoint",
        type=Path,
        default=Path("/root/autodl-tmp/local-llama/models/axisLine.pt"),
    )
    parser.add_argument(
        "--legend-checkpoint",
        type=Path,
        default=Path("/root/autodl-tmp/local-llama/models/legend.pt"),
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--scales",
        default="",
        help="comma-separated override; default uses paper config",
    )
    parser.add_argument("--no-flip-tta", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = _ids(args.ids_file, args.ids_key)
    if args.limit > 0:
        ids = ids[:args.limit]
    config = load_paper_config()
    threshold = float(
        config.foreground.threshold
        if args.threshold is None else args.threshold
    )
    scales = (
        tuple(int(value) for value in args.scales.split(","))
        if args.scales else tuple(config.foreground.tta_scales)
    )
    flip_tta = bool(config.foreground.flip_tta and not args.no_flip_tta)
    separation = dataclasses.replace(
        config.separation,
        spatial_weight=0.5,
        min_cluster_area=200,
        dilation_kernel=3,
    )
    rows = []
    started = time.perf_counter()
    for index, image_id in enumerate(ids, 1):
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text()
        )
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        axes, diagnostics = detect_axes_with_fallback(
            image_path,
            args.axis_checkpoint,
            fallback=_local_axis_fallback,
        )
        legends = detect_legends(
            image_path,
            args.legend_checkpoint,
            confidence=0.3,
        )
        valid_region = build_valid_region(image.shape, axes, legends)
        probability = get_line_prob_multiscale(
            image_path,
            ckpt_path=args.checkpoint,
            scales=scales,
            obj_threshold=float(config.foreground.objectness_threshold),
            flip_tta=flip_tta,
        )
        foreground = (probability >= threshold) & valid_region
        foreground_fraction = (
            float(foreground.sum()) / max(1, int(valid_region.sum()))
        )
        used_fallback = (
            foreground_fraction < config.foreground.fallback_fraction
        )
        pixel_mask = prepare_pixel_mask(
            image,
            foreground,
            valid_region,
            used_fallback,
            separation,
        )
        gt_points = [
            [
                tuple(point["pixel"])
                for point in line.get("points", [])
                if "pixel" in point
            ]
            for line in annotation.get("lines", {}).values()
        ]
        gt_masks = [
            _rasterize(points, image.shape[:2]) for points in gt_points
        ]
        masks = separate_curves(
            image,
            pixel_mask,
            max(1, len(gt_points)),
            valid_region,
            separation,
        )
        pred_masks = [
            _rasterize(mask_to_polyline(mask), image.shape[:2])
            for mask in masks
        ]
        matched = _match(gt_masks, pred_masks)
        rows.append({
            "image_id": image_id,
            "n_gt": len(gt_points),
            "n_pred": len(pred_masks),
            "lr05": (
                sum(value >= 0.5 for value in matched) / len(gt_points)
                if gt_points else 0.0
            ),
            "lr06": (
                sum(value >= 0.6 for value in matched) / len(gt_points)
                if gt_points else 0.0
            ),
            "lr07": (
                sum(value >= 0.7 for value in matched) / len(gt_points)
                if gt_points else 0.0
            ),
            "mean_matched_iou": (
                float(np.mean(matched)) if matched else 0.0
            ),
            "foreground_fraction": foreground_fraction,
            "used_fallback": used_fallback,
            "axis_method": diagnostics.get("selected_method"),
            "axis_source": "official_axis",
            "tta_scales": list(scales),
            "flip_tta": flip_tta,
        })
        print(f"evaluated {index}/{len(ids)}", flush=True)
    output = {
        "checkpoint": str(args.checkpoint),
        "ids_file": str(args.ids_file),
        "panels": len(rows),
        "threshold": threshold,
        "scales": list(scales),
        "flip_tta": flip_tta,
        "lr05": float(np.mean([row["lr05"] for row in rows])),
        "lr06": float(np.mean([row["lr06"] for row in rows])),
        "lr07": float(np.mean([row["lr07"] for row in rows])),
        "mean_matched_iou": float(np.mean([
            row["mean_matched_iou"] for row in rows
        ])),
        "exact_count_accuracy": float(np.mean([
            row["n_pred"] == row["n_gt"] for row in rows
        ])),
        "latency_seconds": time.perf_counter() - started,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps({
        key: value for key, value in output.items() if key != "results"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
