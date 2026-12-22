#!/usr/bin/env python3
"""Tune official v4 separation against a fixed foreground checkpoint."""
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


def _load_panels(data_root: Path, split_file: Path, key: str):
    ids = json.loads(split_file.read_text())[key]
    panels = []
    for image_id in ids:
        path = data_root / "images" / f"{image_id}.jpg"
        annotation = json.loads(
            (data_root / "annotations" / f"{image_id}.json").read_text()
        )
        panels.append((image_id, path, cv2.imread(str(path)), annotation))
    return panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT / "training_runs/l1_foreground_synth_v2/split.json",
    )
    parser.add_argument("--split-key", default="val")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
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
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panels = _load_panels(args.data_root, args.split_file, args.split_key)
    if args.limit > 0:
        panels = panels[:args.limit]
    config = load_paper_config()
    cached = []
    started = time.perf_counter()
    for index, (image_id, path, image, annotation) in enumerate(panels, 1):
        axes, _ = detect_axes_with_fallback(
            path,
            args.axis_checkpoint,
            fallback=_local_axis_fallback,
        )
        legends = detect_legends(
            path,
            args.legend_checkpoint,
            confidence=0.3,
        )
        valid_region = build_valid_region(image.shape, axes, legends)
        probability = get_line_prob_multiscale(
            path,
            ckpt_path=args.checkpoint,
            scales=tuple(config.foreground.tta_scales),
            obj_threshold=float(config.foreground.objectness_threshold),
            flip_tta=bool(config.foreground.flip_tta),
        )
        cached.append((
            image_id, image, annotation, probability, valid_region
        ))
        print(f"cached foreground {index}/{len(panels)}", flush=True)

    def evaluate(threshold: float, spatial: float, min_area: int, dilation: int):
        separation = dataclasses.replace(
            config.separation,
            spatial_weight=float(spatial),
            min_cluster_area=int(min_area),
            dilation_kernel=int(dilation),
        )
        scores = []
        exact = 0
        for image_id, image, annotation, probability, valid_region in cached:
            gt_points = [
                [tuple(point["pixel"]) for point in line.get("points", [])]
                for line in annotation.get("lines", {}).values()
            ]
            gt_masks = [_rasterize(points, image.shape[:2]) for points in gt_points]
            foreground = (probability >= float(threshold)) & valid_region
            used_fallback = (
                foreground.sum() / max(1, valid_region.sum())
                < config.foreground.fallback_fraction
            )
            pixel_mask = prepare_pixel_mask(
                image,
                foreground,
                valid_region,
                used_fallback,
                separation,
            )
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
            scores.append(
                sum(value >= 0.5 for value in matched) / len(gt_masks)
                if gt_masks else 0.0
            )
            exact += int(len(pred_masks) == len(gt_masks))
        return {
            "threshold": threshold,
            "spatial_weight": spatial,
            "min_cluster_area": min_area,
            "dilation_kernel": dilation,
            "lr05": float(np.mean(scores)),
            "exact_count": exact / len(scores),
        }

    results = []
    for threshold in (0.20, 0.25, 0.30, 0.35, 0.40):
        for spatial in (0.25, 0.5, 0.75, 1.0):
            result = evaluate(
                threshold,
                spatial,
                config.separation.min_cluster_area,
                config.separation.dilation_kernel,
            )
            results.append(result)
            print(json.dumps(result), flush=True)
    best = max(results, key=lambda item: (item["lr05"], item["exact_count"]))
    stage_two = []
    for min_area in (100, 200, 350):
        for dilation in (1, 3, 5):
            result = evaluate(
                best["threshold"],
                best["spatial_weight"],
                min_area,
                dilation,
            )
            stage_two.append(result)
            print(json.dumps(result), flush=True)
    best = max(stage_two + [best], key=lambda item: (
        item["lr05"], item["exact_count"]
    ))
    payload = {
        "checkpoint": str(args.checkpoint),
        "panels": len(cached),
        "best": best,
        "stage_one": results,
        "stage_two": stage_two,
        "latency_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print("BEST", json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()
