#!/usr/bin/env python3
"""Tune foreground threshold and KMeans spatial weight on validation only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.evaluate_l1_foreground import (  # noqa: E402
    _crop_box,
    _match,
    _predict_union,
    _rasterize,
    _separate,
)


def _ids(path: Path, key: str) -> list[str]:
    if path.suffix.lower() == ".json":
        return [str(value) for value in json.loads(path.read_text())[key]]
    return path.read_text().split()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"),
    )
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--thresholds", default="0.15,0.20,0.25,0.30,0.40")
    parser.add_argument("--spatial-weights", default="0.0,0.25,0.5,1.0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = payload.get("config", {})
    model = Mask2FormerStyleModel(
        encoder_name=config.get("encoder", "mit_b3"),
        hidden_dim=int(config.get("hidden_dim", 256)),
        n_queries=int(config.get("n_queries", 12)),
        dec_layers=int(config.get("dec_layers", 3)),
    )
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    head = str(config.get("inference_head", "query"))

    ids = _ids(args.split_json, args.split_key)
    rows = []
    for threshold in [float(value) for value in args.thresholds.split(",")]:
        for spatial_weight in [float(value) for value in args.spatial_weights.split(",")]:
            scores = []
            for image_id in ids:
                image_path = args.data_root / "images" / f"{image_id}.jpg"
                annotation_path = args.data_root / "annotations" / f"{image_id}.json"
                image = cv2.imread(str(image_path))
                annotation = json.loads(annotation_path.read_text())
                x0, y0, x1, y1 = _crop_box(image, annotation)
                crop = image[y0:y1, x0:x1]
                _, foreground = _predict_union(
                    model, crop, device, 640, threshold, inference_head=head
                )
                gt_points = [
                    [tuple(map(float, point["pixel"])) for point in line.get("points", [])]
                    for line in annotation.get("lines", {}).values()
                ]
                clusters = _separate(
                    crop,
                    foreground,
                    max(1, len(gt_points)),
                    spatial_weight=spatial_weight,
                )
                pred_masks = [
                    _rasterize(
                        [(x + x0, y + y0) for x, y in mask_to_polyline(cluster)],
                        image.shape,
                    )
                    for cluster in clusters
                ]
                gt_masks = [_rasterize(points, image.shape) for points in gt_points]
                matched = _match(gt_masks, pred_masks)
                scores.append(
                    sum(value >= 0.5 for value in matched) / len(gt_points)
                    if gt_points else 0.0
                )
            row = {
                "threshold": threshold,
                "spatial_weight": spatial_weight,
                "val_lr05": float(np.mean(scores)) if scores else 0.0,
                "panels": len(scores),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    best = max(rows, key=lambda row: (row["val_lr05"], -row["spatial_weight"]))
    result = {
        "checkpoint": str(args.checkpoint),
        "split_file": str(args.split_json),
        "split_key": args.split_key,
        "inference_head": head,
        "best": best,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("BEST", json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()
