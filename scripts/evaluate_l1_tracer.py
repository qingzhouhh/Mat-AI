#!/usr/bin/env python3
"""Compare foreground probability trajectory tracers on a fixed split."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from matcurvs_patch.curve_tracer import component_traces, trace_curves  # noqa: E402
from scripts.evaluate_l1_foreground import (  # noqa: E402
    _crop_box,
    _predict_union,
    _rasterize,
    _separate,
)


def _ids(path: Path, key: str) -> list[str]:
    if path.suffix.lower() == ".json":
        return [str(value) for value in json.loads(path.read_text())[key]]
    return path.read_text().split()


def _iou(first, second) -> float:
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _match(gt, pred):
    if not gt or not pred:
        return []
    matrix = np.asarray([[_iou(target, candidate) for candidate in pred] for target in gt])
    rows, columns = linear_sum_assignment(-matrix)
    return [float(matrix[row, column]) for row, column in zip(rows, columns)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-json-key", default="val")
    parser.add_argument("--methods", default="components,dp,hybrid")
    parser.add_argument("--thresholds", default="0.2,0.3,0.4")
    parser.add_argument("--max-steps", default="4")
    parser.add_argument("--jump-penalties", default="0.1")
    parser.add_argument("--kmeans-threshold", type=float, default=0.4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids = _ids(args.ids_file, args.ids_json_key)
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
    inference_head = str(config.get("inference_head", "query"))

    probabilities = []
    started = time.perf_counter()
    for image_id in ids:
        image = cv2.imread(str(args.data_root / "images" / f"{image_id}.jpg"))
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text()
        )
        x0, y0, x1, y1 = _crop_box(image, annotation)
        crop = image[y0:y1, x0:x1]
        probability, _ = _predict_union(
            model,
            crop,
            device,
            640,
            0.5,
            inference_head=inference_head,
        )
        probabilities.append((image_id, image, annotation, x0, y0, crop, probability))

    results = []
    for method in args.methods.split(","):
        max_steps = [4] if method == "components" else [
            int(value) for value in args.max_steps.split(",")
        ]
        jump_penalties = [0.1] if method == "components" else [
            float(value) for value in args.jump_penalties.split(",")
        ]
        for threshold in [float(value) for value in args.thresholds.split(",")]:
            for max_step in max_steps:
                for jump_penalty in jump_penalties:
                    rows = []
                    route_counts = {"components": 0, "kmeans": 0}
                    for image_id, image, annotation, x0, y0, crop, probability in probabilities:
                        gt_points = [
                            [
                                tuple(map(float, point["pixel"]))
                                for point in line.get("points", [])
                                if "pixel" in point
                            ]
                            for line in annotation.get("lines", {}).values()
                        ]
                        gt_masks = [_rasterize(points, image.shape) for points in gt_points]
                        if method == "adaptive":
                            component_candidates = component_traces(
                                probability,
                                len(gt_points),
                                threshold=threshold,
                            )
                            use_components = (
                                len(gt_points) >= 3
                                and len(component_candidates)
                                >= math.ceil(0.75 * len(gt_points))
                            )
                            if use_components:
                                route_counts["components"] += 1
                                traces = [
                                    {
                                        "pixel_points": [[x, y] for x, y in points],
                                        "source": "components",
                                    }
                                    for points in component_candidates
                                ]
                            else:
                                route_counts["kmeans"] += 1
                                clusters = _separate(
                                    crop,
                                    probability >= args.kmeans_threshold,
                                    max(1, len(gt_points)),
                                    spatial_weight=1.0,
                                )
                                traces = [
                                    {
                                        "pixel_points": [
                                            [x, y] for x, y in mask_to_polyline(cluster)
                                        ],
                                        "source": "kmeans",
                                    }
                                    for cluster in clusters
                                ]
                        else:
                            traces = trace_curves(
                                probability,
                                len(gt_points),
                                method=method,
                                threshold=threshold,
                                max_step=max_step,
                                jump_penalty=jump_penalty,
                            )
                        pred_masks = []
                        for trace in traces:
                            points = [
                                (x + x0, y + y0)
                                for x, y in trace.get("pixel_points", [])
                            ]
                            pred_masks.append(_rasterize(points, image.shape))
                        matched = _match(gt_masks, pred_masks)
                        rows.append(
                            {
                                "image_id": image_id,
                                "n_gt": len(gt_points),
                                "n_pred": len(pred_masks),
                                "lr05": (
                                    sum(value >= 0.5 for value in matched)
                                    / len(gt_points)
                                    if gt_points else 0.0
                                ),
                                "lr06": (
                                    sum(value >= 0.6 for value in matched)
                                    / len(gt_points)
                                    if gt_points else 0.0
                                ),
                                "lr07": (
                                    sum(value >= 0.7 for value in matched)
                                    / len(gt_points)
                                    if gt_points else 0.0
                                ),
                                "mean_matched_iou": (
                                    float(np.mean(matched)) if matched else 0.0
                                ),
                            }
                        )
                    result = {
                        "method": method,
                        "threshold": threshold,
                        "max_step": max_step,
                        "jump_penalty": jump_penalty,
                        "lr05": float(np.mean([row["lr05"] for row in rows])),
                        "lr06": float(np.mean([row["lr06"] for row in rows])),
                        "lr07": float(np.mean([row["lr07"] for row in rows])),
                        "mean_matched_iou": float(
                            np.mean([row["mean_matched_iou"] for row in rows])
                        ),
                        "route_counts": route_counts,
                        "results": rows,
                    }
                    results.append(result)
                    print(json.dumps({
                        key: result[key]
                        for key in (
                            "method", "threshold", "max_step",
                            "jump_penalty", "lr05", "lr06", "lr07",
                            "mean_matched_iou",
                            "route_counts",
                        )
                    }), flush=True)
    output = {
        "checkpoint": str(args.checkpoint),
        "ids_file": str(args.ids_file),
        "ids_json_key": args.ids_json_key,
        "panels": len(ids),
        "kmeans_threshold": args.kmeans_threshold,
        "latency_seconds": time.perf_counter() - started,
        "runs": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
