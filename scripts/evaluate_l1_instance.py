#!/usr/bin/env python3
"""Evaluate query-instance masks produced by Hungarian fine-tuning."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.train_l1_foreground import (  # noqa: E402
    MEAN,
    STD,
    _load_annotation,
    _plot_crop,
    _rasterize,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-json-key", default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = (
        [str(value) for value in json.loads(args.ids_file.read_text())[args.ids_json_key]]
        if args.ids_file.suffix.lower() == ".json"
        else args.ids_file.read_text().split()
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Mask2FormerStyleModel().to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    rows = []
    for image_id in ids:
        image = cv2.imread(str(args.data_root / "images" / f"{image_id}.jpg"))
        annotation = _load_annotation(
            args.data_root / "annotations" / f"{image_id}.json"
        )
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = image[y0:y1, x0:x1]
        rgb = cv2.cvtColor(cv2.resize(crop, (640, 640)), cv2.COLOR_BGR2RGB)
        rgb = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output = model(tensor)
        probability = F.interpolate(
            output["mask_logits"].float().sigmoid(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0]
        objectness = output["objectness_logits"][0].float()
        gt_points = [
            [tuple(point["pixel"]) for point in line.get("points", []) if "pixel" in point]
            for line in annotation.get("lines", {}).values()
        ]
        selected = torch.topk(objectness, k=min(len(gt_points), 12)).indices
        predicted = []
        for index in selected.tolist():
            points = mask_to_polyline((probability[index] >= 0.5).cpu().numpy())
            predicted.append(_rasterize(
                [(x + x0, y + y0) for x, y in points], image.shape, thickness=5
            ))
        gt_masks = [_rasterize(points, image.shape, thickness=5) for points in gt_points]
        if gt_masks and predicted:
            matrix = np.asarray([
                [
                    float(np.logical_and(g, p).sum() / max(1, np.logical_or(g, p).sum()))
                    for p in predicted
                ]
                for g in gt_masks
            ])
            rr, cc = linear_sum_assignment(-matrix)
            matched = [float(matrix[r, c]) for r, c in zip(rr, cc)]
        else:
            matched = []
        rows.append({
            "image_id": image_id,
            "n_gt": len(gt_points),
            "n_pred": len(predicted),
            "lr05": sum(x >= 0.5 for x in matched) / len(gt_points) if gt_points else 0.0,
            "lr06": sum(x >= 0.6 for x in matched) / len(gt_points) if gt_points else 0.0,
            "lr07": sum(x >= 0.7 for x in matched) / len(gt_points) if gt_points else 0.0,
            "mean_matched_iou": float(np.mean(matched)) if matched else 0.0,
        })
    result = {
        "checkpoint": str(args.checkpoint),
        "panels": len(rows),
        "lr05": float(np.mean([row["lr05"] for row in rows])),
        "lr06": float(np.mean([row["lr06"] for row in rows])),
        "lr07": float(np.mean([row["lr07"] for row in rows])),
        "mean_matched_iou": float(np.mean([row["mean_matched_iou"] for row in rows])),
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
