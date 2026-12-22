#!/usr/bin/env python3
"""Evaluate high-precision seeded hysteresis plus embedding clustering."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.embedding_model import IndependentEmbeddingCenterlineModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.train_l1_embedding import MEAN, STD, _rasterize  # noqa: E402


def _iou(first, second):
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _target_fractions(manifest_path):
    rows = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["panels"]
    values = defaultdict(list)
    for panel in rows:
        image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = panel["crop_box"]
        crop = image[y0:y1, x0:x1]
        target = np.zeros(crop.shape[:2], dtype=bool)
        for instance in panel["instances"]:
            target |= _rasterize(
                [tuple(point) for point in instance["polyline"]],
                crop.shape,
                thickness=5,
            ) > 0
        values[panel["instance_count"]].append(float(target.mean()))
    return {
        count: float(np.median(samples))
        for count, samples in values.items()
    }


def _prepare(model, panel, image_size):
    image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = panel["crop_box"]
    crop = image[y0:y1, x0:x1]
    rgb = cv2.cvtColor(
        cv2.resize(crop, (image_size, image_size)),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model(tensor)
    query = F.interpolate(
        output["mask_logits"].sigmoid().amax(dim=1, keepdim=True),
        size=crop.shape[:2],
        mode="bilinear",
        align_corners=False,
    )[0, 0].float().cpu().numpy()
    embeddings = F.interpolate(
        output["embeddings"].float(),
        size=crop.shape[:2],
        mode="bilinear",
        align_corners=False,
    )[0].cpu().numpy()
    gt_masks = [
        _rasterize(
            [tuple(point) for point in instance["polyline"]],
            crop.shape,
            thickness=5,
        ) > 0
        for instance in panel["instances"]
    ]
    return crop, query, embeddings, gt_masks


def _hysteresis(query, seed_fraction, low_threshold):
    seed_threshold = float(np.quantile(query, 1.0 - seed_fraction))
    seeds = (query >= seed_threshold).astype(np.uint8)
    low = (query >= low_threshold).astype(np.uint8)
    count, labels = cv2.connectedComponents(low, connectivity=8)
    selected_seed_labels = np.unique(labels[seeds > 0])
    selected_seed_labels = selected_seed_labels[selected_seed_labels > 0]
    grown = np.isin(labels, selected_seed_labels)
    return grown, seed_threshold


def _evaluate(panel, prepared, target_fraction, seed_ratio, low_threshold):
    crop, query, embeddings, gt_masks = prepared
    foreground, seed_threshold = _hysteresis(
        query,
        target_fraction * seed_ratio,
        low_threshold,
    )
    ys, xs = np.where(foreground)
    k = len(gt_masks)
    if k == 0 or len(xs) < max(50, k * 10):
        return {
            "lr05": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "iou": 0.0,
            "seed_threshold": seed_threshold,
        }
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    height, width = crop.shape[:2]
    spatial = np.column_stack([xs / width, ys / height]).astype(np.float32)
    features = np.concatenate([
        embeddings[:, ys, xs].T.astype(np.float32),
        StandardScaler().fit_transform(
            lab[ys, xs].astype(np.float32)
        ),
        StandardScaler().fit_transform(spatial) * 0.5,
    ], axis=1)
    labels = KMeans(
        n_clusters=k,
        n_init=5,
        random_state=42,
    ).fit_predict(features)
    predictions = []
    for index in range(k):
        cluster = np.zeros(crop.shape[:2], dtype=np.uint8)
        cluster[ys[labels == index], xs[labels == index]] = 1
        predictions.append(
            _rasterize(mask_to_polyline(cluster), crop.shape, 5) > 0
        )
    matrix = np.asarray([
        [_iou(target, prediction) for prediction in predictions]
        for target in gt_masks
    ])
    rows, columns = linear_sum_assignment(-matrix)
    matched = [float(matrix[row, column]) for row, column in zip(rows, columns)]
    gt_union = np.logical_or.reduce(gt_masks)
    intersection = int((foreground & gt_union).sum())
    precision = intersection / max(1, int(foreground.sum()))
    recall = intersection / max(1, int(gt_union.sum()))
    return {
        "lr05": sum(value >= 0.5 for value in matched) / k,
        "precision": precision,
        "recall": recall,
        "iou": intersection / max(1, int((foreground | gt_union).sum())),
        "seed_threshold": seed_threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-ratios", default="0.5,0.75,1.0")
    parser.add_argument("--low-thresholds", default="0.2,0.3,0.4")
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = IndependentEmbeddingCenterlineModel(
        embedding_dim=int(payload.get("config", {}).get("embedding_dim", 16))
    ).cuda()
    model.load_state_dict(payload["model"])
    model.eval()
    fractions = _target_fractions(args.train_manifest)
    default_fraction = float(np.mean(list(fractions.values())))
    panels = json.loads(args.eval_manifest.read_text(encoding="utf-8"))["panels"]
    prepared = [(panel, _prepare(model, panel, args.image_size)) for panel in panels]
    rows = []
    for seed_ratio in [float(value) for value in args.seed_ratios.split(",")]:
        for low_threshold in [float(value) for value in args.low_thresholds.split(",")]:
            values = [
                _evaluate(
                    panel,
                    data,
                    fractions.get(panel["instance_count"], default_fraction),
                    seed_ratio,
                    low_threshold,
                )
                for panel, data in prepared
            ]
            rows.append({
                "seed_ratio": seed_ratio,
                "low_threshold": low_threshold,
                "panels": len(values),
                **{
                    key: float(np.mean([value[key] for value in values]))
                    for key in (
                        "lr05",
                        "precision",
                        "recall",
                        "iou",
                        "seed_threshold",
                    )
                },
            })
    output = {
        "checkpoint": str(args.checkpoint),
        "train_manifest": str(args.train_manifest),
        "eval_manifest": str(args.eval_manifest),
        "target_fractions": fractions,
        "results": rows,
        "best_lr": max(rows, key=lambda row: row["lr05"]),
        "best_precision_above_lr_030": (
            max(
                [row for row in rows if row["lr05"] >= 0.30],
                key=lambda row: row["precision"],
            )
            if any(row["lr05"] >= 0.30 for row in rows)
            else None
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
