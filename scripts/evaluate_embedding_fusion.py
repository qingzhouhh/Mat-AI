#!/usr/bin/env python3
"""Evaluate embedding, color and spatial feature fusion without retraining."""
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
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.embedding_model import IndependentEmbeddingCenterlineModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.train_l1_embedding import MEAN, STD, _rasterize  # noqa: E402


def _iou(first, second) -> float:
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _features(
    image,
    xs,
    ys,
    embeddings,
    mode,
    color_weight,
    spatial_weight,
):
    parts = []
    if "embedding" in mode:
        parts.append(embeddings[:, ys, xs].T.astype(np.float32))
    if "color" in mode:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        color = lab[ys, xs].astype(np.float32)
        parts.append(StandardScaler().fit_transform(color) * color_weight)
    if "spatial" in mode:
        height, width = image.shape[:2]
        spatial = np.column_stack([xs / width, ys / height]).astype(np.float32)
        parts.append(StandardScaler().fit_transform(spatial) * spatial_weight)
    return np.concatenate(parts, axis=1)


def _evaluate_panel(
    model,
    panel,
    image_size,
    threshold,
    mode,
    foreground_mode,
    color_weight,
    spatial_weight,
    cache,
):
    key = panel["source_image"] + str(panel["crop_box"])
    if key not in cache:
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
        query = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
        query_probability = F.interpolate(
            query,
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].float().cpu().numpy()
        aux_probability = F.interpolate(
            output["aux_logits"].sigmoid(),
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
                [tuple(point) for point in instance.get("polyline", [])],
                crop.shape,
                thickness=5,
            ) > 0
            for instance in panel["instances"]
        ]
        cache[key] = {
            "crop": crop,
            "query_probability": query_probability,
            "aux_probability": aux_probability,
            "embeddings": embeddings,
            "gt_masks": gt_masks,
        }
    data = cache[key]
    crop = data["crop"]
    if foreground_mode == "aux":
        probability = data["aux_probability"]
    elif foreground_mode == "fused":
        probability = 0.5 * data["query_probability"] + 0.5 * data["aux_probability"]
    else:
        probability = data["query_probability"]
    foreground = probability >= threshold
    embeddings = data["embeddings"]
    ys, xs = np.where(foreground)
    gt_masks = data["gt_masks"]
    k = len(gt_masks)
    if k == 0 or len(xs) < max(50, k * 10):
        return 0.0
    features = _features(
        crop,
        xs,
        ys,
        embeddings,
        mode,
        color_weight,
        spatial_weight,
    )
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
            _rasterize(
                mask_to_polyline(cluster),
                crop.shape,
                thickness=5,
            ) > 0
        )
    matrix = np.asarray([
        [_iou(target, predicted) for predicted in predictions]
        for target in gt_masks
    ])
    rows, columns = linear_sum_assignment(-matrix)
    matched = [
        float(matrix[row, column]) for row, column in zip(rows, columns)
    ]
    return sum(value >= 0.5 for value in matched) / max(1, k)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.5,0.6,0.7")
    parser.add_argument("--foreground-modes", default="query,fused")
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = payload.get("config", {})
    model = IndependentEmbeddingCenterlineModel(
        embedding_dim=int(config.get("embedding_dim", 16))
    ).cuda()
    model.load_state_dict(payload["model"])
    model.eval()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cache = {}
    variants = [
        ("embedding", 0.0, 0.0),
        ("color", 1.0, 0.0),
        ("embedding+color", 1.0, 0.0),
        ("embedding+spatial", 0.0, 0.5),
        ("embedding+color+spatial", 1.0, 0.5),
        ("color+spatial", 1.0, 0.5),
    ]
    rows = []
    for foreground_mode in args.foreground_modes.split(","):
        for threshold in [float(value) for value in args.thresholds.split(",")]:
            for mode, color_weight, spatial_weight in variants:
                scores = [
                    _evaluate_panel(
                        model,
                        panel,
                        args.image_size,
                        threshold,
                        mode,
                        foreground_mode,
                        color_weight,
                        spatial_weight,
                        cache,
                    )
                    for panel in manifest["panels"]
                ]
                rows.append({
                    "foreground_mode": foreground_mode,
                    "threshold": threshold,
                    "mode": mode,
                    "color_weight": color_weight,
                    "spatial_weight": spatial_weight,
                    "lr05": float(np.mean(scores)) if scores else 0.0,
                    "panels": len(scores),
                })
    payload = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "results": rows,
        "best": max(rows, key=lambda row: row["lr05"]) if rows else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload["best"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
