#!/usr/bin/env python3
"""Evaluate a trained L1 foreground checkpoint on the leakage-clean hold."""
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
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from matcurvs_patch.lite_engine import detect_plot_area  # noqa: E402

MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _crop_box(image, annotation):
    axes = annotation.get("axis_detection") or {}
    xline = axes.get("x_axis_line")
    yline = axes.get("y_axis_line")
    if not xline or not yline:
        return detect_plot_area(image)
    x1, _, x2, y2 = [float(v) for v in xline]
    _, y1, _, _ = [float(v) for v in yline]
    h, w = image.shape[:2]
    return (
        max(0, min(w - 2, int(math.floor(min(x1, x2))))),
        max(0, min(h - 2, int(math.floor(min(y1, y2))))),
        max(2, min(w, int(math.ceil(max(x1, x2))))),
        max(2, min(h, int(math.ceil(max(y1, y2))))),
    )


def _predict_union(model, crop, device, size, threshold, inference_head="query"):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = (rgb - MEAN) / STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        output = model(tensor)
        query_probability = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
        if inference_head == "aux":
            probability = output["aux_logits"].sigmoid()
        elif inference_head == "fused":
            probability = 0.5 * query_probability + 0.5 * output["aux_logits"].sigmoid()
        else:
            probability = query_probability
    probability = F.interpolate(
        probability,
        size=crop.shape[:2],
        mode="bilinear",
        align_corners=False,
    )
    probability = probability[0, 0].float().cpu().numpy()
    return probability, probability >= threshold


def _separate(crop, foreground, k, spatial_weight=0.5, seed=42):
    ys, xs = np.where(foreground)
    if len(xs) < max(50, k * 10):
        return []
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    colors = lab[ys, xs].astype(np.float32)
    h, w = crop.shape[:2]
    coords = np.column_stack([xs / w, ys / h]).astype(np.float32)
    features = np.concatenate(
        [
            StandardScaler().fit_transform(colors),
            StandardScaler().fit_transform(coords) * spatial_weight,
        ],
        axis=1,
    )
    if np.unique(features, axis=0).shape[0] < k:
        return []
    labels = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(features)
    masks = []
    for index in range(k):
        mask = np.zeros((h, w), dtype=bool)
        selected = labels == index
        mask[ys[selected], xs[selected]] = True
        masks.append(mask)
    return masks


def _rasterize(points, shape, thickness=5):
    mask = np.zeros(shape[:2], np.uint8)
    if len(points) >= 2:
        array = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [array], False, 1, thickness, cv2.LINE_AA)
    return mask.astype(bool)


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _match(gts, preds):
    if not gts or not preds:
        return []
    matrix = np.asarray([[_iou(g, p) for p in preds] for g in gts])
    rows, cols = linear_sum_assignment(-matrix)
    return [float(matrix[r, c]) for r, c in zip(rows, cols)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--spatial-weight", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument(
        "--inference-head",
        choices=["query", "aux", "fused"],
        help="override the head stored in checkpoint metadata",
    )
    parser.add_argument("--preview-dir", type=Path)
    parser.add_argument(
        "--ids-file", type=Path,
        help="text list or split.json; defaults to leakage-clean hold",
    )
    parser.add_argument(
        "--ids-json-key", default="val",
        help="key used when --ids-file is JSON (default: val)",
    )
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
    inference_head = str(
        args.inference_head or config.get("inference_head", "query")
    )
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    ids_file = args.ids_file or (args.data_root / "leakage_clean_hold.txt")
    if ids_file.suffix.lower() == ".json":
        payload = json.loads(ids_file.read_text())
        hold = [str(value) for value in payload[args.ids_json_key]]
    else:
        hold = ids_file.read_text().split()
    rows = []
    started = time.perf_counter()
    for index, image_id in enumerate(hold, 1):
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        annotation_path = args.data_root / "annotations" / f"{image_id}.json"
        image = cv2.imread(str(image_path))
        annotation = json.loads(annotation_path.read_text())
        x0, y0, x1, y1 = _crop_box(image, annotation)
        crop = image[y0:y1, x0:x1]
        probability, foreground = _predict_union(
            model, crop, device, args.image_size, args.threshold,
            inference_head=inference_head,
        )
        gt_points = [
            [tuple(map(float, point["pixel"])) for point in line.get("points", [])]
            for line in annotation.get("lines", {}).values()
        ]
        gt_masks = [_rasterize(points, image.shape) for points in gt_points]
        n_gt = len(gt_points)
        clusters = _separate(
            crop, foreground, max(1, n_gt), spatial_weight=args.spatial_weight
        )
        pred_masks = []
        for cluster in clusters:
            local_points = mask_to_polyline(cluster)
            points = [(x + x0, y + y0) for x, y in local_points]
            pred_masks.append(_rasterize(points, image.shape))
        matched = _match(gt_masks, pred_masks)
        row = {
            "image_id": image_id,
            "n_gt": n_gt,
            "n_pred": len(pred_masks),
            "exact_count": len(pred_masks) == n_gt,
            "lr05": sum(value >= 0.5 for value in matched) / n_gt if n_gt else 0.0,
            "lr06": sum(value >= 0.6 for value in matched) / n_gt if n_gt else 0.0,
            "lr07": sum(value >= 0.7 for value in matched) / n_gt if n_gt else 0.0,
            "mean_matched_iou": float(np.mean(matched)) if matched else 0.0,
        }
        rows.append(row)
        if args.preview_dir:
            preview = image.copy()
            preview[y0:y1, x0:x1][foreground] = (0, 0, 255)
            cv2.imwrite(str(args.preview_dir / f"{image_id}.png"), preview)
        if index % 10 == 0:
            print(f"evaluated {index}/{len(hold)}", flush=True)

    summary = {
        "checkpoint": str(args.checkpoint),
        "inference_head": inference_head,
        "panels": len(rows),
        "ids_file": str(ids_file),
        "threshold": args.threshold,
        "spatial_weight": args.spatial_weight,
        "count_mode": "oracle",
        "exact_count_accuracy": float(np.mean([r["exact_count"] for r in rows])),
        "lr05": float(np.mean([r["lr05"] for r in rows])),
        "lr06": float(np.mean([r["lr06"] for r in rows])),
        "lr07": float(np.mean([r["lr07"] for r in rows])),
        "mean_matched_iou": float(np.mean([r["mean_matched_iou"] for r in rows])),
        "latency_seconds": time.perf_counter() - started,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
