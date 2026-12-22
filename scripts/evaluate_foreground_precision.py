#!/usr/bin/env python3
"""Evaluate foreground query/aux/fused outputs for precision and recall."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.embedding_model import IndependentEmbeddingCenterlineModel  # noqa: E402
from scripts.train_l1_embedding import MEAN, STD, _rasterize  # noqa: E402


def _metrics(prediction, target):
    intersection = int((prediction & target).sum())
    precision = intersection / max(1, int(prediction.sum()))
    recall = intersection / max(1, int(target.sum()))
    union = int((prediction | target).sum())
    return {
        "precision": precision,
        "recall": recall,
        "iou": intersection / max(1, union),
        "pred_fraction": float(prediction.mean()),
        "gt_fraction": float(target.mean()),
    }


def _panel_output(model, panel, image_size):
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
    target = np.zeros(crop.shape[:2], dtype=bool)
    for instance in panel["instances"]:
        target |= _rasterize(
            [tuple(point) for point in instance.get("polyline", [])],
            crop.shape,
            thickness=5,
        ) > 0
    return {
        "query": F.interpolate(
            output["mask_logits"].sigmoid(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0].cpu().numpy(),
        "objectness": output["objectness_logits"][0].float().cpu().numpy(),
        "aux": F.interpolate(
            output["aux_logits"].sigmoid(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy(),
        "target": target,
        "count": len(panel["instances"]),
    }


def _foreground(panel, mode, threshold):
    query = panel["query"]
    if mode == "query_all":
        probability = query.max(axis=0)
    elif mode == "query_topk":
        count = min(max(1, panel["count"]), query.shape[0])
        selected = np.argsort(panel["objectness"])[-count:]
        probability = query[selected].max(axis=0)
    elif mode == "aux":
        probability = panel["aux"]
    elif mode == "fused_all":
        probability = 0.5 * query.max(axis=0) + 0.5 * panel["aux"]
    elif mode == "fused_topk":
        count = min(max(1, panel["count"]), query.shape[0])
        selected = np.argsort(panel["objectness"])[-count:]
        probability = 0.5 * query[selected].max(axis=0) + 0.5 * panel["aux"]
    else:
        raise ValueError(mode)
    return probability >= threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7,0.8")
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
    panels = [
        _panel_output(model, panel, args.image_size)
        for panel in manifest["panels"]
    ]
    modes = ["query_all", "query_topk", "aux", "fused_all", "fused_topk"]
    rows = []
    for mode in modes:
        for threshold in [float(value) for value in args.thresholds.split(",")]:
            values = [
                _metrics(_foreground(panel, mode, threshold), panel["target"])
                for panel in panels
            ]
            rows.append({
                "mode": mode,
                "threshold": threshold,
                **{
                    key: float(np.mean([value[key] for value in values]))
                    for key in (
                        "precision",
                        "recall",
                        "iou",
                        "pred_fraction",
                        "gt_fraction",
                    )
                },
            })
    output = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "panels": len(panels),
        "results": rows,
        "best_iou": max(rows, key=lambda row: row["iou"]),
        "best_precision_above_recall_040": max(
            [
                row for row in rows
                if row["recall"] >= 0.40
            ],
            key=lambda row: row["precision"],
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
