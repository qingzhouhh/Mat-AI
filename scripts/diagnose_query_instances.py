#!/usr/bin/env python3
"""Export and score individual Mask2Former query masks for curve instances."""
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
from scripts.evaluate_l1_foreground import (  # noqa: E402
    _crop_box,
    _rasterize,
)
from scripts.train_l1_foreground import MEAN, STD  # noqa: E402


def _ids(path: Path, key: str) -> list[str]:
    if path.suffix.lower() == ".json":
        return [str(value) for value in json.loads(path.read_text())[key]]
    return [value for value in path.read_text().split() if value]


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _hungarian_iou(targets: list[np.ndarray], predictions: list[np.ndarray]) -> list[float]:
    if not targets or not predictions:
        return []
    matrix = np.asarray(
        [[_iou(target, prediction) for prediction in predictions] for target in targets]
    )
    rows, columns = linear_sum_assignment(-matrix)
    return [float(matrix[row, column]) for row, column in zip(rows, columns)]


def _load_model(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload.get("config", {})
    model = Mask2FormerStyleModel(
        encoder_name=config.get("encoder", "mit_b3"),
        hidden_dim=int(config.get("hidden_dim", 256)),
        n_queries=int(config.get("n_queries", 12)),
        dec_layers=int(config.get("dec_layers", 3)),
    )
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def _predict(model, crop: np.ndarray, image_size: int, device: torch.device):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = (rgb - MEAN) / STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        output = model(tensor)
    probability = F.interpolate(
        output["mask_logits"].sigmoid().float(),
        size=crop.shape[:2],
        mode="bilinear",
        align_corners=False,
    )[0].cpu().numpy()
    objectness = output["objectness_logits"][0].float().sigmoid().cpu().numpy()
    return probability, objectness


def _contact_sheet(
    crop: np.ndarray,
    probability: np.ndarray,
    objectness: np.ndarray,
    best_iou: np.ndarray,
    threshold: float,
    output: Path,
) -> None:
    thumb_width = 320
    scale = thumb_width / max(1, crop.shape[1])
    thumb_height = max(1, int(round(crop.shape[0] * scale)))
    base = cv2.resize(crop, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
    cells = []
    for index in range(probability.shape[0]):
        overlay = base.copy()
        mask = cv2.resize(
            (probability[index] >= threshold).astype(np.uint8),
            (thumb_width, thumb_height),
            interpolation=cv2.INTER_NEAREST,
        )
        overlay[mask > 0] = (0, 0, 255)
        image = cv2.addWeighted(base, 0.45, overlay, 0.55, 0)
        cv2.rectangle(image, (0, 0), (thumb_width - 1, 26), (255, 255, 255), -1)
        cv2.putText(
            image,
            f"q{index} obj={objectness[index]:.2f} bestGT={best_iou[index]:.2f}",
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        cells.append(image)
    columns = 4
    blank = np.full_like(base, 255)
    while len(cells) % columns:
        cells.append(blank.copy())
    rows = [
        cv2.hconcat(cells[start:start + columns])
        for start in range(0, len(cells), columns)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), cv2.vconcat(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-json-key", default="val")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()

    ids = _ids(args.ids_file, args.ids_json_key)
    if args.limit > 0:
        ids = ids[: args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(args.checkpoint, device)
    panels = []
    for index, image_id in enumerate(ids, 1):
        image = cv2.imread(str(args.data_root / "images" / f"{image_id}.jpg"))
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text()
        )
        x0, y0, x1, y1 = _crop_box(image, annotation)
        crop = image[y0:y1, x0:x1]
        targets = []
        for line in annotation.get("lines", {}).values():
            points = [
                (point["pixel"][0] - x0, point["pixel"][1] - y0)
                for point in line.get("points", [])
                if "pixel" in point
            ]
            targets.append(_rasterize(points, crop.shape, thickness=5))
        probability, objectness = _predict(
            model, crop, args.image_size, device
        )
        predictions = [probability[query] >= args.threshold for query in range(probability.shape[0])]
        best_iou = np.asarray([
            max((_iou(target, prediction) for target in targets), default=0.0)
            for prediction in predictions
        ])
        best_queries = [
            int(np.argmax([_iou(target, prediction) for prediction in predictions]))
            for target in targets
        ]
        best_per_gt = [
            float(max(_iou(target, prediction) for prediction in predictions))
            for target in targets
        ]
        top_indices = list(np.argsort(-objectness)[: min(len(targets), len(predictions))])
        top_iou = _hungarian_iou(targets, [predictions[item] for item in top_indices])
        all_iou = _hungarian_iou(targets, predictions)
        union_probability = probability.max(axis=0)
        union_prediction = union_probability >= args.threshold
        gt_union = (
            np.logical_or.reduce(targets)
            if targets
            else np.zeros(crop.shape[:2], dtype=bool)
        )
        record = {
            "image_id": image_id,
            "gt_count": len(targets),
            "objectness": [round(float(value), 6) for value in objectness],
            "query_area_fraction": [
                round(float(prediction.mean()), 6) for prediction in predictions
            ],
            "best_query_per_gt": best_queries,
            "best_iou_per_gt": [round(value, 6) for value in best_per_gt],
            "query_oracle_lr05": (
                sum(value >= 0.5 for value in best_per_gt) / len(targets)
                if targets
                else 0.0
            ),
            "topk_objectness_lr05": (
                sum(value >= 0.5 for value in top_iou) / len(targets)
                if targets
                else 0.0
            ),
            "all_queries_hungarian_lr05": (
                sum(value >= 0.5 for value in all_iou) / len(targets)
                if targets
                else 0.0
            ),
            "query_union_iou": _iou(gt_union, union_prediction),
            "topk_indices": [int(value) for value in top_indices],
        }
        panels.append(record)
        if args.preview_dir:
            _contact_sheet(
                crop,
                probability,
                objectness,
                best_iou,
                args.threshold,
                args.preview_dir / f"{image_id}.jpg",
            )
        if index % 5 == 0 or index == len(ids):
            print(f"diagnosed {index}/{len(ids)}", flush=True)

    summary = {
        "checkpoint": str(args.checkpoint),
        "ids_file": str(args.ids_file),
        "ids_json_key": args.ids_json_key,
        "panels": len(panels),
        "threshold": args.threshold,
        "query_count": int(probability.shape[0]),
        "mean_query_oracle_lr05": float(np.mean([
            panel["query_oracle_lr05"] for panel in panels
        ])) if panels else 0.0,
        "mean_topk_objectness_lr05": float(np.mean([
            panel["topk_objectness_lr05"] for panel in panels
        ])) if panels else 0.0,
        "mean_all_queries_hungarian_lr05": float(np.mean([
            panel["all_queries_hungarian_lr05"] for panel in panels
        ])) if panels else 0.0,
        "mean_query_union_iou": float(np.mean([
            panel["query_union_iou"] for panel in panels
        ])) if panels else 0.0,
        "per_panel": panels,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if key != "per_panel"}, indent=2))


if __name__ == "__main__":
    main()
