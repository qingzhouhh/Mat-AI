#!/usr/bin/env python3
"""Evaluate the FTimg SegFormer curve parser on fixed L1 panels.

The external model is kept as a benchmark-only baseline. One forward pass is
used for two postprocess modes:

- ``natural``: use FTimg's curve-count head.
- ``forced_k``: inject the L1 annotation count to isolate extraction quality.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FTIMG = Path("/root/autodl-tmp/mat-ai/tools/FTimg")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _rasterize(
    points: list[list[float]],
    shape: tuple[int, ...],
    thickness: int = 5,
) -> np.ndarray:
    image = np.zeros(shape[:2], np.uint8)
    if len(points) >= 2:
        array = (
            np.rint(np.asarray(points, dtype=float))
            .astype(np.int32)
            .reshape((-1, 1, 2))
        )
        cv2.polylines(
            image,
            [array],
            False,
            1,
            thickness,
            cv2.LINE_AA,
        )
    return image.astype(bool)


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.logical_or(left, right).sum()
    return (
        float(np.logical_and(left, right).sum() / union)
        if union else 0.0
    )


def _lr(
    gt_masks: list[np.ndarray],
    predicted_points: list[list[list[float]]],
    shape: tuple[int, ...],
) -> dict[str, float | int]:
    predicted = [
        _rasterize(points, shape) for points in predicted_points
    ]
    if not gt_masks or not predicted:
        return {
            "lr05": 0.0,
            "lr06": 0.0,
            "lr07": 0.0,
            "mean_iou": 0.0,
            "predicted_curves": len(predicted),
        }
    matrix = np.asarray([
        [_iou(gt, prediction) for prediction in predicted]
        for gt in gt_masks
    ])
    gt_indices, pred_indices = linear_sum_assignment(-matrix)
    matched = [
        float(matrix[gt_index, pred_index])
        for gt_index, pred_index in zip(gt_indices, pred_indices)
    ]
    return {
        "lr05": sum(value >= 0.5 for value in matched) / len(gt_masks),
        "lr06": sum(value >= 0.6 for value in matched) / len(gt_masks),
        "lr07": sum(value >= 0.7 for value in matched) / len(gt_masks),
        "mean_iou": float(np.mean(matched)),
        "predicted_curves": len(predicted),
    }


def _adapt_ftimg_state_dict(state: dict) -> dict:
    """Map the checkpoint's newer SegFormer block names to this runtime."""

    def remap(key: str) -> str:
        patterns = (
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.attention\.q_proj\.",
                r"encoder.encoder.block.\1.\2.attention.self.query.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.attention\.k_proj\.",
                r"encoder.encoder.block.\1.\2.attention.self.key.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.attention\.v_proj\.",
                r"encoder.encoder.block.\1.\2.attention.self.value.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.attention\.o_proj\.",
                r"encoder.encoder.block.\1.\2.attention.output.dense.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\."
                r"attention\.sequence_reduction\.layer_norm\.",
                r"encoder.encoder.block.\1.\2.attention.self.layer_norm.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\."
                r"attention\.sequence_reduction\.sequence_reduction\.",
                r"encoder.encoder.block.\1.\2.attention.self.sr.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.layernorm_before\.",
                r"encoder.encoder.block.\1.\2.layer_norm_1.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.layernorm_after\.",
                r"encoder.encoder.block.\1.\2.layer_norm_2.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.mlp\.fc1\.",
                r"encoder.encoder.block.\1.\2.mlp.dense1.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.mlp\.fc2\.",
                r"encoder.encoder.block.\1.\2.mlp.dense2.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.blocks\.(\d+)\.mlp\.dwconv\.",
                r"encoder.encoder.block.\1.\2.mlp.dwconv.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.patch_embeddings\.",
                r"encoder.encoder.patch_embeddings.\1.",
            ),
            (
                r"^encoder\.stages\.(\d+)\.layer_norm\.",
                r"encoder.encoder.layer_norm.\1.",
            ),
        )
        for pattern, replacement in patterns:
            key = re.sub(pattern, replacement, key)
        return key

    return {remap(key): value for key, value in state.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ftimg-root", type=Path, default=DEFAULT_FTIMG)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/ftimg_best_full.pt"
        ),
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l1/images"
        ),
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l1/annotations"
        ),
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT
        / "training_runs/l1_foreground_20261210/split.json",
    )
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.ftimg_root))
    import torch
    from infer import load_raw_image_canvas, normalize_image
    from chart_parser.src.data.curve_cache import load_config
    from chart_parser.src.eval.eval_curve_points import strip_debug
    from chart_parser.src.models.segformer_curve import (
        build_model_from_config,
    )
    from chart_parser.src.postprocess.xgrid_extractor import (
        extract_curves_xgrid,
    )

    config_path = (
        args.ftimg_root
        / "configs/segformer_curve_1536_fast_d2.yaml"
    )
    postprocess_path = (
        args.ftimg_root
        / "outputs/best_postprocess_1536_fast_d2.json"
    )
    config = load_config(config_path)
    config["postprocess"].update(
        json.loads(postprocess_path.read_text(encoding="utf-8"))
    )
    device = torch.device(args.device)
    model = build_model_from_config(
        config,
        pretrained=False,
    ).to(device)
    payload = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )
    state = payload["model"] if isinstance(payload, dict) else payload
    state = _adapt_ftimg_state_dict(state)
    model.load_state_dict(state, strict=True)
    model.eval()

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    ids = [str(image_id) for image_id in split[args.split_key]]
    if args.limit:
        ids = ids[: args.limit]

    rows = []
    for image_id in ids:
        image_path = args.images / f"{image_id}.jpg"
        annotation = json.loads(
            (
                args.annotations / f"{image_id}.json"
            ).read_text(encoding="utf-8")
        )
        curves = [
            [
                [float(point["pixel"][0]), float(point["pixel"][1])]
                for point in line.get("points", [])
                if "pixel" in point
            ]
            for line in annotation.get("lines", {}).values()
        ]
        curves = [curve for curve in curves if len(curve) >= 2]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        gt_masks = [
            _rasterize(curve, image.shape) for curve in curves
        ]

        started = time.perf_counter()
        canvas, meta = load_raw_image_canvas(
            str(image_path),
            config,
        )
        tensor = normalize_image(canvas).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(tensor)
        foreground = (
            torch.sigmoid(outputs["foreground_logits"][0, 0])
            .float()
            .cpu()
            .numpy()
        )
        centerline = (
            torch.sigmoid(outputs["centerline_logits"][0, 0])
            .float()
            .cpu()
            .numpy()
        )
        point_heatmap = (
            torch.sigmoid(outputs["point_logits"][0, 0])
            .float()
            .cpu()
            .numpy()
        )
        embedding = (
            outputs["embedding"][0].float().cpu().numpy()
        )
        count_logits = (
            outputs["count_logits"][0].float().cpu().numpy()
        )

        variants = {}
        for name, use_count_head in (
            ("natural", True),
            ("forced_k", False),
        ):
            variant_config = copy.deepcopy(config)
            variant_config["postprocess"][
                "use_curve_count_head"
            ] = use_count_head
            variant_meta = dict(meta)
            variant_meta["num_curves"] = len(curves)
            series = strip_debug(extract_curves_xgrid(
                foreground,
                centerline,
                point_heatmap,
                embedding,
                count_logits,
                variant_meta,
                variant_config,
            ))
            predicted_points = [
                item["points_px"] for item in series
            ]
            variants[name] = _lr(
                gt_masks,
                predicted_points,
                image.shape,
            )
        row = {
            "image_id": image_id,
            "gt_curves": len(curves),
            "elapsed_seconds": round(
                time.perf_counter() - started,
                4,
            ),
            **variants,
        }
        rows.append(row)
        print(json.dumps({
            "image_id": image_id,
            "gt_curves": len(curves),
            "natural_lr05": row["natural"]["lr05"],
            "natural_k": row["natural"]["predicted_curves"],
            "forced_lr05": row["forced_k"]["lr05"],
            "forced_k": row["forced_k"]["predicted_curves"],
        }, ensure_ascii=False), flush=True)

    summary = {
        "model": "FTimg SegFormer-B2",
        "checkpoint": str(args.checkpoint),
        "checkpoint_note": (
            "External FTimg checkpoint; not an official MatCurvs weight"
        ),
        "panels": len(rows),
        "natural_lr05": float(np.mean([
            row["natural"]["lr05"] for row in rows
        ])),
        "forced_k_lr05": float(np.mean([
            row["forced_k"]["lr05"] for row in rows
        ])),
        "natural_mean_iou": float(np.mean([
            row["natural"]["mean_iou"] for row in rows
        ])),
        "forced_k_mean_iou": float(np.mean([
            row["forced_k"]["mean_iou"] for row in rows
        ])),
        "mean_elapsed_seconds": float(np.mean([
            row["elapsed_seconds"] for row in rows
        ])),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items()
        if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
