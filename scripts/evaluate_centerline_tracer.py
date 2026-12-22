#!/usr/bin/env python3
"""Evaluate centerline-first trajectory recovery on an instance manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment

try:
    from skimage.morphology import skeletonize
except ImportError:  # pragma: no cover
    skeletonize = None

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.centerline_tracer import (  # noqa: E402
    prepare_outputs,
    trace_from_outputs,
)
from scripts.train_l1_embedding import _rasterize  # noqa: E402
from scripts.train_l1_foreground import (  # noqa: E402
    _load_annotation,
    _plot_crop,
)


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    union = int((first | second).sum())
    return float((first & second).sum() / union) if union else 0.0


def _centerline_metrics(
    probability: np.ndarray,
    target: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predicted = probability >= threshold
    if skeletonize is not None and predicted.any():
        predicted = skeletonize(predicted)
    if predicted.any() and target.any():
        to_target = distance_transform_edt(~target)
        to_prediction = distance_transform_edt(~predicted)
        precision = float((to_target[predicted] <= 2.0).mean())
        recall = float((to_prediction[target] <= 2.0).mean())
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        chamfer = float(0.5 * (
            to_target[predicted].mean()
            + to_prediction[target].mean()
        ))
    else:
        precision = recall = f1 = 0.0
        chamfer = float("inf")
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "chamfer_px": chamfer,
    }


def _prepare_panel(
    panel: dict,
    centerline_checkpoint: str,
    embedding_checkpoint: str,
    crop_mode: str,
) -> dict:
    image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
    annotation = _load_annotation(Path(panel["source_annotation"]))
    crop_box = (
        tuple(panel["crop_box"])
        if crop_mode == "manifest"
        else _plot_crop(image, annotation)
    )
    prepared = prepare_outputs(
        panel["source_image"],
        centerline_checkpoint=centerline_checkpoint,
        embedding_checkpoint=embedding_checkpoint,
        crop_box=crop_box,
    )
    crop = prepared["crop"]
    gt_masks = []
    centerline = np.zeros(crop.shape[:2], bool)
    if crop_mode == "manifest":
        for instance in panel["instances"]:
            points = [
                tuple(point) for point in instance["polyline"]
            ]
            gt_masks.append(
                _rasterize(points, crop.shape, thickness=5) > 0
            )
            centerline |= _rasterize(
                points, crop.shape, thickness=1
            ) > 0
    else:
        x0, y0, _, _ = crop_box
        for line in annotation.get("lines", {}).values():
            points = [
                (
                    float(point["pixel"][0]) - x0,
                    float(point["pixel"][1]) - y0,
                )
                for point in line.get("points", [])
                if "pixel" in point
            ]
            if len(points) < 2:
                continue
            gt_masks.append(
                _rasterize(points, crop.shape, thickness=5) > 0
            )
            centerline |= _rasterize(
                points,
                crop.shape,
                thickness=1,
            ) > 0
    return {
        "prepared": prepared,
        "gt_masks": gt_masks,
        "centerline": centerline,
        "n_gt": len(gt_masks),
    }


def _evaluate_threshold(
    payload: dict,
    prepared: dict,
    threshold: float,
    feature_mode: str,
    seed_mode: str,
) -> dict:
    x0, y0, _, _ = prepared["prepared"]["plot_box"]
    try:
        trace = trace_from_outputs(
            prepared["prepared"],
            len(prepared["gt_masks"]),
            centerline_threshold=threshold,
            feature_mode=feature_mode,
            seed_mode=seed_mode,
        )
    except RuntimeError as exc:
        centerline = _centerline_metrics(
            prepared["prepared"]["centerline"],
            prepared["centerline"],
            threshold,
        )
        return {
            "lr05": 0.0,
            "lr06": 0.0,
            "lr07": 0.0,
            "matched_iou": 0.0,
            "curve_recall": 0.0,
            **{
                f"centerline_{key}": value
                for key, value in centerline.items()
            },
            "trace_error": str(exc),
        }
    predictions = []
    for curve in trace["curves"]:
        local = [
            (point[0] - x0, point[1] - y0)
            for point in curve["pixel_points"]
        ]
        predictions.append(
            _rasterize(
                local,
                prepared["prepared"]["crop"].shape,
                thickness=5,
            ) > 0
        )
    targets = prepared["gt_masks"]
    if predictions and targets:
        matrix = np.asarray([
            [_iou(target, prediction) for prediction in predictions]
            for target in targets
        ])
        rows, columns = linear_sum_assignment(-matrix)
        matched = [
            float(matrix[row, column])
            for row, column in zip(rows, columns)
        ]
    else:
        matched = []
    count = max(1, len(targets))
    centerline = _centerline_metrics(
        prepared["prepared"]["centerline"],
        prepared["centerline"],
        threshold,
    )
    return {
        "lr05": sum(value >= 0.5 for value in matched) / count,
        "lr06": sum(value >= 0.6 for value in matched) / count,
        "lr07": sum(value >= 0.7 for value in matched) / count,
        "matched_iou": float(np.mean(matched)) if matched else 0.0,
        "curve_recall": len(predictions) / count,
        **{f"centerline_{key}": value for key, value in centerline.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--centerline-checkpoint", type=Path, required=True)
    parser.add_argument("--embedding-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6")
    parser.add_argument(
        "--feature-modes",
        default="embedding+color+spatial",
    )
    parser.add_argument(
        "--seed-modes",
        default="centerline",
    )
    parser.add_argument(
        "--crop-mode",
        choices=["plot", "manifest"],
        default="plot",
    )
    args = parser.parse_args()
    panels = json.loads(args.manifest.read_text(encoding="utf-8"))["panels"]
    prepared = [
        _prepare_panel(
            panel,
            str(args.centerline_checkpoint),
            str(args.embedding_checkpoint),
            args.crop_mode,
        )
        for panel in panels
    ]
    rows = []
    for seed_mode in [
        value.strip() for value in args.seed_modes.split(",")
        if value.strip()
    ]:
        for feature_mode in [
            value.strip() for value in args.feature_modes.split(",")
            if value.strip()
        ]:
            for threshold in [
                float(value) for value in args.thresholds.split(",")
            ]:
                values = [
                    _evaluate_threshold(
                        panel,
                        panel_data,
                        threshold,
                        feature_mode,
                        seed_mode,
                    )
                    for panel, panel_data in zip(panels, prepared)
                ]
                numeric_keys = set(values[0])
                for value in values[1:]:
                    numeric_keys &= {
                        key for key, item in value.items()
                        if isinstance(item, (int, float))
                    }
                rows.append({
                    "seed_mode": seed_mode,
                    "feature_mode": feature_mode,
                    "centerline_threshold": threshold,
                    "panels": len(values),
                    "trace_errors": sum(
                        "trace_error" in value for value in values
                    ),
                    **{
                        key: float(np.mean([
                            value[key] for value in values
                        ]))
                        for key in sorted(numeric_keys)
                    },
                    "panel_scores": [
                        {
                            "image_id": panel["image_id"],
                            "n_gt": panel_data["n_gt"],
                            **value,
                        }
                        for panel, panel_data, value in zip(
                            panels, prepared, values
                        )
                    ],
                })
    result = {
        "manifest": str(args.manifest),
        "centerline_checkpoint": str(args.centerline_checkpoint),
        "embedding_checkpoint": str(args.embedding_checkpoint),
        "results": rows,
        "best_lr05": max(rows, key=lambda row: row["lr05"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
