#!/usr/bin/env python3
"""Audit Plottracer automatic-axis real coordinates against L1 annotations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from matcurvs_patch.plottracer_adapter import extract_with_plottracer


def _rasterize(points, shape) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    if len(points) >= 2:
        array = np.rint(np.asarray(points, dtype=float)).astype(np.int32)
        cv2.polylines(mask, [array.reshape(-1, 1, 2)], False, 1, 5)
    return mask.astype(bool)


def _iou(first, second) -> float:
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _match_count(gt_masks, pred_masks):
    if not gt_masks or not pred_masks:
        return []
    matrix = np.asarray([
        [_iou(gt, pred) for pred in pred_masks]
        for gt in gt_masks
    ])
    rows, columns = linear_sum_assignment(-matrix)
    return list(zip(rows.tolist(), columns.tolist()))


def _y_error(predicted, expected):
    predicted = np.asarray(predicted, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if len(predicted) < 2 or len(expected) < 2:
        return None
    predicted = predicted[np.argsort(predicted[:, 0])]
    expected = expected[np.argsort(expected[:, 0])]
    left = max(float(predicted[:, 0].min()), float(expected[:, 0].min()))
    right = min(float(predicted[:, 0].max()), float(expected[:, 0].max()))
    if right <= left:
        return None
    sample = np.linspace(left, right, min(512, max(16, len(expected))))
    pred_y = np.interp(sample, predicted[:, 0], predicted[:, 1])
    gt_y = np.interp(sample, expected[:, 0], expected[:, 1])
    mae = float(np.mean(np.abs(pred_y - gt_y)))
    normalized = mae / max(1e-12, float(np.ptp(expected[:, 1])))
    return mae, normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-key", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.ids_file.suffix.lower() == ".json":
        ids = [
            str(value)
            for value in json.loads(
                args.ids_file.read_text(encoding="utf-8")
            )[args.ids_key]
        ]
    else:
        ids = [
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if args.limit > 0:
        ids = ids[:args.limit]
    rows = []
    for image_id in ids:
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text(
                encoding="utf-8"
            )
        )
        gt_pixel = []
        gt_real = []
        for line in annotation.get("lines", {}).values():
            pixel = [
                [float(point["pixel"][0]), float(point["pixel"][1])]
                for point in line.get("points", [])
                if "pixel" in point and "real" in point
            ]
            real = [
                [float(point["real"][0]), float(point["real"][1])]
                for point in line.get("points", [])
                if "pixel" in point and "real" in point
            ]
            if pixel:
                gt_pixel.append(pixel)
                gt_real.append(real)
        image = cv2.imread(str(image_path))
        gt_masks = [_rasterize(points, image.shape) for points in gt_pixel]
        try:
            result = extract_with_plottracer(
                str(image_path),
                n_curves=max(1, len(gt_pixel)),
                timeout=args.timeout,
            )
            predicted = result["curves"]
            pred_masks = [
                _rasterize(curve["pixel_points"], image.shape)
                for curve in predicted
            ]
            matches = _match_count(gt_masks, pred_masks)
            errors = []
            for gt_index, pred_index in matches:
                error = _y_error(
                    predicted[pred_index]["real_points"],
                    gt_real[gt_index],
                )
                if error is not None:
                    errors.append({
                        "gt_curve": gt_index,
                        "pred_curve": pred_index,
                        "y_mae": error[0],
                        "y_normalized_mae": error[1],
                    })
            rows.append({
                "image_id": image_id,
                "status": "ok",
                "coordinate_space": result["metadata"].get(
                    "coordinate_space"
                ),
                "curves_requested": len(gt_pixel),
                "curves_recovered": len(predicted),
                "matched_curves": len(matches),
                "curve_errors": errors,
            })
        except Exception as exc:
            rows.append({
                "image_id": image_id,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            })
    valid = [row for row in rows if row["status"] == "ok"]
    errors = [
        error for row in valid for error in row["curve_errors"]
    ]
    y_values = [error["y_normalized_mae"] for error in errors]
    payload = {
        "panels": len(rows),
        "valid_panels": len(valid),
        "real_axis_panels": sum(
            row["coordinate_space"] == "real_auto_axis" for row in valid
        ),
        "matched_curves": len(errors),
        "y_normalized_mae_mean": float(np.mean(y_values)) if y_values else None,
        "y_normalized_mae_median": float(np.median(y_values)) if y_values else None,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in payload.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
