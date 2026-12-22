#!/usr/bin/env python3
"""Evaluate matcurvs_lite on the MatCurvs L1 leakage-clean hold.

This is an alternative-model evaluation. It is not an official checkpoint
reproduction. Curves are rasterized at 5 px and matched by Hungarian IoU using
the convention documented in the MatCurvs L1 dataset card.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.lite_engine import extract  # noqa: E402


def _pairs(points: Iterable) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for point in points:
        if isinstance(point, dict):
            point = point.get("pixel", [point.get("x"), point.get("y")])
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            out.append((float(point[0]), float(point[1])))
    return out


def _prediction_pairs(curve: dict, offset_x: float, offset_y: float) -> list[tuple[float, float]]:
    points = (
        curve.get("pixel_points")
        or curve.get("points")
        or curve.get("pixel_coordinates")
        or []
    )
    return [(x + offset_x, y + offset_y) for x, y in _pairs(points)]


def _rasterize(points: list[tuple[float, float]], shape: tuple[int, int], thickness: int = 5):
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) < 2:
        return mask
    polyline = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(
        mask,
        [polyline],
        isClosed=False,
        color=1,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )
    return mask.astype(bool)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _match(gt: list[np.ndarray], pred: list[np.ndarray]) -> tuple[list[float], float, float]:
    if not gt or not pred:
        return [], 0.0, 0.0
    matrix = np.asarray([[_iou(g, p) for p in pred] for g in gt], dtype=np.float64)
    rows, cols = linear_sum_assignment(-matrix)
    matched = [float(matrix[r, c]) for r, c in zip(rows, cols)]
    gt_union = np.logical_or.reduce(gt)
    pred_union = np.logical_or.reduce(pred)
    union = np.logical_or(gt_union, pred_union).sum()
    coverage_gt = float(np.logical_and(gt_union, pred_union).sum() / union) if union else 0.0
    return matched, coverage_gt, float(np.mean(matched)) if matched else 0.0


def _load_count_cache(path: Path | None) -> dict[str, int]:
    if path is None or not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = [
            name
            for name in (reader.fieldnames or [])
            if name.endswith("_k") or name in {"k", "curve_count"}
        ]
        if len(columns) != 1:
            raise ValueError("count cache must contain exactly one count column")
        result = {}
        for row in reader:
            try:
                result[str(row["image_id"])] = int(row[columns[0]])
            except (KeyError, TypeError, ValueError):
                continue
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"),
    )
    parser.add_argument("--hold", type=Path, default=None)
    parser.add_argument(
        "--count-mode",
        choices=["oracle", "auto", "cached"],
        default="oracle",
    )
    parser.add_argument("--count-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()

    hold_path = args.hold or args.data_root / "leakage_clean_hold.txt"
    stems = [line.strip() for line in hold_path.read_text().splitlines() if line.strip()]
    counts = _load_count_cache(args.count_cache)
    preview_dir = args.preview_dir
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    results = []
    started = time.perf_counter()
    for index, stem in enumerate(stems, 1):
        image_path = args.data_root / "images" / f"{stem}.jpg"
        annotation_path = args.data_root / "annotations" / f"{stem}.json"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        gt_curves = [
            _pairs((line or {}).get("points", []))
            for line in annotation.get("lines", {}).values()
        ]
        gt_masks = [_rasterize(points, image.shape[:2]) for points in gt_curves]

        n_gt = len(gt_curves)
        requested = n_gt if args.count_mode == "oracle" else counts.get(stem)
        if args.count_mode == "cached" and requested is None:
            result = {
                "image_id": stem,
                "error": "missing_cached_count",
                "n_gt": n_gt,
            }
            results.append(result)
            continue
        if args.count_mode == "auto":
            requested = None

        prediction = extract(str(image_path), n_curves=requested)
        plot_area = prediction.get("metadata", {}).get("plot_area", [0, 0, 0, 0])
        offset_x, offset_y = float(plot_area[0]), float(plot_area[1])
        pred_curves = [
            _prediction_pairs(curve, offset_x, offset_y)
            for curve in prediction.get("curves", [])
        ]
        pred_masks = [_rasterize(points, image.shape[:2]) for points in pred_curves]
        matched, coverage, mean_iou = _match(gt_masks, pred_masks)
        row = {
            "image_id": stem,
            "family": annotation.get("family"),
            "n_gt": n_gt,
            "n_pred": len(pred_curves),
            "requested_k": requested,
            "exact_count": len(pred_curves) == n_gt,
            "mean_matched_iou": mean_iou,
            "coverage": coverage,
            "lr05": sum(value >= 0.5 for value in matched) / n_gt if n_gt else 0.0,
            "lr06": sum(value >= 0.6 for value in matched) / n_gt if n_gt else 0.0,
            "lr07": sum(value >= 0.7 for value in matched) / n_gt if n_gt else 0.0,
            "matched_ious": matched,
        }
        results.append(row)
        if preview_dir:
            preview = image.copy()
            for gt_mask in gt_masks:
                preview[gt_mask] = (0, 255, 0)
            for pred_mask in pred_masks:
                preview[pred_mask] = (0, 0, 255)
            cv2.imwrite(str(preview_dir / f"{stem}.png"), preview)
        if index % 10 == 0:
            print(f"evaluated {index}/{len(stems)}")

    valid = [row for row in results if "error" not in row]
    summary = {
        "count_mode": args.count_mode,
        "panels": len(valid),
        "errors": len(results) - len(valid),
        "exact_count_accuracy": float(np.mean([row["exact_count"] for row in valid])) if valid else 0.0,
        "mean_matched_iou": float(np.mean([row["mean_matched_iou"] for row in valid])) if valid else 0.0,
        "coverage": float(np.mean([row["coverage"] for row in valid])) if valid else 0.0,
        "lr05": float(np.mean([row["lr05"] for row in valid])) if valid else 0.0,
        "lr06": float(np.mean([row["lr06"] for row in valid])) if valid else 0.0,
        "lr07": float(np.mean([row["lr07"] for row in valid])) if valid else 0.0,
        "latency_seconds": time.perf_counter() - started,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
