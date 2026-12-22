#!/usr/bin/env python3
"""Evaluate Plottracer on MatCurvs L1 using annotation-derived axis geometry."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/root/for_SICCAS/Mat-AI/matcurvs/src")
from matcurvs_patch.lite_engine import detect_plot_area  # noqa: E402
from matdeplot.detectors import detect_axes_with_fallback  # noqa: E402
from matcurvs_patch.official_pipeline import _local_axis_fallback  # noqa: E402


def _rasterize(points, shape, thickness=5):
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) < 2:
        return mask.astype(bool)
    arr = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(mask, [arr], False, 1, thickness, cv2.LINE_AA)
    return mask.astype(bool)


def _count_map(path: Path, column: str) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        output = {}
        for row in csv.DictReader(handle):
            image_id = str(row.get("image_id") or "")
            try:
                value = int(row[column])
            except (KeyError, TypeError, ValueError):
                continue
            if image_id and value >= 1:
                output[image_id] = value
        return output


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _match(gt, pred):
    if not gt or not pred:
        return [], 0.0
    matrix = np.asarray([[_iou(g, p) for p in pred] for g in gt])
    rows, cols = linear_sum_assignment(-matrix)
    vals = [float(matrix[r, c]) for r, c in zip(rows, cols)]
    return vals, float(np.mean(vals)) if vals else 0.0


def _path_quality(series: dict, height: int, width: int) -> dict:
    point_counts = []
    x_pixels = []
    y_pixels = []
    max_jump_ratios = []
    path_ratios = []
    min_x_spans = []
    for points in series.values():
        if len(points) < 2:
            continue
        array = np.asarray(points, dtype=float)
        point_counts.append(len(array))
        xs = array[:, 0]
        ys = array[:, 1]
        x_pixels.extend(xs.tolist())
        y_pixels.extend(ys.tolist())
        x_span = float(np.ptp(xs))
        min_x_spans.append(x_span / max(1.0, width))
        jumps = np.abs(np.diff(ys)) / max(1.0, height)
        max_jump_ratios.append(
            float(jumps.max()) if len(jumps) else 0.0
        )
        path_length = float(np.sum(np.hypot(
            np.diff(xs),
            np.diff(ys),
        )))
        path_ratios.append(path_length / max(1.0, x_span))
    return {
        "curve_point_counts": point_counts,
        "min_point_count": min(point_counts) if point_counts else 0,
        "min_x_span_ratio": min(min_x_spans) if min_x_spans else 0.0,
        "max_y_jump_ratio": (
            max(max_jump_ratios) if max_jump_ratios else 0.0
        ),
        "max_path_ratio": max(path_ratios) if path_ratios else 0.0,
        "bounding_fraction": (
            (
                (max(x_pixels) - min(x_pixels))
                * (max(y_pixels) - min(y_pixels))
            )
            / max(1.0, width * height)
            if x_pixels and y_pixels else 0.0
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"),
    )
    ap.add_argument("--hold", type=Path)
    ap.add_argument(
        "--split-json",
        type=Path,
        help="read panel ids from a train/val split JSON",
    )
    ap.add_argument(
        "--split-key",
        default="train",
        help="list key used with --split-json",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="reuse valid panel rows already present in --output",
    )
    ap.add_argument(
        "--bin",
        type=Path,
        default=Path("/root/autodl-tmp/mat-ai/tools-bin/plottracer"),
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--axis-fallback",
        action="store_true",
        help="use plot-area detection and normalized pixel calibration when axes are absent",
    )
    ap.add_argument(
        "--remove-grid-fallback",
        action="store_true",
        help="add Plottracer --remove-grid for detected-plot-area fallback",
    )
    ap.add_argument(
        "--detect-missing-axes",
        action="store_true",
        help="run official Axis YOLO before using the plot-area fallback",
    )
    ap.add_argument(
        "--force-detected-axes",
        action="store_true",
        help="ignore annotation axes and exercise Axis YOLO for every panel",
    )
    ap.add_argument(
        "--axis-checkpoint",
        type=Path,
        default=Path("/root/autodl-tmp/local-llama/models/axisLine.pt"),
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--count-map", type=Path)
    ap.add_argument("--count-map-column", default="curve_count")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument(
        "--include-curves",
        action="store_true",
        help="store extracted pixel polylines for label-free router features",
    )
    args = ap.parse_args()

    if args.split_json:
        split = json.loads(args.split_json.read_text(encoding="utf-8"))
        if args.split_key not in split:
            raise ValueError(
                f"{args.split_json} has no split key {args.split_key!r}"
            )
        stems = [str(value) for value in split[args.split_key]]
    else:
        hold = args.hold or args.data_root / "leakage_clean_hold.txt"
        stems = [
            x.strip()
            for x in hold.read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
    if args.limit > 0:
        stems = stems[:args.limit]
    if args.stride > 1:
        stems = stems[::args.stride]
    records_by_id = {}
    requested_counts = (
        _count_map(args.count_map, args.count_map_column)
        if args.count_map is not None
        else {}
    )
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        records_by_id = {
            str(record["image_id"]): record
            for record in previous.get("results", [])
            if record.get("image_id") and "lr05" in record
        }
        print(f"resuming with {len(records_by_id)} valid panels")
    records = [
        records_by_id[image_id]
        for image_id in stems
        if image_id in records_by_id
    ]
    started = time.perf_counter()
    for image_id in stems:
        if image_id in records_by_id:
            continue
        axis_diagnostics = {}
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        annotation_path = args.data_root / "annotations" / f"{image_id}.json"
        image = cv2.imread(str(image_path))
        annotation = json.loads(annotation_path.read_text())
        height, width = image.shape[:2]
        axes = annotation.get("axis_detection", {})
        xline = axes.get("x_axis_line")
        yline = axes.get("y_axis_line")
        if args.force_detected_axes:
            xline = None
            yline = None
        axis_source = "annotation"
        axis_confidence = None
        plot_box = None
        if not xline or not yline:
            if not args.axis_fallback:
                records.append(
                    {"image_id": image_id, "error": "missing_axis_geometry"}
                )
                continue
            detected_axes = None
            if args.detect_missing_axes:
                detected_axes, axis_diagnostics = detect_axes_with_fallback(
                    image_path,
                    args.axis_checkpoint,
                    fallback=_local_axis_fallback,
                )
            if detected_axes is not None:
                xline = detected_axes.x_axis
                yline = detected_axes.y_axis
                axis_source = str(
                    axis_diagnostics.get("selected_method") or "detected_axes"
                )
                if detected_axes.plot_box is not None:
                    axis_confidence = detected_axes.plot_box.confidence
                    plot_box = [
                        detected_axes.plot_box.x1,
                        detected_axes.plot_box.y1,
                        detected_axes.plot_box.x2,
                        detected_axes.plot_box.y2,
                    ]
            if xline and yline:
                x1, _, x2, y2 = map(float, xline)
                _, y1, _, _ = map(float, yline)
                x0, y0 = x1, y1
                top, bottom = y1, y2
            else:
                x0, y0, x1, y1 = map(float, detect_plot_area(image))
                x2, y2 = x1, y1
                top = y0
                bottom = y1
                axis_source = "detected_plot_area"
        else:
            x1, _, x2, y2 = map(float, xline)
            _, y1, _, _ = map(float, yline)
            x0 = x1
            y0 = y1
            top = y1
            bottom = y2
        # Plottracer locations use a bottom-left origin.
        loc0 = (x0, height - bottom)
        locx = (x2, height - bottom)
        locy = (x0, height - top)
        gt_lines = list(annotation.get("lines", {}).values())
        requested_curve_count = requested_counts.get(
            image_id,
            max(1, len(gt_lines)),
        )
        gt_masks = []
        for line in gt_lines:
            pts = [
                tuple(map(float, p["pixel"]))
                for p in line.get("points", [])
                if "pixel" in p
            ]
            gt_masks.append(_rasterize(pts, (height, width)))

        with tempfile.TemporaryDirectory(prefix="l1_plot_") as tmp:
            tmpdir = Path(tmp)
            out_csv = tmpdir / "curves.csv"
            out_json = tmpdir / "curves.json"
            cmd = [
                str(args.bin),
                str(image_path),
                "-p",
                "0,0",
                "-p",
                "1,0",
                "-p",
                "0,1",
                "-l",
                f"{loc0[0]:.4f},{loc0[1]:.4f}",
                "-l",
                f"{locx[0]:.4f},{locx[1]:.4f}",
                "-l",
                f"{locy[0]:.4f},{locy[1]:.4f}",
                "-n",
                str(max(1, int(requested_curve_count))),
                "-o",
                str(out_csv),
                "--metadata",
                str(out_json),
            ]
            if (
                axis_source
                in {"detected_plot_area", "axis_yolo", "cv_vlm_axes"}
                and args.remove_grid_fallback
            ):
                cmd.append("--remove-grid")
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=int(args.timeout),
                )
            except subprocess.TimeoutExpired:
                records.append({
                    "image_id": image_id,
                    "error": "plottracer_timeout",
                    "axis_source": axis_source,
                })
                continue
            if proc.returncode != 0 or not out_csv.is_file():
                records.append(
                    {
                        "image_id": image_id,
                        "error": (proc.stderr or proc.stdout or "no output")[-500:],
                    }
                )
                continue
            series = defaultdict(list)
            with out_csv.open(newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    try:
                        x = float(row["x"])
                        y = float(row["y"])
                    except (KeyError, ValueError):
                        continue
                    series[row.get("series") or "1"].append(
                        (
                            x0 + x * (x2 - x0) - 1.0,
                            bottom - y * (bottom - top) - 1.0,
                        )
                    )
        pred_masks = [_rasterize(points, (height, width)) for points in series.values()]
        matched, mean_iou = _match(gt_masks, pred_masks)
        n_gt = len(gt_lines)
        record = {
                "image_id": image_id,
                "n_gt": n_gt,
                "requested_curve_count": int(requested_curve_count),
                "n_pred": len(pred_masks),
                "exact_count": len(pred_masks) == n_gt,
                "mean_matched_iou": mean_iou,
                "lr05": sum(x >= 0.5 for x in matched) / n_gt if n_gt else 0.0,
                "lr06": sum(x >= 0.6 for x in matched) / n_gt if n_gt else 0.0,
                "lr07": sum(x >= 0.7 for x in matched) / n_gt if n_gt else 0.0,
                "axis_source": axis_source,
                "axis_confidence": axis_confidence,
                "plot_box": plot_box,
                "axis_diagnostics": axis_diagnostics,
                "self_quality": _path_quality(
                    series,
                    height,
                    width,
                ),
            }
        if args.include_curves:
            record["curves"] = [
                {
                    "label": str(label),
                    "pixel_points": points,
                    "source": "plottracer",
                }
                for label, points in series.items()
            ]
        records.append(record)
        if len(records) % 10 == 0:
            print(f"evaluated {len(records)}/{len(stems)}")

    valid = [r for r in records if "error" not in r]
    summary = {
        "panels": len(valid),
        "errors": len(records) - len(valid),
        "exact_count_accuracy": float(np.mean([r["exact_count"] for r in valid])) if valid else 0.0,
        "mean_matched_iou": float(np.mean([r["mean_matched_iou"] for r in valid])) if valid else 0.0,
        "lr05": float(np.mean([r["lr05"] for r in valid])) if valid else 0.0,
        "lr06": float(np.mean([r["lr06"] for r in valid])) if valid else 0.0,
        "lr07": float(np.mean([r["lr07"] for r in valid])) if valid else 0.0,
        "latency_seconds": time.perf_counter() - started,
        "results": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
