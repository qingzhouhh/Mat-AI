#!/usr/bin/env python3
"""Evaluate conservative crossing-aware repair on persisted Plottracer curves."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.crossing_repair import crossing_repair_curves  # noqa: E402
from matcurvs_patch.lite_engine import detect_plot_area  # noqa: E402
from matcurvs_patch.trajectory_repair import repair_curves  # noqa: E402

DEFAULT_DATA = Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1")
DEFAULT_BIN = Path("/root/autodl-tmp/mat-ai/tools-bin/plottracer")


def _rasterize(
    points: list[list[float]] | list[tuple[float, float]],
    shape: tuple[int, int],
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    values = np.rint(np.asarray(points, dtype=np.float32)).astype(np.int32)
    if len(values) >= 2:
        cv2.polylines(mask, [values.reshape(-1, 1, 2)], False, 1, 5)
    return mask.astype(bool)


def _match(gt: list[np.ndarray], pred: list[np.ndarray]) -> list[float]:
    if not gt or not pred:
        return []
    matrix = np.asarray([
        [
            float(np.logical_and(target, candidate).sum())
            / max(1, int(np.logical_or(target, candidate).sum()))
            for candidate in pred
        ]
        for target in gt
    ])
    rows, columns = linear_sum_assignment(-matrix)
    return [float(matrix[row, column]) for row, column in zip(rows, columns)]


def _record(
    image_id: str,
    annotation: dict,
    image: np.ndarray,
    curves: list[dict],
) -> dict:
    gt_points = [
        [tuple(map(float, point["pixel"])) for point in line.get("points", [])]
        for line in annotation.get("lines", {}).values()
    ]
    gt_masks = [_rasterize(points, image.shape[:2]) for points in gt_points]
    pred_masks = [
        _rasterize(curve.get("pixel_points", []), image.shape[:2])
        for curve in curves
    ]
    matched = _match(gt_masks, pred_masks)
    n_gt = len(gt_points)
    return {
        "image_id": image_id,
        "n_gt": n_gt,
        "n_pred": len(pred_masks),
        "exact_count": len(pred_masks) == n_gt,
        "mean_matched_iou": float(np.mean(matched)) if matched else 0.0,
        "lr05": sum(value >= 0.5 for value in matched) / max(1, n_gt),
        "lr06": sum(value >= 0.6 for value in matched) / max(1, n_gt),
        "lr07": sum(value >= 0.7 for value in matched) / max(1, n_gt),
    }


def _extract(
    image_id: str,
    data_root: Path,
    binary: Path,
) -> dict:
    image_path = data_root / "images" / f"{image_id}.jpg"
    annotation = json.loads(
        (data_root / "annotations" / f"{image_id}.json").read_text()
    )
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    axes = annotation.get("axis_detection", {})
    xline = axes.get("x_axis_line")
    yline = axes.get("y_axis_line")
    axis_source = "annotation"
    if not xline or not yline:
        x0, y0, x1, y1 = map(float, detect_plot_area(image))
        x2, y2 = x1, y1
        top, bottom = y0, y1
        axis_source = "detected_plot_area"
    else:
        x1, _, x2, y2 = map(float, xline)
        _, y1, _, _ = map(float, yline)
        x0, y0 = x1, y1
        top, bottom = y1, y2
    locations = [
        (x0, height - bottom),
        (x2, height - bottom),
        (x0, height - top),
    ]
    n_curves = max(1, len(annotation.get("lines", {})))
    with tempfile.TemporaryDirectory(prefix="crossing_eval_") as temporary:
        directory = Path(temporary)
        output_csv = directory / "curves.csv"
        output_json = directory / "curves.json"
        command = [
            str(binary),
            str(image_path),
            "-p", "0,0",
            "-p", "1,0",
            "-p", "0,1",
            "-l", f"{locations[0][0]:.4f},{locations[0][1]:.4f}",
            "-l", f"{locations[1][0]:.4f},{locations[1][1]:.4f}",
            "-l", f"{locations[2][0]:.4f},{locations[2][1]:.4f}",
            "-n", str(n_curves),
            "-o", str(output_csv),
            "--metadata", str(output_json),
        ]
        if axis_source == "detected_plot_area":
            command.append("--remove-grid")
        process = subprocess.run(command, capture_output=True, text=True, timeout=240)
        if process.returncode != 0 or not output_csv.is_file():
            raise RuntimeError(
                (process.stderr or process.stdout or "Plottracer failed")[-1000:]
            )
        series: dict[str, list[tuple[float, float]]] = defaultdict(list)
        with output_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    x_value = float(row["x"])
                    y_value = float(row["y"])
                except (KeyError, TypeError, ValueError):
                    continue
                series[row.get("series") or "1"].append((
                    x0 + x_value * (x2 - x0) - 1.0,
                    bottom - y_value * (bottom - top) - 1.0,
                ))
    curves = [
        {
            "label": label,
            "pixel_points": [[float(x), float(y)] for x, y in points],
            "source": "plottracer",
        }
        for label, points in series.items()
        if len(points) >= 2
    ]
    return {
        "image_id": image_id,
        "annotation": annotation,
        "image_shape": [int(height), int(width)],
        "axis_source": axis_source,
        "curves": curves,
    }


def _ids(path: Path, failure_class: str | None) -> list[str]:
    if failure_class is None:
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            row["image_id"]
            for row in csv.DictReader(handle)
            if row.get("failure_class") == failure_class
        ]


def _extract_cached(
    image_id: str,
    data_root: Path,
    binary: Path,
    cache_dir: Path,
) -> dict:
    cache_path = cache_dir / f"{image_id}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text())
    payload = _extract(image_id, data_root, binary)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def _extract_safely(
    image_id: str,
    data_root: Path,
    binary: Path,
    cache_dir: Path,
) -> dict:
    try:
        return _extract_cached(image_id, data_root, binary, cache_dir)
    except Exception as exc:
        return {
            "image_id": image_id,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ids_group = parser.add_mutually_exclusive_group(required=True)
    ids_group.add_argument("--ids-csv", type=Path)
    ids_group.add_argument(
        "--ids-file",
        type=Path,
        help="newline-delimited image ids",
    )
    ids_group.add_argument(
        "--split-json",
        type=Path,
        help="read ids from a train/val split JSON",
    )
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--failure-class", default="crossing_instance_assignment")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "eval/cache/crossing_repair",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT / "eval/l1_crossing_predictions.json",
    )
    args = parser.parse_args()

    if args.ids_csv is not None:
        ids = _ids(args.ids_csv, args.failure_class)
    elif args.split_json is not None:
        ids = [
            str(value)
            for value in json.loads(
                args.split_json.read_text(encoding="utf-8")
            )[args.split_key]
        ]
    else:
        ids = [
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        panels = list(executor.map(
            lambda image_id: _extract_safely(
                image_id,
                args.data_root,
                args.bin,
                args.cache_dir,
            ),
            ids,
        ))

    variant_rows: dict[str, list[dict]] = {
        "base": [],
        "gap_spike_repair": [],
        "crossing_repair": [],
        "crossing_plus_gap_spike": [],
    }
    panel_reports = []
    for panel in panels:
        if "error" in panel:
            panel_reports.append({
                "image_id": panel["image_id"],
                "error": panel["error"],
            })
            continue
        image = np.zeros(tuple(panel["image_shape"]), dtype=np.uint8)
        base = panel["curves"]
        repaired = repair_curves(base)
        crossed, metadata = crossing_repair_curves(base)
        crossed_repaired = repair_curves(crossed)
        variants = {
            "base": base,
            "gap_spike_repair": repaired,
            "crossing_repair": crossed,
            "crossing_plus_gap_spike": crossed_repaired,
        }
        report = {
            "image_id": panel["image_id"],
            "axis_source": panel["axis_source"],
            "crossing": metadata,
            "curves": base,
        }
        for name, curves in variants.items():
            record = _record(
                panel["image_id"],
                panel["annotation"],
                image,
                curves,
            )
            variant_rows[name].append(record)
            report[name] = record
        panel_reports.append(report)

    summaries = {}
    for name, rows in variant_rows.items():
        summaries[name] = {
            key: float(np.mean([row[key] for row in rows])) if rows else 0.0
            for key in ("lr05", "lr06", "lr07", "mean_matched_iou")
        }
        summaries[name]["exact_count"] = (
            float(np.mean([row["exact_count"] for row in rows])) if rows else 0.0
        )
        summaries[name]["coverage"] = len(rows)
        summaries[name]["results"] = rows
    payload = {
        "failure_class": args.failure_class,
        "panels_requested": len(panels),
        "panels_evaluated": len(variant_rows["base"]),
        "errors": [
            panel for panel in panel_reports if "error" in panel
        ],
        "latency_seconds": time.perf_counter() - started,
        "summaries": summaries,
        "panel_reports": panel_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.write_text(json.dumps({
        "panels": [
            {
                "image_id": panel["image_id"],
                "axis_source": panel["axis_source"],
                "curves": panel["curves"],
            }
            for panel in panels
        ]
    }, ensure_ascii=False, indent=2))
    print(json.dumps({
        name: {
            key: value[key]
            for key in ("lr05", "lr06", "lr07", "mean_matched_iou", "exact_count")
        }
        for name, value in summaries.items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
