#!/usr/bin/env python3
"""Evaluate the official-first pipeline with a local foreground checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.official_pipeline import run_official_hybrid  # noqa: E402
from scripts.evaluate_l1_foreground import _match, _rasterize  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT / "training_runs/l1_foreground_synth_v2/split.json",
    )
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--foreground-checkpoint",
        type=Path,
        default=ROOT / "training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt",
    )
    parser.add_argument(
        "--axis-checkpoint",
        type=Path,
        default=Path("/root/autodl-tmp/local-llama/models/axisLine.pt"),
    )
    parser.add_argument(
        "--legend-checkpoint",
        type=Path,
        default=Path("/root/autodl-tmp/local-llama/models/legend.pt"),
    )
    parser.add_argument(
        "--rapid-ocr-python",
        default="/root/autodl-tmp/mat-ai/envs/uv-tools/plottracer/bin/python",
    )
    parser.add_argument(
        "--rapid-ocr-script",
        default=str(ROOT / "scripts/rapid_ocr_json.py"),
    )
    parser.add_argument(
        "--paddle-ocr-python",
        default="/root/autodl-tmp/mat-ai/envs/paddleocr/bin/python",
    )
    parser.add_argument(
        "--paddle-ocr-script",
        default=str(ROOT / "scripts/calibrate_axis_ocr.py"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/matcurvs_outputs/official_hybrid_val",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids = [str(value) for value in json.loads(
        args.split_file.read_text()
    )[args.split_key]]
    if args.limit > 0:
        ids = ids[:args.limit]
    rows = []
    started = time.perf_counter()
    for index, image_id in enumerate(ids, 1):
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text()
        )
        gt_points = [
            [tuple(map(float, point["pixel"])) for point in line.get("points", [])]
            for line in annotation.get("lines", {}).values()
        ]
        gt_masks = [
            _rasterize(points, tuple(annotation["image_size"][::-1]))
            for points in gt_points
        ]
        try:
            result = run_official_hybrid(
                image_path,
                foreground_checkpoint=args.foreground_checkpoint,
                axis_checkpoint=args.axis_checkpoint,
                legend_checkpoint=args.legend_checkpoint,
                output_dir=args.output_dir / image_id,
                explicit_curve_count=max(1, len(gt_points)),
                rapid_ocr_python=args.rapid_ocr_python,
                rapid_ocr_script=args.rapid_ocr_script,
                paddle_ocr_python=args.paddle_ocr_python,
                paddle_ocr_script=args.paddle_ocr_script,
            )
            payload = result["payload"]
            pred_masks = [
                _rasterize(
                    [tuple(point) for point in curve.get("pixel_points", [])],
                    tuple(annotation["image_size"][::-1]),
                )
                for curve in payload.get("curves", [])
            ]
            matched = _match(gt_masks, pred_masks)
            row = {
                "image_id": image_id,
                "n_gt": len(gt_masks),
                "n_pred": len(pred_masks),
                "exact_count": len(pred_masks) == len(gt_masks),
                "lr05": (
                    sum(value >= 0.5 for value in matched) / len(gt_masks)
                    if gt_masks else 0.0
                ),
                "lr06": (
                    sum(value >= 0.6 for value in matched) / len(gt_masks)
                    if gt_masks else 0.0
                ),
                "lr07": (
                    sum(value >= 0.7 for value in matched) / len(gt_masks)
                    if gt_masks else 0.0
                ),
                "axis_method": payload.get("metadata", {}).get(
                    "axis_detection", {}
                ).get("selected_method"),
                "calibrated": payload.get("metadata", {}).get(
                    "calibration", {}
                ).get("calibrated"),
            }
        except Exception as exc:
            row = {
                "image_id": image_id,
                "error": f"{type(exc).__name__}: {exc}",
                "lr05": 0.0,
                "lr06": 0.0,
                "lr07": 0.0,
            }
        rows.append(row)
        print(f"evaluated {index}/{len(ids)}", flush=True)

    summary = {
        "panels": len(rows),
        "errors": sum("error" in row for row in rows),
        "lr05": float(np.mean([row["lr05"] for row in rows])),
        "lr06": float(np.mean([row["lr06"] for row in rows])),
        "lr07": float(np.mean([row["lr07"] for row in rows])),
        "exact_count_accuracy": float(np.mean([
            row.get("exact_count", False) for row in rows
        ])),
        "axis_yolo": sum(
            row.get("axis_method") == "axis_yolo" for row in rows
        ),
        "axis_fallback": sum(
            row.get("axis_method") == "cv_vlm_axes" for row in rows
        ),
        "calibrated": sum(bool(row.get("calibrated")) for row in rows),
        "latency_seconds": time.perf_counter() - started,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({
        key: value for key, value in summary.items() if key != "results"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
