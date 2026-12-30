#!/usr/bin/env python3
"""Evaluate Axis YOLO, tick recognition and coordinate calibration on governed data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import write_json, write_jsonl  # noqa: E402
from matcurvs_patch.model_optimization.axis_calibration import (  # noqa: E402
    DEFAULT_AXIS_CHECKPOINT,
    DEFAULT_OCR_SOCKET,
    evaluate_axis_calibration,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "validation", "holdout"), default="holdout")
    parser.add_argument("--axis-checkpoint", type=Path, default=DEFAULT_AXIS_CHECKPOINT)
    parser.add_argument("--axis-confidence", type=float, default=0.5)
    parser.add_argument("--ocr-service-socket", type=Path, default=DEFAULT_OCR_SOCKET)
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--ocr-timeout", type=int, default=120)
    parser.add_argument(
        "--gpu-integrity",
        choices=("passed", "failed", "not_checked"),
        default="not_checked",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm-repeat", action="store_true")
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    split = "val" if args.split == "validation" else args.split
    try:
        report, rows, snapshot = evaluate_axis_calibration(
            dataset_dir=args.dataset_dir,
            split=split,
            axis_checkpoint=args.axis_checkpoint,
            axis_confidence=args.axis_confidence,
            ocr_service_socket=args.ocr_service_socket,
            calibrate=not args.no_calibration,
            ocr_timeout=args.ocr_timeout,
            gpu_integrity=args.gpu_integrity,
            seed=args.seed,
            command=shlex.join(sys.argv),
            warm_repeat=args.warm_repeat,
            verify_dataset=not args.skip_dataset_validation,
        )
        write_json(args.output, report)
        if args.samples_output:
            write_jsonl(args.samples_output, rows)
    except (OSError, ValueError, RuntimeError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "axis_calibration_evaluation_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    axis_metrics = report["tasks"]["axis_calibration"]["metrics"]
    coordinate_metrics = report["tasks"]["coordinate_calibration"]["metrics"]
    payload = {
        "ok": True,
        "evaluation_id": report["evaluation_id"],
        "axis_metrics": {
            key: axis_metrics[key]
            for key in (
                "axis_detection_f1",
                "plot_box_iou",
                "tick_detection_f1",
                "tick_detection_strict_f1",
                "tick_truth_coverage",
            )
        },
        "coordinate_metrics": {
            key: coordinate_metrics[key]
            for key in (
                "x_axis_calibrated_rate",
                "x_tick_error_mean_norm",
                "x_tick_error_median_norm",
                "y_axis_calibrated_rate",
                "y_tick_error_mean_norm",
                "y_tick_error_median_norm",
            )
        },
        "usage_snapshot_digest": snapshot["snapshot_digest"],
        "output": str(args.output),
        "samples_output": str(args.samples_output) if args.samples_output else None,
    }
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"evaluated {report['evaluation_id']} | "
            f"axis_F1={axis_metrics['axis_detection_f1']:.4f} "
            f"box_IoU={axis_metrics['plot_box_iou']:.4f} "
            f"tick_F1={axis_metrics['tick_detection_f1']:.4f} "
            f"x_cal={coordinate_metrics['x_axis_calibrated_rate']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
