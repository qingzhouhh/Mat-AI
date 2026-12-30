#!/usr/bin/env python3
"""Evaluate an Auto-K curve counter on one governed dataset split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import write_json, write_jsonl  # noqa: E402
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError  # noqa: E402
from matcurvs_patch.model_optimization.curve_count import (  # noqa: E402
    evaluate_curve_count,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "validation", "holdout"), default="holdout")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--axis-checkpoint", type=Path)
    parser.add_argument("--legend-checkpoint", type=Path)
    parser.add_argument("--abstention-threshold", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path)
    parser.add_argument("--warm-repeat", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--gpu-integrity",
        choices=("passed", "failed", "not_checked"),
        default="not_checked",
    )
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    split = "val" if args.split == "validation" else args.split
    try:
        report, rows, snapshot = evaluate_curve_count(
            dataset_dir=args.dataset_dir,
            split=split,
            model_path=args.model,
            axis_checkpoint=args.axis_checkpoint,
            legend_checkpoint=args.legend_checkpoint,
            abstention_threshold=args.abstention_threshold,
            gpu_integrity=args.gpu_integrity,
            seed=args.seed,
            command=shlex.join(sys.argv),
            warm_repeat=args.warm_repeat,
            verify_dataset=not args.skip_dataset_validation,
        )
        write_json(args.output, report)
        if args.samples_output:
            write_jsonl(args.samples_output, rows)
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "curve_count_evaluation_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    metrics = report["tasks"]["curve_count"]["metrics"]
    payload = {
        "ok": True,
        "evaluation_id": report["evaluation_id"],
        "metrics": metrics,
        "usage_snapshot_digest": snapshot["snapshot_digest"],
        "output": str(args.output),
        "samples_output": str(args.samples_output) if args.samples_output else None,
    }
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"evaluated {report['evaluation_id']} | "
            f"exact={metrics['exact_k_rate']:.4f} "
            f"MAE={metrics['mean_abs_error']:.4f} "
            f"within1={metrics['within_1_rate']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
