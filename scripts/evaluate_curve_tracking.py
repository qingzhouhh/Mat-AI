#!/usr/bin/env python3
"""Evaluate curve-fragment connection under the governed tracking protocol."""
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
from matcurvs_patch.model_optimization.tracking import (  # noqa: E402
    evaluate_curve_tracking,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "validation", "holdout"), default="holdout")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs-output", type=Path)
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
        report, _, pair_rows, snapshot = evaluate_curve_tracking(
            dataset_dir=args.dataset_dir,
            split=split,
            model_path=args.model,
            threshold=args.threshold,
            gpu_integrity=args.gpu_integrity,
            seed=args.seed,
            command=shlex.join(sys.argv),
            warm_repeat=args.warm_repeat,
            verify_dataset=not args.skip_dataset_validation,
        )
        write_json(args.output, report)
        if args.pairs_output:
            write_jsonl(args.pairs_output, pair_rows)
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "curve_tracking_evaluation_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    metrics = report["tasks"]["curve_tracking"]["metrics"]
    payload = {
        "ok": True,
        "evaluation_id": report["evaluation_id"],
        "metrics": metrics,
        "usage_snapshot_digest": snapshot["snapshot_digest"],
        "output": str(args.output),
        "pairs_output": str(args.pairs_output) if args.pairs_output else None,
    }
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"evaluated {report['evaluation_id']} | "
            f"LR@0.5={metrics['curve_lr05']:.4f} "
            f"pair_AUC={metrics['pair_roc_auc']:.4f} "
            f"merge={metrics['false_merge_rate']:.4f} "
            f"split={metrics['false_split_rate']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
