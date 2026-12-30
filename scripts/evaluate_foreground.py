#!/usr/bin/env python3
"""Evaluate a foreground checkpoint on a governed Validation or Holdout split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import write_json, write_jsonl  # noqa: E402
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError  # noqa: E402
from matcurvs_patch.model_optimization.foreground import (  # noqa: E402
    evaluate_foreground_checkpoint,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "validation", "holdout"), default="holdout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--inference-head", choices=("query", "aux", "fused"), default="fused")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--gpu-integrity",
        choices=("passed", "failed", "not_checked"),
        default="not_checked",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm-repeat", action="store_true")
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    split = "val" if args.split == "validation" else args.split
    command = " ".join([sys.executable, *sys.argv])
    try:
        report, samples, usage_snapshot = evaluate_foreground_checkpoint(
            dataset_dir=args.dataset_dir,
            checkpoint=args.checkpoint,
            split=split,
            image_size=args.image_size,
            threshold=args.threshold,
            inference_head=args.inference_head,
            device=args.device,
            gpu_integrity=args.gpu_integrity,
            seed=args.seed,
            command=command,
            warm_repeat=args.warm_repeat,
            verify_dataset=not args.skip_dataset_validation,
        )
        write_json(args.output, report)
        samples_output = args.samples_output or args.output.with_name(
            args.output.stem + ".samples.jsonl"
        )
        write_jsonl(samples_output, samples)
    except ModelOptimizationError as exc:
        result = {"ok": False, "error": exc.as_dict()}
        if args.as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {exc.code}: {exc.message}", file=sys.stderr)
        return 2

    summary = {
        "ok": True,
        "evaluation_id": report["evaluation_id"],
        "metrics": report["tasks"]["foreground"]["metrics"],
        "usage_snapshot_digest": usage_snapshot["snapshot_digest"],
        "output": str(args.output),
        "samples_output": str(samples_output),
    }
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"evaluated {report['evaluation_id']} | "
            f"IoU={summary['metrics']['iou']:.4f} "
            f"F1={summary['metrics']['f1']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
