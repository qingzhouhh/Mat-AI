#!/usr/bin/env python3
"""Evaluate one embedding/centerline checkpoint on a governed dataset split."""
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
from matcurvs_patch.model_optimization.embedding import (  # noqa: E402
    evaluate_embedding_centerline,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "holdout"), default="holdout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--foreground-threshold", type=float, default=0.25)
    parser.add_argument("--foreground-mode", choices=("query", "aux", "fused", "precision"), default="query")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-integrity", choices=("passed", "failed", "not_checked"), default="not_checked")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm-repeat", action="store_true")
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        report, rows, snapshot = evaluate_embedding_centerline(
            dataset_dir=args.dataset_dir,
            checkpoint=args.checkpoint,
            split=args.split,
            image_size=args.image_size,
            foreground_threshold=args.foreground_threshold,
            foreground_mode=args.foreground_mode,
            device=args.device,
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
        code = getattr(exc, "code", "embedding_evaluation_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    payload = {
        "ok": True,
        "evaluation_id": report["evaluation_id"],
        "metrics": report["tasks"]["embedding_centerline"]["metrics"],
        "output": str(args.output),
        "samples_output": str(args.samples_output) if args.samples_output else None,
        "usage_snapshot_digest": snapshot["snapshot_digest"],
    }
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"wrote {args.output} | {report['evaluation_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
