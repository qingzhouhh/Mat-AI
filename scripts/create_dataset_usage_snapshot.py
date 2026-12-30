#!/usr/bin/env python3
"""Create a deterministic task-specific training snapshot from governed data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import write_json  # noqa: E402
from matcurvs_patch.model_optimization.contracts import (  # noqa: E402
    SUPPORTED_TASKS,
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import (  # noqa: E402
    load_governed_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--task", choices=sorted(SUPPORTED_TASKS), required=True)
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--allow-pseudo-in-train", action="store_true")
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--skip-image-quality", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        view = load_governed_dataset(
            args.dataset_dir,
            args.task,
            splits=tuple(part.strip() for part in args.splits.split(",") if part.strip()),
            verify_dataset=not args.skip_dataset_validation,
            verify_image_quality=not args.skip_image_quality,
            allow_synthetic=args.allow_synthetic,
            allow_pseudo_in_train=args.allow_pseudo_in_train,
        )
        snapshot = view.snapshot()
        write_json(args.output, snapshot)
    except ModelOptimizationError as exc:
        result = {"ok": False, "error": exc.as_dict()}
        if args.as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {exc.code}: {exc.message}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"snapshot written: {args.output} | digest={snapshot['snapshot_digest']} | "
            f"counts={snapshot['included_sample_counts_by_split']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
