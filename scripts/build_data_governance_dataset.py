#!/usr/bin/env python3
"""Build a traceable curve dataset manifest from an existing image/label pair."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.manifest import build_governance_dataset


DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "MATCURVS_DATA_ROOT",
        str(ROOT / "data" / "matcurvs_l1"),
    )
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", default="matcurvs_l1")
    parser.add_argument("--source-version", default="v1")
    parser.add_argument("--dataset-version", default="v1")
    parser.add_argument(
        "--group-key",
        choices=("paper_id", "base_id", "group_id", "source_id"),
        default="paper_id",
    )
    parser.add_argument("--hold-file", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--label-origin", default="upstream_annotation")
    parser.add_argument(
        "--review-status",
        choices=("approved", "pending", "rejected", "not_required"),
        default="pending",
    )
    parser.add_argument("--created-at")
    parser.add_argument("--no-expand-holdout-groups", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = build_governance_dataset(
        data_root=args.data_root,
        output_dir=args.output,
        source=args.source,
        source_version=args.source_version,
        dataset_version=args.dataset_version,
        group_key=args.group_key,
        hold_file=args.hold_file,
        seed=args.seed,
        val_fraction=args.val_fraction,
        label_origin=args.label_origin,
        review_status=args.review_status,
        created_at=args.created_at,
        expand_holdout_groups=not args.no_expand_holdout_groups,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"dataset built: {result['sample_count']} samples")
        print(f"digest: {result['dataset_digest']}")
        print(json.dumps(result["split_counts"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
