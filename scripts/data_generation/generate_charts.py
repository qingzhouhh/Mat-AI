#!/usr/bin/env python3
"""Generate reproducible synthetic charts with masks, centerlines, and labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.synthetic import (
    SCENARIOS,
    generate_synthetic_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=len(SCENARIOS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="parallel worker count; 0 selects an automatic safe default",
    )
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse complete shards whose configuration and files still match",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="estimate files, curves, and storage without writing samples",
    )
    parser.add_argument("--max-disk-fraction", type=float, default=0.85)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    last_bucket = -1

    def report_progress(event: dict) -> None:
        nonlocal last_bucket
        bucket = min(100, int(float(event["percent"]) // 5) * 5)
        if bucket == last_bucket and event["completed"] < event["total"]:
            return
        last_bucket = bucket
        state = "reused" if event["resumed"] else "generated"
        print(
            f"{event['completed']}/{event['total']} "
            f"({event['percent']:.2f}%) {event['shard_id']} {state}",
            file=sys.stderr,
        )

    result = generate_synthetic_dataset(
        args.output,
        sample_count=args.count,
        seed=args.seed,
        width=args.width,
        height=args.height,
        workers=args.workers,
        shard_size=args.shard_size,
        resume=args.resume,
        dry_run=args.dry_run,
        max_disk_fraction=args.max_disk_fraction,
        progress=None if args.quiet or args.dry_run else report_progress,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        if result.get("dry_run"):
            print(f"planned samples: {result['sample_count']}")
            print(f"planned curves: {result['curve_count']}")
            print(f"planned files: {result['total_file_count']}")
            print(f"planned shards: {result['shard_count']}")
            print(f"estimated storage: {result['estimated_output_gib']:.3f} GiB")
            print(f"free storage: {result['free_gib']:.3f} GiB")
            print(f"disk check: {'PASS' if result['disk_ok'] else 'FAIL'}")
        else:
            print(f"synthetic dataset generated: {result['sample_count']} samples")
            print(f"curves: {result['curve_count']}")
            print(f"shards: {result['shard_count']}")
            print(f"payload: {result['payload_bytes'] / 1024 ** 3:.3f} GiB")
            print(f"workers: {result['workers_used']}")
            print(f"elapsed: {result['elapsed_seconds']:.2f} s")
            print(f"digest: {result['dataset_digest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
