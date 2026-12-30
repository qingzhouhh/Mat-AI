#!/usr/bin/env python3
"""Build and freeze the WP9.2 three-layer independent reference benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.reference_benchmarks import (
    DEFAULT_BENCHMARK_REL,
    REFERENCE_EXTERNAL_MIN_RECORDS,
    REFERENCE_SYNTHETIC_ROOT_SEED,
    REFERENCE_SYNTHETIC_VARIANTS_PER_SCENARIO,
    build_reference_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--output", default=str(DEFAULT_BENCHMARK_REL))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--variants-per-scenario",
        type=int,
        default=REFERENCE_SYNTHETIC_VARIANTS_PER_SCENARIO,
    )
    parser.add_argument(
        "--records-per-source",
        type=int,
        default=REFERENCE_EXTERNAL_MIN_RECORDS,
    )
    parser.add_argument("--seed", type=int, default=REFERENCE_SYNTHETIC_ROOT_SEED)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = build_reference_benchmark(
        project_root=args.project_root,
        benchmark_root=args.output,
        overwrite=args.overwrite,
        variants_per_scenario=args.variants_per_scenario,
        records_per_source=args.records_per_source,
        root_seed=args.seed,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"benchmark_root={result['benchmark_root']}")
        print(f"ok={result['ok']}")
        print(f"synthetic_samples={result['synthetic']['samples']}")
        print(f"external_records={sum(result['external'].values())}")
        print(f"freeze_sha256={result['freeze_sha256']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
