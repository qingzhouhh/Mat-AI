#!/usr/bin/env python3
"""Evaluate predictions against one layer of the frozen WP9.2 benchmark.

The evaluator keeps claim ceilings explicit: Synthetic results use generator-domain
accuracy, External results are agreement only, and Real-world checks are consistency
or heuristic only.  Missing predictions and abstentions never become correct answers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.reference_benchmarks import (
    DEFAULT_BENCHMARK_REL,
    assess_g7_readiness,
    evaluate_consistency_reports,
    evaluate_external_benchmark,
    evaluate_synthetic_benchmark,
    validate_frozen_benchmark,
)


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--benchmark-root", default=str(DEFAULT_BENCHMARK_REL))
    parser.add_argument(
        "--layer",
        choices=("all", "synthetic", "external", "consistency", "g7"),
        default="all",
    )
    parser.add_argument("--predictions", help="JSONL predictions for synthetic/external or JSON consistency reports")
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()
    root = Path(args.project_root).expanduser().resolve()
    benchmark = Path(args.benchmark_root)
    benchmark = benchmark if benchmark.is_absolute() else root / benchmark
    predictions_path = Path(args.predictions).expanduser().resolve() if args.predictions else None

    freeze = validate_frozen_benchmark(benchmark, project_root=root)
    result: dict[str, Any] = {
        "benchmark_root": str(benchmark),
        "freeze_validation": freeze,
        "note": (
            "This command evaluates supplied predictions only. It does not promote benchmark "
            "construction to scientific validation or G7 approval."
        ),
    }
    if args.layer in {"all", "synthetic"}:
        result["synthetic"] = evaluate_synthetic_benchmark(benchmark, predictions_path)
    if args.layer in {"all", "external"}:
        result["external"] = evaluate_external_benchmark(benchmark, predictions_path)
    if args.layer in {"all", "consistency"}:
        records: list[dict[str, Any]] = []
        if predictions_path and predictions_path.is_file():
            text = predictions_path.read_text(encoding="utf-8")
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = [json.loads(line) for line in text.splitlines() if line.strip()]
            if isinstance(payload, list):
                records = [item for item in payload if isinstance(item, dict)]
            elif isinstance(payload, dict) and isinstance(payload.get("records"), list):
                records = [item for item in payload["records"] if isinstance(item, dict)]
        result["consistency"] = evaluate_consistency_reports(records)
    if args.layer in {"all", "g7"}:
        result["g7_assessment"] = assess_g7_readiness(benchmark, project_root=root)

    if args.output:
        _write_report(Path(args.output).expanduser().resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if freeze["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
