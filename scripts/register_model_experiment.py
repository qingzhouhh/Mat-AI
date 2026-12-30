#!/usr/bin/env python3
"""Create and append an immutable model experiment record."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    read_json,
    write_json,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError  # noqa: E402
from matcurvs_patch.model_optimization.registry import (  # noqa: E402
    append_experiment_record,
    build_experiment_record,
    validate_experiment_registry,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--training-script", required=True)
    parser.add_argument("--training-command", required=True)
    parser.add_argument("--dataset-usage-snapshot", type=Path, required=True)
    parser.add_argument("--synthetic-usage-snapshot", type=Path)
    parser.add_argument("--evaluation-report", type=Path, required=True)
    parser.add_argument("--promotion-decision", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--record-output", type=Path)
    parser.add_argument("--created-at")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        record = build_experiment_record(
            experiment_id=args.experiment_id,
            task=args.task,
            model_id=args.model_id,
            model_config=read_json(args.model_config),
            training_script=args.training_script,
            training_command=args.training_command,
            dataset_usage_snapshot=read_json(args.dataset_usage_snapshot),
            synthetic_usage_snapshot=(
                read_json(args.synthetic_usage_snapshot)
                if args.synthetic_usage_snapshot
                else None
            ),
            evaluation_report=read_json(args.evaluation_report),
            promotion_decision=read_json(args.promotion_decision),
            checkpoint=args.checkpoint,
            created_at=args.created_at,
        )
        result = append_experiment_record(args.registry, record)
        if args.record_output:
            write_json(args.record_output, record)
        registry_validation = validate_experiment_registry(args.registry)
        if not registry_validation["ok"]:
            raise ModelOptimizationError(
                "experiment_registry_invalid",
                json.dumps(registry_validation, ensure_ascii=False),
            )
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "experiment_registration_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    payload = {**result, "record_digest": record["record_digest"]}
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"registered {record['experiment_id']} appended={result['appended']} "
            f"digest={record['record_digest']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
