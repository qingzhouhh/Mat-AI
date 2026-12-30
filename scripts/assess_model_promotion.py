#!/usr/bin/env python3
"""Apply a task promotion gate to candidate and baseline evaluation reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import read_json, write_json  # noqa: E402
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError  # noqa: E402
from matcurvs_patch.model_optimization.promotion import (  # noqa: E402
    assess_promotion,
    load_promotion_policy,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        candidate = read_json(args.candidate_report)
        baseline = read_json(args.baseline_report)
        policy = load_promotion_policy(args.policy)
        decision = assess_promotion(candidate, baseline, policy)
        write_json(args.output, decision)
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "promotion_assessment_failed")
        result = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"decision={decision['decision']} promoted={decision['production_promoted']} "
            f"digest={decision['decision_digest']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
