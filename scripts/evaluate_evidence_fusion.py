#!/usr/bin/env python3
"""Audit Evidence Fusion candidate data before Holdout evaluation or promotion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import write_json  # noqa: E402
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError  # noqa: E402
from matcurvs_patch.model_optimization.evidence_fusion import (  # noqa: E402
    audit_governed_evidence_candidates,
    build_evidence_fusion_availability_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "data" / "governance" / "matcurvs_l1_stage4_v1",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=(
            ROOT
            / "data"
            / "model_datasets"
            / "evidence_fusion_v3"
            / "train_candidates.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    try:
        audit, _payload, snapshot = audit_governed_evidence_candidates(
            args.dataset_dir,
            args.candidates,
        )
        report = build_evidence_fusion_availability_report(
            audit=audit,
            snapshot=snapshot,
            command=shlex.join(sys.argv),
            seed=args.seed,
        )
        write_json(args.output, report)
    except (OSError, ValueError, json.JSONDecodeError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "evidence_fusion_evaluation_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    result = {
        "ok": True,
        "evaluation_id": report["evaluation_id"],
        "task_status": report["tasks"]["evidence_fusion"]["status"],
        "eligible_for_training": audit["eligible_for_training"],
        "eligible_for_holdout_evaluation": audit["eligible_for_holdout_evaluation"],
        "decision": audit["decision"],
        "blocking_findings": audit["blocking_findings"],
        "coverage_by_split": audit["coverage_by_split"],
        "output": str(args.output),
    }
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"audited {report['evaluation_id']} | status={result['task_status']} "
            f"decision={result['decision']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
