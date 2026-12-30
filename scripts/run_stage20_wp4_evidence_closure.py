#!/usr/bin/env python3
"""Validate WP4 rollback evidence and optionally hand it to WP3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp4_evidence_closure import (  # noqa: E402
    Stage20WP4EvidenceClosureError,
    run_stage20_wp4_evidence_closure,
)
from matcurvs_patch.runtime.stage20_wp4_executor import (  # noqa: E402
    DEFAULT_EXECUTION_REPORT_REL,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--execution-report",
        type=Path,
        default=DEFAULT_EXECUTION_REPORT_REL,
    )
    parser.add_argument(
        "--isolation-manifest",
        type=Path,
        default=Path("data/runtime/wp4/isolation_manifest.json"),
    )
    parser.add_argument("--previous-stable-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-wp3", action="store_true")
    parser.add_argument("--wp3-output-dir", type=Path)
    parser.add_argument("--independent-holdout-manifest", type=Path)
    parser.add_argument("--independent-holdout-report", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp4_evidence_closure(
            args.root.expanduser().resolve(),
            execution_report=args.execution_report,
            isolation_manifest=args.isolation_manifest,
            previous_stable_manifest=args.previous_stable_manifest,
            output_dir=args.output_dir,
            run_wp3=args.run_wp3,
            wp3_output_dir=args.wp3_output_dir,
            independent_holdout_manifest=args.independent_holdout_manifest,
            independent_holdout_report=args.independent_holdout_report,
        )
    except (Stage20WP4EvidenceClosureError, OSError, ValueError) as exc:
        payload = {
            "ok": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(payload["error"], file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"status={report.get('status')} "
            f"wp4_verified={str(report.get('wp4_verified')).lower()} "
            f"wp3_audited={str(report.get('wp3_audited')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        blockers = report.get("blockers") or []
        if blockers:
            print(f"blockers={len(blockers)}")
            for blocker in blockers:
                print(f"- {blocker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
