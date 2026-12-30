#!/usr/bin/env python3
"""Run the WP4.2 isolated V2 -> V1 rollback execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp4_executor import (  # noqa: E402
    DEFAULT_EXECUTION_REPORT_REL,
    Stage20WP4ExecutionError,
    run_stage20_wp4_rollback_execution,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--isolation-manifest",
        type=Path,
        default=Path("data/runtime/wp4/isolation_manifest.json"),
    )
    parser.add_argument("--previous-stable-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXECUTION_REPORT_REL)
    parser.add_argument(
        "--result-output",
        type=Path,
        help="Optional JSON file for the preflight/execution result summary.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        root = args.root.expanduser().resolve()
        result_output = (
            args.result_output.expanduser().resolve()
            if args.result_output is not None
            else None
        )
        if result_output is not None:
            result_output.relative_to(root)
            if result_output.exists():
                raise Stage20WP4ExecutionError("result_output_already_exists")
        report = run_stage20_wp4_rollback_execution(
            root,
            isolation_manifest=args.isolation_manifest,
            previous_stable_manifest=args.previous_stable_manifest,
            output_path=args.output,
        )
        if result_output is not None:
            result_output.parent.mkdir(parents=True, exist_ok=True)
            result_output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    except (Stage20WP4ExecutionError, OSError, ValueError) as exc:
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
            f"executed={str(report.get('executed')).lower()} "
            f"actual_rollback_verified={str(report.get('actual_rollback_verified')).lower()} "
            f"production_state_modified={str(report.get('production_state_modified')).lower()}"
        )
        blockers = report.get("blockers") or []
        if blockers:
            print(f"blockers={len(blockers)}")
            for blocker in blockers:
                print(f"- {blocker}")
        if report.get("execution_report"):
            print(f"execution_report={report['execution_report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
