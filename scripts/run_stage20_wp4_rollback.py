#!/usr/bin/env python3
"""Run the Stage 20 WP4 isolated real-rollback audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp4_rollback import (  # noqa: E402
    Stage20WP4RollbackError,
    run_stage20_wp4_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the WP4 readiness, audit and contract outputs.",
    )
    parser.add_argument(
        "--previous-stable-manifest",
        type=Path,
        help="Previous V1 Release Manifest. Defaults to the current manifest rollback target.",
    )
    parser.add_argument(
        "--isolation-manifest",
        type=Path,
        help="JSON describing the isolated root, ports and data directories.",
    )
    parser.add_argument(
        "--execution-report",
        type=Path,
        help="JSON emitted by the isolated V2 -> V1 rollback harness.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp4_audit(
            args.root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
            previous_stable_manifest=args.previous_stable_manifest,
            isolation_manifest=args.isolation_manifest,
            execution_report=args.execution_report,
        )
    except (Stage20WP4RollbackError, OSError, ValueError) as exc:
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
            f"status={report.get('status')} ok={str(report.get('ok')).lower()} "
            f"wp4_completed={str(report.get('wp4_completed')).lower()} "
            f"actual_rollback_verified={str(report.get('actual_rollback_verified')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        blockers = report.get("blocking_findings") or []
        print(f"blockers={len(blockers)}")
        for code in blockers:
            print(f"- {code}")
        for label, output in (report.get("outputs") or {}).items():
            print(f"{label}={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
