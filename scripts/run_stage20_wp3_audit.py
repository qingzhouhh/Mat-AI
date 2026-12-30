#!/usr/bin/env python3
"""Run the Stage 20 WP3 Stage 8 gate-closure audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_stage8_gate_closure import (  # noqa: E402
    Stage20GateClosureError,
    run_stage20_wp3_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the four Stage 20 WP3 gate-closure outputs.",
    )
    parser.add_argument(
        "--independent-holdout-manifest",
        type=Path,
        help="Project-relative or absolute path to an independent Holdout Manifest.",
    )
    parser.add_argument(
        "--independent-holdout-report",
        type=Path,
        help="Project-relative or absolute path to the independent Holdout evaluation report.",
    )
    parser.add_argument(
        "--wp4-rollback-report",
        type=Path,
        help="Path to the WP4 isolated real-rollback verification report.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp3_audit(
            args.root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
            independent_holdout_manifest=args.independent_holdout_manifest,
            independent_holdout_report=args.independent_holdout_report,
            wp4_rollback_report=args.wp4_rollback_report,
        )
    except (Stage20GateClosureError, OSError, ValueError) as exc:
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
        overview = report["summary"]
        print(
            f"status={report.get('status')} ok={str(report.get('ok')).lower()} "
            f"wp3_completed={str(report.get('wp3_completed')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        print(
            f"gates={overview['gate_count']} "
            f"verified={overview['verified_gate_count']} "
            f"open={overview['open_gate_count']} "
            f"open_gate_ids={','.join(overview['open_gate_ids']) or 'none'}"
        )
        for gate_id, gate in report["gates"].items():
            print(
                f"gate={gate_id} status={gate.get('status')} "
                f"can_close={str(gate.get('can_close_gate')).lower()} "
                f"blockers={len(gate.get('blocking_findings') or [])}"
            )
        for label, output in (report.get("outputs") or {}).items():
            print(f"{label}={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
