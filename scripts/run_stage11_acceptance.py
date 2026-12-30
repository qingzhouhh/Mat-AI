#!/usr/bin/env python3
"""Run Stage 11 workflow and task-evaluation acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.workflows.acceptance import run_stage11_acceptance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/reports/stage11",
    )
    parser.add_argument(
        "--skip-live-local",
        action="store_true",
        help="Validate contracts only; do not execute local deterministic tools.",
    )
    parser.add_argument(
        "--require-verified",
        action="store_true",
        help="Return non-zero unless every live workflow requirement is verified.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = run_stage11_acceptance(
        args.root,
        output_dir=args.output_dir,
        live_local=not args.skip_live_local,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print(
            f"status={report.get('status')} ok={report.get('ok')} "
            f"release_ready={report.get('release_ready')} reports={args.output_dir}"
        )
        for item in report.get("requirements") or []:
            print(f"{str(item.get('status')):>21} {item.get('id')}: {item.get('detail')}")
    ok = bool(report.get("ok"))
    if args.require_verified:
        ok = ok and report.get("status") == "verified"
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
