#!/usr/bin/env python3
"""Run the Stage 20 WP6.6.0 blocker decomposition and baseline builder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_6_baseline import (  # noqa: E402
    Stage20WP6_6BaselineError,
    run_stage20_wp6_6_baseline,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for WP6.6.0 JSON evidence.",
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        help="Project-relative or absolute path for the WP6.6.0 Markdown report.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the three WP6.6.0 baseline artifacts.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp6_6_baseline(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
        )
    except (Stage20WP6_6BaselineError, OSError, ValueError) as exc:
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
        summary = report.get("baseline_summary") or {}
        print(
            f"status={report.get('status')} "
            f"ok={str(report.get('ok')).lower()} "
            f"wp6_6_0_baseline_complete="
            f"{str(report.get('wp6_6_0_baseline_complete')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        print(
            f"blockers={summary.get('blocker_count')} "
            f"formal={summary.get('formal_release_blocking_count')} "
            f"core_agent={summary.get('core_agent_blocking_count')} "
            f"mandatory={summary.get('mandatory_blocker_count')} "
            f"failed_checks={len(report.get('failed_checks') or [])}"
        )
        for label, path in (report.get("artifacts") or {}).items():
            print(f"{label}={path}")

    return 0 if report.get("wp6_6_0_baseline_complete") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
