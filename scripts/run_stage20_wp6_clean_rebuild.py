#!/usr/bin/env python3
"""Run the Stage 20 WP6.4.5 clean CPU environment rebuild audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_clean_rebuild import (  # noqa: E402
    Stage20WP6CleanRebuildError,
    plan_wp6_4_5,
    run_wp6_4_5_audit,
)


def _progress(line: str) -> None:
    if not line:
        return
    interesting = (
        "verified ",
        "Collecting ",
        "Successfully installed",
        "Cloning into",
        "Building wheels",
        "Created wheel",
    )
    if any(marker in line for marker in interesting):
        print(f"[clean-rebuild] {line}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for the JSON report.",
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        help="Project-relative or absolute path for the Markdown report.",
    )
    parser.add_argument(
        "--profile",
        default="all-cpu",
        choices=("all-cpu",),
        help="Only the explicit CPU profile is accepted in WP6.4.5.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Number of independent clean rebuilds (minimum 2).",
    )
    parser.add_argument(
        "--python312",
        type=Path,
        help="Exact CPython 3.12.4 base interpreter, or set MATERIAL_AGENT_PYTHON312.",
    )
    parser.add_argument(
        "--python314",
        type=Path,
        help="Exact CPython 3.14.10 base interpreter, or set MATERIAL_AGENT_PYTHON314.",
    )
    parser.add_argument(
        "--temp-root",
        type=Path,
        help="Project-relative temporary root; removed after each rebuild round.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable pip cache and force fresh dependency downloads for both rounds.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the clean rebuilds. Without this flag, only print the plan.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the WP6.4.5 JSON and Markdown reports.",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        if not args.execute:
            plan = plan_wp6_4_5(
                args.root.expanduser().resolve(),
                profile=args.profile,
                rounds=args.rounds,
                python312=args.python312,
                python314=args.python314,
                no_cache=args.no_cache,
            )
            if args.as_json:
                print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            else:
                print(
                    f"status={plan['status']} profile={plan['profile']} "
                    f"rounds={plan['rounds']} gpu_profile={plan['gpu_profile']}"
                )
                print("network_required=true package_cache_disabled=true")
            return 0

        report = run_wp6_4_5_audit(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
            profile=args.profile,
            rounds=args.rounds,
            python312=args.python312,
            python314=args.python314,
            temp_root=args.temp_root,
            no_cache=args.no_cache,
            progress=_progress if args.verbose else None,
        )
    except (Stage20WP6CleanRebuildError, OSError, ValueError) as exc:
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
            f"wp6_4_complete={str(report.get('wp6_4_complete')).lower()} "
            f"clean_rebuild_match={str(report.get('clean_rebuild_match')).lower()} "
            f"gpu_profile={report.get('gpu_profile')} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        for label, path in (report.get("artifacts") or {}).items():
            print(f"{label}={path}")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
