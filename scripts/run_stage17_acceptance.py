#!/usr/bin/env python3
"""Run Stage 17 read-only MatCurvs governance and evaluation acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.stage17_acceptance import (  # noqa: E402
    run_stage17_acceptance,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-candidates", type=int, default=100)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 17 report files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage17_acceptance(
            args.root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
            max_candidates=args.max_candidates,
        )
    except Exception as exc:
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
        summary = report.get("summary") or {}
        levels = report.get("acceptance_levels") or {}
        print(
            f"status={report.get('status')} ok={str(report.get('ok')).lower()} "
            f"holdout_modified={str((report.get('flags') or {}).get('holdout_modified')).lower()} "
            f"image_level_ready={str(levels.get('image_level_evaluation_ready')).lower()} "
            f"release_ready={str(levels.get('release_ready')).lower()}"
        )
        print(
            f"baseline_badcases={summary.get('baseline_validation_badcases')} "
            f"candidate_badcases={summary.get('candidate_validation_badcases')} "
            f"starrydata2_candidates={summary.get('starrydata2_candidates')}"
        )
        failed = report.get("failed_checks") or []
        if failed:
            print("failed_checks=" + ", ".join(str(item) for item in failed))
    return 0 if report.get("ok") is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
