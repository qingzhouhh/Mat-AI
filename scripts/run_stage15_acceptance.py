#!/usr/bin/env python3
"""Run Stage 15 structural acceptance for paper experiment data graphs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.paper_stage15_acceptance import run_stage15_acceptance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 15 report files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage15_acceptance(
            args.root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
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
        print(
            f"status={report.get('status')} ok={str(report.get('ok')).lower()} "
            f"science_verified={str((report.get('acceptance_levels') or {}).get('science_verified')).lower()}"
        )
        failed = report.get("failed_checks") or []
        if failed:
            print("failed_checks=" + ", ".join(str(item) for item in failed))
        summary = report.get("real_audit_summary") or {}
        print(
            f"papers={summary.get('papers_parsed')} "
            f"traceability={summary.get('source_traceability_ratio')} "
            f"missing_refs={summary.get('missing_evidence_refs')} "
            f"abs_paths={summary.get('absolute_path_violations')}"
        )
    return 0 if report.get("ok") is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
