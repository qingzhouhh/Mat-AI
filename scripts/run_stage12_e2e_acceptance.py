#!/usr/bin/env python3
"""Run Stage 12 end-to-end material AI acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_services.e2e_acceptance import run_stage12_e2e_acceptance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/reports/stage12",
        help="Directory for the five Stage 12 end-to-end evidence files.",
    )
    parser.add_argument(
        "--api-base-url",
        default=None,
        help="Optional local API origin for read-only /health and /ready probes.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing Stage 12 end-to-end evidence files.",
    )
    parser.add_argument(
        "--require-all-tasks",
        action="store_true",
        help="Return non-zero unless all seven task acceptance checks pass.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage12_e2e_acceptance(
            args.root,
            output_dir=args.output_dir,
            api_base_url=args.api_base_url,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError) as exc:
        if args.as_json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        summary = report.get("summary") or {}
        print(
            f"status={report.get('status')} ok={report.get('ok')} "
            f"release_ready={report.get('release_ready')} "
            f"tasks={summary.get('accepted_task_count')}/{summary.get('task_count')} "
            f"reports={args.output_dir}"
        )
        for item in report.get("requirements") or []:
            print(f"{str(item.get('status')):>21} {item.get('id')}: {item.get('detail')}")

    ok = report.get("ok") is True
    if args.require_all_tasks:
        summary = report.get("summary") or {}
        ok = (
            ok
            and summary.get("task_count") == 7
            and summary.get("accepted_task_count") == 7
            and summary.get("failed_task_count") == 0
        )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
