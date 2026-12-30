#!/usr/bin/env python3
"""Execute the fixed 30-case Stage 11 research-task acceptance set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.workflows.task_acceptance import run_research_task_acceptance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/reports/stage11",
    )
    parser.add_argument(
        "--include-online",
        action="store_true",
        help="允许执行在线文献和 Materials Project 工具；仍需有效 API 配置。",
    )
    parser.add_argument(
        "--allow-confirmed-writes",
        action="store_true",
        help="仅对输入中 confirmed=true 的 ELN 写操作放行；默认禁止。",
    )
    parser.add_argument(
        "--require-verified",
        action="store_true",
        help="30 条全部为 executed_verified 时才返回 0。",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = run_research_task_acceptance(
        args.root,
        output_dir=args.output_dir,
        include_online=args.include_online,
        allow_confirmed_writes=args.allow_confirmed_writes,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        summary = report.get("summary") or {}
        print(
            f"status={report.get('status')} ok={report.get('ok')} "
            f"executed={summary.get('executed_case_count', 0)}/30 "
            f"verified={summary.get('verified_case_count', 0)} "
            f"blocked={summary.get('blocked_case_count', 0)} "
            f"release_ready={report.get('release_ready')}"
        )
        for item in report.get("requirements") or []:
            print(f"{str(item.get('status')):>10} {item.get('id')}: {item.get('detail')}")
        print(f"reports={args.output_dir}")

    ok = bool(report.get("ok"))
    if args.require_verified:
        ok = ok and report.get("status") == "verified"
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
