#!/usr/bin/env python3
"""Run Stage 14 local materials-data Agent/MCP acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from materials_data_service.stage14_acceptance import (  # noqa: E402
    run_stage14_acceptance,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 14 report files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage14_acceptance(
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
            f"release_ready={str((report.get('flags') or {}).get('release_ready')).lower()}"
        )
        failed = report.get("failed_checks") or []
        if failed:
            print("failed_checks=" + ", ".join(str(item) for item in failed))
        e2e = report.get("agent_e2e") or {}
        for source, item in e2e.items():
            print(
                f"{source}: tools={item.get('tools_executed')} "
                f"statuses={item.get('envelope_statuses')} "
                f"trace_events={item.get('trace_event_count')}"
            )
    return 0 if report.get("ok") is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
