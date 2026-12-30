#!/usr/bin/env python3
"""Run the Stage 19 release-gate, rollback, and model-extension audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage19_acceptance import (  # noqa: E402
    run_stage19_acceptance,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 19 report files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage19_acceptance(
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
        summary = report.get("summary") or {}
        levels = report.get("acceptance_levels") or {}
        stage8 = report.get("stage8") or {}
        print(
            f"status={report.get('status')} ok={str(report.get('ok')).lower()} "
            f"gates={summary.get('release_gate_count')} "
            f"release_bound_gates={summary.get('release_ready_gate_count')} "
            f"release_ready={str(levels.get('release_ready')).lower()} "
            f"formal_manifest={str(levels.get('formal_release_manifest_verified')).lower()} "
            f"actual_rollback={str(levels.get('actual_rollback_verified')).lower()}"
        )
        print(
            f"stage8_status={stage8.get('stage8_status')} "
            f"stage8_pending={','.join(stage8.get('pending_requirements') or []) or 'none'}"
        )
        failed = report.get("failed_checks") or []
        if failed:
            print("failed_checks=" + ", ".join(str(item) for item in failed))
    return 0 if report.get("ok") is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
