#!/usr/bin/env python3
"""Run the Stage 20 WP5 external materials-data access audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp5_data_access import (  # noqa: E402
    Stage20WP5DataAccessError,
    run_stage20_wp5_data_access_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for WP5.1-WP5.3 JSON artifacts.",
    )
    parser.add_argument(
        "--final-output-dir",
        type=Path,
        help="Project-relative or absolute directory for the access matrix and Markdown report.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the five Stage 20 WP5 audit artifacts.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp5_data_access_audit(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            final_output_dir=args.final_output_dir,
            overwrite=args.overwrite,
        )
    except (Stage20WP5DataAccessError, OSError, ValueError) as exc:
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
        state = report.get("production_access_state") or {}
        print(
            f"status={report.get('status')} "
            f"wp5_audit_complete={str(report.get('wp5_audit_complete')).lower()} "
            f"wp5_1_ok={str(report.get('wp5_1_ok')).lower()} "
            f"wp5_2_ok={str(report.get('wp5_2_ok')).lower()} "
            f"matrix_ok={str(report.get('matrix_ok')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        print(
            "production_approved_sources="
            + (",".join(state.get("production_approved_sources") or []) or "none")
        )
        print(
            "external_exposure_approved_sources="
            + (",".join(state.get("external_exposure_approved_sources") or []) or "none")
        )
        print(f"blockers={len(report.get('blockers') or [])}")
        for label, artifact in (report.get("artifacts") or {}).items():
            if isinstance(artifact, dict):
                print(f"{label}={artifact.get('path')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
