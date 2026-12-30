#!/usr/bin/env python3
"""Run Stage 16 material-alignment and cross-source comparison acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from materials_data_service.stage16_acceptance import (  # noqa: E402
    run_stage16_acceptance,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 16 report files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage16_acceptance(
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
        levels = report.get("acceptance_levels") or {}
        print(
            f"status={report.get('status')} ok={str(report.get('ok')).lower()} "
            f"science_verified={str(levels.get('science_entity_equivalence_verified')).lower()} "
            f"release_ready={str(levels.get('release_ready')).lower()}"
        )
        failed = report.get("failed_checks") or []
        if failed:
            print("failed_checks=" + ", ".join(str(item) for item in failed))
        comparison = (report.get("audit_summary") or {}).get(
            "cross_source_comparison", {}
        )
        print(
            f"matched_clusters={comparison.get('matched_cluster_count')} "
            f"comparison_count={comparison.get('comparison_count')} "
            f"comparison_status={comparison.get('status')}"
        )
    return 0 if report.get("ok") is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
