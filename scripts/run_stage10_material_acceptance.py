#!/usr/bin/env python3
"""Run the Stage 10 material-model capability acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_services.stage10_material import (  # noqa: E402
    run_stage10_material_acceptance,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--skip-reproducible-training",
        action="store_true",
        help="Evaluate the frozen model without running the isolated retraining check.",
    )
    parser.add_argument(
        "--require-verified",
        action="store_true",
        help=(
            "Return non-zero unless the local material-model capability passes "
            "its verification boundary."
        ),
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage10_material_acceptance(
            args.root,
            output_dir=args.output_dir,
            verify_reproducible_training=not args.skip_reproducible_training,
        )
    except Exception as exc:
        report = {
            "status": "failed",
            "ok": False,
            "release_ready": False,
            "error_type": type(exc).__name__,
            "message": "Stage 10 material-model acceptance failed before completion.",
        }

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print(
            f"status={report.get('status')} ok={report.get('ok')} "
            f"verified_task={report.get('verified_material_task')} "
            f"stage10_fully_complete={report.get('stage10_fully_complete')} "
            f"release_ready={report.get('release_ready')}"
        )
        for item in report.get("requirements") or []:
            print(f"{str(item.get('status')):>23} {item.get('id')}: {item.get('detail')}")
        if report.get("error_type"):
            print(
                f"error={report.get('error_type')}: {report.get('message')}"
            )

    ok = bool(report.get("ok"))
    if args.require_verified:
        ok = ok and report.get("status") in {
            "verified",
            "verified_with_access_boundary",
        }
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
