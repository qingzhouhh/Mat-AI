#!/usr/bin/env python3
"""Run Stage 12 independent material AI service acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_services.acceptance import run_stage12_acceptance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/reports/stage12",
    )
    parser.add_argument(
        "--require-live-models",
        action="store_true",
        help="Return non-zero unless MLIP and all live model gates pass.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = run_stage12_acceptance(
        args.root,
        output_dir=args.output_dir,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print(
            f"status={report.get('status')} ok={report.get('ok')} "
            f"release_ready={report.get('release_ready')} reports={args.output_dir}"
        )
        for item in report.get("requirements") or []:
            print(f"{str(item.get('status')):>21} {item.get('id')}: {item.get('detail')}")
    ok = bool(report.get("ok"))
    if args.require_live_models:
        ok = ok and bool(report.get("release_ready"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
