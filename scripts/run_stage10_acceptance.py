#!/usr/bin/env python3
"""Freeze the MatCurvs baseline and audit governed model promotion evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage10_acceptance import (  # noqa: E402
    run_stage10_acceptance,
    write_stage10_reports,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "reports" / "stage10")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--baseline-config", type=Path)
    parser.add_argument("--skip-model-hashes", action="store_true")
    parser.add_argument("--require-release-ready", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = run_stage10_acceptance(
        args.root,
        verify_model_hashes=not args.skip_model_hashes,
        protocol_path=args.protocol,
        baseline_config_path=args.baseline_config,
    )
    written = write_stage10_reports(report, args.output_dir)
    report["written_files"] = written
    write_stage10_reports(report, args.output_dir)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"status={report.get('status')} ok={report.get('ok')} "
            f"release_ready={report.get('release_ready')} reports={args.output_dir}"
        )
        for item in report.get("requirements") or []:
            print(f"{str(item.get('status')):>21} {item.get('id')}: {item.get('detail')}")
    ok = bool(report.get("ok"))
    if args.require_release_ready:
        ok = ok and bool(report.get("release_ready"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
