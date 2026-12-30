#!/usr/bin/env python3
"""Audit local Materials Project and JARVIS assets for Stage 9.2.3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.external_data_audit import (  # noqa: E402
    JARVIS_EXPECTED_SELECTED_RECORDS,
    run_stage9_2_3,
)


def _print_result(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    summary = payload.get("summary") or {}
    print(
        f"phase={payload.get('phase')} status={payload.get('status')} "
        f"ok={str(payload.get('ok')).lower()} "
        f"downloads_performed={str(payload.get('downloads_performed')).lower()} "
        f"training_started={str(payload.get('training_started')).lower()}"
    )
    print(
        "counts: "
        f"raw_files={summary.get('raw_file_count')} "
        f"materials_project={summary.get('materials_project_summary_rows')} "
        f"jarvis={summary.get('jarvis_selected_rows')} "
        f"starrydata2={summary.get('starrydata2_battery_materials_rows')}"
    )
    failed = payload.get("failed_checks") or []
    if failed:
        print("failed_checks=" + ", ".join(str(item) for item in failed))
    if payload.get("registry_snapshot_path"):
        print(f"registry_snapshot={payload['registry_snapshot_path']}")
    if payload.get("error"):
        print(f"error: {payload['error']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--registry-snapshot", type=Path)
    parser.add_argument(
        "--expected-jarvis-records",
        type=int,
        default=JARVIS_EXPECTED_SELECTED_RECORDS,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 9.2.3 outputs.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    kwargs: dict[str, Any] = {
        "overwrite": args.overwrite,
        "expected_jarvis_records": args.expected_jarvis_records,
    }
    if args.raw_root is not None:
        kwargs["raw_root"] = args.raw_root.expanduser().resolve()
    if args.output_dir is not None:
        kwargs["output_dir"] = args.output_dir.expanduser().resolve()
    if args.registry_snapshot is not None:
        kwargs["registry_snapshot_path"] = args.registry_snapshot.expanduser().resolve()

    try:
        payload = run_stage9_2_3(root, **kwargs)
    except Exception as exc:  # CLI returns a structured error without hiding it.
        payload = {
            "phase": "9.2.3",
            "status": "failed",
            "ok": False,
            "downloads_performed": False,
            "training_started": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        _print_result(payload, as_json=args.as_json)
        return 1

    _print_result(payload, as_json=args.as_json)
    return 0 if payload.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
