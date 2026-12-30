#!/usr/bin/env python3
"""Run Stage 9.3 local materials-data service acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from materials_data_service.acceptance import run_stage9_3  # noqa: E402


def _print_result(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    print(
        f"phase={payload.get('phase')} status={payload.get('status')} "
        f"ok={str(payload.get('ok')).lower()} "
        f"service_ready={str(payload.get('service_ready')).lower()} "
        f"release_ready={str(payload.get('release_ready')).lower()}"
    )
    failed = payload.get("failed_checks") or []
    if failed:
        print("failed_checks=" + ", ".join(str(item) for item in failed))
    probe = payload.get("query_probe") or {}
    print(
        "probes: "
        f"mp={probe.get('materials_project_id')} "
        f"jarvis={probe.get('jarvis_id')} "
        f"starrydata2={probe.get('starrydata2_material_id')} "
        f"comparison={probe.get('comparison_status')}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 9.3 report files.",
    )
    parser.add_argument(
        "--no-index-cache",
        action="store_true",
        help="Do not create derived SQLite query caches.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        payload = run_stage9_3(
            args.project_root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
            use_index_cache=not args.no_index_cache,
        )
    except Exception as exc:
        payload = {
            "phase": "9.3",
            "status": "failed",
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        _print_result(payload, as_json=args.as_json)
        return 1
    _print_result(payload, as_json=args.as_json)
    return 0 if payload.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
