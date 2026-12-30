#!/usr/bin/env python3
"""Organize manually downloaded external data into isolated stage 9.2.2 staging."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.external_staging import (  # noqa: E402
    REGISTRY_SNAPSHOT_REL,
    REPORT_REL,
    STAGING_REL,
    run_stage9_2_2,
)


def _print_result(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    print(
        f"phase={payload.get('phase')} status={payload.get('status')} "
        f"ok={str(payload.get('ok')).lower()} "
        f"downloads_performed={str(payload.get('downloads_performed')).lower()} "
        f"training_started={str(payload.get('training_started')).lower()}"
    )
    if payload.get("staged_row_counts"):
        counts = payload["staged_row_counts"]
        print(
            "BatteryMaterials rows: "
            f"papers={counts.get('papers')} "
            f"samples={counts.get('samples')} "
            f"curves={counts.get('curves')}"
        )
    if payload.get("staged_dir"):
        print(f"staged_dir={payload['staged_dir']}")
    if payload.get("report_dir"):
        print(f"report_dir={payload['report_dir']}")
    if payload.get("registry_snapshot"):
        print(f"registry_snapshot={payload['registry_snapshot']}")
    if payload.get("error"):
        print(f"error: {payload['error']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--staging-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--registry-snapshot", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated stage 9.2.2 isolated outputs.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    kwargs: dict[str, Any] = {"overwrite": args.overwrite}
    if args.raw_root is not None:
        kwargs["raw_root"] = args.raw_root.expanduser().resolve()
    if args.staging_root is not None:
        kwargs["staging_root"] = args.staging_root.expanduser().resolve()
    else:
        kwargs["staging_root"] = root / STAGING_REL
    if args.output_dir is not None:
        kwargs["output_dir"] = args.output_dir.expanduser().resolve()
    else:
        kwargs["output_dir"] = root / REPORT_REL
    if args.registry_snapshot is not None:
        kwargs["registry_snapshot_path"] = args.registry_snapshot.expanduser().resolve()
    else:
        kwargs["registry_snapshot_path"] = root / REGISTRY_SNAPSHOT_REL

    try:
        result = run_stage9_2_2(root, **kwargs)
    except Exception as exc:  # The CLI reports a structured failure without hiding it.
        payload = {
            "ok": False,
            "phase": "9.2.2",
            "status": "failed",
            "downloads_performed": False,
            "training_started": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        _print_result(payload, as_json=args.as_json)
        return 1

    _print_result(result, as_json=args.as_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
