#!/usr/bin/env python3
"""Run the Stage 20 WP6.1-WP6.2 model and dependency audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_model_dependencies import (  # noqa: E402
    Stage20WP6Error,
    run_stage20_wp6_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for WP6.1/WP6.2 detail JSON files.",
    )
    parser.add_argument(
        "--final-output-dir",
        type=Path,
        help="Project-relative or absolute directory for inventories and Markdown reports.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the seven Stage 20 WP6 audit artifacts.",
    )
    parser.add_argument(
        "--skip-content-hash",
        action="store_true",
        help="Skip reading large model weights; the report is marked fingerprint-incomplete.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp6_audit(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            final_output_dir=args.final_output_dir,
            overwrite=args.overwrite,
            hash_content=not args.skip_content_hash,
        )
    except (Stage20WP6Error, OSError, ValueError) as exc:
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
            f"status={report.get('status')} "
            f"wp6_audit_complete={str(report.get('wp6_audit_complete')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        summary = report.get("summary") or {}
        print(
            "manifest_assets="
            f"{summary.get('existing_manifest_asset_count')}/"
            f"{summary.get('manifest_asset_count')}"
        )
        print(
            "content_fingerprints="
            f"{summary.get('content_fingerprint_count')}/"
            f"{summary.get('existing_manifest_asset_count')}"
        )
        print(
            "missing_assets="
            f"{summary.get('missing_manifest_asset_count')} "
            "not_bundled_assets="
            f"{summary.get('not_bundled_asset_count')}"
        )
        print(
            "dependency_lock_present="
            f"{str(summary.get('dependency_lock_present')).lower()} "
            "undeclared_runtime_imports="
            f"{summary.get('undeclared_runtime_import_count')}"
        )
        print(f"blockers={len(report.get('blockers') or [])}")
        for label, artifact in (report.get("artifacts") or {}).items():
            if isinstance(artifact, dict):
                print(f"{label}={artifact.get('path')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
