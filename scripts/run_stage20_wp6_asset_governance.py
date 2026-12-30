#!/usr/bin/env python3
"""Run the Stage 20 WP6.3 model-asset governance plan."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_asset_governance import (  # noqa: E402
    Stage20WP6GovernanceError,
    run_stage20_wp6_asset_governance,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for WP6.3 detail JSON files.",
    )
    parser.add_argument(
        "--final-output-dir",
        type=Path,
        help="Directory for the governance matrix and Markdown report.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the six Stage 20 WP6.3 governance artifacts.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp6_asset_governance(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            final_output_dir=args.final_output_dir,
            overwrite=args.overwrite,
        )
    except (Stage20WP6GovernanceError, OSError, ValueError) as exc:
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
            f"wp6_3_plan_complete={str(report.get('wp6_3_plan_complete')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        summary = report.get("summary") or {}
        print(
            "external_symlinks="
            f"{summary.get('external_symlink_asset_count')} "
            "fallback_paths="
            f"{summary.get('fallback_path_asset_count')} "
            "missing_assets="
            f"{summary.get('missing_asset_count')}"
        )
        print(
            "license_subjects="
            f"{summary.get('license_review_subject_count')} "
            "license_verified="
            f"{summary.get('license_verified_count')} "
            "blocked_profiles="
            f"{summary.get('blocked_profile_count')}/{summary.get('profile_count')}"
        )
        for label, artifact in (report.get("artifacts") or {}).items():
            if isinstance(artifact, dict):
                print(f"{label}={artifact.get('path')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
