#!/usr/bin/env python3
"""Run or verify the WP10.10 BandGap dual-route readiness audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.bandgap_dual_route_readiness import (  # noqa: E402
    BandGapDualRouteError,
    run_wp10_10_bandgap_dual_route,
    verify_wp10_10_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        help="new WP10.10 artifact directory, or existing directory with --verify",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify an existing audit directory without modifying it",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        if args.verify:
            if args.audit_dir is None:
                parser.error("--verify requires --audit-dir")
            result = verify_wp10_10_audit(args.project_root, args.audit_dir)
            ok = bool(result.get("verified"))
        else:
            result = run_wp10_10_bandgap_dual_route(
                args.project_root,
                args.audit_dir,
            )
            ok = bool(result.get("verification", {}).get("verified"))
    except (BandGapDualRouteError, FileExistsError, ValueError) as exc:
        result = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        ok = False
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    elif ok:
        if args.verify:
            print(
                "WP10.10 verification passed: "
                f"{result.get('artifact_hashes_checked')} artifact hashes checked."
            )
        else:
            print(f"Audit directory: {result.get('audit_dir')}")
            print(f"WP10.10 audit complete: {result.get('wp10_10_audit_complete')}")
            print(f"Training state: {result.get('training_readiness_state')}")
            print(f"Structure model state: {result.get('structure_model_state')}")
            print(f"Training authorized: {result.get('training_authorized')}")
            print(f"Verified structure pairings: {result.get('verified_structure_pairing_count')}")
            print(f"Candidate training records: {result.get('candidate_training_record_count')}")
            print(f"Release ready: {result.get('release_ready')}")
    else:
        print(result.get("error") or "WP10.10 verification failed")
        for error in result.get("errors", []):
            print(f"- {error}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
