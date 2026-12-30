#!/usr/bin/env python3
"""Run or verify the WP10.9 BandGap data-governance audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.bandgap_data_governance import (  # noqa: E402
    BandGapGovernanceError,
    run_wp10_9_bandgap_governance,
    verify_wp10_9_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        help="WP10.9 artifact directory (created when omitted)",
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
            result = verify_wp10_9_audit(args.project_root, args.audit_dir)
            ok = bool(result.get("verified"))
        else:
            result = run_wp10_9_bandgap_governance(
                args.project_root, args.audit_dir
            )
            ok = bool(result.get("verification", {}).get("verified"))
    except (BandGapGovernanceError, FileExistsError, ValueError) as exc:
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
                "WP10.9 verification passed: "
                f"{result.get('artifact_hashes_checked')} artifact hashes checked."
            )
        else:
            summary = result.get("summary") or {}
            print(f"Audit directory: {result.get('audit_dir')}")
            print(f"WP10.9 audit complete: {result.get('wp10_9_audit_complete')}")
            print(f"Training state: {result.get('training_readiness_state')}")
            print(f"Training authorized: {result.get('training_authorized')}")
            print(f"Release ready: {result.get('release_ready')}")
            print(f"Labels above 8 eV: {summary.get('labels_above_8_ev')}")
            print(f"Verified structure pairings: {summary.get('verified_structure_pairings')}")
    else:
        print(result.get("error") or "WP10.9 verification failed")
        for error in result.get("errors", []):
            print(f"- {error}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
