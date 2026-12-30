#!/usr/bin/env python3
"""Run or verify the WP10.12 BandGap candidate acceptance audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.bandgap_candidate_acceptance import (  # noqa: E402
    BandGapCandidateAcceptanceError,
    run_wp10_12_bandgap_candidate_acceptance,
    verify_wp10_12_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        help="new WP10.12 audit directory, or existing directory with --verify",
    )
    parser.add_argument(
        "--wp10-11-audit-dir",
        type=Path,
        help="frozen WP10.11 audit directory; defaults to the latest matching directory",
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
            result = verify_wp10_12_audit(args.project_root, args.audit_dir)
            ok = bool(result.get("verified"))
        else:
            result = run_wp10_12_bandgap_candidate_acceptance(
                args.project_root,
                audit_dir=args.audit_dir,
                wp10_11_audit_dir=args.wp10_11_audit_dir,
            )
            ok = bool(result.get("verification", {}).get("verified"))
    except (
        BandGapCandidateAcceptanceError,
        FileExistsError,
        ValueError,
    ) as exc:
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
                "WP10.12 verification passed: "
                f"{result.get('artifact_hashes_checked')} artifact hashes checked."
            )
        else:
            print(f"Audit directory: {result.get('audit_dir')}")
            print(f"WP10.12 audit complete: {result.get('wp10_12_audit_complete')}")
            print(f"G9 candidate acceptance passed: {result.get('g9_candidate_acceptance_passed')}")
            print(f"Candidate promoted: {result.get('candidate_promoted')}")
            print(f"Decision: {result.get('decision')}")
            print(f"Baseline retained: {result.get('baseline_retained')}")
            print(f"Release ready: {result.get('release_ready')}")
    else:
        print(result.get("error") or "WP10.12 verification failed")
        for error in result.get("errors", []):
            print(f"- {error}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
