#!/usr/bin/env python3
"""Run or verify the WP10.11 BandGap ablation and generalization audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.bandgap_ablation_generalization import (  # noqa: E402
    BandGapAblationError,
    run_wp10_11_bandgap_ablation_generalization,
    verify_wp10_11_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        help="new WP10.11 audit directory, or existing directory with --verify",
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
            result = verify_wp10_11_audit(args.project_root, args.audit_dir)
            ok = bool(result.get("verified"))
        else:
            result = run_wp10_11_bandgap_ablation_generalization(
                args.project_root,
                args.audit_dir,
            )
            ok = bool(result.get("verification", {}).get("verified"))
    except (BandGapAblationError, FileExistsError, ValueError) as exc:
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
                "WP10.11 verification passed: "
                f"{result.get('artifact_hashes_checked')} artifact hashes checked."
            )
        else:
            print(f"Audit directory: {result.get('audit_dir')}")
            print(f"WP10.11 audit complete: {result.get('wp10_11_audit_complete')}")
            print(f"WP10.11 execution complete: {result.get('wp10_11_execution_complete')}")
            print(f"Ablation executed: {result.get('ablation_executed')}")
            print(f"Generalization verified: {result.get('generalization_verified')}")
            print(f"Decision: {result.get('decision')}")
            print(f"Training authorized: {result.get('training_authorized')}")
            print(f"Release ready: {result.get('release_ready')}")
    else:
        print(result.get("error") or "WP10.11 verification failed")
        for error in result.get("errors", []):
            print(f"- {error}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
