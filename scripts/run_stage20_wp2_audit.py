#!/usr/bin/env python3
"""Build the Stage 20 WP2 non-official release-candidate asset binding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_release_candidate import (  # noqa: E402
    DEFAULT_MAX_AUTO_HASH_BYTES,
    Stage20ReleaseCandidateError,
    run_stage20_wp2_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the three Stage 20 WP2 output files.",
    )
    parser.add_argument(
        "--hash-large-files",
        action="store_true",
        help="Recompute SHA-256 for model and data files larger than the automatic limit.",
    )
    parser.add_argument(
        "--max-auto-hash-bytes",
        type=int,
        default=DEFAULT_MAX_AUTO_HASH_BYTES,
        help="Maximum file size hashed automatically in the candidate inventory.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        summary = run_stage20_wp2_audit(
            args.root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
            hash_large_files=args.hash_large_files,
            max_auto_hash_bytes=args.max_auto_hash_bytes,
        )
    except (Stage20ReleaseCandidateError, OSError, ValueError) as exc:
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
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        overview = summary["summary"]
        print(
            f"status={summary.get('status')} ok={str(summary.get('ok')).lower()} "
            f"wp2_completed={str(summary.get('wp2_completed')).lower()} "
            f"release_ready={str(summary.get('release_ready')).lower()}"
        )
        print(
            f"candidate_id={summary.get('candidate_id')} "
            f"assets={overview['asset_count']} "
            f"missing={overview['missing_asset_count']} "
            f"eligible={overview['release_eligible_asset_count']}"
        )
        print(
            f"gates={overview['gate_count']} "
            f"candidate_bound_gates={overview['candidate_release_eligible_gate_count']} "
            f"blockers={overview['blocker_count']}"
        )
        for label, output in (summary.get("outputs") or {}).items():
            print(f"{label}={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
