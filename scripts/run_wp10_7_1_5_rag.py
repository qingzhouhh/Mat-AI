#!/usr/bin/env python3
"""Build, evaluate, accept, or verify the WP10.7.1-WP10.7.5 offline RAG candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.rag_full_optimization import (  # noqa: E402
    verify_wp10_7_1_5_audit,
    write_wp10_7_1_5_audit,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument(
        "--audit-dir",
        default=None,
        help="new output directory, or an existing audit directory with --verify",
    )
    parser.add_argument("--config", default=None, help="optional WP10.7.1-5 config path")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    if args.verify:
        if not args.audit_dir:
            parser.error("--verify requires --audit-dir")
        result = verify_wp10_7_1_5_audit(root, args.audit_dir)
        if args.as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(
                f"WP10.7.1-5 verify ok={result['ok']} "
                f"artifacts={result['checked_artifacts']} "
                f"errors={len(result.get('errors') or [])}"
            )
            for error in result.get("errors") or []:
                print(f"- {error}")
        return 0 if result["ok"] else 1

    result = write_wp10_7_1_5_audit(
        root,
        args.audit_dir,
        config_path=args.config,
    )
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"WP10.7.1-5 audit written to: {result['audit_dir']}")
        print(
            f"offline_audit_complete={result['offline_audit_complete']} "
            f"candidate_accepted={result['offline_candidate_accepted']} "
            f"status={result['acceptance_status']} "
            f"promotion_allowed={result['production_promotion_allowed']} "
            f"release_ready={result['release_ready']} "
            f"ok={result['ok']}"
        )
        for error in (result.get("verification") or {}).get("errors") or []:
            print(f"ERROR: {error}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
