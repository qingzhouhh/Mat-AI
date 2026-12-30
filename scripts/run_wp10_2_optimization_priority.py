#!/usr/bin/env python3
"""Create or verify the read-only WP10.2 optimization-priority audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.optimization_priority import (
    audit_dir_name,
    verify_wp10_2_optimization_priority,
    write_wp10_2_optimization_priority,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--baseline-freeze", default=None)
    parser.add_argument(
        "--audit-dir",
        default=None,
        help=(
            "output directory for a new priority audit; with --verify, an existing "
            "priority directory or WP10_2_OPTIMIZATION_PRIORITY.json"
        ),
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    if args.verify:
        if not args.audit_dir:
            parser.error("--verify requires --audit-dir")
        result = verify_wp10_2_optimization_priority(root, args.audit_dir)
        if args.as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(
                f"WP10.2 priority verify ok={result['ok']} "
                f"artifacts={result['checked_artifacts']} "
                f"errors={len(result.get('errors') or [])}"
            )
            for error in result.get("errors") or []:
                print(f"- {error}")
        return 0 if result["ok"] else 1

    audit_dir = (
        Path(args.audit_dir).expanduser().resolve()
        if args.audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = write_wp10_2_optimization_priority(
        root,
        audit_dir,
        baseline_freeze_path=args.baseline_freeze,
    )
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"WP10.2 optimization-priority audit written to: {result['audit_dir']}")
        print(
            f"wp10_2_optimization_priority_complete="
            f"{result['wp10_2_optimization_priority_complete']} "
            f"top_priority={result['top_priority']} "
            f"release_ready={result['release_ready']}"
        )
        for error in result.get("errors") or []:
            print(f"ERROR: {error}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
