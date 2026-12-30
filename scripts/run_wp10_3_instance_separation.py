#!/usr/bin/env python3
"""Run or verify the WP10.3 controlled instance-separation experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.instance_separation import (  # noqa: E402
    verify_wp10_3_instance_separation,
    write_wp10_3_instance_separation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument(
        "--audit-dir",
        default=None,
        help="new output directory, or an audit directory when --verify is used",
    )
    parser.add_argument("--device", default=None, help="auto, cpu or cuda")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    if args.verify:
        if not args.audit_dir:
            parser.error("--verify requires --audit-dir")
        result = verify_wp10_3_instance_separation(root, args.audit_dir)
        if args.as_json:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(
                f"WP10.3 verify ok={result['ok']} "
                f"artifacts={result['checked_artifacts']} "
                f"errors={len(result.get('errors') or [])}"
            )
            for error in result.get("errors") or []:
                print(f"- {error}")
        return 0 if result["ok"] else 1

    result = write_wp10_3_instance_separation(
        root,
        args.audit_dir,
        device=args.device,
    )
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"WP10.3 audit written to: {result['audit_dir']}")
        print(
            f"candidate_status={result['candidate_status']} "
            f"selected_candidate={result['selected_candidate_id']} "
            f"promotion_allowed={result['model_promotion_allowed']} "
            f"ok={result['ok']}"
        )
        for error in (result.get("verification") or {}).get("errors") or []:
            print(f"ERROR: {error}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
