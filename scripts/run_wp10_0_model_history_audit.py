#!/usr/bin/env python3
"""Run the read-only WP10.0 model, training, and data-lineage audit.

The command only reads existing files and writes a new audit directory.  It
does not train, load models for inference, download data, change Holdout
state, start services, or perform Git write operations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.model_optimization.model_history_audit import (
    audit_dir_name,
    write_wp10_0_audit,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument(
        "--audit-dir",
        default=None,
        help="new or empty output directory; default is a new timestamped docs/audit directory",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    audit_dir = (
        Path(args.audit_dir).expanduser().resolve()
        if args.audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = write_wp10_0_audit(root, audit_dir)

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"WP10.0 audit written to: {result['audit_dir']}")
        print(
            f"complete={result['ok']} artifacts={result['artifact_count']} "
            f"findings={result['finding_count']} priorities={result['priority_count']} "
            f"release_ready={result['release_ready']}"
        )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
