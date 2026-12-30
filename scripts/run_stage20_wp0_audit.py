#!/usr/bin/env python3
"""Run the Stage 20 WP0 read-only baseline audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_baseline_audit import (  # noqa: E402
    Stage20BaselineAuditError,
    run_stage20_wp0_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only previously generated Stage 20 WP0 audit files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        summary = run_stage20_wp0_audit(
            args.root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
        )
    except (Stage20BaselineAuditError, OSError, ValueError) as exc:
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
        print(
            f"status={summary.get('status')} ok={str(summary.get('ok')).lower()} "
            f"wp0_completed={str(summary.get('wp0_completed')).lower()} "
            f"release_ready={str(summary.get('release_ready')).lower()}"
        )
        print(
            f"git_head={summary.get('git_head')} "
            f"working_tree_clean={str(summary.get('working_tree_clean')).lower()} "
            f"dirty_entries={summary.get('dirty_entry_count')}"
        )
        print(
            f"stage8_open_gates={summary.get('stage8_open_gate_count')} "
            f"stage19_release_bound_gates="
            f"{summary.get('stage19_release_bound_gate_count')} "
            f"formal_release_manifests="
            f"{summary.get('formal_release_manifest_count')}"
        )
        for output in summary.get("outputs") or []:
            print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
