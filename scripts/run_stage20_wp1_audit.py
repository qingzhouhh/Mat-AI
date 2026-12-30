#!/usr/bin/env python3
"""Run the Stage 20 WP1 read-only Git change ownership audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_git_change_audit import (  # noqa: E402
    Stage20GitChangeAuditError,
    run_stage20_wp1_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the two Stage 20 WP1 audit output files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        summary = run_stage20_wp1_audit(
            args.root.expanduser().resolve(),
            output_dir=(
                args.output_dir.expanduser().resolve()
                if args.output_dir is not None
                else None
            ),
            overwrite=args.overwrite,
        )
    except (Stage20GitChangeAuditError, OSError, ValueError) as exc:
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
            f"wp1_completed={str(summary.get('wp1_completed')).lower()} "
            f"release_ready={str(summary.get('release_ready')).lower()}"
        )
        print(
            f"inventory_records={overview['inventory_record_count']} "
            f"status_at_scan={overview['status_entry_count_at_scan']} "
            f"generated_outputs={overview['generated_output_record_count']}"
        )
        print(
            "categories="
            + ",".join(
                f"{name}:{count}"
                for name, count in overview["stage_category_counts"].items()
            )
        )
        print(
            f"missing_report_refs={summary['reference_audit']['missing_report_reference_count']} "
            f"credential_findings={summary['special_checks']['credential_scan']['finding_count']}"
        )
        for label, output in (summary.get("outputs") or {}).items():
            print(f"{label}={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
