#!/usr/bin/env python3
"""Validate a release manifest and print a read-only rollback plan."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.release_manifest import (  # noqa: E402
    ReleaseManifestError,
    build_rollback_plan,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--mode",
        choices=("local", "api", "dual"),
        default="dual",
        help="Deployment mode used when generating start commands.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        plan = build_rollback_plan(
            args.manifest,
            root=args.root.resolve(),
            deployment_mode=args.mode,
            verify_files=True,
        )
    except (OSError, ValueError, ReleaseManifestError) as exc:
        plan = {
            "schema_version": "materials-agent/rollback-plan/v1",
            "ok": False,
            "mode": "plan_only",
            "errors": [str(exc)],
            "warnings": [],
        }

    if args.output:
        output = (
            args.output
            if args.output.is_absolute()
            else Path.cwd() / args.output
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp")
        temporary.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)

    if args.as_json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    elif plan.get("ok"):
        print(
            f"current={plan.get('current_release')} -> target={plan.get('target_release')} "
            f"commit={plan.get('target_git_commit')}"
        )
        for command in plan.get("commands") or []:
            print(command)
        for warning in plan.get("warnings") or []:
            print(f"WARN {warning}", file=sys.stderr)
    else:
        print("rollback plan unavailable", file=sys.stderr)
        for error in plan.get("errors") or []:
            print(f"ERROR {error}", file=sys.stderr)
    return 0 if plan.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
