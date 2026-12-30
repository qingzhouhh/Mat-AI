#!/usr/bin/env python3
"""Inspect or prepare a WP4.1 isolated rollback environment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp4_isolation import (  # noqa: E402
    DEFAULT_PORT_BASE,
    Stage20WP4IsolationError,
    prepare_stage20_wp4_isolation_environment,
    run_stage20_wp4_isolation_preflight,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--previous-stable-manifest", type=Path)
    parser.add_argument(
        "--isolation-root",
        type=Path,
        help="Disjoint directory reserved for isolated WP4 runtime data.",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="Project-relative path for the generated local isolation manifest.",
    )
    parser.add_argument("--v2-workspace", type=Path)
    parser.add_argument("--v1-workspace", type=Path)
    parser.add_argument("--port-base", type=int, default=DEFAULT_PORT_BASE)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Create the empty isolation boundary and write its manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional project-relative JSON file for the preflight/prepare result.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    try:
        if args.prepare:
            if args.isolation_root is None:
                parser.error("--prepare requires --isolation-root")
            report = prepare_stage20_wp4_isolation_environment(
                root,
                isolation_root=args.isolation_root,
                manifest_output=args.manifest_output,
                port_base=args.port_base,
                v2_workspace=args.v2_workspace,
                v1_workspace=args.v1_workspace,
                previous_stable_manifest=args.previous_stable_manifest,
            )
        else:
            report = run_stage20_wp4_isolation_preflight(
                root,
                previous_stable_manifest=args.previous_stable_manifest,
                isolation_root=args.isolation_root,
                v2_workspace=args.v2_workspace,
                v1_workspace=args.v1_workspace,
                port_base=args.port_base,
            )
        if args.output is not None:
            output_path = args.output.expanduser()
            output_path = (
                output_path.resolve()
                if output_path.is_absolute()
                else (root / output_path).resolve()
            )
            output_path.relative_to(root)
            if output_path.exists():
                raise Stage20WP4IsolationError("output_already_exists")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    except (Stage20WP4IsolationError, OSError, ValueError) as exc:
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
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"status={report.get('status')} "
            f"ok={str(report.get('ok')).lower()} "
            f"production_state_modified={str(report.get('production_state_modified')).lower()}"
        )
        if "rollback_prerequisites_met" in report:
            print(
                f"infrastructure_ready={str(report.get('infrastructure_ready')).lower()} "
                f"rollback_prerequisites_met={str(report.get('rollback_prerequisites_met')).lower()}"
            )
        blockers = report.get("blockers") or report.get("preflight", {}).get("blockers") or []
        print(f"blockers={len(blockers)}")
        for blocker in blockers:
            print(f"- {blocker}")
        if report.get("manifest_path"):
            print(f"manifest_path={report['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
