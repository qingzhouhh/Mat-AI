#!/usr/bin/env python3
"""Run the Stage 20 WP6.6.1 read-only Agent CUDA environment audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_6_1_environment import (  # noqa: E402
    Stage20WP6_6_1EnvironmentError,
    run_stage20_wp6_6_1_environment,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--agent-python",
        type=Path,
        default=Path(os.environ.get("MATERIAL_AGENT_PYTHON", sys.executable)),
        help=(
            "Existing Agent CUDA interpreter to inspect. Defaults to "
            "MATERIAL_AGENT_PYTHON, then the current interpreter."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for WP6.6.1 JSON evidence.",
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        help="Project-relative or absolute path for the WP6.6.1 Markdown report.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the five WP6.6.1 artifacts.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_stage20_wp6_6_1_environment(
            args.root.expanduser().resolve(),
            # Keep the virtual-environment symlink path. Resolving it to the
            # base Python would bypass pyvenv.cfg and the virtual environment's
            # site-packages during the audit.
            agent_python=args.agent_python.expanduser(),
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
        )
    except (Stage20WP6_6_1EnvironmentError, OSError, ValueError) as exc:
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
        versions = report.get("observed_versions") or {}
        print(
            f"status={report.get('status')} "
            f"ok={str(report.get('ok')).lower()} "
            f"wp6_6_1_audit_complete={str(report.get('wp6_6_1_audit_complete')).lower()} "
            f"wp6_6_1_remediation_complete="
            f"{str(report.get('wp6_6_1_remediation_complete')).lower()} "
            f"verified_resolved={str(report.get('verified_resolved')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        print(
            f"blocker={report.get('blocker_id')} "
            f"blocker_status={report.get('blocker_status')} "
            f"sse_starlette={versions.get('sse_starlette')} "
            f"services={report.get('service_summary', {}).get('total', 0)}"
        )
        print(
            "failed_audit_checks="
            + ",".join(report.get("failed_audit_checks") or [])
        )
        for label, path in (report.get("artifact_paths") or {}).items():
            print(f"{label}={path}")
        for path, digest in (report.get("artifact_sha256") or {}).items():
            print(f"sha256[{path}]={digest}")

    return 0 if report.get("wp6_6_1_audit_complete") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())

