#!/usr/bin/env python3
"""Run the Stage 20 WP6.6.2 four-profile clean rebuild acceptance."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_6_2_rebuild import (  # noqa: E402
    Stage20WP6_6_2RebuildError,
    run_wp6_6_2_rebuild,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for WP6.6.2 JSON evidence.",
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        help="Project-relative or absolute path for the WP6.6.2 Markdown report.",
    )
    parser.add_argument(
        "--python312",
        type=Path,
        default=(
            Path(os.environ["MATERIAL_AGENT_PYTHON312"])
            if os.environ.get("MATERIAL_AGENT_PYTHON312")
            else None
        ),
        help="Exact CPython 3.12.4 base interpreter for isolated environments.",
    )
    parser.add_argument(
        "--python314",
        type=Path,
        default=(
            Path(os.environ["MATERIAL_AGENT_PYTHON314"])
            if os.environ.get("MATERIAL_AGENT_PYTHON314")
            else None
        ),
        help="Exact CPython 3.14.10 base interpreter for isolated environments.",
    )
    parser.add_argument(
        "--temp-root",
        type=Path,
        help="Project-local temporary directory used for isolated rebuilds.",
    )
    parser.add_argument(
        "--bootstrap-temp-root",
        type=Path,
        help=(
            "Optional existing directory for isolated pip download/build buffers "
            "when the staging volume cannot hold wheels and the virtualenv together. "
            "These temporary buffers are removed after each profile."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the WP6.6.2 acceptance, profile, log and report files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_wp6_6_2_rebuild(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
            # Preserve symlink paths so each venv inherits the intended base
            # interpreter and pyvenv.cfg configuration.
            python312=args.python312.expanduser() if args.python312 else None,
            python314=args.python314.expanduser() if args.python314 else None,
            temp_root=args.temp_root,
            bootstrap_temp_root=args.bootstrap_temp_root,
            progress=(
                (lambda message: print(message, flush=True))
                if not args.as_json
                else None
            ),
        )
    except (Stage20WP6_6_2RebuildError, OSError, ValueError) as exc:
        payload = {
            "ok": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(payload["error"], file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"status={report.get('status')} "
            f"clean_rebuild_verified="
            f"{str(report.get('clean_rebuild_verified')).lower()} "
            f"blocker={report.get('blocker_id')} "
            f"blocker_status={report.get('blocker_status')} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        for profile, item in (report.get("profiles") or {}).items():
            print(
                f"profile={profile} status={item.get('status')} "
                f"issues={len(item.get('issues') or [])}"
            )
        for label, path in (report.get("artifact_paths") or {}).items():
            if isinstance(path, dict):
                for profile, value in path.items():
                    print(f"{label}[{profile}]={value}")
            else:
                print(f"{label}={path}")
        for path, digest in (report.get("artifact_sha256") or {}).items():
            print(f"sha256[{path}]={digest}")

    return 0 if report.get("clean_rebuild_verified") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
