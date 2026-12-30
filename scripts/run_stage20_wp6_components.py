#!/usr/bin/env python3
"""Run the Stage 20 WP6.4.4 external component pinning audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_components import (  # noqa: E402
    Stage20WP6ComponentsError,
    run_wp6_4_4_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for the JSON report.",
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        help="Project-relative or absolute path for the Markdown report.",
    )
    parser.add_argument("--matcurvs-repo", type=Path)
    parser.add_argument("--llama-source", type=Path)
    parser.add_argument("--llama-binary", type=Path)
    parser.add_argument("--llama-build-dir", type=Path)
    parser.add_argument("--paddle-python", type=Path)
    parser.add_argument("--plottracer-python", type=Path)
    parser.add_argument("--paddle-cache", type=Path)
    parser.add_argument("--plottracer-source", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the WP6.4.4 JSON and Markdown reports.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_wp6_4_4_audit(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
            matcurvs_repo=args.matcurvs_repo,
            llama_source=args.llama_source,
            llama_binary=args.llama_binary,
            llama_build_dir=args.llama_build_dir,
            paddle_python=args.paddle_python,
            plottracer_python=args.plottracer_python,
            paddle_cache=args.paddle_cache,
            plottracer_source=args.plottracer_source,
        )
    except (Stage20WP6ComponentsError, OSError, ValueError) as exc:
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
            f"external_components={report.get('summary', {}).get('external_component_pin_count')}/4 "
            f"wp6_4_complete={str(report.get('wp6_4_complete')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        print("checks=" + " ".join(
            f"{name}:{str(bool(value)).lower()}"
            for name, value in (report.get("checks") or {}).items()
        ))
        for label, path in (report.get("artifacts") or {}).items():
            print(f"{label}={path}")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
