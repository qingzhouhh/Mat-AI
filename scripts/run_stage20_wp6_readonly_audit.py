#!/usr/bin/env python3
"""Run the Stage 20 WP6.4.5 read-only runtime reproducibility audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_readonly_audit import (  # noqa: E402
    Stage20WP6ReadonlyAuditError,
    run_wp6_4_5_readonly_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--agent-python",
        type=Path,
        help="Existing Agent CUDA environment interpreter to inspect.",
    )
    parser.add_argument(
        "--paddle-python",
        type=Path,
        required=True,
        help="Existing PaddleOCR environment interpreter to inspect.",
    )
    parser.add_argument(
        "--plottracer-python",
        type=Path,
        required=True,
        help="Existing Plottracer environment interpreter to inspect.",
    )
    parser.add_argument(
        "--matcurvs-repo",
        type=Path,
        required=True,
        help="Existing pinned MatCurvs source checkout.",
    )
    parser.add_argument(
        "--llama-source",
        type=Path,
        required=True,
        help="Existing llama-server source checkout.",
    )
    parser.add_argument(
        "--llama-binary",
        type=Path,
        required=True,
        help="Existing llama-server binary to fingerprint.",
    )
    parser.add_argument(
        "--llama-build-dir",
        type=Path,
        help="Existing llama-server build directory with CMakeCache.txt.",
    )
    parser.add_argument(
        "--paddle-cache",
        type=Path,
        required=True,
        help="Configured PaddleOCR model cache directory.",
    )
    parser.add_argument(
        "--plottracer-source",
        type=Path,
        required=True,
        help="Existing Plottracer source snapshot.",
    )
    parser.add_argument(
        "--python312",
        type=Path,
        help="Exact CPython 3.12.4 interpreter for bootstrap dry-run validation.",
    )
    parser.add_argument(
        "--python314",
        type=Path,
        help="Exact CPython 3.14.10 interpreter for bootstrap dry-run validation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Project-relative or absolute directory for the JSON evidence files.",
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        help="Project-relative or absolute path for the Markdown audit report.",
    )
    parser.add_argument(
        "--no-bootstrap-dry-run",
        action="store_true",
        help="Disable bootstrap dry-run while retaining the static bootstrap audit.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the new WP6.4.5 read-only audit artifacts.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_wp6_4_5_readonly_audit(
            args.root.expanduser().resolve(),
            agent_python=args.agent_python,
            paddle_python=args.paddle_python,
            plottracer_python=args.plottracer_python,
            matcurvs_repo=args.matcurvs_repo,
            llama_source=args.llama_source,
            llama_binary=args.llama_binary,
            llama_build_dir=args.llama_build_dir,
            paddle_cache=args.paddle_cache,
            plottracer_source=args.plottracer_source,
            python312=args.python312,
            python314=args.python314,
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
            execute_bootstrap_dry_run=not args.no_bootstrap_dry_run,
        )
    except (Stage20WP6ReadonlyAuditError, OSError, ValueError) as exc:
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
        summary = report.get("summary") or {}
        print(
            f"status={report.get('status')} "
            f"audit_completed={str(report.get('audit_completed')).lower()} "
            f"clean_rebuild_verified={str(report.get('clean_rebuild_verified')).lower()} "
            f"wp6_4_complete={str(report.get('wp6_4_complete')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        print(
            f"locks={summary.get('lock_file_count')}/4 "
            f"packages={summary.get('lock_package_count')} "
            f"hashes={summary.get('lock_hash_count')} "
            f"existing_environments={summary.get('existing_environment_count')}/3 "
            f"runtime_differences={summary.get('critical_environment_difference_count')}"
        )
        failed = report.get("failed_checks") or []
        print(f"failed_checks={','.join(str(item) for item in failed) or 'none'}")
        for label, path in (report.get("artifacts") or {}).items():
            print(f"{label}={path}")
    return 0 if report.get("audit_completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
