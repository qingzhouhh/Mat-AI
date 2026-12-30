#!/usr/bin/env python3
"""Run the Stage 20 WP6.4.1-WP6.4.3 environment reproducibility audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_environment import (  # noqa: E402
    Stage20WP6EnvironmentError,
    run_wp6_4_1_to_3_audit,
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
    parser.add_argument(
        "--main-python",
        type=Path,
        help="Interpreter to probe for the Agent dependency closure.",
    )
    parser.add_argument(
        "--paddle-python",
        type=Path,
        help="Optional PaddleOCR environment interpreter to probe.",
    )
    parser.add_argument(
        "--plottracer-python",
        type=Path,
        help="Optional Plottracer environment interpreter to probe.",
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="Validate declarations and locks without probing installed environments.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the new WP6.4.1-WP6.4.3 JSON and Markdown reports.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = run_wp6_4_1_to_3_audit(
            args.root.expanduser().resolve(),
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
            main_python=args.main_python,
            paddle_python=args.paddle_python,
            plottracer_python=args.plottracer_python,
            probe_environments=not args.no_probe,
        )
    except (Stage20WP6EnvironmentError, OSError, ValueError) as exc:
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
        steps = report.get("steps") or {}
        summary = report.get("summary") or {}
        closure = report.get("closure_checks") or {}
        print(
            f"status={report.get('status')} "
            f"wp6_4_complete={str(report.get('wp6_4_complete')).lower()} "
            f"release_ready={str(report.get('release_ready')).lower()}"
        )
        print(
            "steps="
            + " ".join(
                f"{name}:{str(bool(value)).lower()}" for name, value in steps.items()
            )
        )
        print(
            "lock_packages="
            f"agent_cu124:{summary.get('agent_cu124_package_count')} "
            f"agent_cpu:{summary.get('agent_cpu_package_count')} "
            f"paddleocr:{summary.get('paddleocr_package_count')} "
            f"plottracer:{summary.get('plottracer_package_count')} "
            f"hashes:{summary.get('lock_hash_count')}"
        )
        print(
            "closure="
            + " ".join(
                f"{name}:{str(value.get('ok')).lower()}"
                for name, value in closure.items()
            )
        )
        print(f"pending_steps={','.join(report.get('pending_steps') or [])}")
        for label, path in (report.get("artifacts") or {}).items():
            print(f"{label}={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
