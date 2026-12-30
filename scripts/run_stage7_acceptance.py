#!/usr/bin/env python3
"""Run Stage 7 integration, trace, scenario and release acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage7_acceptance import (  # noqa: E402
    run_stage7_acceptance,
)


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument(
        "--require-live-models",
        action="store_true",
        help="Require every model declared by the full_demo profile to exist and pass SHA-256 verification.",
    )
    parser.add_argument(
        "--http-base-url",
        help="Probe /health, /ready and /version on a running local or public deployment.",
    )
    parser.add_argument(
        "--no-hardware-probes",
        action="store_true",
        help="Skip OS/GPU memory observation; latencies are still measured.",
    )
    parser.add_argument(
        "--require-release-ready",
        action="store_true",
        help="Fail when any live-data, model or deployment prerequisite is still pending.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = run_stage7_acceptance(
        args.root.resolve(),
        registry_path=args.registry,
        protocol_path=args.protocol,
        require_live_models=args.require_live_models,
        http_base_url=args.http_base_url,
        include_hardware_probes=not args.no_hardware_probes,
    )
    if args.output:
        output = (
            args.output
            if args.output.is_absolute()
            else Path.cwd() / args.output
        )
        _write_report(output, report)

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        summary = report.get("summary") or {}
        print(
            f"ok={report.get('ok')} release_ready={report.get('release_ready')} "
            f"tools={summary.get('tool_verified_count')}/{summary.get('tool_count')} "
            f"scenes={summary.get('scene_total')} "
            f"pending={len(summary.get('pending_live_requirements') or [])}"
        )
        for requirement in report.get("requirements") or []:
            print(
                f"{str(requirement.get('status') or 'unavailable'):>21} "
                f"{requirement.get('id')}: {requirement.get('detail') or ''}"
            )

    ok = bool(report.get("ok"))
    if args.require_release_ready:
        ok = ok and bool(report.get("release_ready"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
