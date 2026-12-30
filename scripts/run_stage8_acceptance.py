#!/usr/bin/env python3
"""Run Stage 8 real-environment acceptance and write report files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage8_acceptance import (  # noqa: E402
    run_stage8_acceptance,
    write_stage8_reports,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--pdf", type=Path, help="Authorized multi-page PDF for the real paper flow.")
    parser.add_argument("--pdf-output-dir", type=Path)
    parser.add_argument(
        "--reuse-pdf-artifact",
        action="store_true",
        help="Reuse an existing paper.json only when its source SHA-256 matches.",
    )
    parser.add_argument(
        "--http-base-url",
        help="Running Agent API base URL, for example http://127.0.0.1:8090.",
    )
    parser.add_argument(
        "--llama-base-url",
        help="Running llama-server URL for a real chat inference probe.",
    )
    parser.add_argument(
        "--skip-model-hashes",
        action="store_true",
        help="Skip SHA-256 checks for large model files; the report will not be release-ready.",
    )
    parser.add_argument(
        "--skip-deep-model-probes",
        action="store_true",
        help="Skip Qwen-VL load/inference; those assets remain contract_verified.",
    )
    parser.add_argument(
        "--vision-timeout-seconds",
        type=float,
        default=480.0,
        help="Per-vision-model subprocess timeout for real CPU load/inference.",
    )
    parser.add_argument("--evidence-dataset-dir", type=Path)
    parser.add_argument("--evidence-candidates", type=Path)
    parser.add_argument("--release-manifest", type=Path)
    parser.add_argument("--stage7-report", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "reports" / "stage8",
    )
    parser.add_argument(
        "--require-release-ready",
        action="store_true",
        help="Return non-zero unless every Stage 8 gate is verified.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    report = run_stage8_acceptance(
        root,
        pdf_path=args.pdf,
        pdf_output_dir=args.pdf_output_dir,
        reuse_pdf_artifact=args.reuse_pdf_artifact,
        http_base_url=args.http_base_url,
        llama_base_url=args.llama_base_url,
        verify_model_hashes=not args.skip_model_hashes,
        deep_model_probes=not args.skip_deep_model_probes,
        vision_timeout_seconds=args.vision_timeout_seconds,
        evidence_dataset_dir=args.evidence_dataset_dir,
        evidence_candidates_path=args.evidence_candidates,
        release_manifest=args.release_manifest,
        stage7_report=args.stage7_report,
    )
    written = write_stage8_reports(report, args.output_dir)
    report["written_files"] = written
    if args.output_dir and args.output_dir.is_dir():
        combined = args.output_dir / "stage8_acceptance.json"
        # Persist the file map without rewriting component reports.
        combined.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        summary = report.get("summary") or {}
        print(
            f"status={report.get('status')} release_ready={report.get('release_ready')} "
            f"verified={summary.get('verified_count')}/{summary.get('requirement_count')} "
            f"pending={summary.get('pending_count')} unavailable={summary.get('unavailable_count')}"
        )
        for requirement in report.get("requirements") or []:
            print(
                f"{str(requirement.get('status') or 'unavailable'):>21} "
                f"{requirement.get('id')}: {requirement.get('detail') or ''}"
            )
        print(f"reports={Path(args.output_dir).expanduser().resolve()}")

    ok = bool(report.get("ok"))
    if args.require_release_ready:
        ok = ok and bool(report.get("release_ready"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
