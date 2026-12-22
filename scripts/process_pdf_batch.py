#!/usr/bin/env python3
"""Process a directory of PDFs through document/panel/curve/calculation tools."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.document_tool import process_pdf_document_figures  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pdf-backend", choices=["pymupdf", "docling_native"], default="pymupdf")
    parser.add_argument("--classifier-model", choices=[
        "qwen3-vl-4b", "qwen2.5-vl-7b",
    ], default="qwen3-vl-4b")
    parser.add_argument("--count-model", default="qwen2.5-vl-7b")
    parser.add_argument("--count-verifier-model", default="qwen3-vl-4b")
    parser.add_argument(
        "--count-policy",
        choices=["interactive", "lr", "exact", "analysis"],
        default="interactive",
    )
    parser.add_argument("--curve-count", type=int, default=0)
    parser.add_argument("--max-figures", type=int, default=12)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for pdf_path in sorted(args.pdf_dir.glob("*.pdf")):
        destination = args.output_root / pdf_path.stem
        result = process_pdf_document_figures(
            str(pdf_path),
            pdf_backend=args.pdf_backend,
            classifier_model=args.classifier_model,
            count_model=args.count_model,
            count_verifier_model=args.count_verifier_model,
            count_policy=args.count_policy,
            curve_count=args.curve_count,
            max_figures=args.max_figures,
            output_dir=str(destination),
        )
        item = {
            "pdf": str(pdf_path),
            "status": result.get("status"),
            "figures": len(result.get("figures", [])),
            "report_file": result.get("report_file"),
            "error": result.get("error") or result.get("message"),
        }
        results.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    summary_path = args.output_root / "batch_summary.json"
    summary_path.write_text(
        json.dumps({"documents": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"documents": len(results), "summary": str(summary_path)}))


if __name__ == "__main__":
    main()
