#!/usr/bin/env python3
"""Run the auditable PDF -> page -> figure -> curves -> analysis demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.document_tool import process_pdf_chart_workflow  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--figure-label")
    parser.add_argument("--page", type=int)
    parser.add_argument(
        "--curve-count", type=int, default=0,
        help="0 means automatic local Qwen-VL count",
    )
    parser.add_argument(
        "--count-model", default="qwen2.5-vl-7b",
        choices=["qwen3-vl-4b", "qwen2.5-vl-7b"],
    )
    parser.add_argument(
        "--count-policy",
        choices=["interactive", "lr", "exact", "analysis"],
        default="interactive",
    )
    parser.add_argument("--material-task", choices=[
        "summary", "y_at_x", "argmax_in_range", "y_amplitude",
        "peaks", "fit_peaks", "fwhm_main_peak", "peak_ratio",
        "raman_top3_peaks", "raman_id_ig_ratio",
        "stacked_intensity_offset", "scherrer_size",
        "eis_intercept", "eis_high_freq_intercept",
    ])
    parser.add_argument("--curve-label")
    parser.add_argument("--secondary-curve-label")
    parser.add_argument("--x-query", type=float)
    parser.add_argument("--range-a", type=float)
    parser.add_argument("--range-b", type=float)
    parser.add_argument(
        "--analysis-args-json",
        help="Additional analyze_curve_file keyword arguments as JSON",
    )
    parser.add_argument(
        "--peak-model",
        choices=["gaussian", "lorentzian", "pseudo_voigt"],
        default="pseudo_voigt",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    analysis_args = (
        json.loads(args.analysis_args_json)
        if args.analysis_args_json else {}
    )
    for key, value in (
        ("curve_label", args.curve_label),
        ("secondary_curve_label", args.secondary_curve_label),
        ("x_query", args.x_query),
        ("range_a", args.range_a),
        ("range_b", args.range_b),
    ):
        if value is not None:
            analysis_args[key] = value

    result = process_pdf_chart_workflow(
        pdf_path=args.pdf,
        query=args.query,
        figure_label=args.figure_label,
        page=args.page,
        curve_count=args.curve_count,
        count_model=args.count_model,
        count_policy=args.count_policy,
        material_task=args.material_task,
        analysis_args=analysis_args or None,
        peak_model=args.peak_model,
    )
    output = args.output or ROOT / "eval" / "pdf_chart_workflow_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    extraction = result.get("extraction", {})
    print(json.dumps({
        "status": result.get("status"),
        "query": result.get("query"),
        "page_hits": result.get("page_hits"),
        "selected_figure": result.get("selected_figure"),
        "panels_extracted": extraction.get("panels_extracted"),
        "review_required": result.get("review_required"),
        "review_queue_file": result.get("review_queue_file"),
        "analyses": len(result.get("analyses", [])),
        "report": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
