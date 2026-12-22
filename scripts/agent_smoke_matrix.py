#!/usr/bin/env python3
"""Run a documented smoke matrix for all registered local Agent tools."""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.tool_registry import load_callable_tools  # noqa: E402


def _first(paths: list[Path]) -> str:
    for path in paths:
        if path.is_file():
            return str(path)
    return ""


IMAGE = _first([
    ROOT / "data/uploads/web-chat-user/upload_f9de40fd365a47ba83c45c8e9c6a84c3.jpg",
    *sorted((ROOT / "data/uploads/web-chat-user").glob("*.jpg")),
])
PDF = _first(sorted((ROOT / "data/uploads/web-chat-user").glob("*.pdf")))
CURVE = _first(sorted((ROOT / "data/matcurvs_outputs").glob("*/extraction.json")))
DOCUMENT_JSON = _first(
    sorted((ROOT / "data/documents").glob("*/document.json"))
)


CASES: dict[str, dict[str, Any]] = {
    "search_literature": {
        "tier": "quick",
        "args": {"query": "NaCl 岩盐结构", "top_k": 2},
    },
    "search_online_literature": {
        "tier": "heavy",
        "args": {
            "query": "LiCoO2 high voltage cathode",
            "top_k": 2,
            "since_year": 2023,
            "timeout_seconds": 5,
        },
    },
    "predict_property": {
        "tier": "quick",
        "args": {"formula": "SiO2", "target": "band_gap"},
    },
    "parse_composition": {
        "tier": "quick",
        "args": {"formula": "NaCL"},
    },
    "resolve_material": {
        "tier": "quick",
        "args": {"query": "氯化钠", "max_candidates": 3},
    },
    "check_composition_feasibility": {
        "tier": "quick",
        "args": {
            "formula": "Li2O3",
            "oxidation_states_set": "icsd24",
            "max_solutions": 8,
        },
    },
    "analyze_structure": {
        "tier": "quick",
        "args": {"formula": "LiCoO2"},
    },
    "validate_units": {
        "tier": "quick",
        "expect_result": {"valid": True},
        "args": {
            "value": 1.0,
            "unit": "eV",
            "expected_dimension": "energy",
            "target_unit": "J",
        },
    },
    "validate_charge": {
        "tier": "quick",
        "args": {
            "formula": "NaCl",
            "oxidation_states": {"Na": 1, "Cl": -1},
        },
    },
    "validate_recipe_record": {
        "tier": "quick",
        "args": {
            "record": {
                "project": "smoke",
                "formula": "LiFePO4",
                "components": [
                    {"name": "Li2CO3", "amount": 1.0, "unit": "g"},
                    {"name": "FeC2O4", "amount": 1.0, "unit": "g"},
                ],
                "temperature_c": 700,
                "duration_min": 120,
                "atmosphere": "Ar",
                "source_document": "smoke-matrix",
            }
        },
    },
    "build_crystal": {
        "tier": "quick",
        "args": {"structure": "fcc", "element": "Cu", "a": 3.61},
    },
    "predict_xrd_peaks": {
        "tier": "quick",
        "args": {
            "formula": "NaCl",
            "phase": "rock-salt",
            "max_two_theta": 80,
        },
    },
    "match_xrd_phases": {
        "tier": "quick",
        "args": {
            "observed_peaks": [31.7, 45.45, 56.48, 66.23],
            "candidate_formula": "NaCl",
            "top_k": 3,
        },
    },
    "analyze_image": {
        "tier": "quick",
        "args": {"image_path": IMAGE, "mode": "particles"},
    },
    "detect_image_type": {
        "tier": "quick",
        "args": {"image_path": IMAGE},
    },
    "analyze_xrd_image": {
        "tier": "quick",
        "args": {"image_path": IMAGE, "top_n": 5},
    },
    "dft_interface": {
        "tier": "quick",
        "args": {
            "formula": "LiFePO4",
            "task": "band_structure",
            "functional": "PBE",
        },
    },
    "md_interface": {
        "tier": "quick",
        "args": {
            "formula": "Cu",
            "ensemble": "NVT",
            "temperature_k": 300,
        },
    },
    "analyze_curve_file": {
        "tier": "quick",
        "args": {
            "curve_file": CURVE,
            "task": "summary",
            "series_index": 0,
        },
    },
    "extract_pdf_document": {
        "tier": "quick",
        "args": {"pdf_path": PDF, "max_images": 20},
    },
    "extract_pdf_recipe": {
        "tier": "quick",
        "args": {"pdf_path": PDF, "max_pages": 8},
    },
    "extract_pdf_document_mineru": {
        "tier": "heavy",
        "args": {"pdf_path": PDF, "pages": "1-2", "wait_seconds": 30},
    },
    "extract_pdf_document_docling": {
        "tier": "heavy",
        "args": {"pdf_path": PDF, "page_range": "1-2"},
    },
    "search_pdf_document": {
        "tier": "quick",
        "args": {
            "document_json": DOCUMENT_JSON,
            "query": "voltage profile",
            "top_k": 3,
        },
    },
    "find_pdf_figures": {
        "tier": "quick",
        "args": {"pdf_path": PDF, "render_dpi": 120},
    },
    "extract_pdf_figure_curves": {
        "tier": "heavy",
        "args": {
            "pdf_path": PDF,
            "figure_label": "3",
            "curve_count": 3,
            "panel_workers": 1,
        },
    },
    "process_pdf_chart_workflow": {
        "tier": "heavy",
        "args": {
            "pdf_path": PDF,
            "query": "Figure 3 voltage profiles",
            "figure_label": "3",
            "curve_count": 3,
        },
    },
    "process_pdf_document_figures": {
        "tier": "heavy",
        "args": {
            "pdf_path": PDF,
            "max_figures": 2,
            "curve_count": 0,
            "max_workers": 1,
            "panel_workers": 1,
        },
    },
    "process_paper": {
        "tier": "heavy",
        "args": {
            "pdf_path": PDF,
            "mode": "summary",
            "max_figures": 2,
            "extract_recipe": False,
            "max_workers": 1,
            "panel_workers": 1,
        },
    },
    "extract_curves": {
        "tier": "heavy",
        "args": {"image_path": IMAGE, "curve_count": 3},
    },
    "extract_curves_precision": {
        "tier": "heavy",
        "args": {"image_path": IMAGE, "curve_count": 3},
    },
    "count_chart_curves": {
        "tier": "heavy",
        "args": {"image_path": IMAGE, "model": "qwen3-vl-4b"},
    },
    "count_chart_curves_consensus": {
        "tier": "heavy",
        "args": {"image_path": IMAGE, "selection_policy": "balanced"},
    },
    "count_chart_curves_cv": {
        "tier": "heavy",
        "args": {"image_path": IMAGE},
    },
    "classify_chart_panel": {
        "tier": "heavy",
        "args": {"image_path": IMAGE, "model": "qwen3-vl-4b"},
    },
    "record_experiment": {
        "tier": "write",
        "args": {
            "record": {
                "project_id": "smoke-matrix",
                "sample_id": "sample-lifepo4",
                "project_title": "Smoke matrix verification",
                "formula": "LiFePO4",
                "title": "Smoke experiment",
                "status": "planned",
                "operator": "local-agent",
                "idempotency_key": "smoke-matrix-v1",
                "recipe": {},
                "process": {},
                "result": {},
            }
        },
    },
    "get_experiment": {
        "tier": "quick",
        "args": {"experiment_id": "__DYNAMIC__"},
    },
    "search_experiments": {
        "tier": "quick",
        "args": {"query": "LiFePO4", "limit": 3},
    },
    "record_approval": {
        "tier": "write",
        "args": {
            "experiment_id": "__DYNAMIC__",
            "action": "smoke",
            "decision": "approved",
            "approver": "smoke",
            "idempotency_key": "smoke-approval-v1",
        },
    },
    "discover_materials": {
        "tier": "network",
        "args": {"material_id": "mp-1020122"},
    },
    "compare_materials": {
        "tier": "network",
        "args": {
            "identifiers": ["mp-1020122", "mp-149"],
            "properties": ["formula", "band_gap_eV", "energy_above_hull_eV_per_atom"],
        },
    },
}


def _payload(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value if isinstance(value, dict) else {"result": value}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-heavy", action="store_true")
    parser.add_argument("--include-writes", action="store_true")
    parser.add_argument("--include-network", action="store_true")
    parser.add_argument("--tools", nargs="*")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval/local_agent_smoke_report.json",
    )
    args = parser.parse_args()
    tools = load_callable_tools()
    missing_cases = sorted(set(tools) - set(CASES))
    unknown_cases = sorted(set(CASES) - set(tools))
    selected = set(args.tools or tools)
    rows = []
    experiment_ids: list[str] = []
    # The ELN read/approval cases consume the id produced by record_experiment.
    # Keep that producer ahead of its dependants even though the default tool
    # order is alphabetical.
    ordered_names = sorted(
        selected,
        key=lambda item: (0 if item == "record_experiment" else 1, item),
    )
    for name in ordered_names:
        case = CASES.get(name)
        if case is None:
            rows.append({"tool": name, "status": "missing_case"})
            continue
        tier = case["tier"]
        if tier == "heavy" and not args.include_heavy:
            rows.append({"tool": name, "status": "skipped_heavy"})
            continue
        if tier == "write" and not args.include_writes:
            rows.append({"tool": name, "status": "skipped_write"})
            continue
        if tier == "network" and not args.include_network:
            rows.append({"tool": name, "status": "skipped_network"})
            continue
        call_args = json.loads(
            json.dumps(case["args"], ensure_ascii=False)
        )
        if call_args.get("experiment_id") == "__DYNAMIC__":
            if not experiment_ids:
                rows.append({
                    "tool": name,
                    "status": "skipped_no_experiment",
                })
                continue
            call_args["experiment_id"] = experiment_ids[-1]
        if name == "record_approval":
            suffix = uuid.uuid4().hex[:8]
            call_args["action"] = f"smoke-{suffix}"
            call_args["idempotency_key"] = f"smoke-approval-{suffix}"
        print(f"RUN {name} [{tier}]", flush=True)
        started = time.monotonic()
        try:
            result = _payload(tools[name](**call_args))
            elapsed = round(time.monotonic() - started, 3)
            status = str(result.get("status") or "unknown")
            result_data = result.get("result") or {}
            assertion_errors: list[str] = []
            for field, expected in case.get("expect_result", {}).items():
                actual = (
                    result_data.get(field)
                    if isinstance(result_data, dict)
                    else None
                )
                if actual != expected:
                    assertion_errors.append(
                        f"{field}: expected {expected!r}, got {actual!r}"
                    )
            if assertion_errors:
                status = "assertion_failed"
            if name == "record_experiment":
                experiment_id = result_data.get("experiment_id")
                if experiment_id:
                    experiment_ids.append(str(experiment_id))
            rows.append({
                "tool": name,
                "tier": tier,
                "status": status,
                "outcome_class": result.get("outcome_class"),
                "source": result.get("source"),
                "caveat": result.get("caveat"),
                "duration_ms": round(elapsed * 1000, 2),
                "arguments": call_args,
                "result": result_data,
                **({"assertion_errors": assertion_errors} if assertion_errors else {}),
            })
        except Exception as exc:
            rows.append({
                "tool": name,
                "tier": tier,
                "status": "exception",
                "error": f"{type(exc).__name__}: {exc}",
                "arguments": call_args,
            })
    summary = {
        "registry_tools": len(tools),
        "cases": len(CASES),
        "missing_cases": missing_cases,
        "unknown_cases": unknown_cases,
        "rows": rows,
        "passed": sum(
            row.get("status") in {"ok", "degraded", "interface_only", "partial"}
            for row in rows
        ),
        "failed": sum(
            row.get("status") in {
                "error",
                "exception",
                "missing_case",
                "assertion_failed",
            }
            for row in rows
        ),
        "skipped": sum(
            str(row.get("status", "")).startswith("skipped")
            for row in rows
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))
    for row in rows:
        print(
            f"{row['tool']:<36} {row.get('status', '?'):<20} "
            f"{row.get('duration_ms', '-')}"
        )


if __name__ == "__main__":
    main()
