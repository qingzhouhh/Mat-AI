#!/usr/bin/env python3
"""Convert MatCurvs-Reasoning QA into deterministic engineering task specs."""
# ##20261214 qing.zhou [PROJECT-ONLY]
# L2 QA 是可执行曲线计算问题的来源，但自然语言不适合直接调度工具。
# 本脚本把 QA 记录转换为带参数、坐标要求、输出字段和期望值的 task spec。
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TOLERANCES = {
    "y_at_x": {"relative": 0.03, "absolute": 1e-6},
    "argmax_in_range": {"relative": 0.03, "absolute": 1e-6},
    "fwhm_main_peak": {"relative": 0.10, "absolute": 1e-6},
    "stacked_intensity_offset": {"relative": 0.10, "absolute": 1e-6},
    "raman_top3_peaks": {"relative": 0.03, "absolute": 1e-6},
    "raman_id_ig_ratio": {"relative": 0.10, "absolute": 1e-6},
    "eis_high_freq_intercept": {"relative": 0.10, "absolute": 1e-6},
    "y_amplitude": {"relative": 0.03, "absolute": 1e-6},
}

TASK_SPECS: dict[str, dict[str, Any]] = {
    "y_at_x": {
        "operation": "curve.interpolate_y",
        "tool_task": "y_at_x",
        "output_field": "y_at_x",
        "requires_real_x": True,
        "requires_real_y": True,
    },
    "argmax_in_range": {
        "operation": "curve.argmax_x_in_range",
        "tool_task": "argmax_in_range",
        "output_field": "argmax_x",
        "requires_real_x": True,
        "requires_real_y": False,
    },
    "fwhm_main_peak": {
        "operation": "curve.fwhm_main_peak",
        "tool_task": "fwhm_main_peak",
        "output_field": "fwhm",
        "requires_real_x": True,
        "requires_real_y": True,
    },
    "stacked_intensity_offset": {
        "operation": "curve.stacked_baseline_offset",
        "tool_task": "stacked_intensity_offset",
        "output_field": "offset_upper_minus_lower",
        "requires_real_x": False,
        "requires_real_y": True,
    },
    "raman_top3_peaks": {
        "operation": "raman.top_peaks",
        "tool_task": "raman_top3_peaks",
        "output_field": "top_peaks_x",
        "requires_real_x": True,
        "requires_real_y": False,
    },
    "raman_id_ig_ratio": {
        "operation": "raman.id_ig_ratio",
        "tool_task": "raman_id_ig_ratio",
        "output_field": "id_ig_ratio",
        "requires_real_x": True,
        "requires_real_y": True,
    },
    "eis_high_freq_intercept": {
        "operation": "eis.high_frequency_intercept",
        "tool_task": "eis_high_freq_intercept",
        "output_field": "high_frequency_intercept",
        "requires_real_x": True,
        "requires_real_y": False,
    },
    "y_amplitude": {
        "operation": "curve.peak_to_peak_amplitude",
        "tool_task": "y_amplitude",
        "output_field": "y_amplitude",
        "requires_real_x": False,
        "requires_real_y": True,
    },
}

FAMILY_X_UNIT = {
    "XRD": "degree",
    "XPS": "eV",
    "Raman": "cm^-1",
    "EIS": "ohm",
    "XAFS": "eV",
}


def _task_arguments(record: dict[str, Any]) -> dict[str, Any]:
    task = str(record["task"])
    common = {"curve_label": record.get("curve_label")}
    if task == "y_at_x":
        return {**common, "x_query": record.get("x_query")}
    if task == "argmax_in_range":
        return {
            **common,
            "range_a": record.get("range_a"),
            "range_b": record.get("range_b"),
        }
    if task == "stacked_intensity_offset":
        return {
            "curve_label": record.get("curve_label_lower"),
            "secondary_curve_label": record.get("curve_label_upper"),
        }
    return common


def _engineering_question(record: dict[str, Any]) -> str:
    task = str(record["task"])
    curve = record.get("curve_label") or record.get("curve_label_lower")
    if task == "y_at_x":
        return f"计算 {curve} 在 x={record.get('x_query'):.6g} 处的 y 插值。"
    if task == "argmax_in_range":
        return (
            f"计算 {curve} 在 x∈[{record.get('range_a'):.6g}, "
            f"{record.get('range_b'):.6g}] 内最大 y 对应的 x。"
        )
    if task == "fwhm_main_peak":
        return f"计算 {curve} 主峰的半高宽 FWHM。"
    if task == "stacked_intensity_offset":
        return (
            f"计算 {record.get('curve_label_upper')} 相对 "
            f"{record.get('curve_label_lower')} 的基线强度偏移。"
        )
    if task == "raman_top3_peaks":
        return f"列出 {curve} 最显著的 Raman 峰位，按 x 升序。"
    if task == "raman_id_ig_ratio":
        return f"计算 {curve} 的 Raman I_D/I_G 强度比。"
    if task == "eis_high_freq_intercept":
        return f"计算 {curve} 的 EIS 高频实轴截距。"
    if task == "y_amplitude":
        return f"计算 {curve} 的峰到峰幅值 max(y)-min(y)。"
    return str(record.get("question") or task)


def record_to_question_spec(
    record: dict[str, Any],
    *,
    tolerance_scale: float = 1.0,
) -> dict[str, Any]:
    """Build one machine-executable spec from an L2 QA record."""
    task = str(record.get("task") or "")
    spec = TASK_SPECS.get(task)
    tolerance = dict(DEFAULT_TOLERANCES.get(task, {
        "relative": 0.05,
        "absolute": 1e-6,
    }))
    tolerance["relative"] = round(
        float(tolerance["relative"]) * float(tolerance_scale),
        9,
    )
    required_curves = [
        value for value in (
            record.get("curve_label"),
            record.get("curve_label_lower"),
            record.get("curve_label_upper"),
        )
        if value
    ]
    return {
        "schema_version": "matcurvs-question-spec/v1",
        "source_item_id": record.get("item_id"),
        "source_set": record.get("set"),
        "panel_id": record.get("panel_id"),
        "family": record.get("family"),
        "level": record.get("level"),
        "image_path": record.get("image_path"),
        "l1_json_path": record.get("l1_json_path"),
        "natural_language_question": record.get("question"),
        "engineering_question": _engineering_question(record),
        "supported": spec is not None,
        "engineering_task": (
            {
                "operation": spec["operation"],
                "executor": "analyze_curve_file",
                "tool_task": spec["tool_task"],
                "arguments": _task_arguments(record),
                "output_field": spec["output_field"],
            }
            if spec
            else None
        ),
        "requirements": {
            "coordinate_space": "real",
            "requires_real_x": bool(spec and spec["requires_real_x"]),
            "requires_real_y": bool(spec and spec["requires_real_y"]),
            "x_unit": (
                str(record.get("x_label") or "").strip()
                or FAMILY_X_UNIT.get(str(record.get("family") or ""), "")
            ),
            "required_curves": list(dict.fromkeys(required_curves)),
            "minimum_points": 3,
        },
        "expected": {
            "value": record.get("gt_answer"),
            "tolerance": tolerance,
            "ground_truth_source": record.get("gt_source"),
        },
        "provenance": {
            "battery": record.get("battery"),
            "source_sha": record.get("sha"),
            "panel": record.get("panel"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path(
            "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l2/"
            "matcurvs_reasoning/mr_set_scaled.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/reasoning/question_specs.jsonl",
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--families", nargs="*")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tolerance-scale", type=float, default=1.0)
    parser.add_argument(
        "--only-available",
        action="store_true",
        help="Keep only records whose l1_json_path exists under dataset root",
    )
    args = parser.parse_args()

    selected_families = set(args.families or [])
    selected_tasks = set(args.tasks or [])
    records = []
    for line in args.questions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if selected_families and record.get("family") not in selected_families:
            continue
        if selected_tasks and record.get("task") not in selected_tasks:
            continue
        if args.only_available:
            relative = record.get("l1_json_path")
            if (
                not relative
                or args.dataset_root is None
                or not (args.dataset_root / str(relative)).is_file()
            ):
                continue
        records.append(record)
        if args.limit and len(records) >= args.limit:
            break

    specs = [
        record_to_question_spec(
            record,
            tolerance_scale=args.tolerance_scale,
        )
        for record in records
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(
            json.dumps(spec, ensure_ascii=False) + "\n"
            for spec in specs
        ),
        encoding="utf-8",
    )
    summary_path = args.summary or args.output.with_suffix(".summary.json")
    by_task: dict[str, int] = {}
    by_family: dict[str, int] = {}
    for spec in specs:
        engineering_task = spec.get("engineering_task")
        task_name = (
            str(engineering_task.get("tool_task"))
            if engineering_task
            else "unsupported"
        )
        by_task[task_name] = by_task.get(task_name, 0) + 1
        by_family[str(spec.get("family") or "unknown")] = (
            by_family.get(str(spec.get("family") or "unknown"), 0) + 1
        )
    summary = {
        "questions_file": str(args.questions),
        "output_file": str(args.output),
        "records": len(specs),
        "supported": sum(bool(spec["supported"]) for spec in specs),
        "unsupported": sum(not spec["supported"] for spec in specs),
        "by_task": dict(sorted(by_task.items())),
        "by_family": dict(sorted(by_family.items())),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
