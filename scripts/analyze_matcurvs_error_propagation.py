#!/usr/bin/env python3
"""Summarize cross-module error propagation from existing MatCurvs reports.

This script is a read-only diagnostic.  It consumes the already locked
Oracle-K and Auto-K baseline reports, keeps their panel IDs separate, and does
not tune thresholds, modify datasets, or run a new Holdout evaluation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORACLE_REPORT = (
    ROOT
    / "eval/agent_hybrid_hold90_20261217/v92_hold90_merged_20261219.json"
)
DEFAULT_AUTO_K_REPORT = (
    ROOT
    / "eval/agent_hybrid_hold90_20261217/v93_hold90_final_20261220.json"
)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return f"<external>/{path.name}"


def _quantile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _oracle_record(record: dict[str, Any]) -> dict[str, Any]:
    return record


def _auto_record(record: dict[str, Any]) -> dict[str, Any]:
    run = record.get("auto_k_run")
    if not isinstance(run, dict):
        return record
    merged = dict(record)
    merged.update(run)
    return merged


def _metric_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    panels = len(records)
    valid = [record for record in records if not record.get("error")]
    gt_curves = sum(_int(record.get("n_gt")) for record in valid)
    matched05 = sum(
        _int((record.get("matched_counts") or {}).get("lr05"))
        for record in valid
    )
    matched06 = sum(
        _int((record.get("matched_counts") or {}).get("lr06"))
        for record in valid
    )
    matched07 = sum(
        _int((record.get("matched_counts") or {}).get("lr07"))
        for record in valid
    )
    lr05_values = [_float(record.get("lr05")) for record in valid]
    lr06_values = [_float(record.get("lr06")) for record in valid]
    lr07_values = [_float(record.get("lr07")) for record in valid]
    mean_iou_values = [_float(record.get("mean_matched_iou")) for record in valid]
    count_errors = [
        abs(_int(record.get("n_pred")) - _int(record.get("n_gt")))
        for record in valid
    ]
    return {
        "panels": panels,
        "valid_panels": len(valid),
        "error_panels": panels - len(valid),
        "gt_curves": gt_curves,
        "panel_lr05": _ratio(sum(lr05_values), panels),
        "panel_lr06": _ratio(sum(lr06_values), panels),
        "panel_lr07": _ratio(sum(lr07_values), panels),
        "curve_weighted_lr05": _ratio(matched05, gt_curves),
        "curve_weighted_lr06": _ratio(matched06, gt_curves),
        "curve_weighted_lr07": _ratio(matched07, gt_curves),
        "mean_matched_iou": _ratio(sum(mean_iou_values), panels),
        "exact_count_panels": sum(error == 0 for error in count_errors),
        "exact_count_rate": _ratio(
            sum(error == 0 for error in count_errors),
            len(valid),
        ),
        "mean_abs_count_error": _ratio(sum(count_errors), len(valid)),
        "zero_lr05_panels": sum(value <= 0.0 for value in lr05_values),
        "partial_lr05_panels": sum(
            0.0 < value < 1.0 for value in lr05_values
        ),
        "full_lr05_panels": sum(value >= 1.0 for value in lr05_values),
        "latency_seconds_p50": _quantile(
            [_float(record.get("latency_seconds")) for record in valid],
            0.5,
        ),
        "latency_seconds_p95": _quantile(
            [_float(record.get("latency_seconds")) for record in valid],
            0.95,
        ),
    }


def _group_by(
    records: list[dict[str, Any]],
    key: Callable[[dict[str, Any]], str],
) -> dict[str, dict[str, Any]]:
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    return {
        name: _metric_summary(group)
        for name, group in sorted(groups.items())
    }


def _count_values(
    records: list[dict[str, Any]],
    key: Callable[[dict[str, Any]], Any],
) -> dict[str, int]:
    counts: defaultdict[str, int] = defaultdict(int)
    for record in records:
        counts[str(key(record))] += 1
    return dict(sorted(counts.items()))


def _n_gt_bucket(record: dict[str, Any]) -> str:
    count = _int(record.get("n_gt"))
    if count <= 1:
        return "1"
    if count == 2:
        return "2"
    if count <= 4:
        return "3-4"
    return "5+"


def _count_direction(record: dict[str, Any]) -> str:
    predicted = _int(record.get("n_pred"))
    truth = _int(record.get("n_gt"))
    if predicted == truth:
        return "exact"
    return "over" if predicted > truth else "under"


def _count_error_bucket(record: dict[str, Any]) -> str:
    error = abs(_int(record.get("n_pred")) - _int(record.get("n_gt")))
    if error == 0:
        return "0"
    if error == 1:
        return "1"
    if error <= 3:
        return "2-3"
    return "4+"


def build_report(oracle_path: Path, auto_k_path: Path) -> dict[str, Any]:
    oracle_payload = json.loads(oracle_path.read_text(encoding="utf-8"))
    auto_payload = json.loads(auto_k_path.read_text(encoding="utf-8"))
    oracle_raw = [item for item in oracle_payload.get("results") or [] if isinstance(item, dict)]
    auto_raw = [item for item in auto_payload.get("results") or [] if isinstance(item, dict)]
    oracle_records = [_oracle_record(item) for item in oracle_raw]
    auto_records = [_auto_record(item) for item in auto_raw]

    oracle_ids = {str(item.get("image_id")) for item in oracle_records}
    auto_ids = {str(item.get("image_id")) for item in auto_records}
    common_ids = oracle_ids & auto_ids

    oracle_summary = _metric_summary(oracle_records)
    auto_summary = _metric_summary(auto_records)
    auto_by_direction = _group_by(auto_records, _count_direction)

    wrong_records = [
        record for record in auto_records if _count_direction(record) != "exact"
    ]
    wrong_summary = _metric_summary(wrong_records)
    exact_records = [
        record for record in auto_records if _count_direction(record) == "exact"
    ]
    exact_summary = _metric_summary(exact_records)

    source_groups = _group_by(
        oracle_records,
        lambda record: str(record.get("source") or "unknown"),
    )
    auto_source_groups = _group_by(
        auto_records,
        lambda record: str(record.get("source") or "unknown"),
    )

    oracle_source_lite = source_groups.get("matcurvs_lite") or {}
    oracle_source_plot = source_groups.get("plottracer") or {}
    route_gap = None
    if (
        oracle_source_lite.get("panel_lr05") is not None
        and oracle_source_plot.get("panel_lr05") is not None
    ):
        route_gap = float(oracle_source_lite["panel_lr05"]) - float(
            oracle_source_plot["panel_lr05"]
        )

    count_gap = None
    if (
        exact_summary.get("panel_lr05") is not None
        and wrong_summary.get("panel_lr05") is not None
    ):
        count_gap = float(exact_summary["panel_lr05"]) - float(
            wrong_summary["panel_lr05"]
        )

    return {
        "schema_version": "materials-agent/matcurvs-error-propagation/v1",
        "scope": "read_only_locked_baseline_analysis",
        "inputs": {
            "oracle_k": {
                "path": _display_path(oracle_path),
                "run_id": oracle_payload.get("run_id"),
                "sha256": _sha256(oracle_path),
                "panel_count": len(oracle_records),
            },
            "auto_k": {
                "path": _display_path(auto_k_path),
                "run_id": auto_payload.get("run_id"),
                "sha256": _sha256(auto_k_path),
                "panel_count": len(auto_records),
            },
            "matched_panel_ids": len(common_ids),
            "oracle_only_panel_ids": len(oracle_ids - auto_ids),
            "auto_only_panel_ids": len(auto_ids - oracle_ids),
        },
        "oracle_k": {
            "overall": oracle_summary,
            "by_n_gt": _group_by(oracle_records, _n_gt_bucket),
            "by_source": source_groups,
            "by_x_axis_calibrated": _group_by(
                oracle_records,
                lambda record: str(bool(record.get("x_axis_calibrated"))).lower(),
            ),
            "by_y_axis_calibrated": _group_by(
                oracle_records,
                lambda record: str(bool(record.get("y_axis_calibrated"))).lower(),
            ),
            "by_curve_quality_flag": _group_by(
                oracle_records,
                lambda record: str(bool(record.get("curve_quality_passed"))).lower(),
            ),
            "instance_router_selected": _count_values(
                oracle_records,
                lambda record: record.get("instance_router_selected") or "not_recorded",
            ),
            "instance_router_status": _count_values(
                oracle_records,
                lambda record: record.get("instance_router_status") or "not_recorded",
            ),
            "evidence_fusion_applied": _count_values(
                oracle_records,
                lambda record: (
                    record.get("evidence_fusion") or {}
                ).get("applied", "not_recorded"),
            ),
        },
        "auto_k": {
            "overall": auto_summary,
            "by_count_direction": auto_by_direction,
            "by_abs_count_error": _group_by(auto_records, _count_error_bucket),
            "by_source": auto_source_groups,
        },
        "error_propagation": {
            "exact_count_panels": exact_summary,
            "wrong_count_panels": wrong_summary,
            "panel_lr05_gap_exact_minus_wrong": count_gap,
            "mean_matched_iou_gap_exact_minus_wrong": (
                float(exact_summary["mean_matched_iou"])
                - float(wrong_summary["mean_matched_iou"])
                if exact_summary.get("mean_matched_iou") is not None
                and wrong_summary.get("mean_matched_iou") is not None
                else None
            ),
            "route_panel_lr05_gap_lite_minus_plottracer": route_gap,
        },
        "availability": {
            "panel_detection_accuracy": "unavailable_in_current_reports",
            "legend_binding_accuracy": "unavailable_no_legend_gt",
            "peak_position_accuracy": "unavailable_no_peak_gt",
            "end_to_end_scientific_success_rate": "not_defined_by_current_baseline",
            "curve_structure_metrics": "available",
            "curve_count_metrics": "available",
            "axis_calibration_metrics": "available",
        },
        "boundary": (
            "本报告只分析既有锁定 v92/v93 基线的逐面板结果；Holdout 不用于阈值、规则或模型选择。"
            "曲线结构与计数指标不能替代完整科研结论正确率。"
        ),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle-report",
        type=Path,
        default=DEFAULT_ORACLE_REPORT,
    )
    parser.add_argument(
        "--auto-k-report",
        type=Path,
        default=DEFAULT_AUTO_K_REPORT,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    oracle_path = args.oracle_report.resolve()
    auto_k_path = args.auto_k_report.resolve()
    payload = build_report(oracle_path, auto_k_path)
    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        _write_json(output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
