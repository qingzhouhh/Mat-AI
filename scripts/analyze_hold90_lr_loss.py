#!/usr/bin/env python3
"""拆分 Hold-90 在 LR0.6/LR0.7 严格阈值下的损失来源。

输入是 ``evaluate_agent_hybrid_hold90.py`` 生成的评测 JSON。脚本同时给出：
  - 按提取来源（lite / Plottracer / foreground）的损失；
  - IoU 区间、近失区间和缺失曲线折算后的零分；
  - 多轮结果之间关键指标的差值。

缺失预测的 GT 曲线按 IoU=0 计入，避免只统计已匹配曲线时高估严格阈值表现。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def _panel_curve_rows(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """把面板结果展开成“每条 GT 曲线一行”，缺失曲线补 IoU=0。"""
    rows: list[dict[str, Any]] = []
    for record in records:
        if record.get("error"):
            continue
        n_gt = int(record.get("n_gt") or 0)
        ious = [float(value) for value in record.get("matched_ious") or []]
        # 多预测曲线不会增加 GT 曲线数；欠预测的 GT 曲线必须以零分进入统计。
        gt_ious = (ious + [0.0] * n_gt)[:n_gt]
        for index, iou in enumerate(gt_ious):
            rows.append({
                "image_id": str(record.get("image_id") or ""),
                "source": str(record.get("source") or "unknown"),
                "curve_index": index,
                "iou": iou,
            })
    return rows


def _curve_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    ious = [float(row["iou"]) for row in rows]
    passed = {
        "lr05": sum(value >= 0.5 for value in ious),
        "lr06": sum(value >= 0.6 for value in ious),
        "lr07": sum(value >= 0.7 for value in ious),
    }
    buckets = {
        "below_0.50": sum(value < 0.5 for value in ious),
        "0.50_to_below_0.60": sum(0.5 <= value < 0.6 for value in ious),
        "0.60_to_below_0.70": sum(0.6 <= value < 0.7 for value in ious),
        "at_least_0.70": sum(value >= 0.7 for value in ious),
    }
    return {
        "gt_curves": total,
        "passed_curves": passed,
        "curve_weighted": {
            key: _ratio(count, total)
            for key, count in passed.items()
        },
        "mean_iou_over_gt": _mean(ious),
        "iou_buckets": buckets,
    }


def _loss_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ious = [float(row["iou"]) for row in rows]
    total = len(ious)

    def _part(predicate) -> int:
        return sum(bool(predicate(value)) for value in ious)

    return {
        "lr06": {
            "gt_curves": total,
            "passed": _part(lambda value: value >= 0.6),
            "loss": _part(lambda value: value < 0.6),
            "near_miss_0.55_to_0.60": _part(
                lambda value: 0.55 <= value < 0.6
            ),
            "moderate_0.50_to_0.55": _part(
                lambda value: 0.50 <= value < 0.55
            ),
            "structural_below_0.50": _part(lambda value: value < 0.5),
        },
        "lr07": {
            "gt_curves": total,
            "passed": _part(lambda value: value >= 0.7),
            "loss": _part(lambda value: value < 0.7),
            "near_miss_0.65_to_0.70": _part(
                lambda value: 0.65 <= value < 0.7
            ),
            "moderate_0.60_to_0.65": _part(
                lambda value: 0.60 <= value < 0.65
            ),
            "structural_below_0.60": _part(lambda value: value < 0.6),
        },
    }


def _group_panel_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [record for record in records if not record.get("error")]
    total = len(valid)
    return {
        "panels": total,
        "exact_count_panels": sum(
            bool(record.get("exact_count")) for record in valid
        ),
        "panel_mean": {
            key: _mean(float(record.get(key) or 0.0) for record in valid)
            for key in ("lr05", "lr06", "lr07", "mean_matched_iou")
        },
    }


def _analyze_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = list(payload.get("results") or [])
    curve_rows = _panel_curve_rows(records)
    curve_summary = _curve_summary(curve_rows)

    source_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in curve_rows:
        source_groups[row["source"]].append(row)
    for record in records:
        if not record.get("error"):
            source_records[str(record.get("source") or "unknown")].append(record)

    by_source = {}
    for source, rows in sorted(source_groups.items()):
        by_source[source] = {
            **_group_panel_summary(source_records.get(source, [])),
            **_curve_summary(rows),
        }
    run = {
        "path": str(path),
        "run_id": payload.get("run_id"),
        "panels": int(payload.get("metrics", {}).get("panels_expected") or len(records)),
        "valid_panels": sum(not record.get("error") for record in records),
        "errors": sum(bool(record.get("error")) for record in records),
        "trajectory_cache_hits": sum(
            bool(record.get("trajectory_cache_hit")) for record in records
        ),
        "metrics": payload.get("metrics", {}),
        "curve_summary": curve_summary,
        "loss_breakdown": _loss_breakdown(curve_rows),
        "by_source": by_source,
    }
    return run, curve_rows


def _metric_delta(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "lr05",
        "lr06",
        "lr07",
        "curve_weighted_lr05",
        "curve_weighted_lr06",
        "curve_weighted_lr07",
        "mean_matched_iou",
        "median_panel_latency_seconds",
    )
    return {
        key: float(current.get(key) or 0.0) - float(baseline.get(key) or 0.0)
        for key in keys
    }


def _print_summary(report: dict[str, Any]) -> None:
    for run in report["runs"]:
        metrics = run["metrics"]
        print(
            f"{run['run_id']}: panels={run['valid_panels']}/{run['panels']}, "
            f"cache_hits={run['trajectory_cache_hits']}, "
            f"LR0.5={metrics.get('lr05', 0):.2%}, "
            f"LR0.6={metrics.get('lr06', 0):.2%}, "
            f"LR0.7={metrics.get('lr07', 0):.2%}, "
            f"IoU={metrics.get('mean_matched_iou', 0):.4f}"
        )
        for source, data in run["by_source"].items():
            print(
                f"  source={source}: curves={data['gt_curves']}, "
                f"curve-LR0.5={data['curve_weighted']['lr05']:.2%}, "
                f"curve-LR0.6={data['curve_weighted']['lr06']:.2%}, "
                f"curve-LR0.7={data['curve_weighted']['lr07']:.2%}, "
                f"IoU={data['mean_iou_over_gt']:.4f}"
            )
        lr06 = run["loss_breakdown"]["lr06"]
        lr07 = run["loss_breakdown"]["lr07"]
        print(
            "  LR0.6 loss="
            f"{lr06['loss']} (near .55-.60={lr06['near_miss_0.55_to_0.60']}, "
            f"moderate .50-.55={lr06['moderate_0.50_to_0.55']}, "
            f"structural<.50={lr06['structural_below_0.50']})"
        )
        print(
            "  LR0.7 loss="
            f"{lr07['loss']} (near .65-.70={lr07['near_miss_0.65_to_0.70']}, "
            f"moderate .60-.65={lr07['moderate_0.60_to_0.65']}, "
            f"structural<.60={lr07['structural_below_0.60']})"
        )
    for comparison in report.get("comparisons") or []:
        deltas = comparison["delta"]
        print(
            f"delta {comparison['baseline']} -> {comparison['run']}: "
            f"LR0.6={deltas['lr06']:+.2%}, LR0.7={deltas['lr07']:+.2%}, "
            f"IoU={deltas['mean_matched_iou']:+.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    analyzed = [_analyze_run(path) for path in args.runs]
    runs = [item[0] for item in analyzed]
    comparisons = []
    if len(runs) > 1:
        baseline = runs[0]
        for current in runs[1:]:
            comparisons.append({
                "baseline": baseline["run_id"] or baseline["path"],
                "run": current["run_id"] or current["path"],
                "delta": _metric_delta(current["metrics"], baseline["metrics"]),
            })

    report = {
        "schema_version": "1.0",
        "runs": runs,
        "comparisons": comparisons,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    _print_summary(report)


if __name__ == "__main__":
    main()
