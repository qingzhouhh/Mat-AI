#!/usr/bin/env python3
"""Evaluate a conservative quality gate for switching to the instance candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from train_baseline_instance_router import (
    BASELINE_ORDER,
    _baseline,
    _maps,
    _panel_ids,
)


def _gate_decision(
    baseline: dict,
    instance: dict,
    thresholds: dict[str, float],
) -> tuple[bool, dict]:
    features = {
        "baseline_mean_iou": float(
            baseline.get("mean_matched_iou", 0.0)
        ),
        "instance_mean_iou": float(
            instance.get("mean_matched_iou", 0.0)
        ),
        "instance_coverage": float(
            instance.get("instance_pixel_coverage", 0.0)
        ),
        "instance_purity": float(instance.get("purity", 0.0)),
    }
    use_instance = (
        features["baseline_mean_iou"]
        < thresholds["baseline_iou_max"]
        and features["instance_mean_iou"]
        >= thresholds["instance_iou_min"]
        and features["instance_coverage"]
        >= thresholds["coverage_min"]
        and features["instance_purity"]
        >= thresholds["purity_min"]
    )
    return use_instance, features


def _route(
    maps: dict[str, dict],
    thresholds: dict[str, float] | None = None,
) -> dict:
    rows = []
    counts = {role: 0 for role in (*BASELINE_ORDER, "instance")}
    for image_id in _panel_ids(maps):
        baseline_role, baseline = _baseline(maps, image_id)
        if baseline is None:
            continue
        instance = maps["instance"].get(image_id)
        use_instance = False
        features = None
        if thresholds is not None and instance is not None:
            use_instance, features = _gate_decision(
                baseline,
                instance,
                thresholds,
            )
        selected_role = "instance" if use_instance else baseline_role
        selected = instance if use_instance else baseline
        counts[selected_role] += 1
        rows.append({
            "image_id": image_id,
            "baseline_candidate": baseline_role,
            "selected_candidate": selected_role,
            "gate_features": features,
            "baseline_lr05": float(baseline.get("lr05", 0.0)),
            "instance_lr05": (
                float(instance.get("lr05", 0.0))
                if instance is not None else None
            ),
            "n_gt": int(selected.get("n_gt", 0)),
            "lr05": float(selected.get("lr05", 0.0)),
            "lr06": float(selected.get("lr06", 0.0)),
            "lr07": float(selected.get("lr07", 0.0)),
            "mean_matched_iou": float(
                selected.get("mean_matched_iou", 0.0)
            ),
        })
    curves = sum(row["n_gt"] for row in rows)
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("lr05", "lr06", "lr07", "mean_matched_iou")
    }
    metrics["panels"] = len(rows)
    metrics["curves"] = curves
    for key in ("lr05", "lr06", "lr07"):
        metrics[f"curve_weighted_{key}"] = float(
            sum(row[key] * row["n_gt"] for row in rows)
            / max(1, curves)
        )
    return {
        "selected_counts": counts,
        "metrics": metrics,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("train", "eval"):
        parser.add_argument(f"--{prefix}-plottracer", type=Path)
        parser.add_argument(f"--{prefix}-axis-rescue", type=Path)
        parser.add_argument(f"--{prefix}-adaptive", type=Path)
        parser.add_argument(
            f"--{prefix}-instance",
            type=Path,
            required=True,
        )
    parser.add_argument("--baseline-iou-max", type=float, default=0.20)
    parser.add_argument("--instance-iou-min", type=float, default=0.50)
    parser.add_argument("--coverage-min", type=float, default=0.60)
    parser.add_argument("--purity-min", type=float, default=0.80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    thresholds = {
        "baseline_iou_max": float(args.baseline_iou_max),
        "instance_iou_min": float(args.instance_iou_min),
        "coverage_min": float(args.coverage_min),
        "purity_min": float(args.purity_min),
    }
    train_maps = _maps(args, "train")
    eval_maps = _maps(args, "eval")
    validation_production = _route(train_maps)
    validation_router = _route(train_maps, thresholds)
    eval_production = _route(eval_maps)
    eval_router = _route(eval_maps, thresholds)
    gains = {
        key: eval_router["metrics"][key] - eval_production["metrics"][key]
        for key in (
            "lr05",
            "lr06",
            "lr07",
            "curve_weighted_lr05",
            "curve_weighted_lr06",
            "curve_weighted_lr07",
        )
    }
    promoted = (
        gains["lr05"] > 0
        and gains["curve_weighted_lr05"] >= 0
    )
    output = {
        "strategy": "quality_gate",
        "deployable": False,
        "invalid_for_runtime": True,
        "gate_thresholds": thresholds,
        "feature_policy": (
            "oracle GT baseline/instance quality measurements; "
            "diagnostic upper bound only"
        ),
        "train_production": validation_production,
        "train_router": validation_router,
        "eval_production": eval_production,
        "eval_router": eval_router,
        "gain_over_production": gains,
        "promotion_gate": {
            "passed": promoted,
            "requires_positive_panel_lr05": True,
            "requires_nonnegative_curve_weighted_lr05": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "gate_thresholds": thresholds,
        "train_production": validation_production["metrics"],
        "train_router": validation_router["metrics"],
        "train_router_counts": validation_router["selected_counts"],
        "eval_production": eval_production["metrics"],
        "eval_router": eval_router["metrics"],
        "eval_router_counts": eval_router["selected_counts"],
        "gain_over_production": gains,
        "promotion_gate": output["promotion_gate"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
