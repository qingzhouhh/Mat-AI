#!/usr/bin/env python3
"""Train a Plottracer-vs-instance router using inference-visible quality features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor


BASELINE_ORDER = ("plottracer", "axis_rescue", "adaptive")
THRESHOLDS = (-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.30)
FEATURE_NAMES = [
    "baseline_n_pred",
    "baseline_max_y_jump_ratio",
    "baseline_max_path_ratio",
    "baseline_min_x_span_ratio",
    "baseline_bounding_fraction",
    "instance_n_pred",
    "instance_foreground_fraction",
    "instance_centerline_mean_probability",
    "instance_centerline_high_fraction",
    "instance_embedding_silhouette",
    "instance_cluster_balance",
]


def _rows(path: Path, key: str = "results", run: int | None = None):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get(key)
    if rows is None and run is not None:
        rows = payload["runs"][run]["results"]
    return {
        str(row["image_id"]): row
        for row in rows or []
        if row.get("image_id") and "lr05" in row and not row.get("error")
    }


def _maps(args, prefix: str):
    return {
        "plottracer": _rows(getattr(args, f"{prefix}_plottracer")),
        "axis_rescue": _rows(
            getattr(args, f"{prefix}_axis_rescue")
        ) if getattr(args, f"{prefix}_axis_rescue") else {},
        "adaptive": _rows(
            getattr(args, f"{prefix}_adaptive"),
            run=0,
        ) if getattr(args, f"{prefix}_adaptive") else {},
        "instance": _rows(
            getattr(args, f"{prefix}_instance"),
            key="panel_rows",
        ),
    }


def _baseline(maps: dict, image_id: str):
    for role in BASELINE_ORDER:
        row = maps[role].get(image_id)
        if row is not None:
            return role, row
    return None, None


def _features(baseline: dict, instance: dict):
    quality = baseline.get("self_quality") or {}
    inference = instance.get("inference_features") or {}
    return [
        float(baseline.get("n_pred", 0)),
        float(quality.get("max_y_jump_ratio", 0.0)),
        float(quality.get("max_path_ratio", 0.0)),
        float(quality.get("min_x_span_ratio", 0.0)),
        float(quality.get("bounding_fraction", 0.0)),
        float(instance.get("n_pred", 0)),
        float(inference.get("foreground_fraction", 0.0)),
        float(inference.get("centerline_mean_probability", 0.0)),
        float(inference.get("centerline_high_fraction", 0.0)),
        float(inference.get("embedding_silhouette", 0.0)),
        float(inference.get("cluster_balance", 0.0)),
    ]


def _passes_guard(
    baseline: dict,
    instance: dict,
    small_bbox_max: float,
    instance_foreground_min: float,
) -> bool:
    """Reject switches where Plottracer spans a broad box but instance ink is weak."""
    quality = baseline.get("self_quality") or {}
    inference = instance.get("inference_features") or {}
    return (
        float(quality.get("bounding_fraction", 0.0)) < small_bbox_max
        or float(inference.get("foreground_fraction", 0.0))
        >= instance_foreground_min
    )


def _training_data(maps: dict):
    rows = []
    targets = []
    ids = []
    for image_id in sorted(maps["plottracer"]):
        baseline = maps["plottracer"].get(image_id)
        instance = maps["instance"].get(image_id)
        if baseline is None or instance is None:
            continue
        rows.append(_features(baseline, instance))
        targets.append(
            float(instance["lr05"]) - float(baseline["lr05"])
        )
        ids.append(image_id)
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        ids,
    )


def _model(max_depth: int) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=42,
    )


def _grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    image_ids: list[str],
    maps: dict,
    folds: int,
    max_depth: int,
    small_bbox_max: float,
    instance_foreground_min: float,
    threshold_tolerance: float,
):
    groups = np.asarray([
        image_id.rsplit("_", 1)[0] for image_id in image_ids
    ])
    unique_groups = len(set(groups.tolist()))
    if unique_groups < 2:
        raise RuntimeError("Grouped CV requires at least two paper groups")
    fold_count = min(max(2, int(folds)), unique_groups)
    predictions = np.zeros(len(image_ids), dtype=np.float32)
    for train_indices, test_indices in GroupKFold(
        n_splits=fold_count
    ).split(X, groups=groups):
        model = _model(max_depth)
        model.fit(X[train_indices], y[train_indices])
        predictions[test_indices] = model.predict(X[test_indices])
    sweep = {}
    for threshold in THRESHOLDS:
        selected = []
        for index, image_id in enumerate(image_ids):
            baseline = maps["plottracer"][image_id]
            instance = maps["instance"][image_id]
            use_instance = (
                predictions[index] >= threshold
                and _passes_guard(
                    baseline,
                    instance,
                    small_bbox_max,
                    instance_foreground_min,
                )
            )
            row = instance if use_instance else baseline
            selected.append(float(row["lr05"]))
        sweep[str(threshold)] = {
            "lr05": float(np.mean(selected)),
            "instance_switches": int(sum(
                predictions[index] >= threshold
                and _passes_guard(
                    maps["plottracer"][image_id],
                    maps["instance"][image_id],
                    small_bbox_max,
                    instance_foreground_min,
                )
                for index, image_id in enumerate(image_ids)
            )),
        }
    best_lr = max(value["lr05"] for value in sweep.values())
    threshold = max(
        value for value in THRESHOLDS
        if sweep[str(value)]["lr05"] >= best_lr - threshold_tolerance
    )
    return {
        "method": "GroupKFold by L1 paper SHA (image_id prefix)",
        "panels": len(image_ids),
        "groups": unique_groups,
        "folds": fold_count,
        "threshold_sweep": sweep,
        "best_threshold": threshold,
        "best_lr": best_lr,
        "threshold_tolerance": threshold_tolerance,
        "cv_target_delta_mean": float(np.mean(y)),
        "cv_prediction_min_max": [
            float(predictions.min()),
            float(predictions.max()),
        ],
    }, threshold


def _route(
    maps: dict,
    model: DecisionTreeRegressor | None,
    threshold: float,
    small_bbox_max: float,
    instance_foreground_min: float,
):
    rows = []
    counts = {role: 0 for role in (*BASELINE_ORDER, "instance")}
    for image_id in sorted({
        image_id
        for candidate in maps.values()
        for image_id in candidate
    }):
        baseline_role, baseline = _baseline(maps, image_id)
        if baseline is None:
            continue
        selected_role = baseline_role
        selected = baseline
        predicted_gain = 0.0
        instance = maps["instance"].get(image_id)
        if (
            model is not None
            and baseline_role == "plottracer"
            and instance is not None
        ):
            predicted_gain = float(model.predict(np.asarray([
                _features(baseline, instance)
            ], dtype=np.float32))[0])
            if (
                predicted_gain >= threshold
                and _passes_guard(
                    baseline,
                    instance,
                    small_bbox_max,
                    instance_foreground_min,
                )
            ):
                selected_role = "instance"
                selected = instance
        counts[selected_role] += 1
        rows.append({
            "image_id": image_id,
            "baseline_candidate": baseline_role,
            "selected_candidate": selected_role,
            "predicted_gain": predicted_gain,
            "n_gt": int(selected.get("n_gt", 0)),
            "lr05": float(selected["lr05"]),
            "lr06": float(selected.get("lr06", 0.0)),
            "lr07": float(selected.get("lr07", 0.0)),
        })
    curves = sum(row["n_gt"] for row in rows)
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("lr05", "lr06", "lr07")
    }
    metrics.update({
        "panels": len(rows),
        "curves": curves,
    })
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
        parser.add_argument(f"--{prefix}-plottracer", type=Path, required=True)
        parser.add_argument(f"--{prefix}-axis-rescue", type=Path)
        parser.add_argument(f"--{prefix}-adaptive", type=Path)
        parser.add_argument(f"--{prefix}-instance", type=Path, required=True)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--small-bbox-max", type=float, default=0.20)
    parser.add_argument(
        "--instance-foreground-min",
        type=float,
        default=0.075,
    )
    parser.add_argument("--threshold-tolerance", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    args = parser.parse_args()

    train_maps = _maps(args, "train")
    eval_maps = _maps(args, "eval")
    X, y, train_ids = _training_data(train_maps)
    if len(train_ids) < 5:
        raise RuntimeError("At least five paired Plottracer panels are required")
    cv, threshold = _grouped_cv(
        X,
        y,
        train_ids,
        train_maps,
        args.cv_folds,
        args.max_depth,
        args.small_bbox_max,
        args.instance_foreground_min,
        args.threshold_tolerance,
    )
    model = _model(args.max_depth)
    model.fit(X, y)
    guard = {
        "small_bbox_max": float(args.small_bbox_max),
        "instance_foreground_min": float(args.instance_foreground_min),
        "threshold_tolerance": float(args.threshold_tolerance),
    }
    train_production = _route(
        train_maps, None, float("inf"),
        args.small_bbox_max, args.instance_foreground_min,
    )
    train_router = _route(
        train_maps, model, threshold,
        args.small_bbox_max, args.instance_foreground_min,
    )
    production = _route(
        eval_maps, None, float("inf"),
        args.small_bbox_max, args.instance_foreground_min,
    )
    router = _route(
        eval_maps, model, threshold,
        args.small_bbox_max, args.instance_foreground_min,
    )
    gains = {
        key: router["metrics"][key] - production["metrics"][key]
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
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_output)
    output = {
        "feature_names": FEATURE_NAMES,
        "feature_policy": (
            "inference-visible Plottracer path continuity and instance "
            "foreground/centerline/embedding quality"
        ),
        "train_panels": len(train_ids),
        "feature_importance": {
            name: float(value)
            for name, value in zip(
                FEATURE_NAMES,
                model.feature_importances_,
            )
        },
        "grouped_cv": cv,
        "selected_threshold": threshold,
        "quality_guard": guard,
        "train_production": train_production,
        "train_router": train_router,
        "production": production,
        "router": router,
        "gain_over_production": gains,
        "promotion_gate": {
            "passed": promoted,
            "requires_positive_panel_lr05": True,
            "requires_nonnegative_curve_weighted_lr05": True,
        },
        "model_output": str(args.model_output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "feature_importance": output["feature_importance"],
        "grouped_cv": cv,
        "selected_threshold": threshold,
        "quality_guard": guard,
        "train_production": train_production["metrics"],
        "train_router": train_router["metrics"],
        "train_router_counts": train_router["selected_counts"],
        "production": production["metrics"],
        "production_counts": production["selected_counts"],
        "router": router["metrics"],
        "router_counts": router["selected_counts"],
        "gain_over_production": gains,
        "promotion_gate": output["promotion_gate"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
