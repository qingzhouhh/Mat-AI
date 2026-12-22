#!/usr/bin/env python3
"""Train a conservative baseline-vs-instance panel router."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold


BASELINE_ORDER = ("plottracer", "axis_rescue", "adaptive")
THRESHOLDS = (-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.30, 0.40)
FEATURE_NAMES = [
    "baseline_n_pred",
    "baseline_n_gt",
    "baseline_exact_count",
    "baseline_mean_iou",
    "instance_n_pred",
    "instance_n_gt",
    "instance_count_diff",
    "instance_mean_iou",
    "instance_centerline_f1",
    "instance_centerline_chamfer",
    "instance_foreground_iou",
    "instance_foreground_recall",
    "instance_coverage",
    "instance_purity",
]


def _load_rows(path: Path | None, runs_index: int | None = None) -> dict:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("panel_rows")
    if rows is None:
        rows = payload.get("results")
    if rows is None and runs_index is not None:
        rows = payload["runs"][runs_index]["results"]
    return {
        str(row["image_id"]): row
        for row in rows or []
        if row.get("image_id") and "lr05" in row and not row.get("error")
    }


def _maps(args, prefix: str) -> dict[str, dict]:
    return {
        "plottracer": _load_rows(getattr(args, f"{prefix}_plottracer")),
        "axis_rescue": _load_rows(
            getattr(args, f"{prefix}_axis_rescue")
        ),
        "adaptive": _load_rows(
            getattr(args, f"{prefix}_adaptive"),
            0,
        ),
        "instance": _load_rows(getattr(args, f"{prefix}_instance")),
    }


def _baseline(maps: dict[str, dict], image_id: str):
    for candidate in BASELINE_ORDER:
        row = maps[candidate].get(image_id)
        if row is not None:
            return candidate, row
    return None, None


def _panel_ids(maps: dict[str, dict]):
    return sorted({
        image_id
        for rows in maps.values()
        for image_id in rows
    })


def _features(baseline: dict, instance: dict):
    baseline_n_pred = float(baseline.get("n_pred", 0))
    baseline_n_gt = float(baseline.get("n_gt", 0))
    instance_n_pred = float(instance.get("n_pred", 0))
    instance_n_gt = float(instance.get("n_gt", 0))
    return [
        baseline_n_pred,
        baseline_n_gt,
        float(baseline_n_pred == baseline_n_gt),
        float(baseline.get("mean_matched_iou", 0.0)),
        instance_n_pred,
        instance_n_gt,
        abs(instance_n_pred - baseline_n_pred),
        float(instance.get("mean_matched_iou", 0.0)),
        float(instance.get("centerline_f1", 0.0)),
        min(100.0, float(instance.get("centerline_chamfer_px", 100.0))),
        float(instance.get("foreground_iou", 0.0)),
        float(instance.get("foreground_recall", 0.0)),
        float(instance.get("instance_pixel_coverage", 0.0)),
        float(instance.get("purity", 0.0)),
    ]


def _training_data(maps: dict[str, dict]):
    rows = []
    targets = []
    ids = []
    baseline_roles = []
    for image_id in _panel_ids(maps):
        baseline_role, baseline = _baseline(maps, image_id)
        instance = maps["instance"].get(image_id)
        if baseline is None or instance is None:
            continue
        rows.append(_features(baseline, instance))
        targets.append(float(instance["lr05"]) - float(baseline["lr05"]))
        ids.append(image_id)
        baseline_roles.append(baseline_role)
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        ids,
        baseline_roles,
    )


def _new_model(max_depth: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )


def _grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    image_ids: list[str],
    baseline_roles: list[str],
    maps: dict[str, dict],
    folds: int,
    max_depth: int,
) -> tuple[dict, float]:
    groups = np.asarray([
        image_id.rsplit("_", 1)[0] for image_id in image_ids
    ])
    unique_groups = len(set(groups.tolist()))
    if unique_groups < 2:
        raise RuntimeError("Grouped CV requires at least two paper groups")
    fold_count = min(max(2, int(folds)), unique_groups)
    predictions = np.full(len(image_ids), np.nan, dtype=np.float32)
    for train_indices, test_indices in GroupKFold(
        n_splits=fold_count
    ).split(X, groups=groups):
        model = _new_model(max_depth)
        model.fit(X[train_indices], y[train_indices])
        predictions[test_indices] = model.predict(X[test_indices])
    if np.isnan(predictions).any():
        raise RuntimeError("Grouped CV did not score every panel")
    sweep = {}
    for threshold in THRESHOLDS:
        selected = []
        for index, image_id in enumerate(image_ids):
            role = baseline_roles[index]
            baseline = maps[role][image_id]
            candidate = "instance" if predictions[index] >= threshold else role
            selected.append((candidate, image_id))
        lr05 = float(np.mean([
            float(maps[candidate][image_id]["lr05"])
            for candidate, image_id in selected
        ]))
        sweep[str(threshold)] = {
            "lr05": lr05,
            "instance_switches": sum(
                candidate == "instance" for candidate, _ in selected
            ),
            "predicted_gain_mean": float(np.mean(predictions)),
        }
    best_threshold = max(
        THRESHOLDS,
        key=lambda threshold: (sweep[str(threshold)]["lr05"], threshold),
    )
    return {
        "method": "GroupKFold by L1 paper SHA (image_id prefix)",
        "panels": len(image_ids),
        "groups": unique_groups,
        "folds": fold_count,
        "threshold_sweep": sweep,
        "best_threshold": best_threshold,
        "cv_gain_mean": float(np.mean(y)),
        "cv_prediction_min_max": [
            float(predictions.min()),
            float(predictions.max()),
        ],
    }, best_threshold


def _evaluate_route(
    maps: dict[str, dict],
    model: RandomForestRegressor | None,
    threshold: float,
) -> dict:
    rows = []
    counts = {role: 0 for role in (*BASELINE_ORDER, "instance")}
    for image_id in _panel_ids(maps):
        baseline_role, baseline = _baseline(maps, image_id)
        if baseline is None:
            continue
        selected_role = baseline_role
        predicted_gain = 0.0
        instance = maps["instance"].get(image_id)
        if model is not None and instance is not None:
            predicted_gain = float(
                model.predict(np.asarray([
                    _features(baseline, instance)
                ], dtype=np.float32))[0]
            )
            if predicted_gain >= threshold:
                selected_role = "instance"
        selected = (
            instance
            if selected_role == "instance"
            else baseline
        )
        counts[selected_role] += 1
        rows.append({
            "image_id": image_id,
            "baseline_candidate": baseline_role,
            "selected_candidate": selected_role,
            "predicted_gain": predicted_gain,
            "n_gt": int(selected.get("n_gt", 0)),
            "lr05": float(selected.get("lr05", 0.0)),
            "lr06": float(selected.get("lr06", 0.0)),
            "lr07": float(selected.get("lr07", 0.0)),
        })
    curves = sum(row["n_gt"] for row in rows)
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("lr05", "lr06", "lr07")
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
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    args = parser.parse_args()

    train_maps = _maps(args, "train")
    eval_maps = _maps(args, "eval")
    X, y, train_ids, baseline_roles = _training_data(train_maps)
    if len(train_ids) < 5:
        raise RuntimeError("At least five paired training panels are required")
    cv, threshold = _grouped_cv(
        X,
        y,
        train_ids,
        baseline_roles,
        train_maps,
        args.cv_folds,
        args.max_depth,
    )
    model = _new_model(args.max_depth)
    model.fit(X, y)
    production = _evaluate_route(eval_maps, None, float("inf"))
    router = _evaluate_route(eval_maps, model, threshold)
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
        "feature_policy": "label-free baseline and instance quality features",
        "train_panels": len(train_ids),
        "train_baseline_counts": {
            role: sum(value == role for value in baseline_roles)
            for role in BASELINE_ORDER
        },
        "feature_importance": {
            name: float(value)
            for name, value in zip(
                FEATURE_NAMES,
                model.feature_importances_,
            )
        },
        "grouped_cv": cv,
        "selected_threshold": threshold,
        "production": production,
        "router": router,
        "gain_over_production": gains,
        "promotion_gate": {
            "passed": promoted,
            "requires_positive_panel_lr05": True,
            "requires_nonnegative_curve_weighted_lr05": True,
        },
        "model_output": str(args.model_output),
        "inputs": {
            prefix: {
                key: (
                    str(getattr(args, f"{prefix}_{key}"))
                    if getattr(args, f"{prefix}_{key}") is not None
                    else None
                )
                for key in (
                    "plottracer",
                    "axis_rescue",
                    "adaptive",
                    "instance",
                )
            }
            for prefix in ("train", "eval")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: output[key]
        for key in (
            "train_panels",
            "train_baseline_counts",
            "feature_importance",
            "grouped_cv",
            "selected_threshold",
            "gain_over_production",
            "promotion_gate",
        )
    }, ensure_ascii=False, indent=2))
    print(json.dumps({
        "production": production["metrics"],
        "production_counts": production["selected_counts"],
        "router": router["metrics"],
        "router_counts": router["selected_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
