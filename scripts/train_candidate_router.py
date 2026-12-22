#!/usr/bin/env python3
"""Train and evaluate a label-free candidate router on L1 panel results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold


CANDIDATE_ORDER = {
    "plottracer": 0,
    "axis_rescue": 1,
    "adaptive": 2,
    "centerline": 3,
    "instance": 4,
}
AXIS_SOURCE_CODES = {
    "annotation": 0,
    "axis_yolo": 1,
    "detected_plot_area": 2,
    "cv_vlm_axes": 3,
    "unknown": 4,
}
FEATURE_NAMES = [
    "candidate_rank",
    "n_pred",
    "axis_source_code",
    "centerline_precision",
    "centerline_recall",
    "centerline_f1",
    "centerline_chamfer",
    "candidate_centerline_f1",
    "candidate_foreground_iou",
    "candidate_instance_coverage",
]


def _records(
    path: Path | None,
    runs_index: int | None = None,
    rows_key: str = "results",
) -> dict:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get(rows_key)
    if rows is None and runs_index is not None:
        rows = payload["runs"][runs_index]["results"]
    return {
        str(row["image_id"]): row
        for row in rows or []
        if row.get("image_id") and "lr05" in row and not row.get("error")
    }


def _select_centerline_row(
    path: Path,
    threshold: float,
    seed_mode: str,
    feature_mode: str,
) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]
    candidates = [
        row for row in rows
        if (
            "seed_mode" not in row
            or row["seed_mode"] == seed_mode
        )
        and (
            "feature_mode" not in row
            or row["feature_mode"] == feature_mode
        )
    ]
    row = min(
        candidates,
        key=lambda value: abs(
            float(value["centerline_threshold"]) - threshold
        ),
    )
    return {
        value["image_id"]: value
        for value in row["panel_scores"]
    }


def _candidate_maps(args, prefix: str) -> dict[str, dict]:
    return {
        "plottracer": _records(getattr(args, f"{prefix}_plottracer")),
        "axis_rescue": _records(getattr(args, f"{prefix}_axis_rescue")),
        "adaptive": _records(
            getattr(args, f"{prefix}_adaptive"),
            0,
        ),
        "centerline": _select_centerline_row(
            getattr(args, f"{prefix}_centerline"),
            getattr(args, f"{prefix}_centerline_threshold"),
            getattr(args, f"{prefix}_centerline_seed"),
            getattr(args, f"{prefix}_centerline_features"),
        ),
        "instance": _records(
            getattr(args, f"{prefix}_instance", None),
            rows_key="panel_rows",
        ),
    }


def _panel_context(maps: dict[str, dict], image_id: str) -> dict:
    centerline = maps["centerline"].get(image_id, {})
    rescue = maps["axis_rescue"].get(image_id, {})
    n_pred = 0
    for candidate in CANDIDATE_ORDER:
        record = maps[candidate].get(image_id)
        if record is not None:
            n_pred = int(record.get("n_pred", 0))
            break
    return {
        "n_pred": n_pred,
        "axis_source": str(rescue.get("axis_source") or "unknown"),
        "centerline_precision": float(
            centerline.get("centerline_precision", 0.0)
        ),
        "centerline_recall": float(
            centerline.get("centerline_recall", 0.0)
        ),
        "centerline_f1": float(centerline.get("centerline_f1", 0.0)),
        "centerline_chamfer": float(
            centerline.get("centerline_chamfer_px", 100.0)
        ),
    }


def _features(
    candidate: str,
    row: dict | None,
    context: dict,
) -> list[float]:
    chamfer = float(context["centerline_chamfer"])
    if not np.isfinite(chamfer):
        chamfer = 100.0
    row = row or {}
    candidate_centerline_f1 = float(
        row.get("centerline_f1", context["centerline_f1"])
    )
    candidate_foreground_iou = float(row.get("foreground_iou", 0.0))
    candidate_instance_coverage = float(
        row.get("instance_pixel_coverage", 0.0)
    )
    return [
        float(CANDIDATE_ORDER[candidate]),
        float(context["n_pred"]),
        float(AXIS_SOURCE_CODES.get(
            context["axis_source"], AXIS_SOURCE_CODES["unknown"]
        )),
        float(context["centerline_precision"]),
        float(context["centerline_recall"]),
        float(context["centerline_f1"]),
        chamfer,
        candidate_centerline_f1,
        candidate_foreground_iou,
        candidate_instance_coverage,
    ]


def _panel_ids(
    maps: dict[str, dict],
    rescue_only: bool,
) -> list[str]:
    if rescue_only:
        # This is the actual production fallback set: Plottracer has no
        # successful candidate, so a rescue or adaptive result is required.
        ids = {
            image_id
            for candidate in (
                "axis_rescue",
                "adaptive",
                "centerline",
                "instance",
            )
            for image_id in maps[candidate]
        } - set(maps["plottracer"])
        return sorted(ids)
    if maps["plottracer"]:
        # A Plottracer table defines the evaluation/training population when
        # fallback-only candidate columns cover a wider corpus.
        return sorted(maps["plottracer"])
    return sorted({
        image_id
        for records in maps.values()
        for image_id in records
    })


def _dataset(
    maps: dict[str, dict],
    rescue_only: bool = False,
) -> tuple[np.ndarray, list[str], list[dict]]:
    panel_ids = _panel_ids(maps, rescue_only)
    rows = []
    labels = []
    metadata = []
    for image_id in panel_ids:
        best_candidate = None
        best_score = (-1.0, -1.0)
        image_features = []
        context = _panel_context(maps, image_id)
        for candidate in CANDIDATE_ORDER:
            record = maps[candidate].get(image_id)
            image_features.append((
                candidate,
                _features(candidate, record, context),
            ))
            if record is not None:
                score = (
                    float(record.get("lr05", 0.0)),
                    float(record.get("mean_matched_iou", 0.0)),
                )
                if score > best_score:
                    best_score = score
                    best_candidate = candidate
                metadata.append({
                    "image_id": image_id,
                    "candidate": candidate,
                    "lr05": float(record.get("lr05", 0.0)),
                    "mean_matched_iou": float(
                        record.get("mean_matched_iou", 0.0)
                    ),
                })
            else:
                metadata.append({
                    "image_id": image_id,
                    "candidate": candidate,
                    "lr05": None,
                })
        best_candidate = best_candidate or "axis_rescue"
        for candidate, features in image_features:
            rows.append(features)
            labels.append(candidate == best_candidate)
    return np.asarray(rows, dtype=np.float32), labels, metadata


def _route(
    model: RandomForestClassifier,
    maps: dict[str, dict],
    rescue_only: bool = False,
) -> dict:
    image_ids = _panel_ids(maps, rescue_only)
    rows = []
    selected_counts = {candidate: 0 for candidate in CANDIDATE_ORDER}
    for image_id in image_ids:
        candidates = []
        features = []
        context = _panel_context(maps, image_id)
        for candidate in CANDIDATE_ORDER:
            record = maps[candidate].get(image_id)
            if record is not None and "lr05" in record:
                candidates.append(candidate)
                features.append(_features(candidate, record, context))
        if not candidates:
            continue
        probabilities = model.predict_proba(
            np.asarray(features, dtype=np.float32)
        )
        positive_index = list(model.classes_).index(True)
        allowed = probabilities[:, positive_index]
        selected = candidates[int(np.argmax(allowed))]
        selected_counts[selected] += 1
        rows.append({
            "image_id": image_id,
            "selected_candidate": selected,
            "lr05": float(maps[selected][image_id]["lr05"]),
            "lr06": float(maps[selected][image_id].get("lr06", 0.0)),
            "lr07": float(maps[selected][image_id].get("lr07", 0.0)),
        })
    return {
        "panels": len(rows),
        "selected_counts": selected_counts,
        "metrics": {
            key: float(np.mean([row[key] for row in rows]))
            for key in ("lr05", "lr06", "lr07")
        },
        "rows": rows,
    }


def _production_route(
    maps: dict[str, dict],
    rescue_only: bool = False,
) -> dict:
    image_ids = _panel_ids(maps, rescue_only)
    rows = []
    counts = {candidate: 0 for candidate in CANDIDATE_ORDER}
    for image_id in image_ids:
        selected = None
        for candidate in ("plottracer", "axis_rescue", "adaptive"):
            record = maps[candidate].get(image_id)
            if record is not None and "lr05" in record:
                selected = candidate
                break
        if selected is None:
            continue
        counts[selected] += 1
        row = maps[selected][image_id]
        rows.append({
            "image_id": image_id,
            "selected_candidate": selected,
            "lr05": float(row["lr05"]),
            "lr06": float(row.get("lr06", 0.0)),
            "lr07": float(row.get("lr07", 0.0)),
        })
    return {
        "panels": len(rows),
        "selected_counts": counts,
        "metrics": {
            key: float(np.mean([row[key] for row in rows]))
            for key in ("lr05", "lr06", "lr07")
        },
        "rows": rows,
    }


def _grouped_cv(
    model: RandomForestClassifier,
    maps: dict[str, dict],
    X: np.ndarray,
    y: list[bool],
    folds: int,
    rescue_only: bool,
) -> dict:
    panel_ids = _panel_ids(maps, rescue_only)
    groups = np.asarray([
        panel_id.rsplit("_", 1)[0]
        for panel_id in panel_ids
        for _ in CANDIDATE_ORDER
    ])
    if len(panel_ids) * len(CANDIDATE_ORDER) != len(X):
        raise RuntimeError("candidate row contract mismatch")
    unique_groups = len(set(groups.tolist()))
    if unique_groups < 2:
        raise RuntimeError("Grouped CV requires at least two paper groups")
    fold_count = min(max(2, int(folds)), unique_groups)
    splitter = GroupKFold(n_splits=fold_count)
    selected = []
    for train_indices, test_indices in splitter.split(X, groups=groups):
        fold_model = clone_model(model)
        fold_model.fit(X[train_indices], np.asarray(y)[train_indices])
        probabilities = fold_model.predict_proba(X[test_indices])
        positive_index = list(fold_model.classes_).index(True)
        rows_by_panel = {}
        for row_index, probability in zip(test_indices, probabilities):
            panel_index = int(row_index) // len(CANDIDATE_ORDER)
            candidate = list(CANDIDATE_ORDER)[
                int(row_index) % len(CANDIDATE_ORDER)
            ]
            rows_by_panel.setdefault(panel_index, []).append(
                (candidate, float(probability[positive_index]))
            )
        for panel_index, candidate_rows in rows_by_panel.items():
            available = [
                (candidate, probability)
                for candidate, probability in candidate_rows
                if maps[candidate].get(panel_ids[panel_index]) is not None
            ]
            if not available:
                continue
            candidate = max(available, key=lambda item: item[1])[0]
            selected.append({
                "image_id": panel_ids[panel_index],
                "candidate": candidate,
                "lr05": float(
                    maps[candidate][panel_ids[panel_index]]["lr05"]
                ),
            })
    return {
        "method": "GroupKFold by L1 paper SHA (image_id prefix)",
        "groups": unique_groups,
        "folds": fold_count,
        "panels": len(selected),
        "lr05": float(np.mean([row["lr05"] for row in selected])),
        "selected_counts": {
            candidate: sum(
                row["candidate"] == candidate for row in selected
            )
            for candidate in CANDIDATE_ORDER
        },
    }


def clone_model(model: RandomForestClassifier) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=model.n_estimators,
        max_depth=model.max_depth,
        min_samples_leaf=model.min_samples_leaf,
        class_weight=model.class_weight,
        random_state=model.random_state,
        n_jobs=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("train", "eval"):
        parser.add_argument(
            f"--{prefix}-plottracer", type=Path
        )
        parser.add_argument(f"--{prefix}-axis-rescue", type=Path)
        parser.add_argument(
            f"--{prefix}-adaptive", type=Path, required=prefix == "train"
        )
        parser.add_argument(
            f"--{prefix}-centerline", type=Path, required=prefix == "train"
        )
        parser.add_argument(f"--{prefix}-instance", type=Path)
        parser.add_argument(
            f"--{prefix}-centerline-threshold",
            type=float,
            default=0.4,
        )
        parser.add_argument(
            f"--{prefix}-centerline-seed",
            default="foreground",
        )
        parser.add_argument(
            f"--{prefix}-centerline-features",
            default="embedding",
        )
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--rescue-only", action="store_true")
    parser.add_argument(
        "--train-rescue-only",
        action="store_true",
        help="restrict router training to panels without a Plottracer candidate",
    )
    parser.add_argument(
        "--eval-rescue-only",
        action="store_true",
        help="route only panels without a Plottracer candidate",
    )
    parser.add_argument("--cv-folds", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-output", type=Path)
    args = parser.parse_args()
    train_maps = _candidate_maps(args, "train")
    eval_maps = _candidate_maps(args, "eval")
    train_rescue_only = bool(
        args.rescue_only or args.train_rescue_only
    )
    eval_rescue_only = bool(
        args.rescue_only or args.eval_rescue_only
    )
    X, y, train_rows = _dataset(train_maps, train_rescue_only)
    model = RandomForestClassifier(
        n_estimators=int(args.trees),
        max_depth=int(args.max_depth),
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    if args.model_output is not None:
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.model_output)
    cv = (
        _grouped_cv(
            model, train_maps, X, y, args.cv_folds, train_rescue_only
        )
        if args.cv_folds > 1
        else None
    )
    router = _route(model, eval_maps, eval_rescue_only)
    production = _production_route(eval_maps, eval_rescue_only)
    gains = {
        key: router["metrics"][key] - production["metrics"][key]
        for key in ("lr05", "lr06", "lr07")
    }
    output = {
        "feature_names": FEATURE_NAMES,
        "feature_policy": "label-free candidate quality features only",
        "train_rescue_only": train_rescue_only,
        "eval_rescue_only": eval_rescue_only,
        "train_panels": len(X) // len(CANDIDATE_ORDER),
        "train_rows": len(train_rows),
        "feature_importance": {
            name: float(value)
            for name, value in zip(FEATURE_NAMES, model.feature_importances_)
        },
        "grouped_cv": cv,
        "model_output": (
            str(args.model_output) if args.model_output is not None else None
        ),
        "router": router,
        "production": production,
        "gain_over_production": gains,
        "promotion_gate": {
            "passed": gains["lr05"] > 0,
            "requires_positive_lr05_gain": True,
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
            "feature_importance",
            "router",
            "production",
            "gain_over_production",
            "promotion_gate",
        )
        if key not in {"router", "production"}
    }, ensure_ascii=False, indent=2))
    print(json.dumps({
        "router_metrics": router["metrics"],
        "router_counts": router["selected_counts"],
        "production_metrics": production["metrics"],
        "production_counts": production["selected_counts"],
        "gain": gains,
        "passed": gains["lr05"] > 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
