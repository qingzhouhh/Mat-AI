#!/usr/bin/env python3
"""Train a panel-level baseline-vs-alternative routing policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from train_candidate_router import (
    _candidate_maps,
    _panel_context,
    _panel_ids,
)


BASELINE = "plottracer"
RESCUE_BASELINE = "axis_rescue"
FEATURE_NAMES = [
    "n_pred",
    "centerline_precision",
    "centerline_recall",
    "centerline_f1",
    "centerline_chamfer",
]
MARGINS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def _baseline(maps: dict[str, dict], image_id: str) -> str | None:
    for candidate in (BASELINE, RESCUE_BASELINE, "adaptive"):
        if maps[candidate].get(image_id) is not None:
            return candidate
    return None


def _features(maps: dict[str, dict], image_id: str) -> list[float]:
    context = _panel_context(maps, image_id)
    return [
        float(context["n_pred"]),
        float(context["centerline_precision"]),
        float(context["centerline_recall"]),
        float(context["centerline_f1"]),
        min(100.0, float(context["centerline_chamfer"])),
    ]


def _dataset(
    maps: dict[str, dict],
    eval_rescue_only: bool,
) -> tuple[np.ndarray, list[str], list[str]]:
    image_ids = _panel_ids(
        maps,
        rescue_only=eval_rescue_only,
    )
    rows = []
    labels = []
    used_ids = []
    for image_id in image_ids:
        available = [
            candidate
            for candidate in ("plottracer", "axis_rescue", "adaptive", "centerline")
            if maps[candidate].get(image_id) is not None
        ]
        if not available:
            continue
        best = max(
            available,
            key=lambda candidate: (
                float(maps[candidate][image_id].get("lr05", 0.0)),
                float(maps[candidate][image_id].get("mean_matched_iou", 0.0)),
            ),
        )
        baseline = _baseline(maps, image_id)
        role = "baseline" if best == baseline else best
        rows.append(_features(maps, image_id))
        labels.append(role)
        used_ids.append(image_id)
    return np.asarray(rows, dtype=np.float32), labels, used_ids


def _route(
    model: RandomForestClassifier,
    maps: dict[str, dict],
    image_ids: list[str],
    margin: float,
) -> dict:
    rows = []
    counts = {
        "plottracer": 0,
        "axis_rescue": 0,
        "adaptive": 0,
        "centerline": 0,
    }
    for image_id in image_ids:
        baseline = _baseline(maps, image_id)
        if baseline is None:
            continue
        role_candidates = {"baseline": baseline}
        for candidate in ("adaptive", "centerline"):
            if maps[candidate].get(image_id) is not None:
                role_candidates[candidate] = candidate
        probabilities = model.predict_proba(
            np.asarray([_features(maps, image_id)], dtype=np.float32)
        )[0]
        scores = {
            role: float(probability)
            for role, probability in zip(model.classes_, probabilities)
            if role in role_candidates
        }
        baseline_probability = scores.get("baseline", -1.0)
        alternative = max(
            (
                role for role in ("adaptive", "centerline")
                if role in scores
            ),
            key=scores.get,
            default=None,
        )
        selected_role = "baseline"
        if (
            alternative is not None
            and scores[alternative] > baseline_probability + margin
        ):
            selected_role = alternative
        selected = role_candidates[selected_role]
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


def _production(
    maps: dict[str, dict],
    image_ids: list[str],
) -> dict:
    rows = []
    counts = {"plottracer": 0, "axis_rescue": 0, "adaptive": 0}
    for image_id in image_ids:
        selected = _baseline(maps, image_id)
        if selected is None:
            continue
        counts[selected] += 1
        row = maps[selected][image_id]
        rows.append({
            "image_id": image_id,
            "selected_candidate": selected,
            "lr05": float(row["lr05"]),
        })
    return {
        "panels": len(rows),
        "selected_counts": counts,
        "metrics": {
            "lr05": float(np.mean([row["lr05"] for row in rows]))
        },
    }


def _grouped_cv(
    X: np.ndarray,
    y: list[str],
    image_ids: list[str],
    maps: dict[str, dict],
    folds: int,
) -> tuple[dict, float]:
    groups = np.asarray([image_id.rsplit("_", 1)[0] for image_id in image_ids])
    unique_groups = len(set(groups.tolist()))
    if unique_groups < 2:
        raise RuntimeError("Grouped CV requires at least two paper groups")
    fold_count = min(max(2, int(folds)), unique_groups)
    selected_rows = {margin: [] for margin in MARGINS}
    for train_indices, test_indices in GroupKFold(
        n_splits=fold_count
    ).split(X, groups=groups):
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=2,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        model.fit(X[train_indices], np.asarray(y)[train_indices])
        for index in test_indices:
            image_id = image_ids[int(index)]
            baseline = _baseline(maps, image_id)
            if baseline is None:
                continue
            role_candidates = {"baseline": baseline}
            for candidate in ("adaptive", "centerline"):
                if maps[candidate].get(image_id) is not None:
                    role_candidates[candidate] = candidate
            probabilities = model.predict_proba(X[[index]])[0]
            scores = {
                role: float(probability)
                for role, probability in zip(model.classes_, probabilities)
                if role in role_candidates
            }
            if not scores:
                continue
            baseline_probability = scores.get("baseline", -1.0)
            alternative = max(
                (
                    role for role in ("adaptive", "centerline")
                    if role in scores
                ),
                key=scores.get,
                default=None,
            )
            for margin in MARGINS:
                selected_role = "baseline"
                if (
                    alternative is not None
                    and scores[alternative] > baseline_probability + margin
                ):
                    selected_role = alternative
                candidate = role_candidates[selected_role]
                selected_rows[margin].append({
                    "image_id": image_id,
                    "candidate": candidate,
                    "lr05": float(maps[candidate][image_id]["lr05"]),
                })
    sweep = {
        str(margin): {
            "panels": len(rows),
            "lr05": float(np.mean([row["lr05"] for row in rows])),
            "selected_counts": {
                candidate: sum(
                    row["candidate"] == candidate for row in rows
                )
                for candidate in (
                    "plottracer",
                    "axis_rescue",
                    "adaptive",
                    "centerline",
                )
            },
        }
        for margin, rows in selected_rows.items()
    }
    best_margin = max(
        MARGINS,
        key=lambda margin: (sweep[str(margin)]["lr05"], margin),
    )
    return {
        "method": "GroupKFold by L1 paper SHA (image_id prefix)",
        "panels": len(image_ids),
        "groups": unique_groups,
        "folds": fold_count,
        "best_margin": best_margin,
        "margin_sweep": sweep,
    }, best_margin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("train", "eval"):
        parser.add_argument(f"--{prefix}-plottracer", type=Path)
        parser.add_argument(f"--{prefix}-axis-rescue", type=Path)
        parser.add_argument(f"--{prefix}-adaptive", type=Path, required=True)
        parser.add_argument(f"--{prefix}-centerline", type=Path, required=True)
        parser.add_argument(f"--{prefix}-centerline-threshold", type=float, default=0.4)
        parser.add_argument(f"--{prefix}-centerline-seed", default="foreground")
        parser.add_argument(f"--{prefix}-centerline-features", default="embedding")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_maps = _candidate_maps(args, "train")
    eval_maps = _candidate_maps(args, "eval")
    X, y, train_ids = _dataset(train_maps, eval_rescue_only=False)
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=2,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    cv, margin = _grouped_cv(X, y, train_ids, train_maps, args.cv_folds)
    eval_ids = _panel_ids(eval_maps, rescue_only=True)
    router = _route(model, eval_maps, eval_ids, margin)
    production = _production(eval_maps, eval_ids)
    gain = router["metrics"]["lr05"] - production["metrics"]["lr05"]
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_output)
    output = {
        "feature_names": FEATURE_NAMES,
        "train_panels": len(train_ids),
        "feature_importance": {
            name: float(value)
            for name, value in zip(FEATURE_NAMES, model.feature_importances_)
        },
        "grouped_cv": cv,
        "selected_margin": margin,
        "router": router,
        "production": production,
        "gain_over_production": {"lr05": gain},
        "promotion_gate": {
            "passed": gain > 0,
            "requires_positive_lr05_gain": True,
        },
        "model_output": str(args.model_output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in output.items()
        if key not in {"router", "production"}
    }, ensure_ascii=False, indent=2))
    print(json.dumps({
        "router": {
            "panels": router["panels"],
            "metrics": router["metrics"],
            "selected_counts": router["selected_counts"],
        },
        "production": production,
        "gain": gain,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
