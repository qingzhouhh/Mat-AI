#!/usr/bin/env python3
"""Train the lightweight MatCurvs pairwise continuation scorer.

The scorer is intentionally small and reusable: eight scale-normalised
geometry/colour features -> logistic regression -> continuation probability.
Training uses only the paper-disjoint L1 train manifest and explicitly rejects
any panel/paper that also appears in the locked hold list.  Cross-validation
is grouped by paper so the reported AUC/accuracy do not leak panels from the
same publication across folds.

Example:
    python scripts/train_connection_scorer.py \
        --output data/models/curve_connection_scorer_v1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.curve_tracking_utils import (  # noqa: E402
    CONNECTION_FEATURE_NAMES,
    CONNECTION_MODEL_SCHEMA,
    color_distance,
    connection_features,
    load_connection_model,
    score_connection,
)


DEFAULT_DATA_ROOT = Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1")
DEFAULT_TRAIN_MANIFEST = (
    ROOT / "data" / "model_datasets" / "l1_instance_v2" / "train_manifest.json"
)
DEFAULT_HOLD_MANIFEST = (
    ROOT / "data" / "model_datasets" / "l1_instance_v2" / "hold_manifest.json"
)
DEFAULT_HOLD_FILE = DEFAULT_DATA_ROOT / "leakage_clean_hold.txt"
DEFAULT_OUTPUT = ROOT / "data" / "models" / "curve_connection_scorer_v1.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    panels = payload.get("panels") if isinstance(payload, dict) else payload
    return [item for item in panels or [] if isinstance(item, dict)]


def _paper_id(panel: dict[str, Any]) -> str:
    explicit = str(panel.get("paper_id") or "").strip()
    if explicit:
        return explicit
    image_id = str(panel.get("image_id") or "")
    return image_id.rsplit("_", 1)[0] if "_" in image_id else image_id


def _excluded_hold_sets(
    hold_manifest: Path,
    hold_file: Path,
) -> tuple[set[str], set[str]]:
    panel_ids: set[str] = set()
    paper_ids: set[str] = set()
    if hold_manifest.is_file():
        for panel in _load_manifest(hold_manifest):
            panel_id = str(panel.get("image_id") or "").strip()
            paper_id = _paper_id(panel)
            if panel_id:
                panel_ids.add(panel_id)
            if paper_id:
                paper_ids.add(paper_id)
    if hold_file.is_file():
        for raw in hold_file.read_text(encoding="utf-8").splitlines():
            panel_id = raw.strip()
            if not panel_id or panel_id.startswith("#"):
                continue
            panel_ids.add(panel_id)
            if "_" in panel_id:
                paper_ids.add(panel_id.rsplit("_", 1)[0])
    return panel_ids, paper_ids


def _valid_polyline(raw: Any) -> np.ndarray | None:
    points = np.asarray(raw or [], dtype=float)
    if points.ndim != 2 or points.shape[1] < 2 or len(points) < 3:
        return None
    points = points[:, :2]
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        return None
    points = points[np.argsort(points[:, 0], kind="stable")]
    _, indices = np.unique(points[:, 0], return_index=True)
    points = points[np.sort(indices)]
    return points if len(points) >= 3 else None


def _same_colour_group(first: Any, second: Any) -> bool:
    """Match the production colour-group semantics for negative sampling."""
    if not first or not second:
        return False
    try:
        a = np.asarray(first, dtype=float)
        b = np.asarray(second, dtype=float)
    except (TypeError, ValueError):
        return False
    if a.shape != (3,) or b.shape != (3,):
        return False
    vector_a = a[1:3] - 128.0
    vector_b = b[1:3] - 128.0
    chroma_a = float(np.linalg.norm(vector_a))
    chroma_b = float(np.linalg.norm(vector_b))
    if chroma_a <= 20.0 and chroma_b <= 20.0:
        return True
    if chroma_a <= 20.0 or chroma_b <= 20.0:
        return False
    cosine = float(
        np.dot(vector_a, vector_b) / max(1e-9, chroma_a * chroma_b)
    )
    return cosine >= 0.82


def _jump_threshold(
    signed_delta: float,
    *,
    max_jump: float,
    peak_jump: float,
) -> float:
    if signed_delta < -max_jump * 0.65 and signed_delta >= -peak_jump:
        return peak_jump
    return max_jump


def _interpolate_dense(
    points: np.ndarray,
    x: float,
    *,
    max_gap: float,
) -> float | None:
    xs = points[:, 0]
    if x < xs[0] or x > xs[-1]:
        return None
    right = int(np.searchsorted(xs, x))
    if right <= 0 or right >= len(xs):
        return None
    if float(xs[right] - xs[right - 1]) > max_gap:
        return None
    return float(
        np.interp(
            x,
            (xs[right - 1], xs[right]),
            (points[right - 1, 1], points[right, 1]),
        )
    )


def build_connection_samples(
    panels: list[dict[str, Any]],
    *,
    excluded_panel_ids: set[str] | None = None,
    excluded_paper_ids: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build positive/negative continuation pairs from manual L1 polylines."""
    excluded_panel_ids = excluded_panel_ids or set()
    excluded_paper_ids = excluded_paper_ids or set()
    feature_rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[str] = []
    stats: dict[str, Any] = {
        "input_panels": len(panels),
        "used_panels": 0,
        "used_papers": set(),
        "skipped_hold_panels": 0,
        "skipped_unlabelled_panels": 0,
        "source_transitions": 0,
        "positive_pairs": 0,
        "negative_pairs": 0,
        "positives_filtered_by_threshold": 0,
    }

    for panel in panels:
        panel_id = str(panel.get("image_id") or "")
        paper_id = _paper_id(panel)
        split = str(panel.get("split") or "").lower()
        if (
            panel_id in excluded_panel_ids
            or paper_id in excluded_paper_ids
            or split in {"hold", "hold90", "test", "locked_hold"}
        ):
            stats["skipped_hold_panels"] += 1
            continue

        width = max(1.0, float(panel.get("image_width") or 1.0))
        height = max(1.0, float(panel.get("image_height") or 1.0))
        y_scale = max(4.0, height * 0.12)
        x_scale = max(8.0, width * 0.04)
        max_gap = max(12.0, float(int(width * 0.09)))
        max_jump = max(18.0, height * 0.16)
        peak_jump = max(36.0, height * 0.28)

        curves: list[tuple[np.ndarray, Any]] = []
        for instance in panel.get("instances") or []:
            if not isinstance(instance, dict):
                continue
            points = _valid_polyline(instance.get("polyline"))
            if points is None:
                continue
            curves.append((points, instance.get("color_lab")))
        if len(curves) < 2:
            stats["skipped_unlabelled_panels"] += 1
            continue

        panel_samples = 0
        for curve_index, (points, curve_colour) in enumerate(curves):
            velocity = 0.0
            for index in range(1, len(points)):
                x0, y0 = (float(points[index - 1, 0]), float(points[index - 1, 1]))
                x1, y1 = (float(points[index, 0]), float(points[index, 1]))
                gap = x1 - x0
                if gap <= 0.5:
                    continue
                if gap > max_gap:
                    velocity = 0.0
                    continue
                stats["source_transitions"] += 1
                predicted = y0 + 0.45 * velocity * min(gap, 3.0)
                dy = y1 - predicted
                instant_velocity = (y1 - y0) / gap
                slope_error = instant_velocity - velocity
                positive_threshold = _jump_threshold(
                    dy,
                    max_jump=max_jump,
                    peak_jump=peak_jump,
                )
                if abs(dy) <= positive_threshold:
                    features = connection_features(
                        dy=dy,
                        gap_px=gap,
                        slope_error=slope_error,
                        color_delta=0.0,
                        y_scale=y_scale,
                        x_scale=x_scale,
                    )
                    feature_rows.append(
                        [features[name] for name in CONNECTION_FEATURE_NAMES]
                    )
                    labels.append(1)
                    groups.append(paper_id)
                    stats["positive_pairs"] += 1
                    panel_samples += 1
                else:
                    stats["positives_filtered_by_threshold"] += 1

                negative_candidates: list[tuple[float, list[float]]] = []
                for other_index, (other_points, other_colour) in enumerate(curves):
                    if other_index == curve_index:
                        continue
                    if not _same_colour_group(curve_colour, other_colour):
                        continue
                    other_y = _interpolate_dense(other_points, x1, max_gap=max_gap)
                    if other_y is None:
                        continue
                    # At an actual crossing both curves occupy the same pixels;
                    # identity is resolved by velocity/global matching, so do
                    # not teach the scorer to label indistinguishable points.
                    if abs(other_y - y1) < 2.0:
                        continue
                    signed_delta = other_y - predicted
                    negative_threshold = _jump_threshold(
                        signed_delta,
                        max_jump=max_jump,
                        peak_jump=peak_jump,
                    )
                    if abs(signed_delta) > negative_threshold:
                        continue
                    other_velocity = (other_y - y0) / gap
                    other_slope_error = other_velocity - velocity
                    colour_delta = color_distance(curve_colour, other_colour)
                    features = connection_features(
                        dy=signed_delta,
                        gap_px=gap,
                        slope_error=other_slope_error,
                        color_delta=colour_delta,
                        y_scale=y_scale,
                        x_scale=x_scale,
                    )
                    negative_candidates.append(
                        (
                            abs(signed_delta),
                            [features[name] for name in CONNECTION_FEATURE_NAMES],
                        )
                    )
                negative_candidates.sort(key=lambda item: item[0])
                for _, row in negative_candidates[:3]:
                    feature_rows.append(row)
                    labels.append(0)
                    groups.append(paper_id)
                    stats["negative_pairs"] += 1
                    panel_samples += 1

                velocity = float(
                    np.clip(
                        0.55 * velocity + 0.45 * instant_velocity,
                        -peak_jump,
                        peak_jump,
                    )
                )

        if panel_samples:
            stats["used_panels"] += 1
            stats["used_papers"].add(paper_id)

    stats["used_papers"] = len(stats["used_papers"])
    features_matrix = np.asarray(feature_rows, dtype=float).reshape(
        (-1, len(CONNECTION_FEATURE_NAMES))
    )
    return (
        features_matrix,
        np.asarray(labels, dtype=int),
        np.asarray(groups, dtype=object),
        stats,
    )


def _evaluate_scores(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(labels, scores >= 0.5)), 6),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 6),
        "average_precision": round(float(average_precision_score(labels, scores)), 6),
        "log_loss": round(float(log_loss(labels, np.clip(scores, 1e-6, 1 - 1e-6))), 6),
    }


def _to_raw_weights(
    model: LogisticRegression,
    scaler: StandardScaler,
    *,
    weight_clip: float,
) -> tuple[list[float], float]:
    coef = np.asarray(model.coef_[0], dtype=float)
    raw_weights = coef / np.maximum(1e-9, np.asarray(scaler.scale_, dtype=float))
    intercept = float(model.intercept_[0]) - float(
        np.dot(raw_weights, np.asarray(scaler.mean_, dtype=float))
    )
    clipped = np.clip(raw_weights, -float(weight_clip), float(weight_clip))
    adjusted_intercept = intercept + float(
        np.dot(raw_weights - clipped, np.asarray(scaler.mean_, dtype=float))
    )
    return [float(value) for value in clipped], float(adjusted_intercept)


def train_connection_model(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    folds: int = 5,
    regularization_c: float = 0.05,
    weight_clip: float = 8.0,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(labels) < 20 or len(np.unique(labels)) < 2:
        raise ValueError("need at least 20 labelled pairs from both classes")
    unique_groups = list(dict.fromkeys(str(value) for value in groups.tolist()))
    split_count = min(max(2, int(folds)), len(unique_groups))
    splitter = GroupKFold(n_splits=split_count)
    oof_scores = np.zeros(len(labels), dtype=float)
    fold_metrics: list[dict[str, Any]] = []
    for fold_index, (train_indices, validation_indices) in enumerate(
        splitter.split(features, labels, groups)
    ):
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(features[train_indices])
        model = LogisticRegression(
            C=float(regularization_c),
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=int(seed),
        )
        model.fit(train_scaled, labels[train_indices])
        fold_weights, fold_intercept = _to_raw_weights(
            model,
            scaler,
            weight_clip=weight_clip,
        )
        logits = fold_intercept + features[validation_indices] @ np.asarray(
            fold_weights,
            dtype=float,
        )
        predictions = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        oof_scores[validation_indices] = predictions
        fold_metrics.append({
            "fold": fold_index + 1,
            "train_samples": int(len(train_indices)),
            "validation_samples": int(len(validation_indices)),
            "validation_panels": int(len(set(groups[validation_indices].tolist()))),
            **_evaluate_scores(labels[validation_indices], predictions),
        })

    final_scaler = StandardScaler()
    final_scaled = final_scaler.fit_transform(features)
    final_model = LogisticRegression(
        C=float(regularization_c),
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        random_state=int(seed),
    )
    final_model.fit(final_scaled, labels)
    weights, intercept = _to_raw_weights(
        final_model,
        final_scaler,
        weight_clip=weight_clip,
    )
    model_payload = {
        "schema_version": CONNECTION_MODEL_SCHEMA,
        "feature_names": list(CONNECTION_FEATURE_NAMES),
        "weights": [round(value, 8) for value in weights],
        "intercept": round(intercept, 8),
        "metadata": {
            "source": "l1_instance_v2_paper_grouped",
            "regularization_C": float(regularization_c),
            "class_weight": "balanced",
            "weight_clip": float(weight_clip),
            "feature_means": [round(float(v), 6) for v in final_scaler.mean_],
            "feature_scales": [round(float(v), 6) for v in final_scaler.scale_],
        },
    }
    metrics = {
        "grouped_cv": _evaluate_scores(labels, oof_scores),
        "folds": fold_metrics,
        "groups": len(unique_groups),
    }
    return model_payload, metrics


def _default_scores(features: np.ndarray) -> np.ndarray:
    return np.asarray([
        score_connection(
            {name: float(row[index]) for index, name in enumerate(CONNECTION_FEATURE_NAMES)},
            None,
        )
        for row in features
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--hold-manifest", type=Path, default=DEFAULT_HOLD_MANIFEST)
    parser.add_argument("--hold-file", type=Path, default=DEFAULT_HOLD_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--C", dest="regularization_c", type=float, default=0.05)
    parser.add_argument("--weight-clip", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    excluded_panels, excluded_papers = _excluded_hold_sets(
        args.hold_manifest,
        args.hold_file,
    )
    panels = _load_manifest(args.train_manifest)
    features, labels, groups, sample_stats = build_connection_samples(
        panels,
        excluded_panel_ids=excluded_panels,
        excluded_paper_ids=excluded_papers,
    )
    if len(labels) == 0:
        raise SystemExit("no connection pairs were built")

    model_payload, cv_metrics = train_connection_model(
        features,
        labels,
        groups,
        folds=args.folds,
        regularization_c=args.regularization_c,
        weight_clip=args.weight_clip,
        seed=args.seed,
    )
    default_scores = _default_scores(features)
    model_payload["metadata"].update({
        "train_manifest": str(args.train_manifest),
        "excluded_hold_manifest": str(args.hold_manifest),
        "excluded_hold_file": str(args.hold_file),
        "sample_stats": sample_stats,
        "default_scorer_metrics": _evaluate_scores(labels, default_scores),
        "grouped_cv_metrics": cv_metrics["grouped_cv"],
    })
    _atomic_write_json(args.output, model_payload)
    reloaded = load_connection_model(args.output)
    if reloaded is None:
        raise SystemExit(f"written model failed validation: {args.output}")

    summary = {
        "output": str(args.output),
        "schema_version": model_payload["schema_version"],
        "weights": dict(zip(CONNECTION_FEATURE_NAMES, model_payload["weights"])),
        "intercept": model_payload["intercept"],
        "sample_stats": sample_stats,
        "label_counts": dict(Counter(labels.tolist())),
        "default_scorer_metrics": model_payload["metadata"]["default_scorer_metrics"],
        "grouped_cv_metrics": cv_metrics["grouped_cv"],
        "folds": cv_metrics["folds"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.report:
        _atomic_write_json(args.report, summary)


if __name__ == "__main__":
    main()
