"""Governed training helpers for pairwise curve-connection scoring."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from mcp_servers.curve_tracking_utils import (
    CONNECTION_FEATURE_NAMES,
    CONNECTION_MODEL_SCHEMA,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.tracking import feature_matrix


TRACKING_TRAINING_CONFIG_SCHEMA = "mat-ai/tracking-training-config/v1"


def validate_tracking_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != TRACKING_TRAINING_CONFIG_SCHEMA:
        raise ModelOptimizationError(
            "tracking_training_config_schema_mismatch",
            "unexpected tracking training config schema",
        )
    if not str(config.get("model_id") or "").strip():
        raise ModelOptimizationError(
            "tracking_training_model_id_missing",
            "tracking training config requires model_id",
        )
    dataset = config.get("dataset") or {}
    training = config.get("training") or {}
    selection = config.get("selection") or {}
    validation = config.get("evaluation") or {}
    if not isinstance(dataset, Mapping):
        raise ModelOptimizationError(
            "tracking_training_dataset_invalid",
            "dataset config must be an object",
        )
    if dataset.get("fit_split") != "train" or dataset.get("selection_split") != "val":
        raise ModelOptimizationError(
            "tracking_training_split_policy_invalid",
            "fit_split must be train and selection_split must be val",
        )
    if dataset.get("holdout_role") != "final_evaluation_only":
        raise ModelOptimizationError(
            "tracking_training_holdout_policy_invalid",
            "Holdout must be reserved for final evaluation only",
        )
    if dataset.get("allow_synthetic") is not False:
        raise ModelOptimizationError(
            "tracking_training_synthetic_policy_invalid",
            "this governed candidate does not enable synthetic training",
        )
    if not isinstance(training, Mapping):
        raise ModelOptimizationError(
            "tracking_training_section_invalid",
            "training config must be an object",
        )
    grid = training.get("c_grid")
    if not isinstance(grid, list) or not grid:
        raise ModelOptimizationError(
            "tracking_training_c_grid_invalid",
            "training.c_grid must be a non-empty list",
        )
    for value in grid:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ModelOptimizationError(
                "tracking_training_c_grid_invalid",
                "training.c_grid values must be positive finite numbers",
            )
    if training.get("class_weight") not in {None, "balanced"}:
        raise ModelOptimizationError(
            "tracking_training_class_weight_invalid",
            "training.class_weight must be balanced or null",
        )
    if selection.get("split") != "val":
        raise ModelOptimizationError(
            "tracking_training_selection_split_invalid",
            "selection.split must be val",
        )
    if selection.get("primary_metric") != "curve_lr05":
        raise ModelOptimizationError(
            "tracking_training_selection_metric_invalid",
            "selection.primary_metric must be curve_lr05",
        )
    if validation.get("split") != "val":
        raise ModelOptimizationError(
            "tracking_training_evaluation_split_invalid",
            "evaluation.split must be val for candidate training",
        )
    threshold = validation.get("threshold", 0.5)
    if not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) <= 1.0:
        raise ModelOptimizationError(
            "tracking_training_threshold_invalid",
            "evaluation.threshold must be between 0 and 1",
        )
    sampling = config.get("sampling") or {}
    if not isinstance(sampling, Mapping):
        raise ModelOptimizationError(
            "tracking_training_sampling_invalid",
            "sampling config must be an object",
        )
    negatives = sampling.get("negatives_per_positive", 3)
    if (
        not isinstance(negatives, int)
        or isinstance(negatives, bool)
        or negatives < 0
    ):
        raise ModelOptimizationError(
            "tracking_training_negative_ratio_invalid",
            "sampling.negatives_per_positive must be a non-negative integer",
        )
    features = config.get("features") or list(CONNECTION_FEATURE_NAMES)
    if list(features) != list(CONNECTION_FEATURE_NAMES):
        raise ModelOptimizationError(
            "tracking_training_features_invalid",
            "feature list does not match the production scorer contract",
        )
    return dict(config)


def fit_connection_scorer_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    c_value: float,
    class_weight: str | None = "balanced",
    seed: int = 42,
    weight_clip: float = 8.0,
) -> dict[str, Any]:
    """Fit a class-balanced linear scorer and export production raw weights."""
    from sklearn.linear_model import LogisticRegression

    if not rows:
        raise ModelOptimizationError(
            "tracking_training_rows_empty",
            "cannot fit a connection scorer without training rows",
        )
    matrix = feature_matrix(rows)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    if set(labels.tolist()) != {0, 1}:
        raise ModelOptimizationError(
            "tracking_training_single_class",
            "tracking training rows must contain both positive and negative pairs",
        )
    if matrix.shape[1] != len(CONNECTION_FEATURE_NAMES):
        raise ModelOptimizationError(
            "tracking_training_feature_shape_invalid",
            "tracking feature matrix has the wrong width",
        )

    # Feature zero is the constant bias.  Standardize the remaining seven
    # features for optimization, then transform weights back to the raw
    # production feature contract.
    raw_features = matrix[:, 1:]
    mean = raw_features.mean(axis=0)
    scale = raw_features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = (raw_features - mean) / scale
    classifier = LogisticRegression(
        C=float(c_value),
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=2000,
        random_state=int(seed),
    )
    classifier.fit(standardized, labels)
    original_weights = classifier.coef_[0].astype(float) / scale
    intercept = float(classifier.intercept_[0] - np.dot(original_weights, mean))
    if float(weight_clip) > 0:
        weights = np.clip(
            original_weights,
            -float(weight_clip),
            float(weight_clip),
        )
        intercept = float(intercept + np.dot(weights - original_weights, mean))
    else:
        weights = original_weights

    return {
        "schema_version": CONNECTION_MODEL_SCHEMA,
        "feature_names": list(CONNECTION_FEATURE_NAMES),
        "weights": [0.0, *[float(value) for value in weights]],
        "intercept": float(intercept),
        "metadata": {
            "estimator": "LogisticRegression",
            "c_value": float(c_value),
            "class_weight": class_weight,
            "solver": "lbfgs",
            "max_iter": 2000,
            "seed": int(seed),
            "weight_clip": float(weight_clip),
            "feature_means": [float(value) for value in mean],
            "feature_scales": [float(value) for value in scale],
            "training_pairs": int(len(rows)),
            "positive_pairs": int(labels.sum()),
            "negative_pairs": int(len(labels) - labels.sum()),
        },
    }


def tracking_selection_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    """Deterministic Validation tie-breaking order; Holdout is never included."""
    return (
        float(metrics.get("curve_lr05") or 0.0),
        float(metrics.get("track_continuity") or 0.0),
        float(metrics.get("pair_average_precision") or 0.0),
        -float(metrics.get("false_merge_rate") or 0.0),
        -float(metrics.get("false_split_rate") or 0.0),
        float(metrics.get("mean_matched_iou") or 0.0),
        float(metrics.get("pair_roc_auc") or 0.0),
    )
