"""Governed training helpers for Auto-K count regression."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.curve_count import (
    CURVE_COUNT_FEATURE_NAMES,
    CURVE_COUNT_MODEL_SCHEMA,
    curve_count_feature_vector,
)


CURVE_COUNT_TRAINING_CONFIG_SCHEMA = "mat-ai/curve-count-training-config/v1"


def validate_curve_count_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != CURVE_COUNT_TRAINING_CONFIG_SCHEMA:
        raise ModelOptimizationError(
            "curve_count_training_config_schema_mismatch",
            "unexpected curve count training config schema",
        )
    if not str(config.get("model_id") or "").strip():
        raise ModelOptimizationError(
            "curve_count_training_model_id_missing",
            "curve count training config requires model_id",
        )
    dataset = config.get("dataset") or {}
    if not isinstance(dataset, Mapping):
        raise ModelOptimizationError(
            "curve_count_training_dataset_invalid",
            "dataset config must be an object",
        )
    if dataset.get("fit_split") != "train" or dataset.get("selection_split") != "val":
        raise ModelOptimizationError(
            "curve_count_training_split_policy_invalid",
            "fit_split must be train and selection_split must be val",
        )
    if dataset.get("holdout_role") != "final_evaluation_only":
        raise ModelOptimizationError(
            "curve_count_training_holdout_policy_invalid",
            "Holdout must be reserved for final evaluation only",
        )
    training = config.get("training") or {}
    if not isinstance(training, Mapping):
        raise ModelOptimizationError(
            "curve_count_training_section_invalid",
            "training config must be an object",
        )
    alpha_grid = training.get("alpha_grid")
    if not isinstance(alpha_grid, list) or not alpha_grid:
        raise ModelOptimizationError(
            "curve_count_training_alpha_grid_invalid",
            "training.alpha_grid must be a non-empty list",
        )
    for value in alpha_grid:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ModelOptimizationError(
                "curve_count_training_alpha_grid_invalid",
                "alpha values must be non-negative finite numbers",
            )
    selection = config.get("selection") or {}
    if selection.get("split") != "val":
        raise ModelOptimizationError(
            "curve_count_training_selection_split_invalid",
            "selection.split must be val",
        )
    if selection.get("primary_metric") != "exact_k_rate":
        raise ModelOptimizationError(
            "curve_count_training_selection_metric_invalid",
            "selection.primary_metric must be exact_k_rate",
        )
    if list(config.get("features") or CURVE_COUNT_FEATURE_NAMES) != list(CURVE_COUNT_FEATURE_NAMES):
        raise ModelOptimizationError(
            "curve_count_training_features_invalid",
            "feature list does not match the production count contract",
        )
    return dict(config)


def fit_curve_count_regressor(
    rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    min_count: int = 1,
    max_count: int = 12,
) -> dict[str, Any]:
    from sklearn.linear_model import Ridge

    if not rows:
        raise ModelOptimizationError(
            "curve_count_training_rows_empty",
            "cannot fit a curve count model without training rows",
        )
    matrix = np.asarray([
        curve_count_feature_vector(row)
        for row in rows
    ], dtype=float)
    labels = np.asarray([float(row["truth"]) for row in rows], dtype=float)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = (matrix - mean) / scale
    regressor = Ridge(alpha=float(alpha), fit_intercept=True)
    regressor.fit(standardized, labels)
    weights = np.asarray(regressor.coef_, dtype=float) / scale
    intercept = float(regressor.intercept_ - np.dot(weights, mean))
    return {
        "schema_version": CURVE_COUNT_MODEL_SCHEMA,
        "feature_names": list(CURVE_COUNT_FEATURE_NAMES),
        "weights": [float(value) for value in weights],
        "intercept": intercept,
        "min_count": max(1, int(min_count)),
        "max_count": max(max(1, int(min_count)), int(max_count)),
        "abstention_margin": 0.0,
        "metadata": {
            "estimator": "Ridge",
            "alpha": float(alpha),
            "feature_means": [float(value) for value in mean],
            "feature_scales": [float(value) for value in scale],
            "training_panels": int(len(rows)),
        },
    }


def curve_count_selection_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        float(metrics.get("exact_k_rate") or 0.0),
        float(metrics.get("within_1_rate") or 0.0),
        -float(metrics.get("mean_abs_error") or 0.0),
        float(metrics.get("observed_exact_k_rate") or 0.0),
        float(metrics.get("coverage_rate") or 0.0),
        -float(metrics.get("ece") or 0.0),
    )
