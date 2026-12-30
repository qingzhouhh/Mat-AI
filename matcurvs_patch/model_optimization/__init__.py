"""Governed model training, evaluation, and promotion contracts."""

from matcurvs_patch.model_optimization.contracts import (
    DATASET_USAGE_SNAPSHOT_SCHEMA,
    MODEL_EXPERIMENT_RECORD_SCHEMA,
    MODEL_PROMOTION_DECISION_SCHEMA,
    MODEL_PROMOTION_POLICY_SCHEMA,
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import (
    GovernedDatasetView,
    load_governed_dataset,
)
from matcurvs_patch.model_optimization.promotion import (
    assess_promotion,
    load_promotion_policy,
)

__all__ = [
    "DATASET_USAGE_SNAPSHOT_SCHEMA",
    "MODEL_EXPERIMENT_RECORD_SCHEMA",
    "MODEL_PROMOTION_DECISION_SCHEMA",
    "MODEL_PROMOTION_POLICY_SCHEMA",
    "GovernedDatasetView",
    "ModelOptimizationError",
    "assess_promotion",
    "load_governed_dataset",
    "load_promotion_policy",
]
