"""Schemas and shared constants for governed model optimization."""
from __future__ import annotations


DATASET_USAGE_SNAPSHOT_SCHEMA = "mat-ai/dataset-usage-snapshot/v1"
SYNTHETIC_USAGE_SNAPSHOT_SCHEMA = "mat-ai/synthetic-usage-snapshot/v1"
MODEL_EXPERIMENT_RECORD_SCHEMA = "mat-ai/model-experiment-record/v1"
MODEL_PROMOTION_POLICY_SCHEMA = "mat-ai/model-promotion-policy/v1"
MODEL_PROMOTION_DECISION_SCHEMA = "mat-ai/model-promotion-decision/v1"

SUPPORTED_TASKS = frozenset({
    "foreground",
    "embedding_centerline",
    "curve_tracking",
    "curve_count",
    "ocr",
    "axis_calibration",
    "legend_binding",
    "evidence_fusion",
})

TASK_REQUIRED_LABELS: dict[str, str | None] = {
    "foreground": "foreground",
    "embedding_centerline": "instance",
    "curve_tracking": "trajectory",
    "curve_count": None,
    "ocr": "ocr",
    "axis_calibration": "calibration",
    "legend_binding": "legend",
    "evidence_fusion": "foreground",
}

VALID_DATASET_SPLITS = frozenset({"train", "val", "holdout"})

SPLIT_ALIASES = {
    "train": "train",
    "val": "val",
    "validation": "val",
    "holdout": "holdout",
    "hold": "holdout",
}

EVALUATION_SPLIT_NAMES = {
    "train": "train",
    "val": "validation",
    "holdout": "holdout",
}

DEFAULT_ALLOWED_QUALITY = frozenset({"A", "B"})
DEFAULT_ALLOWED_REVIEW = frozenset({"approved", "not_required"})
DEFAULT_ALLOWED_LABEL_ORIGINS = frozenset({
    "human",
    "human_manual",
    "upstream_annotation",
})
SYNTHETIC_LABEL_ORIGINS = frozenset({"synthetic", "generated"})
PSEUDO_TRAIN_LABEL_ORIGINS = frozenset({
    "pseudo",
    "pseudo_label",
    "pseudo_A",
})

BLOCKING_ANNOTATION_ISSUES = frozenset({
    "no_curves",
    "points_outside_image",
    "unknown_annotation_format",
})


class ModelOptimizationError(ValueError):
    """Raised when governed model data or evaluation violates a hard gate."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}
