"""Schemas and shared helpers for the pseudo-label workflow."""
from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any

from matcurvs_patch.data_governance.contracts import utc_now_iso


PSEUDO_WORKFLOW_VERSION = "pseudo-label-workflow-v1"
CANDIDATE_SCHEMA = "mat-ai/pseudo-label-candidate/v1"
POLICY_SCHEMA = "mat-ai/pseudo-label-policy/v1"
DECISION_SCHEMA = "mat-ai/pseudo-label-decision/v1"
REVIEW_EVENT_SCHEMA = "mat-ai/pseudo-label-review-event/v1"
EFFECTIVE_DECISION_SCHEMA = "mat-ai/pseudo-label-effective-decision/v1"
TRAINING_EXPORT_SCHEMA = "mat-ai/pseudo-label-training-export/v1"
CALIBRATION_SCHEMA = "mat-ai/pseudo-label-policy-calibration/v1"
VERSION_MANIFEST_SCHEMA = "mat-ai/pseudo-label-version/v1"
VALIDATION_REPORT_SCHEMA = "mat-ai/pseudo-label-validation/v1"
REGISTRY_SCHEMA = "mat-ai/pseudo-label-registry/v1"

ALLOWED_TASKS = frozenset({
    "foreground",
    "instance",
    "trajectory",
    "curve_count",
    "x_axis",
    "label_binding",
    "ocr",
})

TASK_ALIASES = {
    "foreground_mask": "foreground",
    "instance_identity": "instance",
    "curves": "trajectory",
    "curve": "trajectory",
    "x_calibration": "x_axis",
}

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "validation": "validation",
    "holdout": "holdout",
    "hold": "holdout",
    "test": "test",
    "diagnostic": "diagnostic",
}

ALLOWED_GRADES = frozenset({"A", "B", "C"})
ALLOWED_DECISION_STATUS = frozenset({
    "auto_accepted",
    "needs_review",
    "rejected",
    "abstained",
})
ALLOWED_REVIEW_DECISIONS = frozenset({
    "accept",
    "reject",
    "request_changes",
    "abstain",
})
ALLOWED_REVIEW_STATUS = frozenset({
    "auto_accepted",
    "human_approved",
    "needs_review",
    "rejected",
    "abstained",
})

VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class PseudoLabelError(ValueError):
    """Base error with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def normalize_task(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = TASK_ALIASES.get(text, text)
    if text not in ALLOWED_TASKS:
        raise PseudoLabelError(
            "unsupported_task",
            f"unsupported pseudo-label task: {value!r}",
        )
    return text


def normalize_split(value: Any, *, missing: str = "unclassified") -> str:
    text = str(value or "").strip().lower()
    if not text:
        return missing
    return SPLIT_ALIASES.get(text, text)


def finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def clamp_unit(value: Any, *, default: float = 0.0) -> tuple[float, bool]:
    number = finite_float(value)
    if number is None:
        return default, False
    return max(0.0, min(1.0, number)), 0.0 <= number <= 1.0


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_PATTERN.fullmatch(value))


def validate_version_id(value: str) -> str:
    text = str(value or "").strip()
    if not VERSION_PATTERN.fullmatch(text):
        raise PseudoLabelError(
            "invalid_version_id",
            "version must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}",
        )
    return text


def require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PseudoLabelError("invalid_field", f"{field} must be an object")
    return value


def created_at_or_now(value: str | None) -> str:
    return str(value) if value else utc_now_iso()
