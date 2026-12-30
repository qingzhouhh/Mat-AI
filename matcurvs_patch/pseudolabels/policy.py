"""Auditable arbitration policy for pseudo-label candidates."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    stable_sha256,
    write_json,
)
from matcurvs_patch.pseudolabels.contracts import (
    ALLOWED_TASKS,
    POLICY_SCHEMA,
    PseudoLabelError,
    finite_float,
    is_sha256,
    normalize_split,
    normalize_task,
)


DEFAULT_FEATURE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("ink_support", 0.20),
    ("foreground_score", 0.15),
    ("geometry_continuity", 0.15),
    ("color_consistency", 0.10),
    ("axis_constraint", 0.10),
    ("legend_consistency", 0.10),
    ("count_evidence", 0.10),
    ("text_consistency", 0.10),
)

DEFAULT_REQUIRED_EVIDENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("foreground", ("ink_support",)),
    ("instance", ("ink_support", "geometry_continuity")),
    ("trajectory", ("ink_support", "geometry_continuity")),
    ("curve_count", ("count_evidence",)),
    ("x_axis", ("axis_constraint",)),
    ("label_binding", ("legend_consistency",)),
    ("ocr", ("text_consistency",)),
)


@dataclass(frozen=True)
class VerifiedSource:
    source_model: str
    model_version: str = "*"
    weight_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_model": self.source_model,
            "model_version": self.model_version,
            "weight_sha256": self.weight_sha256,
        }

    def matches(self, candidate: Mapping[str, Any]) -> bool:
        candidate_model = str(candidate.get("source_model") or "")
        candidate_version = str(candidate.get("model_version") or "")
        if candidate_model != self.source_model:
            return False
        if self.model_version != "*" and candidate_version != self.model_version:
            return False
        if candidate_version in ("", "unspecified"):
            return False
        if self.weight_sha256 is not None:
            return candidate.get("weight_sha256") == self.weight_sha256
        return True


@dataclass(frozen=True)
class PseudoLabelPolicy:
    policy_id: str = "pseudo-label-default-v1"
    mode: str = "draft"
    accept_threshold: float = 0.82
    review_threshold: float = 0.45
    min_independent_sources: int = 2
    min_pairwise_agreement: float = 0.80
    confidence_weight: float = 0.25
    feature_weights: tuple[tuple[str, float], ...] = DEFAULT_FEATURE_WEIGHTS
    required_evidence: tuple[tuple[str, tuple[str, ...]], ...] = DEFAULT_REQUIRED_EVIDENCE
    verified_sources: tuple[VerifiedSource, ...] = ()
    auto_accept_splits: tuple[str, ...] = ("train",)
    excluded_splits: tuple[str, ...] = ("validation", "test", "diagnostic", "holdout")
    calibration: dict[str, Any] | None = field(default=None, hash=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": POLICY_SCHEMA,
            "policy_id": self.policy_id,
            "mode": self.mode,
            "accept_threshold": self.accept_threshold,
            "review_threshold": self.review_threshold,
            "min_independent_sources": self.min_independent_sources,
            "min_pairwise_agreement": self.min_pairwise_agreement,
            "confidence_weight": self.confidence_weight,
            "feature_weights": dict(self.feature_weights),
            "required_evidence": {
                key: list(value) for key, value in self.required_evidence
            },
            "verified_sources": [item.as_dict() for item in self.verified_sources],
            "auto_accept_splits": list(self.auto_accept_splits),
            "excluded_splits": list(self.excluded_splits),
            "calibration": self.calibration,
        }

    def digest(self) -> str:
        return stable_sha256(self.as_dict())

    def feature_weight_map(self) -> dict[str, float]:
        return dict(self.feature_weights)

    def required_evidence_for(self, task: str) -> tuple[str, ...]:
        return dict(self.required_evidence).get(task, ())

    def verify_source(self, candidate: Mapping[str, Any]) -> bool:
        return any(item.matches(candidate) for item in self.verified_sources)

    def with_calibration(
        self,
        *,
        accept_threshold: float,
        calibration: Mapping[str, Any],
    ) -> "PseudoLabelPolicy":
        return replace(
            self,
            mode="calibrated",
            accept_threshold=float(accept_threshold),
            calibration=dict(calibration),
        )


def _unit_interval(value: Any, *, field_name: str) -> float:
    number = finite_float(value)
    if number is None or not 0.0 <= number <= 1.0:
        raise PseudoLabelError(
            "invalid_policy_threshold",
            f"{field_name} must be in [0, 1]",
        )
    return number


def _positive_int(value: Any, *, field_name: str, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise PseudoLabelError(
            "invalid_policy_integer",
            f"{field_name} must be an integer >= {minimum}",
        )
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PseudoLabelError(
            "invalid_policy_integer",
            f"{field_name} must be an integer >= {minimum}",
        ) from exc
    if number < minimum:
        raise PseudoLabelError(
            "invalid_policy_integer",
            f"{field_name} must be an integer >= {minimum}",
        )
    return number


def parse_policy(payload: Mapping[str, Any]) -> PseudoLabelPolicy:
    if not isinstance(payload, Mapping):
        raise PseudoLabelError("policy_not_object", "policy must be a JSON object")
    schema = payload.get("schema_version", POLICY_SCHEMA)
    if schema != POLICY_SCHEMA:
        raise PseudoLabelError(
            "policy_schema_mismatch",
            f"expected policy schema {POLICY_SCHEMA}",
        )
    allowed = {
        "schema_version",
        "policy_id",
        "mode",
        "accept_threshold",
        "review_threshold",
        "min_independent_sources",
        "min_pairwise_agreement",
        "confidence_weight",
        "feature_weights",
        "required_evidence",
        "verified_sources",
        "auto_accept_splits",
        "excluded_splits",
        "calibration",
    }
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise PseudoLabelError(
            "policy_unknown_fields",
            f"unsupported policy fields: {', '.join(unknown)}",
        )

    mode = str(payload.get("mode") or "draft").strip().lower()
    if mode not in {"draft", "calibrated"}:
        raise PseudoLabelError(
            "invalid_policy_mode",
            "policy mode must be draft or calibrated",
        )
    accept_threshold = _unit_interval(
        payload.get("accept_threshold", 0.82),
        field_name="accept_threshold",
    )
    review_threshold = _unit_interval(
        payload.get("review_threshold", 0.45),
        field_name="review_threshold",
    )
    if review_threshold > accept_threshold:
        raise PseudoLabelError(
            "invalid_policy_thresholds",
            "review_threshold cannot exceed accept_threshold",
        )

    raw_weights = payload.get("feature_weights", dict(DEFAULT_FEATURE_WEIGHTS))
    if not isinstance(raw_weights, Mapping) or not raw_weights:
        raise PseudoLabelError(
            "invalid_feature_weights",
            "feature_weights must be a non-empty object",
        )
    weights: list[tuple[str, float]] = []
    for key, value in sorted(raw_weights.items()):
        number = finite_float(value)
        if number is None or number < 0.0:
            raise PseudoLabelError(
                "invalid_feature_weight",
                f"feature weight {key!r} must be a finite non-negative number",
            )
        weights.append((str(key), float(number)))
    if sum(weight for _key, weight in weights) <= 0.0:
        raise PseudoLabelError(
            "invalid_feature_weights",
            "at least one feature weight must be positive",
        )

    raw_required = payload.get(
        "required_evidence",
        {key: list(value) for key, value in DEFAULT_REQUIRED_EVIDENCE},
    )
    if not isinstance(raw_required, Mapping):
        raise PseudoLabelError(
            "invalid_required_evidence",
            "required_evidence must be an object",
        )
    required: list[tuple[str, tuple[str, ...]]] = []
    seen_tasks: set[str] = set()
    for task_value, features in sorted(raw_required.items()):
        task = normalize_task(task_value)
        if task in seen_tasks:
            raise PseudoLabelError(
                "duplicate_required_evidence_task",
                f"duplicate required_evidence task: {task}",
            )
        seen_tasks.add(task)
        if not isinstance(features, list):
            raise PseudoLabelError(
                "invalid_required_evidence",
                f"required_evidence[{task}] must be a list",
            )
        normalized_features = tuple(str(item).strip() for item in features if str(item).strip())
        if not normalized_features:
            raise PseudoLabelError(
                "invalid_required_evidence",
                f"required_evidence[{task}] must contain at least one feature",
            )
        if len(set(normalized_features)) != len(normalized_features):
            raise PseudoLabelError(
                "invalid_required_evidence",
                f"required_evidence[{task}] contains duplicate features",
            )
        required.append((task, normalized_features))

    raw_sources = payload.get("verified_sources", [])
    if not isinstance(raw_sources, list):
        raise PseudoLabelError(
            "invalid_verified_sources",
            "verified_sources must be a list",
        )
    sources: list[VerifiedSource] = []
    seen_sources: set[tuple[str, str, str | None]] = set()
    for index, item in enumerate(raw_sources, start=1):
        if not isinstance(item, Mapping):
            raise PseudoLabelError(
                "invalid_verified_source",
                f"verified_sources[{index}] must be an object",
            )
        model = str(item.get("source_model") or "").strip()
        version = str(item.get("model_version") or "*").strip() or "*"
        weight_value = item.get("weight_sha256")
        weight_sha = None
        if weight_value not in (None, ""):
            weight_sha = str(weight_value).strip().lower()
            if not is_sha256(weight_sha):
                raise PseudoLabelError(
                    "invalid_source_weight_hash",
                    f"verified_sources[{index}].weight_sha256 must be SHA256",
                )
        if not model:
            raise PseudoLabelError(
                "invalid_verified_source",
                f"verified_sources[{index}].source_model is required",
            )
        identity = (model, version, weight_sha)
        if identity in seen_sources:
            raise PseudoLabelError(
                "duplicate_verified_source",
                f"duplicate verified source: {model}@{version}",
            )
        seen_sources.add(identity)
        sources.append(VerifiedSource(model, version, weight_sha))

    def _split_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
        raw_value = payload.get(name, list(default))
        if not isinstance(raw_value, list):
            raise PseudoLabelError(
                "invalid_policy_splits",
                f"{name} must be a list",
            )
        normalized = tuple(sorted({
            normalize_split(item, missing="")
            for item in raw_value
            if str(item).strip()
        }))
        if "" in normalized:
            raise PseudoLabelError(
                "invalid_policy_split",
                f"{name} contains an empty split",
            )
        return normalized

    auto_splits = _split_list("auto_accept_splits", ("train",))
    excluded_splits = _split_list(
        "excluded_splits",
        ("validation", "test", "diagnostic", "holdout"),
    )
    overlap = set(auto_splits) & set(excluded_splits)
    if overlap:
        raise PseudoLabelError(
            "policy_split_conflict",
            f"splits cannot be auto-accepted and excluded: {sorted(overlap)}",
        )
    if auto_splits != ("train",):
        raise PseudoLabelError(
            "invalid_auto_accept_splits",
            "pseudo-label training auto-acceptance is restricted to train",
        )

    calibration_value = payload.get("calibration")
    calibration: dict[str, Any] | None = None
    if calibration_value is not None:
        if not isinstance(calibration_value, Mapping):
            raise PseudoLabelError(
                "invalid_calibration_metadata",
                "calibration must be an object or null",
            )
        calibration = dict(calibration_value)
    if mode == "calibrated":
        if not calibration:
            raise PseudoLabelError(
                "calibration_metadata_required",
                "calibrated policy requires calibration metadata",
            )
        manifest_hash = calibration.get("validation_manifest_sha256")
        if not is_sha256(manifest_hash):
            raise PseudoLabelError(
                "invalid_calibration_manifest_hash",
                "calibration.validation_manifest_sha256 must be SHA256",
            )
        if _positive_int(
            calibration.get("validation_groups", 0),
            field_name="calibration.validation_groups",
            minimum=1,
        ) < 1:
            raise PseudoLabelError(
                "invalid_calibration_groups",
                "calibration.validation_groups must be positive",
            )
        _unit_interval(
            calibration.get("achieved_precision"),
            field_name="calibration.achieved_precision",
        )
        _unit_interval(
            calibration.get("coverage"),
            field_name="calibration.coverage",
        )

    policy_id = str(payload.get("policy_id") or "pseudo-label-default-v1").strip()
    if not policy_id:
        raise PseudoLabelError("invalid_policy_id", "policy_id cannot be empty")
    return PseudoLabelPolicy(
        policy_id=policy_id,
        mode=mode,
        accept_threshold=accept_threshold,
        review_threshold=review_threshold,
        min_independent_sources=_positive_int(
            payload.get("min_independent_sources", 2),
            field_name="min_independent_sources",
        ),
        min_pairwise_agreement=_unit_interval(
            payload.get("min_pairwise_agreement", 0.80),
            field_name="min_pairwise_agreement",
        ),
        confidence_weight=_unit_interval(
            payload.get("confidence_weight", 0.25),
            field_name="confidence_weight",
        ),
        feature_weights=tuple(weights),
        required_evidence=tuple(required),
        verified_sources=tuple(sources),
        auto_accept_splits=auto_splits,
        excluded_splits=excluded_splits,
        calibration=calibration,
    )


def load_policy(path: str | Path) -> PseudoLabelPolicy:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"policy file not found: {source}")
    return parse_policy(read_json(source))


def write_policy(path: str | Path, policy: PseudoLabelPolicy) -> None:
    write_json(path, policy.as_dict())
