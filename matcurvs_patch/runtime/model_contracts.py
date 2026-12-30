"""Stable contracts shared by model registration, serving and arbitration."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal
import uuid


ModelServingStatus = Literal["ok", "degraded", "needs_review", "error"]


class ModelServingError(RuntimeError):
    """Base error carrying a stable code and non-sensitive diagnostics."""

    default_code = "model_serving_error"

    def __init__(
        self,
        detail: str,
        *,
        code: str | None = None,
        retryable: bool = False,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.code = str(code or self.default_code)
        self.detail = str(detail)
        self.retryable = bool(retryable)
        self.details = dict(details or {})
        super().__init__(self.detail)


class ModelIntegrityError(ModelServingError):
    """A model asset is missing, has the wrong size or fails SHA-256 checks."""

    default_code = "model_integrity_failed"


class ModelOutputError(ModelServingError):
    """A model returned a value that cannot enter the JSON result contract."""

    default_code = "invalid_model_output"


class ModelNotFoundError(ModelServingError):
    """The requested model ID is not present in the registry."""

    default_code = "model_not_registered"


class ModelUnavailableError(ModelServingError):
    """The model cannot run because its runtime or device is unavailable."""

    default_code = "model_unavailable"


@dataclass(frozen=True)
class ModelSpec:
    """Runtime description of one model; it contains no training configuration."""

    model_id: str
    task: str
    model_type: str = "custom"
    paths: tuple[str, ...] = ()
    sha256: str | None = None
    expected_bytes: int | None = None
    version: str | None = None
    device: str = "cpu"
    status: str = "production"
    adapter: str = "custom"
    source_group: str | None = None
    fallback: str | None = None
    config: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        model_id = str(self.model_id or "").strip()
        if not model_id:
            raise ValueError("model_id must not be empty")
        digest = str(self.sha256 or "").strip().lower() or None
        if digest is not None and (
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("sha256 must be a 64-character hexadecimal digest")
        expected_bytes = self.expected_bytes
        if expected_bytes is not None and int(expected_bytes) < 0:
            raise ValueError("expected_bytes must be non-negative")
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "task", str(self.task or model_id))
        object.__setattr__(
            self,
            "paths",
            tuple(str(path) for path in (self.paths or ())),
        )
        object.__setattr__(self, "sha256", digest)
        object.__setattr__(
            self,
            "expected_bytes",
            int(expected_bytes) if expected_bytes is not None else None,
        )
        object.__setattr__(self, "version", str(self.version) if self.version else None)
        object.__setattr__(self, "device", str(self.device or "cpu"))
        object.__setattr__(self, "adapter", str(self.adapter or "custom"))
        object.__setattr__(
            self,
            "source_group",
            str(self.source_group) if self.source_group else None,
        )
        object.__setattr__(self, "fallback", str(self.fallback) if self.fallback else None)
        object.__setattr__(self, "config", dict(self.config or {}))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "task": self.task,
            "model_type": self.model_type,
            "paths": list(self.paths),
            "sha256": self.sha256,
            "expected_bytes": self.expected_bytes,
            "version": self.version,
            "device": self.device,
            "status": self.status,
            "adapter": self.adapter,
            "source_group": self.source_group,
            "fallback": self.fallback,
            "config": dict(self.config),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ModelResolution:
    """Result of resolving one project-relative model path."""

    model_id: str
    status: str
    path: str | None = None
    relative_path: str | None = None
    checked_paths: tuple[str, ...] = ()
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    expected_bytes: int | None = None
    actual_bytes: int | None = None
    verified: bool = False
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "status": self.status,
            "path": self.path,
            "relative_path": self.relative_path,
            "checked_paths": list(self.checked_paths),
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "expected_bytes": self.expected_bytes,
            "actual_bytes": self.actual_bytes,
            "verified": self.verified,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ModelInferenceRequest:
    """One online inference request. Training parameters are intentionally absent."""

    model_id: str
    inputs: Any
    task_id: str = ""
    task: str | None = None
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex}")
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Optional caller trace identifier. Tool and model traces can then share one
    # lookup key without making the serving layer depend on Agent internals.
    trace_id: str = ""

    def __post_init__(self) -> None:
        model_id = str(self.model_id or "").strip()
        if not model_id:
            raise ValueError("model_id must not be empty")
        object.__setattr__(self, "model_id", model_id)
        object.__setattr__(self, "task_id", str(self.task_id or ""))
        object.__setattr__(self, "task", str(self.task) if self.task else None)
        object.__setattr__(self, "request_id", str(self.request_id or ""))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        object.__setattr__(self, "trace_id", str(self.trace_id or ""))


@dataclass(frozen=True)
class NormalizedModelOutput:
    """JSON-safe prediction plus evidence extraction shared by all adapters."""

    prediction: dict[str, Any]
    confidence: float | None = None
    agreement_key: str = ""
    review_required: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelInferenceResult:
    """Unified result for one inference or one recorded fallback chain."""

    schema_version: str = "materials-agent/model-inference/v1"
    status: ModelServingStatus = "error"
    trace_id: str = ""
    request_id: str = ""
    task_id: str = ""
    task: str = ""
    model_id: str = ""
    model_version: str | None = None
    weight_sha256: str | None = None
    weight_verified: bool = False
    source_group: str | None = None
    input_sha256: str = ""
    output_sha256: str = ""
    prediction: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None
    raw_confidence: float | None = None
    confidence_adjustment: float = 0.0
    agreement_key: str = ""
    latency_ms: float = 0.0
    load_latency_ms: float = 0.0
    device: str = "cpu"
    cache_hit: bool = False
    fallback_used: bool = False
    fallback_from: str | None = None
    fallback_reason: str | None = None
    error: Mapping[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    review_required: bool = False
    attempts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.status in {"ok", "degraded", "needs_review"}

    def trace_record(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "task_id": self.task_id,
            "task": self.task,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "weight_sha256": self.weight_sha256,
            "weight_verified": self.weight_verified,
            "source_group": self.source_group,
            "input_sha256": self.input_sha256,
            "output_sha256": self.output_sha256,
            "latency_ms": self.latency_ms,
            "load_latency_ms": self.load_latency_ms,
            "device": self.device,
            "cache_hit": self.cache_hit,
            "fallback": {
                "used": self.fallback_used,
                "from": self.fallback_from,
                "reason": self.fallback_reason,
            },
            "error": dict(self.error) if self.error else None,
            "status": self.status,
            "review_required": self.review_required,
            "attempts": list(self.attempts),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "task_id": self.task_id,
            "task": self.task,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "weight_sha256": self.weight_sha256,
            "weight_verified": self.weight_verified,
            "source_group": self.source_group,
            "input_sha256": self.input_sha256,
            "output_sha256": self.output_sha256,
            "prediction": dict(self.prediction),
            "confidence": self.confidence,
            "raw_confidence": self.raw_confidence,
            "confidence_adjustment": self.confidence_adjustment,
            "agreement_key": self.agreement_key,
            "latency_ms": self.latency_ms,
            "load_latency_ms": self.load_latency_ms,
            "device": self.device,
            "cache_hit": self.cache_hit,
            "fallback_used": self.fallback_used,
            "fallback_from": self.fallback_from,
            "fallback_reason": self.fallback_reason,
            "error": dict(self.error) if self.error else None,
            "warnings": list(self.warnings),
            "review_required": self.review_required,
            "attempts": list(self.attempts),
        }
