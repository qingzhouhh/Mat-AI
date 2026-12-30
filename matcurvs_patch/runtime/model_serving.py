"""Unified model inference service with integrity, trace, fallback and arbitration."""
from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import base64
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from matcurvs_patch.inference_runtime import (
    MODEL_INFERENCE_LOCK,
    cuda_context_poisoned,
    note_cuda_error,
)
from matcurvs_patch.runtime.gpu_manager import GPU_RUNTIME
from matcurvs_patch.runtime.model_arbitration import (
    ArbitrationDecision,
    ArbitrationPolicy,
    EvidenceArbitrator,
)
from matcurvs_patch.runtime.model_contracts import (
    ModelInferenceRequest,
    ModelInferenceResult,
    ModelIntegrityError,
    ModelOutputError,
    ModelUnavailableError,
    ModelSpec,
    NormalizedModelOutput,
)
from matcurvs_patch.runtime.model_registry import ModelRegistry, sha256_file
from matcurvs_patch.runtime.model_runtime import (
    MODEL_RUNTIME,
    ModelAdapter,
    ModelLoadRequest,
    ModelMetadata,
    ModelRuntime,
)


_CONFIDENCE_ALIASES = ("confidence", "score", "probability")
_AGREEMENT_FIELDS = (
    "label",
    "class",
    "class_name",
    "curve_count",
    "count",
    "value",
)
_SERIOUS_CUDA_ERROR_CODES = frozenset({
    "gpu_context_poisoned",
    "gpu_memory_integrity_failed",
})


def canonical_sha256(value: Any) -> str:
    """Hash a JSON-compatible value with stable key ordering."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    if depth > 32:
        raise ModelOutputError("model output nesting exceeds 32 levels")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ModelOutputError("model output contains NaN or infinity")
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return {
            "encoding": "base64",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "data": base64.b64encode(raw).decode("ascii"),
        }
    if isinstance(value, Path):
        return str(value)

    # NumPy and torch values are common model outputs. Duck typing keeps this
    # module importable in minimal deployments that do not load those wheels.
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and type(value).__module__.split(".")[0] in {"numpy", "torch"}:
        return _json_safe(tolist(), depth=depth + 1)
    item = getattr(value, "item", None)
    if callable(item) and type(value).__module__.split(".")[0] in {"numpy", "torch"}:
        return _json_safe(item(), depth=depth + 1)
    if type(value).__module__.startswith("PIL.") and hasattr(value, "tobytes"):
        return {
            "mode": str(getattr(value, "mode", "")),
            "size": list(getattr(value, "size", ())),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _json_safe(model_dump(), depth=depth + 1)
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, item_value in value.items():
            if not isinstance(key, (str, int, float, bool)):
                raise ModelOutputError(
                    f"model output mapping has unsupported key type: {type(key).__name__}"
                )
            text_key = str(key)
            if text_key in output:
                raise ModelOutputError(
                    f"model output mapping has colliding key: {text_key}"
                )
            output[text_key] = _json_safe(item_value, depth=depth + 1)
        return output
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth=depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_json_safe(item, depth=depth + 1) for item in value),
            key=lambda item: json.dumps(item, sort_keys=True, default=str),
        )
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return _json_safe(asdict(value), depth=depth + 1)
    raise ModelOutputError(
        f"model output contains unsupported type: {type(value).__module__}.{type(value).__name__}"
    )


def _extract_confidence(
    prediction: Mapping[str, Any],
) -> tuple[float | None, list[str]]:
    sources: list[Mapping[str, Any]] = [prediction]
    for nested_key in ("result", "prediction"):
        nested = prediction.get(nested_key)
        if isinstance(nested, Mapping):
            sources.append(nested)
    for source in sources:
        for alias in _CONFIDENCE_ALIASES:
            raw = source.get(alias)
            if raw is None or isinstance(raw, bool):
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                return None, [f"invalid_{alias}_ignored"]
            if not math.isfinite(value):
                return None, [f"non_finite_{alias}_ignored"]
            if value < 0.0 or value > 1.0:
                clipped = min(1.0, max(0.0, value))
                return clipped, [f"{alias}_clipped_to_unit_interval"]
            return value, []
    return None, []


def _agreement_key(prediction: Mapping[str, Any]) -> str:
    explicit = prediction.get("agreement_key")
    if explicit is not None and isinstance(explicit, (str, int, float, bool)):
        return f"declared:{canonical_sha256(explicit)}"
    for field_name in _AGREEMENT_FIELDS:
        if field_name in prediction and prediction[field_name] is not None:
            return f"{field_name}:{canonical_sha256(prediction[field_name])}"
    comparable = {
        key: value
        for key, value in prediction.items()
        if key not in {
            "confidence",
            "score",
            "probability",
            "review_required",
            "status",
            "agreement_key",
        }
    }
    return f"prediction:{canonical_sha256(comparable)}"


def normalize_model_output(raw: Any) -> NormalizedModelOutput:
    """Convert adapter output into the common JSON-safe prediction contract."""
    if raw is None:
        raise ModelOutputError("model returned no output")
    safe = _json_safe(raw)
    if isinstance(safe, dict):
        prediction = safe
    elif isinstance(safe, list):
        prediction = {"values": safe}
    else:
        prediction = {"value": safe}
    confidence, warnings = _extract_confidence(prediction)
    review_required = bool(prediction.get("review_required"))
    raw_status = str(prediction.get("status") or "").strip().lower()
    if raw_status in {"needs_review", "review", "partial", "uncertain"}:
        review_required = True
    return NormalizedModelOutput(
        prediction=prediction,
        confidence=confidence,
        agreement_key=_agreement_key(prediction),
        review_required=review_required,
        warnings=tuple(warnings),
    )


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(payload).hexdigest()


def _stable_artifact_hash(value: Any, *, depth: int = 0) -> str:
    """Hash request data without retaining it; supports files, arrays and images."""
    if depth > 32:
        return _hash_payload(f"depth:{depth}".encode("utf-8"))
    if isinstance(value, bytes):
        return _hash_payload(b"bytes\0" + value)
    if isinstance(value, (bytearray, memoryview)):
        return _hash_payload(b"bytes\0" + bytes(value))
    if isinstance(value, str):
        if len(value) < 4096 and "\n" not in value:
            candidate = Path(value)
            try:
                if candidate.is_file():
                    return sha256_file(candidate)
            except OSError:
                pass
        return _hash_payload(b"str\0" + value.encode("utf-8"))
    if isinstance(value, Path):
        try:
            if value.is_file():
                return sha256_file(value)
            if value.is_dir():
                inventory = [
                    [item.relative_to(value).as_posix(), item.stat().st_size]
                    for item in sorted(value.rglob("*"))
                    if item.is_file()
                ]
                return canonical_sha256(inventory)
        except OSError:
            pass
        return _hash_payload(b"path\0" + str(value).encode("utf-8"))
    if value is None or isinstance(value, (bool, int, float)):
        return canonical_sha256(value)
    if type(value).__module__.split(".")[0] in {"numpy", "torch"}:
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            return _stable_artifact_hash(tolist(), depth=depth + 1)
    if type(value).__module__.startswith("PIL.") and hasattr(value, "tobytes"):
        header = f"{value.mode}:{value.size}".encode("utf-8")
        digest = hashlib.sha256()
        digest.update(header)
        digest.update(value.tobytes())
        return digest.hexdigest()
    if isinstance(value, Mapping):
        digest = hashlib.sha256()
        for key in sorted(value, key=lambda item: str(item)):
            digest.update(str(key).encode("utf-8"))
            digest.update(b"\0")
            digest.update(_stable_artifact_hash(value[key], depth=depth + 1).encode("ascii"))
        return digest.hexdigest()
    if isinstance(value, (list, tuple)):
        digest = hashlib.sha256()
        for item in value:
            digest.update(_stable_artifact_hash(item, depth=depth + 1).encode("ascii"))
        return digest.hexdigest()
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _stable_artifact_hash(model_dump(), depth=depth + 1)
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return _stable_artifact_hash(asdict(value), depth=depth + 1)
    return _hash_payload(
        f"opaque\0{type(value).__module__}.{type(value).__name__}\0{value!r}".encode(
            "utf-8",
            errors="replace",
        )
    )


def classify_model_error(exc: Exception) -> dict[str, Any]:
    """Map model, integrity, output and CUDA failures to stable error codes."""
    if isinstance(exc, ModelIntegrityError):
        return {
            "code": exc.code,
            "error_class": "integrity",
            "detail": exc.detail[:400],
            "retryable": False,
            "review_required": False,
        }
    if isinstance(exc, ModelOutputError):
        return {
            "code": "invalid_model_output",
            "error_class": "validation",
            "detail": exc.detail[:400],
            "retryable": False,
            "review_required": True,
        }
    if isinstance(exc, ModelUnavailableError):
        return {
            "code": exc.code,
            "error_class": "gpu",
            "detail": exc.detail[:400],
            "retryable": False,
            "review_required": exc.code == "gpu_context_poisoned",
        }
    if isinstance(exc, (TimeoutError,)):
        return {
            "code": "model_timeout",
            "error_class": "timeout",
            "detail": str(exc)[:400],
            "retryable": True,
            "review_required": False,
        }
    message = str(exc).strip() or type(exc).__name__
    lowered = message.lower()
    if any(
        token in lowered
        for token in (
            "device-side assert",
            "misaligned address",
            "illegal memory access",
            "cuda_context_poisoned",
        )
    ):
        code, error_class, retryable, review = (
            "gpu_context_poisoned",
            "gpu",
            False,
            True,
        )
    elif "gpu_memory_integrity_failed" in lowered or "memory integrity" in lowered:
        code, error_class, retryable, review = (
            "gpu_memory_integrity_failed",
            "gpu",
            False,
            True,
        )
    elif any(token in lowered for token in ("insufficient_vram", "out of memory", "cuda oom")):
        code, error_class, retryable, review = (
            "gpu_insufficient_memory",
            "gpu",
            True,
            False,
        )
    elif "cuda_unavailable" in lowered or "cuda is not available" in lowered:
        code, error_class, retryable, review = (
            "gpu_unavailable",
            "gpu",
            True,
            False,
        )
    else:
        code, error_class, retryable, review = (
            "model_inference_failed",
            "model",
            True,
            False,
        )
    return {
        "code": code,
        "error_class": error_class,
        "detail": f"{type(exc).__name__}: {message}"[:400],
        "retryable": retryable,
        "review_required": review,
    }


@dataclass
class _AdapterEntry:
    spec: ModelSpec
    adapter: ModelAdapter[Any]
    config: dict[str, Any]
    loaded: bool = False
    metadata: ModelMetadata | None = None
    source_path: str | None = None


@dataclass(frozen=True)
class _CallRecord:
    cache_hit: bool
    latency_ms: float
    load_latency_ms: float
    status: str
    fallback_used: bool
    review_required: bool


def _latency_summary(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "avg_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "avg_ms": round(sum(values) / len(values), 6),
        "min_ms": round(min(values), 6),
        "max_ms": round(max(values), 6),
    }


class ModelServingRuntime:
    """Load registered adapters and expose one inference/trace contract to Agent."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        *,
        model_runtime: ModelRuntime | None = None,
        gpu_manager: Any | None = None,
        arbitrator: EvidenceArbitrator | None = None,
        low_confidence_threshold: float = 0.5,
        fallback_confidence_penalty: float = 0.1,
        trace_limit: int = 512,
        stats_limit: int = 2048,
        cuda_available: Any | None = None,
        cuda_poisoned: Any | None = None,
        trace_sink: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        if not 0.0 <= float(low_confidence_threshold) <= 1.0:
            raise ValueError("low_confidence_threshold must be between 0 and 1")
        if not 0.0 < float(fallback_confidence_penalty) <= 1.0:
            raise ValueError("fallback_confidence_penalty must be in (0, 1]")
        self.registry = registry or ModelRegistry()
        self.model_runtime = model_runtime or MODEL_RUNTIME
        self.gpu_manager = gpu_manager or GPU_RUNTIME
        self.arbitrator = arbitrator or EvidenceArbitrator()
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.fallback_confidence_penalty = float(fallback_confidence_penalty)
        self._cuda_available = cuda_available or self.gpu_manager.available
        self._cuda_poisoned = cuda_poisoned or cuda_context_poisoned
        self._entries: dict[str, _AdapterEntry] = {}
        self._lock = threading.RLock()
        self._trace_limit = max(1, int(trace_limit))
        self._traces: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._stats_limit = max(1, int(stats_limit))
        self._call_records: list[_CallRecord] = []
        self._fallback_decisions = 0
        self._trace_sink = trace_sink
        self._trace_sink_errors = 0

    def register_adapter(
        self,
        model_id: str,
        adapter: ModelAdapter[Any],
        *,
        spec: ModelSpec | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> ModelSpec:
        if spec is None:
            try:
                spec = self.registry.get(model_id)
            except Exception:
                metadata = adapter.get_metadata()
                spec = ModelSpec(
                    model_id=model_id,
                    task=model_id,
                    adapter=metadata.adapter,
                    version=metadata.version,
                    device=metadata.device,
                    paths=(),
                    metadata={"source": metadata.source},
                )
        self.registry.register(spec)
        with self._lock:
            self._entries[spec.model_id] = _AdapterEntry(
                spec=spec,
                adapter=adapter,
                config=dict(config or {}),
            )
        return spec

    def _record_trace(self, trace: Mapping[str, Any]) -> None:
        trace_id = str(trace.get("trace_id") or "")
        if not trace_id:
            return
        snapshot = json.loads(json.dumps(dict(trace), ensure_ascii=False, default=str))
        with self._lock:
            self._traces[trace_id] = snapshot
            self._traces.move_to_end(trace_id)
            while len(self._traces) > self._trace_limit:
                self._traces.popitem(last=False)
        if self._trace_sink is not None:
            try:
                self._trace_sink(dict(snapshot))
            except Exception:
                # Observability must never change an inference outcome.
                with self._lock:
                    self._trace_sink_errors += 1

    def _record_call(self, result: ModelInferenceResult) -> None:
        with self._lock:
            self._call_records.append(
                _CallRecord(
                    cache_hit=result.cache_hit,
                    latency_ms=result.latency_ms,
                    load_latency_ms=result.load_latency_ms,
                    status=result.status,
                    fallback_used=result.fallback_used,
                    review_required=result.review_required,
                )
            )
            if len(self._call_records) > self._stats_limit:
                del self._call_records[: len(self._call_records) - self._stats_limit]

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            trace = self._traces.get(str(trace_id))
            return json.loads(json.dumps(trace)) if trace is not None else None

    def recent_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [
                json.loads(json.dumps(item))
                for item in list(self._traces.values())[-max(1, int(limit)):]
            ]

    @staticmethod
    def _entry_source(entry: _AdapterEntry) -> str | None:
        if entry.spec.paths:
            return None
        return str(entry.spec.metadata.get("source") or "") or None

    def _check_device(self, device: str) -> None:
        if not str(device).lower().startswith("cuda"):
            return
        if bool(self._cuda_poisoned()):
            raise ModelUnavailableError(
                "CUDA context is poisoned; restart the serving process before GPU inference",
                code="gpu_context_poisoned",
            )
        try:
            available = bool(self._cuda_available())
        except Exception as exc:
            raise ModelUnavailableError(
                f"CUDA availability check failed: {exc}",
                code="gpu_unavailable",
            ) from exc
        if not available:
            raise ModelUnavailableError(
                "CUDA device is unavailable for the registered model",
                code="gpu_unavailable",
            )

    def _load_entry(self, entry: _AdapterEntry) -> ModelMetadata:
        source: str | None = None
        if entry.spec.paths:
            resolution = self.registry.require_resolved(
                entry.spec.model_id,
                verify_hash=False,
                verify_size=True,
            )
            source = resolution.path
        else:
            source = self._entry_source(entry)
        cache_key = f"{entry.spec.model_id}:{source or 'adapter'}:{entry.spec.device}"
        loaded = self.model_runtime.load(
            ModelLoadRequest(
                model_id=entry.spec.model_id,
                source=source,
                device=entry.spec.device,
                adapter=entry.spec.adapter,
                version=entry.spec.version,
                cache_key=cache_key,
                loader=lambda: entry.adapter.load(entry.config),
                metadata={
                    "task": entry.spec.task,
                    "model_type": entry.spec.model_type,
                    "source_group": entry.spec.source_group,
                },
                expected_sha256=entry.spec.sha256,
                expected_bytes=entry.spec.expected_bytes,
            )
        )
        entry.loaded = True
        entry.metadata = loaded.metadata
        entry.source_path = source
        return loaded.metadata

    def _record_warm_load(self, entry: _AdapterEntry) -> ModelMetadata:
        source = entry.source_path
        cache_key = f"{entry.spec.model_id}:{source or 'adapter'}:{entry.spec.device}"
        metadata = self.model_runtime.record_cache_hit(
            model_id=entry.spec.model_id,
            source=source,
            device=entry.spec.device,
            adapter=entry.spec.adapter,
            version=entry.spec.version,
            cache_key=cache_key,
            metadata={
                "task": entry.spec.task,
                "model_type": entry.spec.model_type,
                "source_group": entry.spec.source_group,
            },
        )
        entry.metadata = metadata
        return metadata

    @staticmethod
    def _weight_fields(
        spec: ModelSpec,
        metadata: ModelMetadata | None,
    ) -> tuple[str | None, bool]:
        actual = (
            metadata.fingerprint
            if metadata is not None and metadata.fingerprint_kind == "sha256"
            else None
        )
        if spec.sha256:
            verified = bool(actual and actual.lower() == spec.sha256.lower())
            return actual or spec.sha256, verified
        return actual, False

    def infer(self, request: ModelInferenceRequest) -> ModelInferenceResult:
        """Run one adapter through the unified integrity, output and trace contract."""
        started = time.monotonic()
        trace_id = request.trace_id or f"mtrace_{uuid.uuid4().hex}"
        input_sha256 = _stable_artifact_hash(request.inputs)
        with self._lock:
            entry = self._entries.get(request.model_id)
        spec = entry.spec if entry is not None else None
        task = request.task or (spec.task if spec is not None else "")
        device = spec.device if spec is not None else "cpu"
        cache_hit = False
        load_latency_ms = 0.0
        load_started: float | None = None
        metadata: ModelMetadata | None = entry.metadata if entry is not None else None

        try:
            if entry is None:
                raise ModelUnavailableError(
                    f"adapter is not registered for model: {request.model_id}",
                    code="model_adapter_not_registered",
                )
            self._check_device(entry.spec.device)
            with MODEL_INFERENCE_LOCK:
                if entry.loaded:
                    cache_hit = True
                    metadata = self._record_warm_load(entry)
                    load_latency_ms = 0.0
                else:
                    load_started = time.monotonic()
                    metadata = self._load_entry(entry)
                    load_latency_ms = (time.monotonic() - load_started) * 1000.0
                raw_output = entry.adapter.predict(request.inputs)
            normalized = normalize_model_output(
                entry.adapter.normalize_output(raw_output)
            )
            warnings = list(normalized.warnings)
            lower_confidence = bool(
                normalized.confidence is not None
                and normalized.confidence < self.low_confidence_threshold
            )
            if lower_confidence:
                warnings.append("confidence_below_single_model_threshold")
            weight_sha256, weight_verified = self._weight_fields(entry.spec, metadata)
            if not weight_sha256:
                warnings.append("weight_sha256_not_declared")
            review_required = bool(normalized.review_required or lower_confidence)
            latency_ms = (time.monotonic() - started) * 1000.0
            result = ModelInferenceResult(
                status="needs_review" if review_required else "ok",
                trace_id=trace_id,
                request_id=request.request_id,
                task_id=request.task_id,
                task=str(request.task or (entry.spec.task if entry else "")),
                model_id=entry.spec.model_id,
                model_version=(metadata.version if metadata else None) or entry.spec.version,
                weight_sha256=weight_sha256,
                weight_verified=weight_verified,
                source_group=entry.spec.source_group,
                input_sha256=input_sha256,
                output_sha256=canonical_sha256(normalized.prediction),
                prediction=dict(normalized.prediction),
                confidence=normalized.confidence,
                raw_confidence=normalized.confidence,
                confidence_adjustment=0.0,
                agreement_key=normalized.agreement_key,
                latency_ms=round(latency_ms, 6),
                load_latency_ms=round(load_latency_ms, 6),
                device=str((metadata.device if metadata else device) or device),
                cache_hit=cache_hit,
                fallback_used=False,
                fallback_from=None,
                fallback_reason=None,
                error=None,
                warnings=warnings,
                review_required=review_required,
                attempts=[],
            )
        except Exception as exc:
            if load_started is not None and load_latency_ms == 0.0:
                load_latency_ms = (time.monotonic() - load_started) * 1000.0
            classified = classify_model_error(exc)
            if classified["code"] in _SERIOUS_CUDA_ERROR_CODES:
                note_cuda_error(f"{classified['code']}: {classified['detail']}")
            weight_sha256, weight_verified = self._weight_fields(
                spec,
                metadata,
            ) if spec is not None else (None, False)
            latency_ms = (time.monotonic() - started) * 1000.0
            result = ModelInferenceResult(
                status="error",
                trace_id=trace_id,
                request_id=request.request_id,
                task_id=request.task_id,
                task=task,
                model_id=request.model_id,
                model_version=(metadata.version if metadata else None)
                or (spec.version if spec is not None else None),
                weight_sha256=weight_sha256,
                weight_verified=weight_verified,
                source_group=(
                    spec.source_group if spec is not None else None
                ),
                input_sha256=input_sha256,
                output_sha256="",
                prediction={},
                confidence=None,
                raw_confidence=None,
                confidence_adjustment=0.0,
                agreement_key="",
                latency_ms=round(latency_ms, 6),
                load_latency_ms=round(load_latency_ms, 6),
                device=device,
                cache_hit=cache_hit,
                fallback_used=False,
                fallback_from=None,
                fallback_reason=None,
                error=classified,
                warnings=[],
                review_required=bool(classified["review_required"]),
                attempts=[],
            )

        self._record_trace(result.trace_record())
        self._record_call(result)
        return result

    @staticmethod
    def _attempt_summary(result: ModelInferenceResult) -> dict[str, Any]:
        return {
            "trace_id": result.trace_id,
            "model_id": result.model_id,
            "model_version": result.model_version,
            "status": result.status,
            "cache_hit": result.cache_hit,
            "device": result.device,
            "latency_ms": result.latency_ms,
            "load_latency_ms": result.load_latency_ms,
            "weight_sha256": result.weight_sha256,
            "weight_verified": result.weight_verified,
            "source_group": result.source_group,
            "fallback_used": result.fallback_used,
            "error": dict(result.error) if result.error else None,
        }

    def infer_with_fallback(
        self,
        primary: ModelInferenceRequest,
        fallback_requests: Sequence[ModelInferenceRequest] = (),
    ) -> ModelInferenceResult:
        """Try fallback models only after an explicit primary failure.

        ``needs_review`` is a usable outcome and is not silently replaced by a
        different model. Any successful fallback is marked degraded and its
        confidence is reduced by the configured penalty.
        """
        first = self.infer(primary)
        if first.status != "error" or not fallback_requests:
            return first

        attempts = [self._attempt_summary(first)]
        success: ModelInferenceResult | None = None
        failures: list[ModelInferenceResult] = [first]
        for fallback_request in fallback_requests:
            candidate = self.infer(fallback_request)
            attempts.append(self._attempt_summary(candidate))
            if candidate.status in {"ok", "needs_review"}:
                success = candidate
                break
            failures.append(candidate)

        # Keep one stable top-level trace id for the complete fallback chain.
        # Child attempts retain their own trace_id values in ``attempts``.
        final_trace_id = first.trace_id or f"mtrace_{uuid.uuid4().hex}"
        primary_code = (
            str((first.error or {}).get("code") or "primary_model_failed")
        )
        with self._lock:
            self._fallback_decisions += 1

        if success is None:
            warnings = [
                f"fallback_{index + 1}_failed"
                for index in range(max(0, len(failures) - 1))
            ]
            final = ModelInferenceResult(
                status="error",
                trace_id=final_trace_id,
                request_id=primary.request_id,
                task_id=primary.task_id,
                task=first.task,
                model_id=first.model_id,
                model_version=first.model_version,
                weight_sha256=first.weight_sha256,
                weight_verified=first.weight_verified,
                source_group=first.source_group,
                input_sha256=first.input_sha256,
                output_sha256="",
                prediction={},
                confidence=None,
                raw_confidence=None,
                confidence_adjustment=0.0,
                agreement_key="",
                latency_ms=round(sum(item.latency_ms for item in failures), 6),
                load_latency_ms=round(
                    sum(item.load_latency_ms for item in failures),
                    6,
                ),
                device=first.device,
                cache_hit=any(item.cache_hit for item in failures),
                fallback_used=True,
                fallback_from=first.model_id,
                fallback_reason=primary_code,
                error=dict(first.error or {
                    "code": "fallback_exhausted",
                    "error_class": "model",
                    "detail": "primary and fallback models failed",
                    "retryable": True,
                    "review_required": False,
                }),
                warnings=warnings,
                review_required=bool(first.review_required),
                attempts=attempts,
            )
        else:
            raw_confidence = success.raw_confidence
            adjusted_confidence = raw_confidence
            adjustment = 0.0
            if raw_confidence is not None:
                adjusted_confidence = raw_confidence * (
                    1.0 - self.fallback_confidence_penalty
                )
                adjustment = adjusted_confidence - raw_confidence
            final = replace(
                success,
                status=(
                    "needs_review"
                    if success.review_required
                    else "degraded"
                ),
                trace_id=final_trace_id,
                request_id=primary.request_id,
                task_id=primary.task_id,
                task=first.task,
                confidence=adjusted_confidence,
                raw_confidence=raw_confidence,
                confidence_adjustment=adjustment,
                fallback_used=True,
                fallback_from=first.model_id,
                fallback_reason=primary_code,
                warnings=[
                    *success.warnings,
                    "fallback_used_confidence_adjusted",
                ],
                attempts=attempts,
            )

        self._record_trace(final.trace_record())
        return final

    def infer_and_arbitrate(
        self,
        requests: Sequence[ModelInferenceRequest],
        *,
        policy: ArbitrationPolicy | None = None,
    ) -> ArbitrationDecision:
        """Run registered models serially and fuse their evidence independently."""
        results = [self.infer(request) for request in requests]
        return self.arbitrator.arbitrate(results, policy=policy)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._call_records)
            trace_count = len(self._traces)
            fallback_decisions = self._fallback_decisions
        statuses = Counter(record.status for record in records)
        cold = [record for record in records if not record.cache_hit]
        warm = [record for record in records if record.cache_hit]
        successful_cold = [record for record in cold if record.status != "error"]
        successful_warm = [record for record in warm if record.status != "error"]
        return {
            "schema_version": "materials-agent/model-serving-stats/v1",
            "inference_calls": len(records),
            "status_counts": dict(sorted(statuses.items())),
            "cache_hits": len(warm),
            "cache_misses": len(cold),
            "fallback_decisions": fallback_decisions,
            "trace_sink_errors": self._trace_sink_errors,
            "review_required": sum(1 for record in records if record.review_required),
            "latency_ms": {
                "cold": _latency_summary([record.latency_ms for record in cold]),
                "warm": _latency_summary([record.latency_ms for record in warm]),
                "cold_success": _latency_summary(
                    [record.latency_ms for record in successful_cold]
                ),
                "warm_success": _latency_summary(
                    [record.latency_ms for record in successful_warm]
                ),
            },
            "load_latency_ms": {
                "cold": _latency_summary(
                    [record.load_latency_ms for record in cold]
                ),
                "warm": _latency_summary(
                    [record.load_latency_ms for record in warm]
                ),
            },
            "trace_count": trace_count,
        }

    def health_check(self) -> dict[str, Any]:
        with self._lock:
            adapter_count = len(self._entries)
            loaded_models = sorted(
                model_id
                for model_id, entry in self._entries.items()
                if entry.loaded
            )
        return {
            "schema_version": "materials-agent/model-serving-health/v1",
            "status": "ok",
            "registered_adapters": adapter_count,
            "loaded_models": loaded_models,
            "runtime": self.model_runtime.health_check(),
            "stats": self.stats(),
        }
