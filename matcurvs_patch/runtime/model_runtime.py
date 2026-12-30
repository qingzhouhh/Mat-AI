"""Unified model loading, metadata recording, and adapter contracts.

Model-specific code remains responsible for architecture construction and
prediction. Every local checkpoint or model file is opened through this module
so load provenance, device, source fingerprint, and errors use one contract.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Generic, TypeVar

from matcurvs_patch.runtime.model_contracts import ModelIntegrityError


T = TypeVar("T")


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    source: str
    device: str
    adapter: str
    version: str | None = None
    fingerprint: str | None = None
    fingerprint_kind: str | None = None
    load_seconds: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "source": self.source,
            "device": self.device,
            "adapter": self.adapter,
            "version": self.version,
            "fingerprint": self.fingerprint,
            "fingerprint_kind": self.fingerprint_kind,
            "load_seconds": self.load_seconds,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class ModelLoadRequest(Generic[T]):
    model_id: str
    loader: Callable[[], T]
    source: str | Path | None = None
    device: str = "cpu"
    adapter: str = "custom"
    version: str | None = None
    cache_key: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    expected_sha256: str | None = None
    expected_bytes: int | None = None


@dataclass(frozen=True)
class LoadedModel(Generic[T]):
    value: T
    metadata: ModelMetadata


class ModelAdapter(ABC, Generic[T]):
    """Common interface for a model-specific inference adapter."""

    @abstractmethod
    def load(self, config: Mapping[str, Any]) -> T:
        raise NotImplementedError

    @abstractmethod
    def predict(self, inputs: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_metadata(self) -> ModelMetadata:
        raise NotImplementedError

    def health_check(self) -> bool:
        return True

    def normalize_output(self, outputs: Any) -> Any:
        """Optional adapter hook before the shared output normalizer runs."""
        return outputs


class TorchCheckpointAdapter(ModelAdapter[Any]):
    """Load a PyTorch state-dict checkpoint through the adapter contract."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        map_location: str | dict[str, str] = "cpu",
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.map_location = map_location
        self._value: Any | None = None
        self._metadata = ModelMetadata(
            model_id=self.checkpoint.name,
            source=str(self.checkpoint),
            device=str(map_location),
            adapter="torch_checkpoint",
        )

    def load(self, config: Mapping[str, Any]) -> Any:
        import torch

        started = time.monotonic()
        self._value = torch.load(
            self.checkpoint,
            map_location=self.map_location,
            weights_only=True,
        )
        self._metadata = replace(
            self._metadata,
            load_seconds=round(time.monotonic() - started, 6),
        )
        return self._value

    def predict(self, inputs: Any) -> Any:
        if callable(self._value):
            return self._value(inputs)
        raise RuntimeError(
            "torch_checkpoint_adapter_requires_model_specific_inference"
        )

    def get_metadata(self) -> ModelMetadata:
        return self._metadata

    def health_check(self) -> bool:
        return self.checkpoint.is_file()


class JsonModelAdapter(ModelAdapter[Any]):
    """Load a declarative JSON model through the adapter contract."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._value: Any | None = None
        self._metadata = ModelMetadata(
            model_id=self.path.name,
            source=str(self.path),
            device="cpu",
            adapter="json_model",
        )

    def load(self, config: Mapping[str, Any]) -> Any:
        started = time.monotonic()
        self._value = json.loads(self.path.read_text(encoding="utf-8"))
        self._metadata = replace(
            self._metadata,
            load_seconds=round(time.monotonic() - started, 6),
        )
        return self._value

    def predict(self, inputs: Any) -> Any:
        if inputs is None:
            return self._value
        raise RuntimeError(
            "json_model_adapter_requires_model_specific_scoring_adapter"
        )

    def get_metadata(self) -> ModelMetadata:
        return self._metadata

    def health_check(self) -> bool:
        return self.path.is_file()


class YoloModelAdapter(ModelAdapter[Any]):
    """Load and invoke an Ultralytics model through the adapter contract."""

    def __init__(self, checkpoint: str | Path) -> None:
        self.checkpoint = Path(checkpoint)
        self._value: Any | None = None
        self._metadata = ModelMetadata(
            model_id=self.checkpoint.name,
            source=str(self.checkpoint),
            device="cpu",
            adapter="ultralytics_yolo",
        )

    def load(self, config: Mapping[str, Any]) -> Any:
        from ultralytics import YOLO

        started = time.monotonic()
        self._value = YOLO(str(self.checkpoint))
        self._metadata = replace(
            self._metadata,
            load_seconds=round(time.monotonic() - started, 6),
        )
        return self._value

    def predict(self, inputs: Any) -> Any:
        if self._value is None:
            raise RuntimeError("yolo_adapter_not_loaded")
        if isinstance(inputs, Mapping):
            return self._value.predict(**dict(inputs))
        return self._value.predict(inputs)

    def get_metadata(self) -> ModelMetadata:
        return self._metadata

    def health_check(self) -> bool:
        return self.checkpoint.is_file()


class TransformersAutoModelAdapter(ModelAdapter[tuple[Any, Any]]):
    """Load tokenizer + Transformers auto-model through the adapter contract."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        task: str,
        dtype: str,
        device_map: str = "auto",
        tokenizer_kwargs: Mapping[str, Any] | None = None,
        model_id: str,
        adapter: str,
    ) -> None:
        self.model_path = str(model_path)
        self.task = str(task)
        self.dtype = str(dtype)
        self.device_map = str(device_map)
        self.tokenizer_kwargs = dict(tokenizer_kwargs or {})
        self._value: tuple[Any, Any] | None = None
        self._metadata = ModelMetadata(
            model_id=model_id,
            source=self.model_path,
            device=self.device_map,
            adapter=adapter,
        )

    def load(self, config: Mapping[str, Any]) -> tuple[Any, Any]:
        import torch
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        started = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            **self.tokenizer_kwargs,
        )
        model_class = (
            AutoModelForSequenceClassification
            if self.task == "sequence_classification"
            else AutoModel
        )
        model = model_class.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=getattr(torch, self.dtype),
            device_map=self.device_map,
        ).eval()
        self._value = (tokenizer, model)
        self._metadata = replace(
            self._metadata,
            load_seconds=round(time.monotonic() - started, 6),
        )
        return self._value

    def predict(self, inputs: Any) -> Any:
        if self._value is None:
            raise RuntimeError("transformers_adapter_not_loaded")
        model = self._value[1]
        if isinstance(inputs, Mapping):
            return model(**dict(inputs))
        return model(inputs)

    def get_metadata(self) -> ModelMetadata:
        return self._metadata

    def health_check(self) -> bool:
        return Path(self.model_path).exists()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_inventory_digest(path: Path) -> str:
    """Hash file names and sizes without reading multi-GB model tensors."""
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if not item.is_file():
            continue
        stat = item.stat()
        digest.update(str(item.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


@lru_cache(maxsize=64)
def _cached_source_fingerprint(
    path_text: str,
    kind: str,
    mtime_ns: int,
    size: int,
) -> tuple[str, str]:
    path = Path(path_text)
    if kind == "file":
        return _file_sha256(path), "sha256"
    return _directory_inventory_digest(path), "directory_inventory"


def source_fingerprint(source: str | Path | None) -> tuple[str | None, str | None]:
    """Return a cached content digest for files or an inventory digest for dirs."""
    if source is None:
        return None, None
    path = Path(source)
    try:
        if path.is_file():
            stat = path.stat()
            return _cached_source_fingerprint(
                str(path.resolve()),
                "file",
                int(stat.st_mtime_ns),
                int(stat.st_size),
            )
        if path.is_dir():
            stat = path.stat()
            return _cached_source_fingerprint(
                str(path.resolve()),
                "directory",
                int(stat.st_mtime_ns),
                0,
            )
    except OSError:
        pass
    return None, None


class ModelRuntime:
    """Single loading gateway used by MatCurvs model adapters."""

    def __init__(self, *, history_limit: int = 128) -> None:
        self._lock = threading.RLock()
        self._history_limit = max(1, int(history_limit))
        self._history: list[ModelMetadata] = []
        self._active: dict[str, ModelMetadata] = {}
        self._cache_stats: dict[str, int | float] = {
            "cold_loads": 0,
            "cold_load_failures": 0,
            "warm_hits": 0,
            "cold_load_seconds": 0.0,
            "cold_failure_seconds": 0.0,
            "warm_load_seconds": 0.0,
        }

    @staticmethod
    def _source_size(path: Path) -> int:
        if path.is_file():
            return int(path.stat().st_size)
        return sum(
            int(item.stat().st_size)
            for item in path.rglob("*")
            if item.is_file()
        )

    def _verify_expected_source(
        self,
        request: ModelLoadRequest[Any],
    ) -> tuple[str | None, str | None]:
        """Verify declared size/SHA-256 before model code can allocate memory."""
        expected_sha256 = str(request.expected_sha256 or "").strip().lower() or None
        expected_bytes = request.expected_bytes
        if expected_sha256 is None and expected_bytes is None:
            return None, None
        if request.source is None:
            raise ModelIntegrityError(
                "model source is required when integrity metadata is declared",
                code="model_source_missing",
            )
        path = Path(request.source)
        if not path.exists():
            raise ModelIntegrityError(
                f"model source does not exist: {path.name}",
                code="model_missing",
                details={"source": str(path)},
            )
        if expected_bytes is not None:
            if int(expected_bytes) < 0:
                raise ModelIntegrityError(
                    "expected model byte size must be non-negative",
                    code="model_integrity_config_invalid",
                )
            actual_bytes = self._source_size(path)
            if actual_bytes != int(expected_bytes):
                raise ModelIntegrityError(
                    f"model size mismatch: expected {int(expected_bytes)} bytes, got {actual_bytes}",
                    code="model_size_mismatch",
                    details={
                        "expected_bytes": int(expected_bytes),
                        "actual_bytes": actual_bytes,
                    },
                )
        if expected_sha256 is None:
            return None, None
        if (
            len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            raise ModelIntegrityError(
                "expected SHA-256 must be a 64-character hexadecimal digest",
                code="model_integrity_config_invalid",
            )
        if not path.is_file():
            raise ModelIntegrityError(
                "directory model assets cannot be checked with one file SHA-256",
                code="model_hash_requires_single_file",
            )
        fingerprint, fingerprint_kind = source_fingerprint(path)
        if fingerprint is None or fingerprint_kind != "sha256":
            raise ModelIntegrityError(
                "unable to read the model checkpoint for SHA-256 verification",
                code="model_hash_unreadable",
            )
        if fingerprint.lower() != expected_sha256:
            raise ModelIntegrityError(
                "model SHA-256 does not match the declared checkpoint digest",
                code="model_hash_mismatch",
                details={
                    "expected_sha256": expected_sha256,
                    "actual_sha256": fingerprint,
                },
            )
        return fingerprint, fingerprint_kind

    def load(self, request: ModelLoadRequest[T]) -> LoadedModel[T]:
        started = time.monotonic()
        try:
            verified_fingerprint, verified_kind = self._verify_expected_source(request)
            value = request.loader()
        except Exception as exc:
            elapsed = time.monotonic() - started
            extra = {
                **dict(request.metadata),
                "cache_status": "miss",
                "error": f"{type(exc).__name__}: {exc}",
            }
            fingerprint = None
            fingerprint_kind = None
            if isinstance(exc, ModelIntegrityError):
                extra["error_code"] = exc.code
                extra["error_detail"] = exc.details
                fingerprint = str(exc.details.get("actual_sha256") or "") or None
                fingerprint_kind = "sha256" if fingerprint else None
            metadata = ModelMetadata(
                model_id=request.model_id,
                source=str(request.source or ""),
                device=request.device,
                adapter=request.adapter,
                version=request.version,
                fingerprint=fingerprint,
                fingerprint_kind=fingerprint_kind,
                load_seconds=round(elapsed, 6),
                extra=extra,
            )
            self._record(metadata, request.cache_key, active=False)
            raise
        elapsed = time.monotonic() - started
        fingerprint, fingerprint_kind = (
            (verified_fingerprint, verified_kind)
            if verified_fingerprint is not None
            else source_fingerprint(request.source)
        )
        metadata = ModelMetadata(
            model_id=request.model_id,
            source=str(request.source or ""),
            device=request.device,
            adapter=request.adapter,
            version=request.version,
            fingerprint=fingerprint,
            fingerprint_kind=fingerprint_kind,
            load_seconds=round(elapsed, 6),
            extra={
                **dict(request.metadata),
                "cache_status": "miss",
            },
        )
        self._record(metadata, request.cache_key, active=True)
        return LoadedModel(value=value, metadata=metadata)

    def record_cache_hit(
        self,
        *,
        model_id: str,
        source: str | Path | None,
        device: str,
        adapter: str,
        version: str | None = None,
        cache_key: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ModelMetadata:
        """Record a warm-cache hit without reading or hashing large weights."""
        key = str(cache_key) if cache_key is not None else None
        with self._lock:
            existing = self._active.get(key) if key else None
        if existing is not None and existing.model_id == model_id:
            hit_metadata = replace(
                existing,
                device=str(device),
                adapter=str(adapter),
                version=version if version is not None else existing.version,
                load_seconds=0.0,
                extra={
                    **existing.extra,
                    **dict(metadata or {}),
                    "cache_status": "hit",
                },
            )
        else:
            fingerprint, fingerprint_kind = source_fingerprint(source)
            hit_metadata = ModelMetadata(
                model_id=model_id,
                source=str(source or ""),
                device=str(device),
                adapter=str(adapter),
                version=version,
                fingerprint=fingerprint,
                fingerprint_kind=fingerprint_kind,
                load_seconds=0.0,
                extra={
                    **dict(metadata or {}),
                    "cache_status": "hit",
                },
            )
        self._record(hit_metadata, key, active=True)
        return hit_metadata

    def _record(
        self,
        metadata: ModelMetadata,
        cache_key: str | None,
        *,
        active: bool,
    ) -> None:
        with self._lock:
            self._history.append(metadata)
            if len(self._history) > self._history_limit:
                del self._history[: len(self._history) - self._history_limit]
            if cache_key and active:
                self._active[str(cache_key)] = metadata
            cache_status = str(metadata.extra.get("cache_status") or "miss")
            elapsed = float(metadata.load_seconds or 0.0)
            if cache_status == "hit":
                self._cache_stats["warm_hits"] = int(self._cache_stats["warm_hits"]) + 1
                self._cache_stats["warm_load_seconds"] = (
                    float(self._cache_stats["warm_load_seconds"]) + elapsed
                )
            elif active:
                self._cache_stats["cold_loads"] = int(self._cache_stats["cold_loads"]) + 1
                self._cache_stats["cold_load_seconds"] = (
                    float(self._cache_stats["cold_load_seconds"]) + elapsed
                )
            else:
                self._cache_stats["cold_load_failures"] = (
                    int(self._cache_stats["cold_load_failures"]) + 1
                )
                self._cache_stats["cold_failure_seconds"] = (
                    float(self._cache_stats["cold_failure_seconds"]) + elapsed
                )

    def get_metadata(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            metadata = self._active.get(str(cache_key))
            return metadata.as_dict() if metadata else None

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return [item.as_dict() for item in self._history]

    def health_check(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "active_models": sorted(self._active),
                "recent_loads": len(self._history),
                "cache": self.stats()["cache"],
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cold_loads = int(self._cache_stats["cold_loads"])
            cold_failures = int(self._cache_stats["cold_load_failures"])
            warm_hits = int(self._cache_stats["warm_hits"])
            cold_seconds = float(self._cache_stats["cold_load_seconds"])
            cold_failure_seconds = float(self._cache_stats["cold_failure_seconds"])
            warm_seconds = float(self._cache_stats["warm_load_seconds"])
            return {
                "schema_version": "materials-agent/model-runtime-stats/v1",
                "active_models": len(self._active),
                "history_size": len(self._history),
                "cache": {
                    "cold_loads": cold_loads,
                    "cold_load_failures": cold_failures,
                    "warm_hits": warm_hits,
                    "cold_load_ms_avg": round(
                        (cold_seconds / cold_loads) * 1000.0 if cold_loads else 0.0,
                        6,
                    ),
                    "cold_failure_ms_avg": round(
                        (cold_failure_seconds / cold_failures) * 1000.0
                        if cold_failures
                        else 0.0,
                        6,
                    ),
                    "warm_hit_ms_avg": round(
                        (warm_seconds / warm_hits) * 1000.0 if warm_hits else 0.0,
                        6,
                    ),
                },
            }


MODEL_RUNTIME = ModelRuntime()


def load_torch_checkpoint(
    checkpoint: str | Path,
    *,
    model_id: str,
    map_location: str | dict[str, str] = "cpu",
    version: str | None = None,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
) -> tuple[Any, ModelMetadata]:
    """Load a PyTorch checkpoint through the shared runtime gateway."""
    path = Path(checkpoint)

    adapter = TorchCheckpointAdapter(path, map_location=map_location)

    loaded = MODEL_RUNTIME.load(
        ModelLoadRequest(
            model_id=model_id,
            source=path,
            device=str(map_location),
            adapter="torch_checkpoint",
            version=version,
            cache_key=str(path.resolve()),
            loader=lambda: adapter.load({}),
            metadata={"format": "torch_weights_only"},
            expected_sha256=expected_sha256,
            expected_bytes=expected_bytes,
        )
    )
    return loaded.value, loaded.metadata


def load_json_model(
    path: str | Path,
    *,
    model_id: str,
    version: str | None = None,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
) -> tuple[Any, ModelMetadata]:
    """Read and parse a JSON model through the shared runtime gateway."""
    model_path = Path(path)
    adapter = JsonModelAdapter(model_path)
    loaded = MODEL_RUNTIME.load(
        ModelLoadRequest(
            model_id=model_id,
            source=model_path,
            device="cpu",
            adapter="json_model",
            version=version,
            cache_key=str(model_path.resolve()),
            loader=lambda: adapter.load({}),
            metadata={"format": "json"},
            expected_sha256=expected_sha256,
            expected_bytes=expected_bytes,
        )
    )
    return loaded.value, loaded.metadata


_YOLO_CACHE: dict[tuple[str, str], tuple[Any, ModelMetadata]] = {}
_YOLO_LOCK = threading.RLock()


def load_yolo_model(
    checkpoint: str | Path,
    *,
    model_id: str,
    device: str = "cpu",
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
) -> tuple[Any, ModelMetadata]:
    """Load and cache an Ultralytics YOLO checkpoint through the runtime."""
    path = Path(checkpoint).resolve()
    key = (str(path), str(device))
    with _YOLO_LOCK:
        cached = _YOLO_CACHE.get(key)
        if cached is not None:
            if expected_sha256 is not None or expected_bytes is not None:
                MODEL_RUNTIME._verify_expected_source(
                    ModelLoadRequest(
                        model_id=model_id,
                        source=path,
                        device=str(device),
                        adapter="ultralytics_yolo",
                        loader=lambda: None,
                        expected_sha256=expected_sha256,
                        expected_bytes=expected_bytes,
                    )
                )
            MODEL_RUNTIME.record_cache_hit(
                model_id=model_id,
                source=path,
                device=str(device),
                adapter="ultralytics_yolo",
                cache_key=f"{model_id}:{path}:{device}",
                metadata={"format": "yolo_checkpoint"},
            )
            return cached

        adapter = YoloModelAdapter(path)

        loaded = MODEL_RUNTIME.load(
            ModelLoadRequest(
                model_id=model_id,
                source=path,
                device=str(device),
                adapter="ultralytics_yolo",
                cache_key=f"{model_id}:{path}:{device}",
                loader=lambda: adapter.load({}),
                metadata={"format": "yolo_checkpoint"},
                expected_sha256=expected_sha256,
                expected_bytes=expected_bytes,
            )
        )
        result = (loaded.value, loaded.metadata)
        _YOLO_CACHE[key] = result
        return result


def record_model_cache_hit(
    *,
    model_id: str,
    source: str | Path | None,
    device: str,
    adapter: str,
    version: str | None = None,
    cache_key: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ModelMetadata:
    """Public cache-hit hook for callers that own a model cache."""
    return MODEL_RUNTIME.record_cache_hit(
        model_id=model_id,
        source=source,
        device=device,
        adapter=adapter,
        version=version,
        cache_key=cache_key,
        metadata=metadata,
    )
