"""Qwen-VL model lifecycle and explicit CUDA safety guards."""
from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
import gc
from pathlib import Path
import time
from typing import Any

from matcurvs_patch.inference_runtime import cuda_context_poisoned, note_cuda_error
from matcurvs_patch.runtime.model_runtime import (
    MODEL_RUNTIME,
    ModelAdapter,
    ModelLoadRequest,
    ModelMetadata,
    record_model_cache_hit,
)
from matcurvs_patch.vision_compat import (
    install_qwen_vl_placeholder_compat,
    probe_gpu_memory_integrity,
)


VisionCache = MutableMapping[str, tuple[Any, Any, str]]
VisionState = MutableMapping[str, Any]


class QwenVLVisionAdapter(ModelAdapter[tuple[Any, Any]]):
    """Qwen-VL processor/model adapter used by the vision runtime."""

    def __init__(
        self,
        model: str,
        model_path: Path,
        *,
        torch_module: Any,
        processor_class: Any,
        qwen25_class: Any,
        qwen3_class: Any,
    ) -> None:
        self.model = model
        self.model_path = model_path
        self._torch = torch_module
        self._processor_class = processor_class
        self._qwen25_class = qwen25_class
        self._qwen3_class = qwen3_class
        self._value: tuple[Any, Any] | None = None
        self._metadata = ModelMetadata(
            model_id=f"qwen-vl:{model}",
            source=str(model_path),
            device="cuda:0",
            adapter="qwen_vl_transformers",
            version=model,
        )

    def load(self, config: Mapping[str, Any]) -> tuple[Any, Any]:
        started = time.monotonic()
        processor = self._processor_class.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )
        model_class = (
            self._qwen25_class
            if self.model.startswith("qwen2.5")
            else self._qwen3_class
        )
        vision_model = model_class.from_pretrained(
            str(self.model_path),
            dtype=self._torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to("cuda:0")
        install_qwen_vl_placeholder_compat(vision_model)
        vision_model.eval()
        self._torch.cuda.synchronize()
        self._value = (processor, vision_model)
        self._metadata = ModelMetadata(
            model_id=f"qwen-vl:{self.model}",
            source=str(self.model_path),
            device="cuda:0",
            adapter="qwen_vl_transformers",
            version=self.model,
            load_seconds=round(time.monotonic() - started, 6),
        )
        return self._value

    def predict(self, inputs: Any) -> Any:
        if self._value is None:
            raise RuntimeError("qwen_vl_adapter_not_loaded")
        vision_model = self._value[1]
        if isinstance(inputs, Mapping):
            return vision_model.generate(**dict(inputs))
        return vision_model.generate(inputs)

    def get_metadata(self) -> ModelMetadata:
        return self._metadata

    def health_check(self) -> bool:
        return self.model_path.exists()


def probe_vision_gpu_memory(
    torch_module: Any,
    state: VisionState,
) -> dict[str, Any]:
    """Run the integrity probe once, preserving compatibility with test doubles."""
    if state.get("gpu_memory_probe") is not None:
        return state["gpu_memory_probe"]
    required_api = ("empty", "uint8", "equal")
    if not all(hasattr(torch_module, name) for name in required_api):
        return {"ok": True, "status": "skipped_test_double"}
    result = probe_gpu_memory_integrity(torch_module)
    state["gpu_memory_probe"] = result
    if not result.get("ok"):
        state["gpu_memory_unreliable"] = True
        message = str(result.get("message") or "gpu_memory_integrity_failed")
        state["gpu_memory_message"] = message
        state["last_error"] = message
    return result


def release_vision_cache(cache: VisionCache) -> int:
    """Drop cached Qwen-VL references so another MatCurvs GPU model can load."""
    count = len(cache)
    cache.clear()
    return count


def note_vision_cuda_error(exc: Exception, state: VisionState) -> None:
    """Remember kernel failures that make this process's CUDA context unsafe."""
    raw_message = str(exc)
    if raw_message.startswith("RuntimeError:"):
        raw_message = raw_message.split(":", 1)[1].strip()
    message = (
        raw_message
        if "gpu_memory_integrity_failed" in raw_message
        else f"{type(exc).__name__}: {raw_message}"
    )
    state["last_error"] = message
    note_cuda_error(message)
    lowered = message.lower()
    if any(
        token in lowered
        for token in (
            "device-side assert",
            "misaligned address",
            "illegal memory access",
        )
    ):
        state["cuda_poisoned"] = True


def evict_vision_models(
    cache: VisionCache,
    *,
    keep_key: str | None = None,
) -> list[str]:
    """Free cached vision weights before loading a different model."""
    try:
        import torch

        if torch.cuda.is_available() and not cuda_context_poisoned():
            torch.cuda.synchronize()
    except Exception:
        pass
    removed: list[str] = []
    for key in list(cache):
        if keep_key is not None and key == keep_key:
            continue
        cache.pop(key, None)
        removed.append(key)
    if removed:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return removed


def load_cached_vision_model(
    model: str,
    model_path: Path,
    cfg: dict[str, Any],
    *,
    cache: VisionCache,
    state: VisionState,
    evict_cuda_caches_fn: Callable[..., list[str]],
) -> tuple[Any, Any, str]:
    """Load one Qwen-VL model wholly onto CUDA or fail before partial offload."""
    if state.get("cuda_poisoned") or cuda_context_poisoned():
        raise RuntimeError(
            "cuda_context_poisoned: restart the MatCurvs MCP server before "
            "running GPU vision tools"
        )
    if state.get("gpu_memory_unreliable"):
        raise RuntimeError(
            str(state.get("gpu_memory_message") or "gpu_memory_integrity_failed")
        )
    key = str(model_path)
    if key in cache:
        record_model_cache_hit(
            model_id=f"qwen-vl:{model}",
            source=model_path,
            device="cuda:0",
            adapter="qwen_vl_transformers",
            version=model,
            cache_key=key,
            metadata={
                "dtype": "bfloat16",
                "attn_implementation": "sdpa",
            },
        )
        return cache[key]
    try:
        import torch
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )
    except Exception as exc:
        raise RuntimeError(f"vision_runtime_unavailable: {exc}") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")

    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        process_allocated = torch.cuda.memory_allocated()
        reserved_fn = getattr(torch.cuda, "memory_reserved", None)
        process_reserved = reserved_fn() if callable(reserved_fn) else process_allocated
    except Exception as exc:
        raise RuntimeError(f"cuda_memory_probe_failed: {exc}") from exc
    gib = 1024.0 ** 3
    free_gib = float(free_bytes) / gib
    reclaimable_gib = float(max(process_allocated, process_reserved)) / gib
    required_gib = float(
        cfg.get("vision_vram_requirement_gib", {}).get(model, 10.0)
    )
    if free_gib + reclaimable_gib < required_gib:
        raise RuntimeError(
            f"insufficient_vram: {model} requires about {required_gib:.1f} GiB; "
            f"free={free_gib:.1f} GiB, reclaimable={reclaimable_gib:.1f} GiB"
        )

    evict_vision_models(cache, keep_key=key)
    evict_cuda_caches_fn(keep={"matcurvs_vision_vl"})
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gib = float(free_bytes) / gib
        if free_gib < required_gib:
            raise RuntimeError(
                f"insufficient_vram: {model} requires about {required_gib:.1f} GiB; "
                f"only {free_gib:.1f} GiB free after cache eviction"
            )
        probe = probe_vision_gpu_memory(torch, state)
        if not probe.get("ok"):
            raise RuntimeError(
                str(probe.get("message") or "gpu_memory_integrity_failed")
            )

        adapter = QwenVLVisionAdapter(
            model,
            model_path,
            torch_module=torch,
            processor_class=AutoProcessor,
            qwen25_class=Qwen2_5_VLForConditionalGeneration,
            qwen3_class=Qwen3VLForConditionalGeneration,
        )

        loaded = MODEL_RUNTIME.load(
            ModelLoadRequest(
                model_id=f"qwen-vl:{model}",
                source=model_path,
                device="cuda:0",
                adapter="qwen_vl_transformers",
                version=model,
                cache_key=key,
                loader=lambda: adapter.load({}),
                metadata={
                    "dtype": "bfloat16",
                    "attn_implementation": "sdpa",
                    "required_vram_gib": required_gib,
                },
            )
        )
        processor, vision_model = loaded.value
    except RuntimeError as exc:
        message = str(exc)
        note_vision_cuda_error(exc, state)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        if "out of memory" in message.lower():
            raise RuntimeError(
                f"insufficient_vram: failed to place {model} on GPU: {message}"
            ) from exc
        raise
    entry = (processor, vision_model, model)
    cache[key] = entry
    return entry
