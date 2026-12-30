"""Central GPU probing and cache-release helpers.

The manager coordinates software resources only. A failed memory-integrity
probe is reported as a hardware/runtime problem and is never treated as a
software cache bug that retries can repair.
"""
from __future__ import annotations

from typing import Any

from matcurvs_patch.inference_runtime import (
    MODEL_INFERENCE_LOCK,
    evict_cuda_caches,
)
from matcurvs_patch.vision_compat import probe_gpu_memory_integrity


class GpuManager:
    """Small, side-effect-explicit adapter around CUDA lifecycle operations."""

    def __init__(self, torch_module: Any | None = None) -> None:
        self._torch = torch_module

    def _torch_module(self) -> Any:
        if self._torch is not None:
            return self._torch
        import torch

        return torch

    def available(self) -> bool:
        torch_module = self._torch_module()
        return bool(torch_module.cuda.is_available())

    def free_gib(self) -> float:
        torch_module = self._torch_module()
        free_bytes, _ = torch_module.cuda.mem_get_info()
        return float(free_bytes) / (1024.0 ** 3)

    def probe_integrity(self, size_mib: int = 256) -> dict[str, Any]:
        return probe_gpu_memory_integrity(
            self._torch_module(),
            size_mib=size_mib,
        )

    def evict_caches(self, *, keep: tuple[str, ...] = ()) -> list[str]:
        with MODEL_INFERENCE_LOCK:
            return evict_cuda_caches(keep=keep)

    def synchronize(self) -> None:
        torch_module = self._torch_module()
        if torch_module.cuda.is_available():
            torch_module.cuda.synchronize()

    def empty_cache(self) -> None:
        torch_module = self._torch_module()
        if torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()


GPU_RUNTIME = GpuManager()
