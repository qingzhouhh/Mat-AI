"""进程内 GPU 推理串行锁与模型缓存协调。"""
# ##20261217 qing.zhou [PROJECT-ONLY] [STABILITY]
# matcurvs MCP 会在线程池中并发处理图片。foreground 与 Axis YOLO 若在同一
# CUDA context 同时推理，会出现 misaligned address 一类内核错误；跨进程不会
# 共享 CUDA context，因此只需在当前进程内串行化模型前向。
from __future__ import annotations

import gc
import threading
from collections.abc import Callable, Iterable


MODEL_INFERENCE_LOCK = threading.RLock()

# ##20261219 qing.zhou [PROJECT-ONLY] [STABILITY]
# 同一 MatCurvs MCP 进程会按请求使用实例分割、高精度前景和 Qwen-VL 等多套
# 模型。24 GB 共享卡上不能同时常驻，也不能让旧模型占着缓存导致新模型装载
# 中途失败并污染 CUDA context。各模块注册一个只负责释放引用的回调，由装载方
# 在同一把推理锁内协调驱逐，随后再统一清 PyTorch allocator cache。
_CUDA_CACHE_EVICTORS: dict[str, Callable[[], int]] = {}
_CUDA_CONTEXT_POISONED = False
_CUDA_LAST_ERROR: str | None = None


def register_cuda_cache_evictor(
    name: str,
    evictor: Callable[[], int],
) -> None:
    """Register a cache owner that can release GPU-resident model references."""
    _CUDA_CACHE_EVICTORS[str(name)] = evictor


def evict_cuda_caches(*, keep: Iterable[str] = ()) -> list[str]:
    """Release registered CUDA model caches except explicitly kept owners.

    Callers should hold ``MODEL_INFERENCE_LOCK``. The callbacks only drop Python
    references; this function runs ``gc.collect`` and ``empty_cache`` once so
    allocator blocks are actually returned to the driver before a new load.
    """
    # ##20261219 qing.zhou [PROJECT-ONLY] [STABILITY]
    # 卸载模型前先等待当前流完成，避免已释放的权重仍被异步 H2D/前向内核
    # 引用，导致下一次 CUDA 调用才以 device-side assert 的形式暴露错误。
    try:
        import torch

        if torch.cuda.is_available() and not cuda_context_poisoned():
            torch.cuda.synchronize()
    except Exception:
        pass
    kept = {str(item) for item in keep}
    removed: list[str] = []
    for name, evictor in list(_CUDA_CACHE_EVICTORS.items()):
        if name in kept:
            continue
        try:
            released = int(evictor() or 0)
        except Exception:
            released = 0
        if released > 0:
            removed.append(name)
    # PyTorch/Transformers modules can form reference cycles. The caller may
    # have just dropped the last cache reference while a completed request
    # frame is still unwinding, so run a full collection unconditionally before
    # asking the allocator to return cached blocks to the driver.
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return removed


def note_cuda_error(exc: Exception | str) -> None:
    """Record CUDA kernel failures that make the process context unsafe."""
    global _CUDA_CONTEXT_POISONED, _CUDA_LAST_ERROR
    message = str(exc)
    _CUDA_LAST_ERROR = message
    lowered = message.lower()
    if any(
        token in lowered
        for token in (
            "device-side assert",
            "misaligned address",
            "illegal memory access",
        )
    ):
        _CUDA_CONTEXT_POISONED = True


def cuda_context_poisoned() -> bool:
    return _CUDA_CONTEXT_POISONED


def cuda_last_error() -> str | None:
    return _CUDA_LAST_ERROR
