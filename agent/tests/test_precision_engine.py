from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matdeplot")
from matcurvs_patch import precision_engine


def test_precision_embedding_falls_back_to_cpu_after_cuda_error(
    monkeypatch,
) -> None:
    """CUDA 内核失败不能把整个 precision 工具直接判死。"""
    calls: list[str] = []

    monkeypatch.setattr(
        precision_engine.torch.cuda,
        "is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        precision_engine.torch.cuda,
        "synchronize",
        lambda: None,
    )
    monkeypatch.setattr(
        precision_engine.torch.cuda,
        "empty_cache",
        lambda: None,
    )
    monkeypatch.setattr(
        precision_engine,
        "_load_model",
        lambda checkpoint, device="cuda": device,
    )

    def fake_forward(model, rgb, crop_shape, device):
        calls.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA error: misaligned address")
        return (
            np.full(crop_shape, 0.8, dtype=np.float32),
            np.zeros((2, 4, 4), dtype=np.float32),
        )

    monkeypatch.setattr(
        precision_engine,
        "_embedding_forward",
        fake_forward,
    )

    query, embeddings, selected_device, cuda_error = (
        precision_engine._query_embeddings_with_fallback(
            np.zeros((8, 8, 3), dtype=np.float32),
            (4, 4),
            Path("dummy.pt"),
        )
    )

    assert calls == ["cuda", "cpu"]
    assert selected_device == "cpu"
    assert cuda_error and "misaligned address" in cuda_error
    assert query.shape == (4, 4)
    assert embeddings.shape == (2, 4, 4)


def test_precision_skips_cuda_when_process_context_is_already_poisoned(
    monkeypatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(precision_engine, "cuda_context_poisoned", lambda: True)
    monkeypatch.setattr(
        precision_engine,
        "cuda_last_error",
        lambda: "device-side assert triggered",
    )
    monkeypatch.setattr(precision_engine.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        precision_engine,
        "_load_model",
        lambda checkpoint, device="cuda": device,
    )

    def fake_forward(model, rgb, crop_shape, device):
        calls.append(device)
        return (
            np.full(crop_shape, 0.8, dtype=np.float32),
            np.zeros((2, 4, 4), dtype=np.float32),
        )

    monkeypatch.setattr(precision_engine, "_embedding_forward", fake_forward)

    _, _, selected_device, cuda_error = (
        precision_engine._query_embeddings_with_fallback(
            np.zeros((8, 8, 3), dtype=np.float32),
            (4, 4),
            Path("dummy.pt"),
        )
    )

    assert calls == ["cpu"]
    assert selected_device == "cpu"
    assert cuda_error == "device-side assert triggered"


def test_precision_loader_evicts_sibling_models_when_gpu_is_full(
    monkeypatch,
) -> None:
    memory_reads = iter([(2 * 1024**3, 24 * 1024**3), (12 * 1024**3, 24 * 1024**3)])
    monkeypatch.setattr(precision_engine.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        precision_engine.torch.cuda,
        "mem_get_info",
        lambda: next(memory_reads),
    )
    evicted: list[set[str]] = []
    monkeypatch.setattr(
        precision_engine,
        "evict_cuda_caches",
        lambda *, keep=(): evicted.append(set(keep)) or ["matcurvs_vision_vl"],
    )

    precision_engine._ensure_cuda_capacity_for_precision()

    assert evicted == [{"precision_embedding"}]


def test_precision_loader_rejects_gpu_when_eviction_cannot_free_enough(
    monkeypatch,
) -> None:
    memory_reads = iter([(2 * 1024**3, 24 * 1024**3), (3 * 1024**3, 24 * 1024**3)])
    monkeypatch.setattr(precision_engine.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        precision_engine.torch.cuda,
        "mem_get_info",
        lambda: next(memory_reads),
    )
    monkeypatch.setattr(
        precision_engine,
        "evict_cuda_caches",
        lambda *, keep=(): ["matcurvs_vision_vl"],
    )

    with pytest.raises(RuntimeError, match="insufficient_cuda_memory_for_precision"):
        precision_engine._ensure_cuda_capacity_for_precision()


def test_precision_tool_unwraps_exception_group(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """高精度工具返回结构化错误，不把 TaskGroup 包装字符串直接给用户。"""
    import mcp_servers.matcurvs_tool as tool_module

    image = tmp_path / "plot.jpg"
    image.write_bytes(b"placeholder")
    grouped = ExceptionGroup(
        "unhandled errors in a TaskGroup",
        [RuntimeError("embedding model checkpoint missing")],
    )
    monkeypatch.setattr(precision_engine, "extract", lambda *a, **k: (_ for _ in ()).throw(grouped))

    result = tool_module.extract_curves_precision(
        image_path=str(image),
        curve_count=3,
    )

    assert result["status"] == "error"
    detail = result["result"]["error"]
    assert "ExceptionGroup" not in detail
    assert "TaskGroup" not in detail
    assert "embedding model checkpoint missing" in detail
