from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from matcurvs_patch.vision_compat import probe_gpu_memory_integrity


def test_gpu_memory_probe_reports_stuck_bits(monkeypatch) -> None:
    """A corrupted readback must be reported with location and patterns."""

    class MismatchTensor:
        def __init__(self, *, gpu: bool) -> None:
            self.gpu = gpu
            self.pattern = 0

        def fill_(self, pattern: int) -> None:
            self.pattern = pattern

        def copy_(self, other, non_blocking: bool = False) -> None:
            self.pattern = other.pattern

        def cpu(self):
            return MismatchTensor(gpu=False) if not self.gpu else _Readback(self.pattern)

        def __ne__(self, other):
            return _BadMask(self.pattern)

        def __getitem__(self, index):
            return SimpleNamespace(item=lambda: self.pattern)

    class _Readback(MismatchTensor):
        def __init__(self, pattern: int) -> None:
            super().__init__(gpu=False)
            self.pattern = pattern

        def __getitem__(self, index):
            return SimpleNamespace(item=lambda: 0x55)

    class _BadMask:
        def __init__(self, pattern: int) -> None:
            self.pattern = pattern

        def sum(self):
            return SimpleNamespace(item=lambda: 1)

        def nonzero(self):
            return [SimpleNamespace(item=lambda: 7)]

    class FakeTorch:
        uint8 = torch.uint8
        cuda = SimpleNamespace(
            synchronize=lambda: None,
            is_available=lambda: True,
            empty_cache=lambda: None,
        )

        @staticmethod
        def empty(size, dtype=None, device=None):
            return MismatchTensor(gpu=(device != "cpu"))

        @staticmethod
        def equal(left, right):
            return False

    result = probe_gpu_memory_integrity(FakeTorch, size_mib=1, device="cuda:0")

    assert result["ok"] is False
    assert result["status"] == "failed"
    assert result["mismatch_count"] == 1
    assert result["first_offset"] == 7
    assert result["expected"] == 0x00
    assert result["observed"] == 0x55
    assert "gpu_memory_integrity_failed" in result["message"]


def test_gpu_memory_probe_rejects_non_cuda_device() -> None:
    """A CPU buffer must never be presented as a GPU integrity pass."""
    result = probe_gpu_memory_integrity(
        torch,
        size_mib=1,
        device="cpu",
    )
    assert result["ok"] is False
    assert result["status"] == "error"
    assert "gpu_memory_probe_failed" in result["message"]
