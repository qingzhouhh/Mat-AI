from __future__ import annotations

import numpy as np

from agent.numeric import trapezoid


def test_trapezoid_uses_modern_api_without_touching_removed_alias(
    monkeypatch,
) -> None:
    calls = []

    def modern(*args, **kwargs):
        calls.append((args, kwargs))
        return 1.25

    monkeypatch.setattr(np, "trapezoid", modern)
    monkeypatch.delattr(np, "trapz", raising=False)

    assert trapezoid([0.0, 1.0], [0.0, 2.0]) == 1.25
    assert len(calls) == 1
