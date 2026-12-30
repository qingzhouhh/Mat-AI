"""Presentation-only formatting for user-visible scientific text.

Raw tool results keep stable ASCII/JSON-friendly units such as ``cm^-1``.
Final answers and UI labels use readable typography instead.
"""
from __future__ import annotations

import re
from typing import Any


WAVENUMBER_UNIT = "cm⁻¹"

_RAW_WAVENUMBER_RE = re.compile(
    r"(?i)(?<![A-Za-z])cm\s*(?:"
    r"\^\s*\{?\s*[-−]?\s*1\s*\}?"
    r"|\*\*\s*[-−]?\s*1"
    r"|[-−]\s*1"
    r"|⁻¹"
    r")(?![A-Za-z0-9])"
)


def display_unit(value: Any) -> str:
    """Return a readable unit for human-facing answers without touching data."""

    text = " ".join(str(value or "").split())
    if not text:
        return ""
    return _RAW_WAVENUMBER_RE.sub(WAVENUMBER_UNIT, text)


def format_display_units(text: Any) -> str:
    """Normalize scientific units in an already-rendered answer string."""

    return _RAW_WAVENUMBER_RE.sub(WAVENUMBER_UNIT, str(text or ""))
