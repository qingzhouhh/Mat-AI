"""Shared parsing for explicit text-to-XRD prediction requests.

The queue classifier and the Agent must make the same decision about whether a
text request is a deterministic XRD calculation.  Keeping the extraction here
avoids one route recognizing a phrasing that the other route misses.
"""
from __future__ import annotations

import re
from typing import Any


_XRD_CUE_RE = re.compile(
    r"(?:(?<![A-Za-z])XRD(?![A-Za-z])|x[-\s]*ray\s+diffraction|x射线衍射|x-射线衍射|"
    r"粉末衍射|衍射谱|衍射峰)",
    flags=re.IGNORECASE,
)
_STRONG_PREDICTION_RE = re.compile(
    r"(?:模拟|预测|计算|生成|输出|打印|列出|给出|构建|"
    r"simulate|predict|calculate|compute|generate|output)",
    flags=re.IGNORECASE,
)
_EXPLANATORY_RE = re.compile(
    r"(?:为什么|为何|原理|机理|物理意义|实验意义|意义|原因|区别|"
    r"误差来源|怎么理解|如何理解|解释|说明什么|是什么|"
    r"\bwhy\b|principle|meaning|explain|reason|difference)",
    flags=re.IGNORECASE,
)
_MP_SOURCE_RE = re.compile(
    r"(?:materials\s*project|materials_project|mp\s*[-_ ]?api|"
    r"mp\s*(?:数据库|资料库|库|数据源)|材料项目(?:数据库|资料库|库|数据源)?)",
    flags=re.IGNORECASE,
)
_MP_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])mp-[A-Za-z0-9]+(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_RADIATION_RE = re.compile(
    r"(?:Cu|Co|Mo|Cr|Fe|Ag|copper)\s*[- ]?\s*"
    r"(?:K|L)\s*[- ]?(?:α|β|alpha|beta|a|b|1|2)\b",
    flags=re.IGNORECASE,
)
_SKIPPED_FORMULA_TOKENS = {
    "xrd", "xps", "raman", "pdf", "figure", "fig", "mp",
    "materials", "project", "material", "materials_project",
    "api", "xray", "diffraction", "pattern", "phase", "sample",
    "simulation", "simulate", "predict", "prediction", "calculate",
    "output", "of", "and", "for", "the", "with", "from", "using",
}


def _current_text(question: str) -> str:
    return str(question or "").rsplit("当前问题：", 1)[-1].strip()


def extract_xrd_formula(question: str) -> str | None:
    """Return one unambiguous formula from an explicit XRD request."""
    from pymatgen.core import Composition

    from mcp_servers.structure import normalize_formula

    text = _current_text(question).translate(str.maketrans(
        "₀₁₂₃₄₅₆₇₈₉",
        "0123456789",
    ))
    # Radiation labels such as Cu Kα are source metadata, not a material.
    text = _RADIATION_RE.sub(" ", text)
    candidates: list[str] = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9.]*", text):
        lowered = token.lower()
        if lowered in _SKIPPED_FORMULA_TOKENS:
            continue
        # Require chemical-formula capitalization so ordinary English words such
        # as "of" cannot be parsed as O-F.
        if not any(char.isupper() for char in token):
            continue
        normalized = normalize_formula(token)
        if normalized is None:
            continue
        try:
            reduced = Composition(normalized).reduced_formula
        except Exception:
            continue
        if reduced and reduced not in candidates:
            candidates.append(reduced)
    return candidates[0] if len(candidates) == 1 else None


def extract_xrd_source(question: str) -> tuple[str, str | None]:
    """Return ``(source, material_id)`` for an explicit XRD source request."""
    text = _current_text(question)
    material_id_match = _MP_ID_RE.search(text)
    material_id = (
        "mp-" + material_id_match.group(0)[3:]
        if material_id_match
        else None
    )
    if material_id or _MP_SOURCE_RE.search(text):
        return "materials_project", material_id
    return "local", None


def plan_xrd_prediction_request(question: str) -> dict[str, Any] | None:
    """Map an explicit text XRD prediction request to deterministic inputs."""
    text = _current_text(question)
    if not text or not _XRD_CUE_RE.search(text):
        return None
    if _EXPLANATORY_RE.search(text) and not _STRONG_PREDICTION_RE.search(text):
        return None

    source, material_id = extract_xrd_source(text)
    formula = extract_xrd_formula(text)
    if source == "local" and not formula:
        return None
    if source == "materials_project" and not (formula or material_id):
        return None
    return {
        "formula": formula,
        "source": source,
        "material_id": material_id,
    }
