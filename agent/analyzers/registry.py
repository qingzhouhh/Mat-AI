"""Map chart families to independent analyzer modules."""
# ##20261220 qing.zhou [PROJECT-ONLY] [MODULARIZATION]
from __future__ import annotations

from typing import Any

from .base import AnalysisContext, FamilyAnalyzer
from .cv import CVAnalyzer
from .eis import EISAnalyzer
from .gcd import GCDAnalyzer
from .micrograph import MicrographAnalyzer
from .raman import RamanAnalyzer
from .uvvis import UVVisAnalyzer
from .xps import XPSAnalyzer
from .xrd import XRDAnalyzer


_ANALYZERS: dict[str, FamilyAnalyzer] = {
    analyzer.family: analyzer for analyzer in (
        XRDAnalyzer(),
        RamanAnalyzer(),
        XPSAnalyzer(),
        EISAnalyzer(),
        GCDAnalyzer(),
        CVAnalyzer(),
        UVVisAnalyzer(),
        MicrographAnalyzer(),
    )
}

_ALIASES = {
    "xrd": "XRD",
    "xrpd": "XRD",
    "rietveld": "XRD",
    "raman": "Raman",
    "xps": "XPS",
    "eis": "EIS",
    "gcd": "GCD",
    "cv": "CV",
    "uv-vis": "UV-Vis",
    "uvvis": "UV-Vis",
    "ultraviolet-visible": "UV-Vis",
    "sem": "SEM",
    "tem": "SEM",
    "micrograph": "SEM",
    "microscopy": "SEM",
}


def normalize_family(value: Any) -> str:
    raw = str(value or "General").strip()
    return _ALIASES.get(raw.casefold(), raw or "General")


def supported_families() -> list[str]:
    return sorted(_ANALYZERS)


def analyze_family_profile(
    *,
    family: str,
    data: dict[str, Any],
    features: dict[str, Any],
    semantics: dict[str, Any],
    calibration: dict[str, Any],
    series: list[dict[str, Any]],
    unit: str,
    readiness: dict[str, Any] | None,
    family_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = normalize_family(family)
    analyzer = _ANALYZERS.get(normalized) or FamilyAnalyzer()
    context = AnalysisContext(
        data=data,
        features=features,
        semantics=semantics,
        calibration=calibration,
        series=series,
        unit=unit,
        readiness=readiness,
        family_info=family_info or {},
    )
    result = analyzer.analyze(context)
    # Preserve the source family label for unsupported families (e.g. Cycling)
    # while keeping the generic analyzer contract explicit.
    if normalized != analyzer.family:
        result["source_family"] = normalized
    return result
