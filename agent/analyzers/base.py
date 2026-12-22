"""Shared contract helpers for deterministic, family-specific analyzers."""
# ##20261220 qing.zhou [PROJECT-ONLY] [MODULARIZATION]
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


SCHEMA_VERSION = "materials-agent/family-analyzer/v1"
ANALYZER_VERSION = "20261220.1"


def requirement(
    name: str,
    description: str,
    *,
    required: bool,
    available: bool,
    evidence: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "required": bool(required),
        "available": bool(available),
        "evidence": evidence,
    }


def refusal(code: str, message: str, *, blocking: bool = True) -> dict[str, Any]:
    return {"code": code, "message": message, "blocking": bool(blocking)}


def compact_readiness(readiness: dict[str, Any] | None) -> dict[str, Any]:
    value = readiness if isinstance(readiness, dict) else {}
    return {
        "level": value.get("level"),
        "label": value.get("label"),
        "summary": value.get("summary"),
        "score": value.get("score"),
        "can_use_for": list(value.get("can_use_for") or []),
        "do_not_use_for": list(value.get("do_not_use_for") or []),
        "next_actions": list(value.get("next_actions") or []),
        "issues": list(value.get("issues") or []),
    }


def _flatten_peaks(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for item in series:
        label = str(item.get("series") or "")
        for peak in item.get("peaks") or []:
            if not isinstance(peak, dict):
                continue
            position = peak.get("peak_position")
            if position is None:
                position = peak.get("binding_energy_eV")
            if position is None:
                position = peak.get("x")
            record = {
                "series": label,
                "position": position,
                "relative_intensity": peak.get("relative_intensity"),
                "detection_confidence": peak.get("detection_confidence"),
            }
            for key in ("hkl", "d_spacing_angstrom", "prominence"):
                if peak.get(key) is not None:
                    record[key] = peak[key]
            output.append(record)
    return output


@dataclass
class AnalysisContext:
    data: dict[str, Any]
    features: dict[str, Any]
    semantics: dict[str, Any]
    calibration: dict[str, Any]
    series: list[dict[str, Any]]
    unit: str
    readiness: dict[str, Any] | None = None
    family_info: dict[str, Any] = field(default_factory=dict)

    @property
    def coordinate_space(self) -> str:
        for curve in self.data.get("curves") or []:
            if isinstance(curve, dict) and curve.get("coordinate_space"):
                return str(curve["coordinate_space"])
        return str(
            self.data.get("coordinate_space")
            or self.calibration.get("coordinate_space")
            or ""
        )

    @property
    def x_real(self) -> bool:
        space = self.coordinate_space.lower()
        return space == "real" or space.startswith("x_real_")

    @property
    def y_real(self) -> bool:
        return self.coordinate_space.lower() == "real"

    @property
    def all_peaks(self) -> list[dict[str, Any]]:
        return _flatten_peaks(self.series)


class FamilyAnalyzer:
    family = "General"
    analyzer_id = "general"

    def required_inputs(self, context: AnalysisContext) -> list[dict[str, Any]]:
        return []

    def measured_metrics(self, context: AnalysisContext) -> dict[str, Any]:
        return {
            "curve_count": len(context.series),
            "series": [item.get("series") for item in context.series],
            "peaks": context.all_peaks,
        }

    def refusals(self, context: AnalysisContext) -> list[dict[str, Any]]:
        return []

    def limitations(self, context: AnalysisContext) -> list[str]:
        return ["结果来自渲染图/曲线坐标的确定性计算，不推断未观测到的材料机理。"]

    def analyze(self, context: AnalysisContext) -> dict[str, Any]:
        requirements = self.required_inputs(context)
        metrics = self.measured_metrics(context)
        refusals = self.refusals(context)
        return {
            "schema_version": SCHEMA_VERSION,
            "family": self.family,
            "analyzer_id": self.analyzer_id,
            "analyzer_version": ANALYZER_VERSION,
            "mode": "specialized_contract_with_legacy_flat_fields",
            "input_requirements": requirements,
            "measured_metrics": metrics,
            "refusals": refusals,
            "limitations": list(dict.fromkeys(self.limitations(context))),
            "research_readiness": compact_readiness(context.readiness),
        }
