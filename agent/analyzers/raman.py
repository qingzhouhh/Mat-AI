"""Raman family analyzer: peak candidates and D/G ratio boundaries."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class RamanAnalyzer(FamilyAnalyzer):
    family = "Raman"
    analyzer_id = "raman_peaks_dg"

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        return [
            requirement(
                "calibrated_raman_shift_axis",
                "横轴应为标定后的 Raman shift（cm^-1）",
                required=True,
                available=context.x_real,
                evidence=context.coordinate_space or None,
            ),
            requirement(
                "spectrum_trace",
                "至少一条可追踪光谱曲线",
                required=True,
                available=bool(context.series),
                evidence=f"{len(context.series)} curve(s)",
            ),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        return {
            "candidate_peaks_cm1": context.all_peaks,
            "dg_applicable": context.features.get("raman_dg_applicable"),
            "dg_metrics": list(context.features.get("raman") or []),
        }

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not context.x_real:
            output.append(refusal(
                "raman_shift_uncalibrated",
                "横轴未恢复到 cm^-1，峰位只能作为曲线位置参考。",
            ))
        if context.features.get("raman_dg_applicable") is False:
            output.append(refusal(
                "raman_dg_range_not_observed",
                "图中未覆盖典型 D/G 波段，不报告 I_D/I_G。",
                blocking=False,
            ))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "D/G 比依赖基线、积分区间和峰高/面积口径；不同口径不可混用。",
            "峰位到振动模式的唯一归属需要已知样品、激发波长和文献/标样核验。",
            "渲染图中无强度刻度时，不比较不同曲线之间的绝对峰高。",
        ]
