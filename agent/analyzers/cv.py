"""CV family analyzer: geometry metrics and mechanistic-claim refusals."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class CVAnalyzer(FamilyAnalyzer):
    family = "CV"
    analyzer_id = "cv_geometry_and_kinetics_boundary"

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        return [
            requirement("real_potential_axis", "横轴应为真实电位", required=True, available=context.x_real, evidence=context.coordinate_space or None),
            requirement("real_current_axis", "纵轴应为真实电流", required=True, available=context.y_real, evidence=context.coordinate_space or None),
            requirement("scan_rate_series", "反应机理/动力学判断需要多扫描速率序列", required=False, available=bool(context.data.get("scan_rates")), evidence=context.data.get("scan_rates")),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        return {"curve_geometry": list(context.features.get("curve_metrics") or []), "scan_rates": context.data.get("scan_rates")}

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not (context.x_real and context.y_real):
            output.append(refusal("cv_axes_uncalibrated", "电位或电流轴未完整标定，不能报告物理峰位/电流。"))
        if not context.data.get("scan_rates"):
            output.append(refusal("cv_mechanism_requires_scan_rates", "单张 CV 图不足以判定可逆性、扩散/电容贡献或峰对机理。", blocking=False))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "可见闭合曲线形状不自动等于氧化还原峰可逆性。",
            "峰电流–扫描速率关系、b 值和电容贡献需要原始序列数据而非仅一张渲染图。",
        ]
