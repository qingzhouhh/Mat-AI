"""UV-Vis family analyzer: optical modes and band-gap refusal conditions."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class UVVisAnalyzer(FamilyAnalyzer):
    family = "UV-Vis"
    analyzer_id = "uvvis_optical_features"

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        figure_kind = str(context.semantics.get("figure_kind") or "")
        return [
            requirement("wavelength_axis", "横轴应为真实波长", required=True, available=context.x_real, evidence=context.coordinate_space or None),
            requirement("optical_mode", "需区分透过率/反射率/吸光度", required=True, available=bool(figure_kind or context.features.get("analysis_mode")), evidence=figure_kind or context.features.get("analysis_mode")),
            requirement("tauc_model", "带隙估算需要明确 Tauc 模型和线性区", required=False, available=bool(context.data.get("tauc_model")), evidence=context.data.get("tauc_model")),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        return {
            "analysis_mode": context.features.get("analysis_mode"),
            "optical_features": context.all_peaks,
            "absorption_bands": list(context.features.get("absorption_bands") or []),
        }

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not context.x_real:
            output.append(refusal("uvvis_wavelength_uncalibrated", "波长轴未标定，不能报告 nm 峰位。"))
        if not context.data.get("tauc_model"):
            output.append(refusal("uvvis_bandgap_requires_tauc", "未给 Tauc 指数、线性拟合区与模式转换前，不报告带隙。", blocking=False))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "透过率极小值与吸收峰/反射率极值的物理含义不同，必须按光学模式解释。",
            "带隙需要 Tauc 转换、线性区选择和拟合质量检查；单张渲染图不能自动替代。",
        ]
