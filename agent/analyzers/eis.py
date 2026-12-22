"""EIS family analyzer: Nyquist geometry versus formal equivalent-circuit fitting."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class EISAnalyzer(FamilyAnalyzer):
    family = "EIS"
    analyzer_id = "eis_geometry_and_circuit_boundary"

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        frequency_available = bool(
            context.data.get("frequency_hz") or context.data.get("frequencies_hz")
        )
        circuit_available = bool(context.data.get("equivalent_circuit"))
        return [
            requirement(
                "real_impedance_x_axis",
                "Z′ 横轴需标定为真实电阻单位",
                required=True,
                available=context.x_real,
                evidence=context.coordinate_space or None,
            ),
            requirement(
                "real_impedance_y_axis",
                "Z″ 纵轴需标定为真实虚部单位",
                required=True,
                available=context.y_real,
                evidence=context.coordinate_space or None,
            ),
            requirement(
                "frequency_axis",
                "正式等效电路拟合需要逐点频率轴",
                required=False,
                available=frequency_available,
                evidence="frequency_hz" if frequency_available else None,
            ),
            requirement(
                "equivalent_circuit",
                "正式拟合需要明确等效电路模型",
                required=False,
                available=circuit_available,
                evidence=context.data.get("equivalent_circuit"),
            ),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        return {
            "plot_type": context.features.get("eis_plot_type"),
            "analysis_mode": context.features.get("eis_analysis_mode"),
            "traces": list(context.features.get("eis") or []),
            "fitted_circuit": context.data.get("eis_fit"),
        }

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not (context.x_real and context.y_real):
            output.append(refusal(
                "eis_axes_uncalibrated",
                "只有像素或单轴标定时，不能报告物理 Rs/Rct。",
            ))
        if not context.data.get("eis_fit"):
            output.append(refusal(
                "eis_formal_fit_unavailable",
                "当前只给可见几何估计；正式 Rs/Rct 需要频率轴、等效电路与残差检查。",
                blocking=False,
            ))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "Nyquist 最左端 x 值只是高频起点几何估计，不等于经拟合验证的 Rs。",
            "没有频率轴时无法区分高频接触电阻与电化学过程，也不能可靠验证 CPE/Warburg 模型。",
        ]
