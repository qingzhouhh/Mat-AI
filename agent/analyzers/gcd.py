"""GCD family analyzer: branch-aware capacity and coulombic-efficiency boundaries."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class GCDAnalyzer(FamilyAnalyzer):
    family = "GCD"
    analyzer_id = "gcd_branch_capacity"

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        contract = context.data.get("analysis_contract") or {}
        inputs = contract.get("inputs") if isinstance(contract, dict) else {}
        inputs = inputs if isinstance(inputs, dict) else {}
        return [
            requirement("real_time_axis", "横轴应为真实时间轴", required=True, available=context.x_real, evidence=context.coordinate_space or None),
            requirement("real_voltage_axis", "纵轴应为真实电压轴", required=True, available=context.y_real, evidence=context.coordinate_space or None),
            requirement("current_a", "比容量需要显式恒定电流", required=False, available=inputs.get("current_a") is not None, evidence=inputs.get("current_a")),
            requirement("sample_mass_g", "比容量需要活性物质质量", required=False, available=inputs.get("sample_mass_g") is not None, evidence=inputs.get("sample_mass_g")),
            requirement("time_unit", "时间积分需要显式单位", required=False, available=bool(inputs.get("time_unit")), evidence=inputs.get("time_unit")),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        return {
            "curve_geometry": list(context.features.get("curve_metrics") or []),
            "branch_capacity": context.data.get("gcd_branch_metrics"),
        }

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not (context.x_real and context.y_real):
            output.append(refusal("gcd_axes_uncalibrated", "时间或电压轴未完整标定，不能换算真实容量/能量。"))
        contract = context.data.get("analysis_contract") or {}
        inputs = contract.get("inputs") if isinstance(contract, dict) else {}
        inputs = inputs if isinstance(inputs, dict) else {}
        missing = [name for name in ("current_a", "sample_mass_g", "time_unit") if inputs.get(name) in (None, "")]
        if missing and not context.data.get("gcd_branch_metrics"):
            output.append(refusal(
                "gcd_capacity_inputs_missing",
                "缺少电流、活性物质质量或时间单位时，仅能比较曲线形状。",
                blocking=False,
            ))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "全曲线 IΔt/(3.6m) 不是可逆比容量；需分别指定充电/放电时间区间。",
            "库仑效率应按选定放电容量/充电容量计算，并声明截止电压、电流方向与质量归一化基准。",
        ]
