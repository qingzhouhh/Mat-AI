"""XPS family analyzer: orbital peaks, spacing candidates and quantitative limits."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class XPSAnalyzer(FamilyAnalyzer):
    family = "XPS"
    analyzer_id = "xps_orbital_and_fit_contract"

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        figure_kind = str(context.semantics.get("figure_kind") or "")
        return [
            requirement(
                "binding_energy_axis",
                "横轴应为标定后的结合能（eV）",
                required=True,
                available=context.x_real,
                evidence=context.coordinate_space or None,
            ),
            requirement(
                "orbital_label",
                "高分辨价态分析通常需要元素轨道标签（如 Si 2p、Al 2p）",
                required=False,
                available=bool(context.semantics.get("orbital")),
                evidence=context.semantics.get("orbital"),
            ),
            requirement(
                "background_and_peak_model",
                "价态比例/面积比需要基线、峰形模型和约束条件",
                required=figure_kind == "xps_deconvolution",
                available=bool(context.data.get("xps_fit") or context.data.get("baseline_method")),
                evidence=figure_kind or "not_declared",
            ),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        return {
            "figure_mode": context.features.get("figure_mode"),
            "orbital": context.semantics.get("orbital"),
            "candidate_peaks": context.all_peaks,
            "peak_spacings_eV": list(context.features.get("xps_peak_spacings") or []),
            "doublet_candidates": list(context.features.get("xps_doublets") or []),
            "fitted_area_fractions": context.data.get("xps_fit", {}).get("area_fractions")
            if isinstance(context.data.get("xps_fit"), dict) else None,
        }

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not context.x_real:
            output.append(refusal(
                "xps_binding_energy_uncalibrated",
                "结合能轴未标定，不能报告 eV 峰位或自旋-轨道分裂。",
            ))
        if str(context.semantics.get("figure_kind") or "") == "xps_deconvolution":
            fit = context.data.get("xps_fit") if isinstance(context.data.get("xps_fit"), dict) else {}
            if not fit.get("baseline_method") or not fit.get("components"):
                output.append(refusal(
                    "xps_valence_fraction_requires_fit",
                    "未提供基线、分峰模型与拟合面积前，拒绝价态比例/原子百分比。",
                ))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "候选峰高不是积分峰面积；自旋-轨道双峰间距也只是候选证据，不是价态定量结论。",
            "严格面积比需要扣除基线、约束双峰面积比/分裂、检查残差并声明灵敏度因子。",
            "荷电校正参照（如 C 1s）未在图中明确给出时，结合能比较存在系统偏移风险。",
        ]
