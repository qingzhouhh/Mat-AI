"""SEM/TEM micrograph analyzer: calibrated size or pixel-only boundary."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class MicrographAnalyzer(FamilyAnalyzer):
    family = "SEM"
    analyzer_id = "micrograph_scale_and_structure"

    def _contract_metrics(self, context: AnalysisContext) -> list[dict]:
        contract = context.data.get("analysis_contract") or {}
        metrics = contract.get("metrics") if isinstance(contract, dict) else []
        return [item for item in metrics or [] if isinstance(item, dict)]

    def _calibrated(self, context: AnalysisContext) -> bool:
        if context.data.get("physical_size_available"):
            return True
        contract = context.data.get("analysis_contract") or {}
        provenance = contract.get("provenance") if isinstance(contract, dict) else {}
        if isinstance(provenance, dict) and str(provenance.get("coordinate_space") or "") == "pixel+scale_bar":
            return True
        for item in self._contract_metrics(context):
            if item.get("name") == "pixels_per_um" and item.get("value"):
                return True
        return False

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        calibrated = self._calibrated(context)
        return [
            requirement("micrograph_image", "输入应为显微图而非曲线图", required=True, available=True, evidence=context.data.get("mode") or "micrograph"),
            requirement("scale_bar", "真实 μm/nm 尺寸需要可靠比例尺和实际像素长度", required=True, available=calibrated, evidence=context.data.get("scale_bar_text") if calibrated else None),
            requirement("analysis_mode", "颗粒/晶粒/纤维需使用对应分割路径", required=True, available=bool(context.data.get("mode")), evidence=context.data.get("mode")),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        return {
            "mode": context.data.get("mode"),
            "scale_calibrated": self._calibrated(context),
            "contract_metrics": self._contract_metrics(context),
            "particle_count": context.data.get("particle_count"),
            "edge_contours": context.data.get("edge_contours"),
            "fiber_count": context.data.get("fiber_count"),
            "fiber_length_stats": context.data.get("fiber_length_px"),
            "fiber_orientation": context.data.get("fiber_orientation_deg"),
        }

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not self._calibrated(context):
            output.append(refusal("micrograph_scale_uncalibrated", "未检测到可靠比例尺；只能报告像素域统计，不能报告真实粒径/长度。"))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "显微图分割是二维投影统计，不是三维粒径或统计筛分分布。",
            "阈值、遮挡、团聚和图像边缘目标会改变计数；需要人工复核关键样品。",
            "纤维长度和取向受图像边界截断影响，应结合视场与方向直方图解释。",
        ]
