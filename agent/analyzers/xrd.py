"""XRD/XRPD family analyzer: angle units, candidate peaks and Bragg d-spacing."""
from __future__ import annotations

from .base import AnalysisContext, FamilyAnalyzer, refusal, requirement


class XRDAnalyzer(FamilyAnalyzer):
    family = "XRD"
    analyzer_id = "xrd_peaks_and_bragg"

    def required_inputs(self, context: AnalysisContext) -> list[dict]:
        angle_unit_ok = context.unit in {"degree", "degrees", "deg", "°"}
        return [
            requirement(
                "calibrated_2theta_axis",
                "横轴应为标定后的 2θ（degree）",
                required=True,
                available=context.x_real,
                evidence=context.coordinate_space or None,
            ),
            requirement(
                "angle_unit",
                "2θ 单位需为 degree",
                required=True,
                available=angle_unit_ok,
                evidence=context.unit or None,
            ),
            requirement(
                "xray_wavelength",
                "Bragg d 间距需要显式波长；当前默认 Cu Kα 1.5406 Å",
                required=False,
                available=bool(context.data.get("wavelength_A")),
                evidence="Cu Kα default" if not context.data.get("wavelength_A") else "explicit",
            ),
        ]

    def measured_metrics(self, context: AnalysisContext) -> dict:
        peaks = context.all_peaks
        reflections = [
            peak for peak in peaks if isinstance(peak.get("position"), (int, float))
        ]
        return {
            "candidate_peak_count": len(reflections),
            "candidate_peaks_2theta_deg": reflections,
            "d_spacing_basis": "Bragg law with Cu Kα 1.5406 Å unless caller supplies wavelength",
        }

    def refusals(self, context: AnalysisContext) -> list[dict]:
        output = []
        if not context.x_real:
            output.append(refusal(
                "xrd_x_axis_uncalibrated",
                "横轴尚未恢复到真实 2θ，不能报告物理衍射角或 d 间距。",
            ))
        if context.x_real and context.unit not in {"degree", "degrees", "deg", "°"}:
            output.append(refusal(
                "xrd_angle_unit_missing",
                "缺少 degree 单位时拒绝 Bragg 物理换算。",
                blocking=False,
            ))
        if not context.all_peaks:
            output.append(refusal(
                "xrd_no_candidate_peaks",
                "未检测到候选衍射峰，不能进行物相匹配。",
            ))
        return output

    def limitations(self, context: AnalysisContext) -> list[str]:
        return [
            "仅从图中可见峰位计算候选 2θ/d；缺原始强度和仪器参数，不能做 Rietveld 精修。",
            "物相鉴定需要另行匹配带来源的本地 CIF/JCPDS 卡片，单凭峰位不能唯一定相。",
            "Cu Kα λ=1.5406 Å 是默认假设；图中若使用其他辐射源必须显式传入波长。",
        ]
