"""Industry-oriented, auditable result contracts for materials analysis.

The goal is not to turn every plot into a number. It is to make the unit,
formula, assumption and provenance of every reported number explicit, and to
return ``insufficient_input`` when a physical calculation would be misleading.
"""
# ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
# Official MatCurvs stops at curve coordinates. This layer defines the
# normalized analysis contract used by the Agent for XRD/Raman/XPS/EIS/GCD.
from __future__ import annotations

import math
from typing import Any


SCHEMA_VERSION = "materials-analysis/v1"
SUPPORTED_TYPES = {"XRD", "Raman", "XPS", "EIS", "GCD", "SEM", "General"}


def _x_is_calibrated(coordinate_space: str | None) -> bool:
    """Return whether the x coordinate is physical.

    ##20261219 qing.zhou [PROJECT-ONLY] [BUGFIX]
    ``x_real_y_pixel`` contains the word ``pixel`` but its x axis is already
    calibrated.  Treating the full string with ``"pixel" in ...`` silently
    dropped XRD d-spacing and downgraded valid x-axis results to trend-only.
    """
    space = str(coordinate_space or "").strip().lower()
    return space == "real" or space.startswith("x_real_")


def normalize_analysis_type(value: str | None) -> str | None:
    text = str(value or "").strip().lower()
    mapping = {
        "xrd": "XRD",
        "x-ray-diffraction": "XRD",
        "diffraction": "XRD",
        "raman": "Raman",
        "xps": "XPS",
        "eis": "EIS",
        "impedance": "EIS",
        "gcd": "GCD",
        "galvanostatic": "GCD",
        "sem": "SEM",
        "tem": "SEM",
        "micrograph": "SEM",
        "generic": "General",
        "general": "General",
    }
    return mapping.get(text)


def infer_analysis_type(task: str, params: dict[str, Any]) -> str:
    explicit = normalize_analysis_type(params.get("analysis_type"))
    if explicit:
        return explicit
    task_name = str(task or "").lower()
    if task_name.startswith("xrd_") or task_name == "scherrer_size":
        return "XRD"
    if task_name.startswith("raman_"):
        return "Raman"
    if task_name.startswith("xps_"):
        return "XPS"
    if task_name.startswith("eis_"):
        return "EIS"
    if task_name.startswith("gcd_"):
        return "GCD"
    if task_name.startswith("sem_"):
        return "SEM"
    return "General"


def _axis_unit(analysis_type: str, coordinate_space: str, params: dict[str, Any]) -> str:
    if coordinate_space.startswith("normalized"):
        return "normalized_x"
    if not _x_is_calibrated(coordinate_space):
        return "pixel_x"
    explicit = str(params.get("x_unit") or "").strip()
    if explicit:
        return explicit
    return {
        "XRD": "degree",
        "Raman": "cm^-1",
        "XPS": "eV",
        "EIS": "ohm",
        "GCD": "unknown_x_unit",
    }.get(analysis_type, "unknown")


def _y_unit(analysis_type: str, coordinate_space: str, params: dict[str, Any]) -> str:
    if coordinate_space != "real":
        return "pixel_y"
    explicit = str(params.get("y_unit") or "").strip()
    if explicit:
        return explicit
    return {
        "XRD": "counts",
        "Raman": "a.u.",
        "XPS": "counts",
        "EIS": "ohm",
        "GCD": "unknown_y_unit",
    }.get(analysis_type, "a.u.")


def metric(
    name: str,
    value: Any,
    *,
    unit: str | None = None,
    formula: str | None = None,
    method: str | None = None,
    confidence: float | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": name,
        "value": value,
        "unit": unit,
        "formula": formula,
        "method": method,
        "confidence": (
            round(max(0.0, min(1.0, float(confidence))), 4)
            if confidence is not None
            else None
        ),
    }
    if details:
        payload["details"] = details
    return payload


def _confidence(coordinate_space: str, base: float) -> float:
    if coordinate_space == "real":
        return base
    if coordinate_space == "x_real_y_pixel":
        return min(base, 0.60)
    return min(base, 0.35)


def _d_spacing(angle_degree: float, wavelength_a: float) -> float | None:
    theta = math.radians(float(angle_degree) / 2.0)
    denominator = 2.0 * math.sin(theta)
    if denominator <= 1e-12:
        return None
    return float(wavelength_a) / denominator


def _task_metrics(
    *,
    task: str,
    analysis_type: str,
    params: dict[str, Any],
    result: dict[str, Any],
    coordinate_space: str,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Return metrics, assumptions and warnings for one curve-analysis task."""
    metrics: list[dict[str, Any]] = []
    assumptions: list[str] = []
    warnings: list[str] = []
    x_unit = _axis_unit(analysis_type, coordinate_space, params)
    y_unit = _y_unit(analysis_type, coordinate_space, params)
    real_space = coordinate_space == "real"
    x_calibrated = _x_is_calibrated(coordinate_space)
    base_confidence = _confidence(coordinate_space, 0.82)

    if task in {"peaks", "xps_peaks"}:
        peaks = result.get("peaks") or []
        wavelength = float(params.get("wavelength_A") or 1.5406)
        for index, peak in enumerate(peaks, 1):
            position = peak.get("x")
            metrics.append(metric(
                "peak_position",
                position,
                unit=x_unit,
                method="local_maximum_with_prominence",
                confidence=base_confidence,
                details={"index": index, "prominence": peak.get("prominence")},
            ))
            if analysis_type == "XRD" and x_calibrated:
                d_value = _d_spacing(float(position), wavelength)
                if d_value is not None:
                    metrics.append(metric(
                        "d_spacing",
                        round(d_value, 6),
                        unit="angstrom",
                        formula="lambda / (2*sin(theta))",
                        method="Bragg_law",
                        confidence=base_confidence,
                        details={"index": index, "wavelength_A": wavelength},
                    ))
        if analysis_type == "XRD":
            assumptions.append(
                f"Bragg 计算采用 Cu Kα λ={wavelength} Å；实测波长不同必须显式传入 wavelength_A"
            )
        if analysis_type == "XPS":
            warnings.append(
                "XPS 峰高不是积分峰面积，不能据此计算价态比例或原子百分比"
            )

    elif task == "fit_peaks":
        for index, peak in enumerate(result.get("fitted_peaks") or [], 1):
            if peak.get("error"):
                warnings.append(f"peak_{index}_fit_failed: {peak['error']}")
                continue
            fit_confidence = float(peak.get("r2") or 0.0)
            r2_value = peak.get("r2")
            for key, metric_name, unit in (
                ("center", "peak_center", x_unit),
                ("fwhm", "fwhm", x_unit),
                ("area", "integrated_peak_area", f"{x_unit}*{y_unit}"),
                ("amplitude", "peak_height", y_unit),
            ):
                if peak.get(key) is not None:
                    metrics.append(metric(
                        metric_name,
                        peak[key],
                        unit=unit,
                        method=f"{peak.get('model') or 'pseudo_voigt'}_fit",
                        confidence=fit_confidence,
                        details={"index": index, "r2": r2_value},
                    ))
        assumptions.append("峰拟合以局部常数基线扣底；复杂重叠峰需要显式多峰模型")

    elif task == "xps_deconvolution":
        baseline = result.get("baseline") if isinstance(result.get("baseline"), dict) else {}
        fit_quality = result.get("fit_quality") if isinstance(result.get("fit_quality"), dict) else {}
        if baseline.get("method") is not None:
            assumptions.append(f"XPS 基线方法：{baseline.get('method')}")
        if fit_quality.get("r2") is not None:
            metrics.append(metric(
                "xps_fit_r2",
                fit_quality.get("r2"),
                unit="dimensionless",
                method="constrained_multipeak_least_squares",
                confidence=float(fit_quality.get("r2") or 0.0),
            ))
        for component in result.get("components") or []:
            index = component.get("index")
            for key, name, unit in (
                ("center", "xps_component_center", x_unit),
                ("fwhm", "xps_component_fwhm", x_unit),
                ("area", "xps_component_area", f"{x_unit}*{y_unit}"),
                ("area_fraction", "xps_fitted_area_fraction", "dimensionless"),
            ):
                if component.get(key) is None:
                    continue
                details = {"component_index": index}
                if key == "area_fraction":
                    details["interpretation"] = "fitted mathematical component, not valence/atomic fraction"
                metrics.append(metric(
                    name,
                    component[key],
                    unit=unit,
                    method="constrained_multipeak_fit",
                    confidence=0.70 if result.get("quantitative_area_ready") else 0.45,
                    details=details,
                ))
        assumptions.extend(result.get("assumptions") or [])
        warnings.extend(result.get("warnings") or [])

    elif task == "fwhm_main_peak":
        if result.get("fwhm") is not None:
            fit = result.get("peak_fit") or {}
            metrics.append(metric(
                "fwhm",
                result.get("fwhm"),
                unit=x_unit,
                method="pseudo_voigt_fit" if fit else "half_height_width",
                confidence=float(fit.get("r2") or base_confidence),
            ))
        if result.get("peak_x") is not None:
            metrics.append(metric(
                "main_peak_position",
                result.get("peak_x"),
                unit=x_unit,
                method="maximum_fitted_or_observed",
                confidence=base_confidence,
            ))

    elif task == "peak_ratio":
        if result.get("ratio_first_to_second") is not None:
            metrics.append(metric(
                "peak_ratio",
                result["ratio_first_to_second"],
                unit="dimensionless",
                formula="peak_1_intensity / peak_2_intensity",
                method="peak_height_ratio",
                confidence=base_confidence,
            ))

    elif task == "raman_top3_peaks":
        for index, value in enumerate(result.get("top_peaks_x") or [], 1):
            metrics.append(metric(
                "raman_peak_position",
                value,
                unit=x_unit,
                method="prominence_ranked_local_maximum",
                confidence=base_confidence,
                details={"rank": index},
            ))

    elif task == "raman_id_ig_ratio":
        if result.get("id_ig_ratio") is not None:
            ratio_mode = str(result.get("ratio_mode") or "height")
            metrics.append(metric(
                "I_D/I_G",
                result["id_ig_ratio"],
                unit="dimensionless",
                formula=(
                    "integrated_D_area / integrated_G_area"
                    if ratio_mode == "area"
                    else "D_peak_height / G_peak_height"
                ),
                method=f"raman_{ratio_mode}_ratio",
                confidence=base_confidence,
                details={
                    "ratio_mode": ratio_mode,
                    "baseline_method": result.get("baseline_method"),
                    "d_range": result.get("d_range"),
                    "g_range": result.get("g_range"),
                },
            ))
        assumptions.append(
            "D/G 指标仅适用于碳材料 Raman 窗口（约 1200–1700 cm^-1）；其他材料不应解释为石墨化程度"
        )
        warnings.append(
            "I_D/I_G 必须同时报告峰高比或峰面积比，二者不可混用"
        )
        if result.get("baseline_method") in {None, "none"}:
            warnings.append("未扣除 Raman 基线；噪声或荧光背景会直接污染 I_D/I_G")

    elif task == "stacked_intensity_offset":
        if result.get("offset_upper_minus_lower") is not None:
            metrics.append(metric(
                "stacked_intensity_offset",
                result["offset_upper_minus_lower"],
                unit=y_unit,
                method=str(result.get("baseline_method") or "percentile_baseline"),
                confidence=base_confidence,
            ))

    elif task == "scherrer_size":
        if result.get("crystallite_size_nm") is not None:
            fitted = result.get("peak_fit") or {}
            metrics.append(metric(
                "crystallite_size",
                result["crystallite_size_nm"],
                unit="nm",
                formula="K*lambda / (beta_rad*cos(theta))",
                method="Scherrer_equation",
                confidence=float(fitted.get("r2") or base_confidence),
                details={
                    "K": result.get("shape_factor_K"),
                    "wavelength_A": result.get("wavelength_A"),
                    "fwhm_deg_observed": result.get("fwhm_deg"),
                    "instrument_fwhm_deg": result.get("instrument_fwhm_deg"),
                    "fwhm_deg_corrected": result.get("fwhm_deg_corrected"),
                    "fwhm_source": result.get("fwhm_source"),
                },
            ))
        assumptions.extend([
            "Scherrer 公式假设晶粒无微应变、无尺寸分布、各向同性且峰形为指定模型",
            "若提供仪器展宽，使用 beta=sqrt(beta_obs^2-beta_inst^2)",
        ])
        if result.get("instrument_fwhm_deg") in {None, 0, 0.0}:
            warnings.append("未做仪器展宽修正；所得晶粒尺寸通常是下限/偏小估计")
        if not real_space:
            warnings.append("Y 轴未标定为真实强度；峰宽拟合仍需人工复核")

    elif task == "eis_high_freq_intercept":
        if result.get("high_frequency_intercept") is not None:
            metrics.append(metric(
                "Rs",
                result["high_frequency_intercept"],
                unit=_axis_unit("EIS", coordinate_space, params),
                method=str(result.get("definition") or "minimum_real_impedance_x"),
                confidence=min(base_confidence, 0.68),
            ))
        warnings.append(
            "没有频率轴时只能给出 Nyquist 图几何近似 Rs，不能验证高频极限或等效电路"
        )

    elif task == "eis_intercept":
        crossings = result.get("zero_crossings_x") or []
        if result.get("lowest_positive_intercept") is not None:
            metrics.append(metric(
                "lowest_positive_real_intercept",
                result["lowest_positive_intercept"],
                unit="ohm",
                method="linear_zero_crossing",
                confidence=base_confidence,
            ))
        if len(crossings) >= 2:
            high, low = min(crossings), max(crossings)
            metrics.append(metric(
                "Rct_geometric_estimate",
                round(low - high, 9),
                unit="ohm",
                formula="low_frequency_intercept - high_frequency_intercept",
                method="two_real_axis_crossings",
                confidence=min(base_confidence, 0.65),
            ))

    elif task == "eis_metrics":
        for item in result.get("metrics") or []:
            metrics.append(item)
        assumptions.extend(result.get("assumptions") or [])
        warnings.extend(result.get("warnings") or [])

    elif task == "gcd_metrics":
        for item in result.get("metrics") or []:
            metrics.append(item)
        assumptions.extend(result.get("assumptions") or [])
        warnings.extend(result.get("warnings") or [])

    return metrics, assumptions, warnings


def contract_from_curve_result(
    *,
    task: str,
    params: dict[str, Any],
    raw_result: dict[str, Any],
    coordinate_space: str,
    source_file: str | None = None,
) -> dict[str, Any]:
    """Attach the normalized contract without changing legacy flat fields."""
    analysis_type = infer_analysis_type(task, params)
    error = raw_result.get("error")
    status = "ok"
    warnings: list[str] = []
    if error:
        error_text = str(error).lower()
        insufficient = any(token in error_text for token in (
            "requires", "need", "outside", "no points", "not_applicable",
            "zero", "no xrd peak", "insufficient", "must be positive",
        ))
        status = "insufficient_input" if insufficient else "error"
        warnings.append(str(error))
    elif (
        analysis_type in {"XRD", "Raman", "XPS", "EIS", "GCD"}
        and not _x_is_calibrated(coordinate_space)
    ):
        status = "degraded"
        warnings.append("当前坐标未完全物理标定；只可做相对趋势或峰位形状分析")

    # ##20261220 qing.zhou [PROJECT-ONLY] [CONTRACT]
    # Specialist analyzers may be able to compute relative values yet still
    # refuse quantitative claims (for example, XPS with pixel intensity or an
    # EIS circuit whose fit failed acceptance).  Propagate that status so a
    # successful NumPy call is not silently upgraded to an unqualified "ok".
    specialist_status = str(raw_result.get("status") or "").strip().lower()
    if status == "ok" and specialist_status:
        if specialist_status == "degraded":
            status = "degraded"
            warnings.append("专业分析器返回降级结果；仅可使用其明确保留指标，并需人工复核")
        elif specialist_status == "needs_review":
            status = "degraded"
            warnings.append("专业分析器拟合/识别未达验收阈值，需人工复核")
        elif specialist_status == "insufficient_input":
            status = "insufficient_input"
            warnings.append("专业分析器判定输入不足")
        elif specialist_status == "error":
            status = "error"
            warnings.append("专业分析器返回错误")

    metrics, assumptions, task_warnings = _task_metrics(
        task=task,
        analysis_type=analysis_type,
        params=params,
        result=raw_result,
        coordinate_space=coordinate_space,
    )
    warnings.extend(task_warnings)
    if analysis_type == "General":
        warnings.append("分析类型未确定；仅返回通用曲线指标，不自动套用专业材料公式")
    provenance = {
        "source": "local_engine:numpy/scipy",
        "source_file": source_file,
        "coordinate_space": coordinate_space,
        "x_calibrated": _x_is_calibrated(coordinate_space),
        "y_calibrated": coordinate_space == "real",
        "calibration_confidence": raw_result.get("calibration_confidence"),
    }
    contract = {
        "schema_version": SCHEMA_VERSION,
        "analysis_type": analysis_type,
        "status": status,
        "inputs": {
            key: value for key, value in params.items()
            if value is not None
            and key not in {"curve_file"}
        },
        "assumptions": list(dict.fromkeys(assumptions)),
        "units": {
            "x": _axis_unit(analysis_type, coordinate_space, params),
            "y": _y_unit(analysis_type, coordinate_space, params),
        },
        "metrics": metrics,
        "warnings": list(dict.fromkeys(warnings)),
        "provenance": provenance,
        "review_required": status != "ok",
    }
    from .research_readiness import assess_analysis_contract

    contract["research_readiness"] = assess_analysis_contract(contract)
    return contract


def build_sem_contract(
    *,
    result: dict[str, Any],
    source_file: str | None,
    caveat: str,
) -> dict[str, Any]:
    """Normalized SEM/TEM metrics while retaining legacy pixel fields."""
    calibrated = bool(result.get("physical_size_available"))
    scale_fields = {
        key: result.get(key)
        for key in (
            "mode",
            "scale_bar_present",
            "scale_bar_text",
            "scale_bar_pixels",
            "scale_bar_value",
            "scale_bar_unit",
            "pixels_per_unit",
            "pixels_per_um",
            "physical_size_available",
            "calibration_status",
            "scale_bar_method",
            "mean_perimeter_px",
            "mean_particle_size_um",
        )
        if key in result
    }
    if "fiber_count" in result:
        foreground_count = result.get("fiber_count")
        foreground_method = "frangi_ridge_otsu_regionprops"
    elif "particle_count" in result:
        foreground_count = result.get("particle_count")
        foreground_method = "opencv_connected_components"
    else:
        foreground_count = result.get("edge_contours")
        foreground_method = "opencv_canny_contours"
    metrics = [
        metric(
            "foreground_object_count",
            foreground_count,
            unit="count",
            method=foreground_method,
            confidence=0.55,
        ),
        metric(
            "pixels_per_um",
            result.get("pixels_per_um"),
            unit="px/um",
            method=str(result.get("scale_bar_method") or "none"),
            confidence=0.85 if calibrated else 0.0,
        ),
    ]
    if calibrated and result.get("mean_particle_size_um") is not None:
        metrics.append(metric(
            "mean_equivalent_diameter",
            result["mean_particle_size_um"],
            unit="um",
            method="equivalent_circle_diameter_from_segmented_region",
            confidence=0.60,
        ))
    if calibrated and result.get("mean_perimeter_um") is not None:
        metrics.append(metric(
            "mean_edge_contour_perimeter",
            result["mean_perimeter_um"],
            unit="um",
            method="canny_contour_perimeter",
            confidence=0.50,
        ))
    if result.get("mode") == "fibers":
        physical = result.get("physical_metrics") if isinstance(result.get("physical_metrics"), dict) else {}
        length_stats = (
            (physical.get("fiber_length_um") or {})
            if calibrated
            else (result.get("fiber_length_px") or {})
        )
        width_stats = (
            (physical.get("fiber_width_um") or {})
            if calibrated
            else (result.get("fiber_width_px") or {})
        )
        length_unit = "um" if calibrated else "px"
        for name, stats, unit in (
            ("fiber_mean_length", length_stats, length_unit),
            ("fiber_d50_length", length_stats, length_unit),
            ("fiber_mean_width", width_stats, length_unit),
        ):
            key = "mean" if "mean" in name else "d50"
            if stats.get(key) is not None:
                metrics.append(metric(
                    name,
                    stats[key],
                    unit=unit,
                    method="regionprops_equivalent_ellipse_axes",
                    confidence=0.58 if calibrated else 0.40,
                ))
        orientation = result.get("fiber_orientation_deg") if isinstance(result.get("fiber_orientation_deg"), dict) else {}
        if orientation.get("alignment_R") is not None:
            metrics.append(metric(
                "fiber_orientation_alignment_R",
                orientation.get("alignment_R"),
                unit="dimensionless",
                method="axial_second_moment_orientation",
                confidence=0.55,
            ))
    warnings = []
    if not calibrated:
        warnings.append(
            "未检测到可靠比例尺；比例尺相关字段保留为 null，physical_size_available=false"
        )
    contract = {
        "schema_version": SCHEMA_VERSION,
        "analysis_type": "SEM",
        "status": "ok" if calibrated else "degraded",
        "inputs": {
            "image_size_px": result.get("image_size_px"),
            **scale_fields,
        },
        "units": {
            "pixel": "px",
            "physical_length": "um" if calibrated else None,
        },
        "metrics": metrics,
        "assumptions": [
            (
                "纤维长度/宽度采用二维椭圆等效主轴/短轴；取向按 0–180° 轴向统计，交叉与边界截断会影响结果"
                if result.get("mode") == "fibers"
                else "颗粒/晶粒尺寸采用二维投影等效圆直径；并非三维粒径或标准筛分粒径"
            ),
        ],
        "warnings": warnings,
        "caveat": caveat,
        "provenance": {
            "source": "local_engine:opencv",
            "source_file": source_file,
            "coordinate_space": "pixel" if not calibrated else "pixel+scale_bar",
            "calibration_confidence": 0.85 if calibrated else 0.0,
        },
        "review_required": not calibrated,
    }
    from .research_readiness import assess_analysis_contract

    contract["research_readiness"] = assess_analysis_contract(contract)
    return contract

