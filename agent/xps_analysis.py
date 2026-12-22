"""Deterministic XPS background estimation and constrained multi-peak fitting.

##20261220 qing.zhou [PROJECT-ONLY] [SCIENTIFIC-ANALYSIS]
This is not part of official MatCurvs.  It provides reproducible, explicitly
bounded XPS processing for calibrated curve files: linear, Shirley-like or
endpoint-anchored Tougaard-shaped background, followed by constrained
Gaussian/Lorentzian/pseudo-Voigt component fitting.  Area fractions are fitted
peak areas, not automatically atomic percentages or oxidation-state fractions.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks


SCHEMA_VERSION = "materials-agent/xps-fit/v1"
BASELINE_METHODS = {
    "none",
    "linear_endpoints",
    "shirley",
    "tougaard",
    "percentile_10",
}
PEAK_MODELS = {"gaussian", "lorentzian", "pseudo_voigt"}


def _edge_levels(y: np.ndarray) -> tuple[float, float]:
    count = max(1, min(20, len(y) // 20 or 1))
    return float(np.median(y[:count])), float(np.median(y[-count:]))


def estimate_background(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "shirley",
    parameter: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate a bounded XPS background on ascending x coordinates."""
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    if len(xs) != len(ys) or len(xs) < 5:
        raise ValueError("background estimation needs at least five points")
    normalized = str(method or "none").strip().lower()
    if normalized not in BASELINE_METHODS:
        raise ValueError(
            f"baseline_method must be one of {sorted(BASELINE_METHODS)}"
        )
    y0, y1 = _edge_levels(ys)
    low, high = min(y0, y1), max(y0, y1)
    metadata: dict[str, Any] = {
        "method": normalized,
        "low_endpoint": round(y0, 9),
        "high_endpoint": round(y1, 9),
        "iterations": 0,
    }
    if normalized == "none":
        return np.zeros_like(ys), {**metadata, "anchored": False}
    if normalized == "percentile_10":
        return np.full_like(ys, float(np.percentile(ys, 10))), {
            **metadata,
            "anchored": False,
        }
    if normalized == "linear_endpoints":
        fraction = (xs - xs[0]) / max(float(xs[-1] - xs[0]), 1e-12)
        return y0 + (y1 - y0) * fraction, {**metadata, "anchored": True}

    trapz = getattr(np, "trapezoid", np.trapz)
    if normalized == "shirley":
        # Start from the endpoint line, then iteratively distribute the
        # inelastic step using the cumulative positive signal on each side.
        background = y0 + (y1 - y0) * (
            (xs - xs[0]) / max(float(xs[-1] - xs[0]), 1e-12)
        )
        total_signal = float(np.sum(np.maximum(ys - background, 0.0))) or 1.0
        delta = 0.0
        for iteration in range(1, 41):
            residual = np.maximum(ys - background, 0.0)
            total_area = float(trapz(residual, xs))
            if total_area <= 1e-12:
                break
            right_area = np.zeros_like(xs)
            running = 0.0
            for index in range(len(xs) - 2, -1, -1):
                width = float(xs[index + 1] - xs[index])
                running += 0.5 * (
                    float(residual[index + 1]) + float(residual[index])
                ) * width
                right_area[index] = running
            candidate = y0 + (y1 - y0) * (right_area / total_area)
            candidate = np.clip(candidate, low, high)
            delta = float(np.max(np.abs(candidate - background)))
            background = candidate
            if delta <= max(1e-9, abs(high - low) * 1e-6):
                break
        return background, {
            **metadata,
            "iterations": iteration,
            "convergence_delta": round(delta, 9),
            "anchored": True,
            "total_positive_area": round(total_signal, 9),
            "implementation": "endpoint_anchored_iterative_shirley",
        }

    # Tougaard-shaped background.  A full Tougaard inversion requires the
    # inelastic cross-section and acquisition parameters.  Here the universal
    # cross-section shape d/(d+B)^2 is used as a bounded, endpoint-anchored
    # approximation and is explicitly labeled as such.
    b_ev = float(parameter if parameter is not None else 20.0)
    if not math.isfinite(b_ev) or b_ev <= 1e-9:
        raise ValueError("baseline_parameter must be positive for tougaard")
    bins = min(512, max(32, len(xs)))
    grid = np.linspace(float(xs[0]), float(xs[-1]), bins)
    residual = np.maximum(ys - y0, 0.0)
    binned, _ = np.histogram(xs, bins=bins, range=(float(xs[0]), float(xs[-1])), weights=residual)
    spacing = float(grid[1] - grid[0]) if len(grid) > 1 else 1.0
    distances = np.arange(bins, dtype=float) * spacing
    kernel = distances / np.square(distances + b_ev)
    kernel[0] = 0.0
    kernel_sum = float(kernel.sum())
    if kernel_sum > 0:
        kernel /= kernel_sum
    convolved = np.convolve(binned, kernel, mode="full")[:bins]
    maximum = float(convolved.max())
    normalized_shape = convolved / maximum if maximum > 0 else np.zeros_like(convolved)
    shape_at_points = np.interp(xs, grid, normalized_shape)
    background = y0 + (y1 - y0) * shape_at_points
    background = np.clip(background, low, high)
    return background, {
        **metadata,
        "iterations": 1,
        "anchored": True,
        "baseline_parameter_eV": b_ev,
        "implementation": "endpoint_anchored_tougaard_universal_shape_approx",
        "limitation": "非完整 Tougaard 反演；未使用采集参数和真实非弹性散射截面",
    }


def _profile_values(
    x: np.ndarray,
    model: str,
    amplitude: float,
    center: float,
    width: float,
    eta: float,
) -> np.ndarray:
    if model == "gaussian":
        return amplitude * np.exp(-0.5 * np.square((x - center) / width))
    if model == "lorentzian":
        return amplitude / (1.0 + np.square((x - center) / width))
    gaussian = np.exp(-0.5 * np.square((x - center) / width))
    lorentzian = 1.0 / (1.0 + np.square((x - center) / width))
    return amplitude * (eta * lorentzian + (1.0 - eta) * gaussian)


def _initial_ranges(
    xs: np.ndarray,
    corrected: np.ndarray,
    component_ranges: Iterable[Iterable[float]] | None,
    max_peaks: int,
) -> list[tuple[float, float]]:
    x_span = max(float(xs[-1] - xs[0]), 1e-12)
    ranges: list[tuple[float, float]] = []
    if component_ranges:
        for item in component_ranges:
            values = list(item)
            if len(values) != 2:
                raise ValueError("each component range must be [low, high]")
            low, high = sorted((float(values[0]), float(values[1])))
            if low == high:
                raise ValueError("component range must have positive width")
            ranges.append((max(float(xs[0]), low), min(float(xs[-1]), high)))
        return ranges[:max(1, min(12, int(max_peaks)))]

    prominence = max(float(np.ptp(corrected)) * 0.05, 1e-12)
    indices, properties = find_peaks(corrected, prominence=prominence)
    if len(indices) == 0:
        raise ValueError("no positive peak found for XPS fitting")
    ranked = sorted(
        zip(indices.tolist(), properties.get("prominences", []).tolist()),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:max(1, min(12, int(max_peaks)))]
    half_window = x_span * 0.08
    for index, _ in ranked:
        center = float(xs[int(index)])
        ranges.append((max(float(xs[0]), center - half_window), min(float(xs[-1]), center + half_window)))
    return ranges


def _peak_area(x: np.ndarray, values: np.ndarray) -> float:
    trapz = getattr(np, "trapezoid", np.trapz)
    return float(max(0.0, trapz(values, x)))


def fit_xps_spectrum(
    x: Iterable[float],
    y: Iterable[float],
    *,
    coordinate_space: str,
    baseline_method: str = "shirley",
    baseline_parameter: float | None = None,
    component_ranges: list[list[float]] | None = None,
    peak_model: str = "pseudo_voigt",
    max_peaks: int = 6,
) -> dict[str, Any]:
    """Estimate XPS background, fit constrained components and return provenance."""
    xs_raw = np.asarray(list(x), dtype=float)
    ys_raw = np.asarray(list(y), dtype=float)
    finite = np.isfinite(xs_raw) & np.isfinite(ys_raw)
    xs_raw, ys_raw = xs_raw[finite], ys_raw[finite]
    order = np.argsort(xs_raw)
    xs, ys = xs_raw[order], ys_raw[order]
    if len(xs) < 9:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "need at least nine finite points for XPS fitting",
            "warnings": [],
        }
    if not str(coordinate_space or "").lower().startswith(("real", "x_real_")):
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "xps_deconvolution requires a calibrated binding-energy x axis",
            "warnings": ["像素横轴不能给出结合能、分裂或价态峰位置"],
        }
    model = str(peak_model or "pseudo_voigt").strip().lower()
    if model not in PEAK_MODELS:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "error": f"peak_model must be one of {sorted(PEAK_MODELS)}",
            "warnings": [],
        }
    try:
        baseline, baseline_meta = estimate_background(
            xs,
            ys,
            method=baseline_method,
            parameter=baseline_parameter,
        )
        corrected = ys - baseline
        ranges = _initial_ranges(xs, corrected, component_ranges, max_peaks)
    except Exception as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": f"{type(exc).__name__}: {exc}",
            "warnings": [],
        }

    x_span = max(float(xs[-1] - xs[0]), 1e-12)
    initial: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for low, high in ranges:
        mask = (xs >= low) & (xs <= high)
        if int(mask.sum()) < 2:
            return {
                "schema_version": SCHEMA_VERSION,
                "status": "insufficient_input",
                "error": f"component range [{low}, {high}] contains too few points",
                "warnings": [],
            }
        local_x = xs[mask]
        local_y = corrected[mask]
        center_index = int(np.argmax(local_y))
        center = float(local_x[center_index])
        amplitude = max(float(local_y[center_index]), 1e-9)
        width = max((high - low) / 5.0, x_span * 1e-5)
        initial.extend([amplitude, center, width])
        lower.extend([0.0, low, max(x_span * 1e-6, 1e-9)])
        upper.extend([np.inf, high, max(x_span * 0.25, (high - low))])
        if model == "pseudo_voigt":
            initial.append(0.5)
            lower.append(0.0)
            upper.append(1.0)
    initial.append(0.0)
    lower.append(-np.inf)
    upper.append(np.inf)

    stride = 3 if model in {"gaussian", "lorentzian"} else 4

    def unpack(parameters: np.ndarray):
        components = []
        offset = float(parameters[-1])
        for index in range(len(ranges)):
            base = index * stride
            amplitude = float(parameters[base])
            center = float(parameters[base + 1])
            width = float(parameters[base + 2])
            eta = 0.0 if model == "gaussian" else 1.0 if model == "lorentzian" else float(parameters[base + 3])
            components.append((amplitude, center, width, eta))
        return components, offset

    def evaluate(parameters: np.ndarray, target: np.ndarray) -> np.ndarray:
        components, offset = unpack(parameters)
        predicted = np.full_like(target, offset, dtype=float)
        for amplitude, center, width, eta in components:
            predicted += _profile_values(target, model, amplitude, center, width, eta)
        return predicted

    try:
        fitted = least_squares(
            lambda params: evaluate(params, xs) - corrected,
            np.asarray(initial, dtype=float),
            bounds=(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)),
            max_nfev=3000,
            x_scale="jac",
        )
    except Exception as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "error": f"least_squares_failed: {type(exc).__name__}: {exc}",
            "baseline": baseline_meta,
            "warnings": [],
        }

    components, offset = unpack(fitted.x)
    predicted_signal = evaluate(fitted.x, xs)
    fitted_total = baseline + offset + predicted_signal
    residual = ys - fitted_total
    total_variance = float(np.sum(np.square(ys - ys.mean())))
    r2 = 1.0 - float(np.sum(np.square(residual))) / max(total_variance, 1e-12)
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    trapz = getattr(np, "trapezoid", np.trapz)
    component_output = []
    areas = []
    for index, (amplitude, center, width, eta) in enumerate(components):
        values = _profile_values(xs, model, amplitude, center, width, eta)
        area = _peak_area(xs, values)
        fwhm = (
            2.354820045 * width
            if model == "gaussian"
            else 2.0 * width
            if model == "lorentzian"
            else eta * 2.0 * width + (1.0 - eta) * 2.354820045 * width
        )
        areas.append(area)
        component_output.append({
            "index": index + 1,
            "model": model,
            "center": round(center, 6),
            "amplitude": round(amplitude, 6),
            "fwhm": round(float(fwhm), 6),
            "eta_lorentzian": round(float(eta), 6),
            "area": round(float(area), 6),
            "initial_range": [round(ranges[index][0], 6), round(ranges[index][1], 6)],
        })
    total_area = float(sum(areas))
    for item, area in zip(component_output, areas):
        item["area_fraction"] = round(area / total_area, 6) if total_area > 0 else None

    warnings: list[str] = []
    if str(baseline_method).strip().lower() == "none":
        warnings.append("未扣基线；拟合峰面积和面积占比只作形状参考，不能作为价态或元素定量")
    elif str(baseline_method).strip().lower() == "tougaard":
        warnings.append("当前 Tougaard 为端点锚定的通用截面形状近似，不是完整散射截面反演")
    if coordinate_space != "real":
        warnings.append("Y 轴不是真实强度刻度；可查看相对峰形，不报告绝对峰面积")
    if r2 < 0.80:
        warnings.append("整体拟合 R² < 0.80，模型或峰数不足，需人工复核")
    if len(component_output) > 1:
        warnings.append("面积占比是数学拟合分量比例，不是自动价态比例或原子百分比")
    warnings.append("未给灵敏度因子/传输函数时，不能把拟合面积占比直接换算为原子百分比")

    quantitative_ready = bool(
        coordinate_space == "real"
        and str(baseline_method).strip().lower() not in {"", "none"}
        and r2 >= 0.80
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok" if quantitative_ready else "degraded",
        "method": "deterministic_background_and_constrained_multipeak_fit",
        "coordinate_space": coordinate_space,
        "baseline": baseline_meta,
        "peak_model": model,
        "components": component_output,
        "n_components": len(component_output),
        "baseline_offset": round(float(offset), 9),
        "total_fitted_area": round(total_area, 9),
        "fit_quality": {
            "r2": round(float(r2), 6),
            "rmse": round(rmse, 9),
            "success": bool(fitted.success),
            "nfev": int(fitted.nfev),
            "residual_area_above_fit": round(_peak_area(xs, np.maximum(residual, 0.0)), 9),
        },
        "quantitative_area_ready": quantitative_ready,
        "assumptions": [
            "峰形在拟合窗口内由所选 Gaussian/Lorentzian/pseudo-Voigt 近似",
            "每个分量中心被约束在给定或自动候选窗口内，振幅非负、宽度有上限",
        ],
        "warnings": warnings,
        "limitations": [
            "拟合分量比例不是氧化态/原子百分比；仍需化学约束、灵敏度因子和样品信息",
            "电荷校正、卫星峰、非弹性背景和仪器展宽未由图自动确定",
        ],
        "review_required": not quantitative_ready,
    }
