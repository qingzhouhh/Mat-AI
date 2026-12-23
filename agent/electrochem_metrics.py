"""Specialized EIS circuit fitting and branch-aware GCD calculations.

##20261220 qing.zhou [PROJECT-ONLY] [SCIENTIFIC-ANALYSIS]
Official MatCurvs returns curve coordinates only.  These deterministic helpers
make the required physical inputs, circuit assumptions and branch definitions
explicit, and refuse calculations when those inputs are absent.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from scipy.optimize import least_squares

from agent.numeric import trapezoid


EIS_SCHEMA_VERSION = "materials-agent/eis-circuit-fit/v1"
GCD_SCHEMA_VERSION = "materials-agent/gcd-branch-metrics/v1"
TIME_SCALES = {
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}
VOLTAGE_SCALES = {
    "v": 1.0,
    "volt": 1.0,
    "volts": 1.0,
    "mv": 1e-3,
    "millivolt": 1e-3,
    "millivolts": 1e-3,
}


def fit_randles_cpe(
    z_real: Iterable[float],
    z_imag: Iterable[float],
    frequency_hz: Iterable[float] | None,
) -> dict[str, Any]:
    """Fit a one-time-constant Randles circuit Rs + (Rct || CPE).

    Model: Z = Rs + 1 / (1/Rct + Q*(j*omega)^n).  This is a bounded candidate
    circuit, not a unique mechanism assignment.
    """
    real = np.asarray(list(z_real), dtype=float)
    imag_input = np.asarray(list(z_imag), dtype=float)
    if frequency_hz is None:
        return {
            "schema_version": EIS_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "eis_circuit_fit requires frequency_hz for every curve point",
            "model": "Rs + (Rct || CPE)",
            "circuit_fit_available": False,
        }
    frequency = np.asarray(list(frequency_hz), dtype=float)
    if not (len(real) == len(imag_input) == len(frequency)):
        return {
            "schema_version": EIS_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "z_real, z_imag and frequency_hz must have equal lengths",
            "model": "Rs + (Rct || CPE)",
        }
    finite = np.isfinite(real) & np.isfinite(imag_input) & np.isfinite(frequency)
    real, imag_input, frequency = real[finite], imag_input[finite], frequency[finite]
    if len(real) < 7 or float(frequency.min()) <= 0:
        return {
            "schema_version": EIS_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "eis_circuit_fit needs at least seven finite points with positive frequency",
            "model": "Rs + (Rct || CPE)",
        }
    order = np.argsort(frequency)
    real, imag_input, frequency = real[order], imag_input[order], frequency[order]
    # Many electrochemistry plots show -Z'' upward.  Convert to the complex
    # impedance convention Z'' < 0 for a capacitive arc unless the data already
    # use the negative convention.  Ignore zero-valued real-axis crossings when
    # deciding the sign convention.
    nonzero_imag = imag_input[np.abs(imag_input) > max(1e-12, float(np.ptp(imag_input)) * 1e-9)]
    if len(nonzero_imag) == 0:
        return {
            "schema_version": EIS_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "z_imag is constant; cannot determine the impedance sign convention",
            "model": "Rs + (Rct || CPE)",
            "circuit_fit_available": False,
        }
    sign = -1.0 if float(np.median(nonzero_imag)) > 0 else 1.0
    imag = sign * imag_input
    omega = 2.0 * np.pi * frequency
    x_span = max(float(np.ptp(real)), 1e-12)
    y_span = max(float(np.ptp(imag)), 1e-12)
    scale = max(x_span, y_span)

    def impedance(parameters: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
        rs, rct, q_value, exponent = parameters
        w = 2.0 * np.pi * frequencies
        z_cpe = 1.0 / (q_value * np.power(1j * w, exponent))
        z_parallel = 1.0 / (1.0 / rct + 1.0 / z_cpe)
        return rs + z_parallel

    rct0 = max(x_span, float(max(real)) * 0.2, 1e-6)
    max_real = max(float(np.max(np.abs(real))), 1.0)
    max_freq = max(float(np.max(frequency)), 1.0)
    q0 = max(1.0 / (rct0 * max_freq ** 0.8), 1e-12)
    initial = np.asarray([
        max(0.0, min(float(np.min(real)), max_real)),
        rct0,
        q0,
        0.8,
    ], dtype=float)
    lower = np.asarray([0.0, 1e-12, 1e-15, 0.30], dtype=float)
    upper = np.asarray([
        max_real * 20.0,
        max(max_real * 200.0, rct0 * 100.0),
        max(q0 * 1e6, 1.0),
        1.0,
    ], dtype=float)
    initial = np.minimum(np.maximum(initial, lower + 1e-12), upper - 1e-12)

    def residuals(parameters: np.ndarray) -> np.ndarray:
        predicted = impedance(parameters, frequency)
        return np.concatenate([
            (np.real(predicted) - real) / scale,
            (np.imag(predicted) - imag) / scale,
        ])

    try:
        fitted = least_squares(
            residuals,
            initial,
            bounds=(lower, upper),
            max_nfev=4000,
            x_scale="jac",
        )
    except Exception as exc:
        return {
            "schema_version": EIS_SCHEMA_VERSION,
            "status": "error",
            "error": f"least_squares_failed: {type(exc).__name__}: {exc}",
            "model": "Rs + (Rct || CPE)",
        }

    predicted = impedance(fitted.x, frequency)
    residual_real = np.real(predicted) - real
    residual_imag = np.imag(predicted) - imag
    rmse_normalized = float(np.sqrt(np.mean(np.square(residuals(fitted.x)))))
    ss_res = float(np.sum(np.square(residuals(fitted.x))))
    centered = np.concatenate([real - real.mean(), imag - imag.mean()]) / scale
    ss_tot = float(np.sum(np.square(centered)))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rs, rct, q_value, exponent = [float(value) for value in fitted.x]
    warnings = [
        "Randles-CPE 只是候选模型；需要结合频率范围、残差和物理一致性确认，不能自动证明唯一机理",
        "若包含扩散/多界面过程，单时间常数模型可能欠拟合，应另做 Warburg 或多 RC 模型对照",
    ]
    quality_ok = bool(
        fitted.success
        and r2 >= 0.90
        and math.isfinite(rs)
        and math.isfinite(rct)
        and math.isfinite(q_value)
        and math.isfinite(exponent)
        and 0.30 <= exponent <= 1.0
    )
    if not fitted.success:
        warnings.append("优化器未报告成功收敛，参数只能用于诊断")
    if r2 < 0.90:
        warnings.append("归一化复阻抗拟合 R² < 0.90，模型或数据质量需人工复核")
    return {
        "schema_version": EIS_SCHEMA_VERSION,
        "status": "ok" if quality_ok else "needs_review",
        "model": "Rs + (Rct || CPE)",
        "circuit_fit_available": True,
        "frequency_axis_used": True,
        "frequency_range_hz": [round(float(frequency.min()), 6), round(float(frequency.max()), 6)],
        "parameters": {
            "Rs_ohm": round(rs, 9),
            "Rct_ohm": round(rct, 9),
            "Q_CPE": round(q_value, 12),
            "Q_CPE_unit": "S*s^n",
            "n_CPE": round(exponent, 6),
        },
        "fit_quality": {
            "r2_complex": round(float(r2), 6),
            "rmse_normalized": round(rmse_normalized, 9),
            "success": bool(fitted.success),
            "nfev": int(fitted.nfev),
            "real_rmse_ohm": round(float(np.sqrt(np.mean(np.square(residual_real)))), 9),
            "imag_rmse_ohm": round(float(np.sqrt(np.mean(np.square(residual_imag)))), 9),
            "acceptance_thresholds": {
                "r2_complex_min": 0.90,
                "n_CPE_range": [0.30, 1.0],
                "optimizer_success_required": True,
            },
        },
        "sign_convention": "input -Z'' upward" if sign < 0 else "input Z'' negative upward",
        "assumptions": [
            "等效电路为一个串联电阻 Rs 与一个并联 Rct/CPE 单元串联",
            "频率单位为 Hz；CPE 阻抗 1/[Q*(j*omega)^n]",
            "阻抗实部与虚部等权归一化拟合",
        ],
        "warnings": warnings,
        "review_required": not quality_ok,
    }


def _branch_window(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    interval: list[float] | None,
    voltage_range: list[float] | None,
) -> np.ndarray:
    mask = np.ones_like(xs, dtype=bool)
    if interval is not None:
        low, high = sorted((float(interval[0]), float(interval[1])))
        mask &= (xs >= low) & (xs <= high)
    if voltage_range is not None:
        v_low, v_high = sorted((float(voltage_range[0]), float(voltage_range[1])))
        mask &= (ys >= v_low) & (ys <= v_high)
    return mask


def _segment_metrics(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    mask: np.ndarray,
    current: float,
    mass_g: float,
    time_scale: float,
    voltage_scale: float | None,
    branch: str,
) -> dict[str, Any]:
    selected_x = xs[mask]
    selected_y = ys[mask]
    if len(selected_x) < 2:
        raise ValueError(f"{branch} interval contains fewer than two points")
    duration_s = float(selected_x.max() - selected_x.min()) * time_scale
    capacity = abs(current) * duration_s / (3.6 * mass_g)
    energy = None
    if voltage_scale is not None:
        energy = abs(
            float(
                trapezoid(
                    selected_y * voltage_scale,
                    selected_x * time_scale,
                )
            )
            * current
        ) / (3.6 * mass_g)
    return {
        "branch": branch,
        "duration_s": round(duration_s, 6),
        "specific_capacity_mAh_g": round(capacity, 6),
        "energy_density_Wh_kg": round(energy, 6) if energy is not None else None,
        "n_points": int(len(selected_x)),
        "time_range": [round(float(selected_x.min()), 6), round(float(selected_x.max()), 6)],
    }


def calculate_gcd_branches(
    x: Iterable[float],
    y: Iterable[float],
    *,
    coordinate_space: str,
    current_a: float | None,
    sample_mass_g: float | None,
    time_unit: str | None,
    voltage_unit: str | None,
    branch: str = "both",
    voltage_range: list[float] | None = None,
    x_ranges: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Compute charge/discharge capacities and coulombic efficiency explicitly.

    ``branch=both`` requires two x intervals in order: [charge_interval,
    discharge_interval].  No automatic direction guess is made from the curve.
    """
    space = str(coordinate_space or "").lower()
    if not (space == "real" or space.startswith("x_real_")):
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "gcd branch metrics require calibrated real time x-axis",
        }
    missing = [
        name for name, value in (
            ("current_a", current_a),
            ("sample_mass_g", sample_mass_g),
            ("time_unit", time_unit),
        )
        if value is None or str(value).strip() == ""
    ]
    if missing:
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": f"gcd branch metrics require: {', '.join(missing)}",
            "missing": missing,
        }
    try:
        current = float(current_a)
        mass_g = float(sample_mass_g)
    except (TypeError, ValueError):
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "current_a and sample_mass_g must be numeric",
        }
    if current == 0 or mass_g <= 0:
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "current_a must be non-zero and sample_mass_g must be positive",
        }
    time_scale = TIME_SCALES.get(str(time_unit).strip().lower())
    if time_scale is None:
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "time_unit must be s, min or h",
        }
    voltage_scale = None
    if voltage_unit:
        voltage_scale = VOLTAGE_SCALES.get(str(voltage_unit).strip().lower())
        if voltage_scale is None:
            return {
                "schema_version": GCD_SCHEMA_VERSION,
                "status": "insufficient_input",
                "error": "voltage_unit must be V or mV",
            }
    xs_raw = np.asarray(list(x), dtype=float)
    ys_raw = np.asarray(list(y), dtype=float)
    finite = np.isfinite(xs_raw) & np.isfinite(ys_raw)
    xs_raw, ys_raw = xs_raw[finite], ys_raw[finite]
    order = np.argsort(xs_raw)
    xs, ys = xs_raw[order], ys_raw[order]
    if len(xs) < 2:
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "need at least two finite points",
        }
    normalized_branch = str(branch or "both").strip().lower()
    if normalized_branch not in {"charge", "discharge", "both"}:
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": "branch must be charge, discharge or both",
        }
    try:
        if normalized_branch == "both":
            if not x_ranges or len(x_ranges) != 2:
                return {
                    "schema_version": GCD_SCHEMA_VERSION,
                    "status": "insufficient_input",
                    "error": "branch=both requires exactly two x_ranges: [charge_interval, discharge_interval]",
                }
            charge_mask = _branch_window(xs, ys, interval=x_ranges[0], voltage_range=voltage_range)
            discharge_mask = _branch_window(xs, ys, interval=x_ranges[1], voltage_range=voltage_range)
            charge = _segment_metrics(
                xs, ys, mask=charge_mask, current=current, mass_g=mass_g,
                time_scale=time_scale, voltage_scale=voltage_scale, branch="charge",
            )
            discharge = _segment_metrics(
                xs, ys, mask=discharge_mask, current=current, mass_g=mass_g,
                time_scale=time_scale, voltage_scale=voltage_scale, branch="discharge",
            )
            ce = (
                discharge["specific_capacity_mAh_g"] / charge["specific_capacity_mAh_g"] * 100.0
                if charge["specific_capacity_mAh_g"] > 0 else None
            )
            energy_efficiency = None
            if charge.get("energy_density_Wh_kg") and discharge.get("energy_density_Wh_kg"):
                energy_efficiency = (
                    discharge["energy_density_Wh_kg"] / charge["energy_density_Wh_kg"] * 100.0
                )
            return {
                "schema_version": GCD_SCHEMA_VERSION,
                "status": "ok",
                "branch_scope": "explicit_charge_and_discharge_intervals",
                "charge": charge,
                "discharge": discharge,
                "coulombic_efficiency_percent": round(ce, 6) if ce is not None else None,
                "energy_efficiency_percent": round(energy_efficiency, 6) if energy_efficiency is not None else None,
                "assumptions": [
                    "x_ranges[0] 被显式视为充电区间，x_ranges[1] 被显式视为放电区间",
                    "恒流近似下 Q=IΔt/(3.6m)；库仑效率=Q_discharge/Q_charge×100%",
                ],
                "warnings": [
                    "未根据电压方向自动猜测充放电；区间方向由调用者负责",
                    "若电流非恒定或存在静置段，应改用原始电流积分",
                ],
                "review_required": False,
            }
        interval = x_ranges[0] if x_ranges and len(x_ranges) == 1 else None
        mask = _branch_window(xs, ys, interval=interval, voltage_range=voltage_range)
        selected = _segment_metrics(
            xs, ys, mask=mask, current=current, mass_g=mass_g,
            time_scale=time_scale, voltage_scale=voltage_scale,
            branch=normalized_branch,
        )
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "ok",
            "branch_scope": f"explicit_{normalized_branch}_interval",
            normalized_branch: selected,
            "coulombic_efficiency_percent": None,
            "assumptions": [
                f"按调用者指定的 {normalized_branch} 支路/区间积分",
                "恒流近似下 Q=IΔt/(3.6m)",
            ],
            "warnings": ["单支路结果不能单独计算库仑效率；需同时提供充电与放电区间"],
            "review_required": False,
        }
    except Exception as exc:
        return {
            "schema_version": GCD_SCHEMA_VERSION,
            "status": "insufficient_input",
            "error": f"{type(exc).__name__}: {exc}",
        }
