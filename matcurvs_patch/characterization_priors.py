"""材料表征的确定性先验规则（供提取链路与 Agent 展示共用）。

本模块不调用任何大模型，只把可复核、可回归测试的领域规则独立出来：
XPS 背景/样品谱角色、自旋–轨道标注顺序，以及 EIS Nyquist 图的定量边界。
这样 MatCurvs 适配器和 Agent 不再各自维护一套互相矛盾的判断。
"""
# ##20261217 qing.zhou [PROJECT-ONLY] [CHARACTERIZATION-PRIOR]
from __future__ import annotations

import re
from typing import Any

import numpy as np

_POINT_KEYS = (
    "x_real_y_pixel_points",
    "real_points",
    "pixel_points",
    "pixel_coordinates",
    "points",
)

_SUBSCRIPT_TRANSLATION = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4",
})

# ##20261217 qing.zhou [PROJECT-ONLY] [CHARACTERIZATION-PRIOR]
# 用完整元素周期表约束 OCR 轨道解析，避免把普通材料式或图例误认成 XPS。
_ELEMENTS = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg",
    "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
    "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
    "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
    "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md",
    "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
})

# 常见 OCR 会把斜杠丢掉或把下标拆开，例如 Fe2p_{1/2} -> Fe2P12、
# Fe2p_{3/2} -> Fe2P312。这里只接受自旋-轨道允许的 j 值，降低误判风险。
_J_ALIASES = {
    "12": "1/2",
    "112": "1/2",
    "1/2": "1/2",
    "32": "3/2",
    "312": "3/2",
    "3/2": "3/2",
    "52": "5/2",
    "5/2": "5/2",
    "72": "7/2",
    "7/2": "7/2",
}
_ALLOWED_J = {
    "s": frozenset(),
    "p": frozenset({"1/2", "3/2"}),
    "d": frozenset({"3/2", "5/2"}),
    "f": frozenset({"5/2", "7/2"}),
}
_J_RANK = {"1/2": 0.5, "3/2": 1.5, "5/2": 2.5, "7/2": 3.5}


def _curve_points(curve: dict[str, Any]) -> np.ndarray:
    """Return finite xy points in the first populated coordinate convention."""
    raw: Any = []
    for key in _POINT_KEYS:
        value = curve.get(key)
        if isinstance(value, (list, tuple)) and value:
            raw = value
            break
    values: list[list[float]] = []
    for point in raw or []:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            values.append([x, y])
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] < 2:
        return np.empty((0, 2), dtype=float)
    return array


def parse_xps_orbital(text: str) -> dict[str, Any] | None:
    """解析常见 XPS 轨道标注，兼容 LaTeX、Unicode 下标和 OCR 压缩写法。

    例如 ``C1s``、``Fe 2p1/2``、``Fe2p_{3/2}``、``Fe2P12``、
    ``Fe2P312``。没有分隔符且没有 j 后缀的 ``Fe2P`` 会按材料式拒绝，
    避免把磷化物误判为 Fe 2p 轨道。
    """
    original = str(text or "").strip()
    if not original:
        return None
    normalized = original.translate(_SUBSCRIPT_TRANSLATION)
    normalized = normalized.replace("−", "-").replace("–", "-")
    normalized = re.sub(r"\\(?:mathrm|text|rm|mathdefault)\b", "", normalized)
    had_layout_separator = bool(re.search(r"[\s${}_]", normalized))
    compact = re.sub(r"[\s${}_{}\\]", "", normalized)
    if compact.startswith("01") and len(compact) >= 3 and compact[2].lower() == "s":
        compact = "O" + compact[1:]
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旧实现把“有/无 j 后缀”拆成两个正则分支；第二条分支没有 group(4)，
    # 遇到 C1s、Fe2P 这类无后缀文本时会在读取后缀处抛出 IndexError。
    # 统一使用一个可选分组，既兼容两类输入，也消除这个解析缺陷。
    match = re.fullmatch(
        r"([A-Za-z]{1,2})(\d)([spdfSPDF])(\d{1,3}(?:/\d)?)?",
        compact,
    )
    if not match:
        return None
    raw_element = match.group(1)
    element = raw_element[0].upper() + raw_element[1:].lower()
    if element not in _ELEMENTS:
        return None
    principal = str(match.group(2))
    raw_shell = str(match.group(3))
    shell = raw_shell.lower()
    raw_suffix = str(match.group(4) or "")
    # Fe2P 是常见磷化物材料式；若没有空白/分隔符、没有 j 后缀，而且 P 是
    # 大写，则不能仅凭同名模式把它提升成 Fe 2p 轨道。
    if (
        not raw_suffix
        and raw_shell.isupper()
        and not had_layout_separator
    ):
        return None
    j_value = _J_ALIASES.get(raw_suffix) if raw_suffix else ""
    if raw_suffix and not j_value:
        return None
    if j_value and j_value not in _ALLOWED_J[shell]:
        return None
    canonical = f"{element} {principal}{shell}{j_value}"
    return {
        "element": element,
        "principal": principal,
        "shell": shell,
        "j": j_value or None,
        "j_rank": _J_RANK.get(j_value),
        "key": (element.casefold(), f"{principal}{shell}"),
        "base_orbital": f"{element} {principal}{shell}",
        "canonical": canonical,
        "raw_text": original,
    }


def _curve_structure(curve: dict[str, Any]) -> dict[str, Any] | None:
    """Measure monotonicity and visible local peaks for role classification."""
    points = _curve_points(curve)
    if len(points) < 8:
        return None
    points = points[np.argsort(points[:, 0])]
    y = points[:, 1].astype(float)
    n = len(y)
    coordinate_space = str(curve.get("coordinate_space") or "")
    # 像素 y 向下增大，因此光谱强度是 -y；真实强度坐标系则直接使用 y。
    intensity = y if coordinate_space == "real" else -y
    window = min(15, n if n % 2 else n - 1)
    smooth = intensity
    try:
        from scipy.signal import find_peaks, savgol_filter

        if window >= 5:
            smooth = savgol_filter(intensity, window, 2)
        amplitude = max(float(np.ptp(smooth)), 1e-9)
        distance = max(3, min(20, n // 40))
        peak_indices, props = find_peaks(
            smooth,
            prominence=0.06 * amplitude,
            distance=distance,
        )
        raw_prominences = props.get("prominences")
        if raw_prominences is None:
            raw_prominences = []
        prominences = [
            float(value) / amplitude
            for value in raw_prominences
        ]
    except Exception:
        amplitude = max(float(np.ptp(smooth)), 1e-9)
        peak_indices = np.asarray([], dtype=int)
        prominences = []
    differences = np.diff(smooth)
    tolerance = max(0.003 * amplitude, 0.25)
    directions = np.sign(np.where(np.abs(differences) > tolerance, differences, 0.0))
    nonzero = directions[directions != 0]
    if len(nonzero):
        monotonic_ratio = max(
            float(np.mean(nonzero > 0)),
            float(np.mean(nonzero < 0)),
        )
        reversal_count = int(np.sum(nonzero[1:] != nonzero[:-1]))
    else:
        monotonic_ratio = 1.0
        reversal_count = 0
    noise_ratio = float(np.median(np.abs(intensity - smooth)) / amplitude)
    return {
        "point_count": n,
        "amplitude": amplitude,
        "peak_count": int(len(peak_indices)),
        "max_prominence": max(prominences, default=0.0),
        "monotonic_ratio": monotonic_ratio,
        "reversal_count": reversal_count,
        "noise_ratio": noise_ratio,
        "x_span": float(np.ptp(points[:, 0])),
    }


def classify_xps_curve_roles(
    curves: list[dict[str, Any]],
    *,
    figure_kind: str,
    technique: str,
) -> list[dict[str, Any]]:
    """Separate XPS sample spectra from smooth background/baseline traces.

    The threshold is based on curve geometry, not filenames or chemical names.
    A background trace is accepted only when it has no visible local peak,
    is nearly monotonic and another curve carries structure (or its explicit
    text label says background/baseline).
    """
    if technique != "XPS" or not curves:
        return []
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # XPS 分峰图的曲线标签已经是“总包络/拟合包络/拟合组分/基线”结构角色。
    # 这里把角色映射为稳定的 characterization_role，供寻峰、标签和导出合同
    # 共用；彩色组分不再被当成独立样品谱，基线/拟合包络不重复寻峰。
    if figure_kind == "xps_deconvolution":
        output: list[dict[str, Any]] = []
        for index, curve in enumerate(curves, start=1):
            label = str(curve.get("label") or "").strip()
            if not label:
                continue
            role = "unresolved"
            peak_applicable = True
            confidence = 0.82
            basis = "deconvolution_structural_label"
            if re.search(r"拟合包络", label, re.IGNORECASE):
                role = "fitted_envelope"
                peak_applicable = False
                confidence = 0.90
            elif re.search(r"总包络|实验谱|原始谱|实测谱|raw|envelope", label, re.I):
                role = "measured_envelope"
                confidence = 0.91
            elif re.search(r"拟合组分", label):
                role = "fitted_component"
                confidence = 0.88
            elif re.search(r"基线|背景|辅助线|辅助曲线|baseline|background", label, re.I):
                role = "background"
                peak_applicable = False
                confidence = 0.93
            output.append({
                "curve_index": index,
                "role": role,
                "role_label": label,
                "peak_applicable": peak_applicable,
                "role_confidence": confidence,
                "basis": basis,
            })
        return output
    if figure_kind != "xps_spectrum":
        return []
    observations: list[dict[str, Any] | None] = []
    for curve in curves:
        observations.append(_curve_structure(curve))
    spans = [item["x_span"] for item in observations if item and item["x_span"] > 0]
    max_span = max(spans, default=0.0)
    structured_count = sum(
        1 for item in observations
        if item is not None and item["peak_count"] >= 1
    )
    output: list[dict[str, Any]] = []
    for index, (curve, observation) in enumerate(
        zip(curves, observations),
        start=1,
    ):
        explicit_label = " ".join(str(value or "") for value in (
            curve.get("label"),
            curve.get("series"),
        ))
        explicit_background = bool(re.search(
            r"background|baseline|基线|背景|底底|辅助线",
            explicit_label,
            re.IGNORECASE,
        ))
        if observation is None:
            output.append({
                "curve_index": index,
                "role": "unresolved",
                "role_label": "待确认曲线",
                "peak_applicable": True,
                "role_confidence": 0.0,
                "basis": "insufficient_points",
            })
            continue
        span_fraction = (
            observation["x_span"] / max_span if max_span > 0 else 0.0
        )
        smooth_background = bool(
            observation["peak_count"] == 0
            and observation["monotonic_ratio"] >= 0.92
            and observation["reversal_count"] <= 2
            and observation["noise_ratio"] <= 0.03
            and span_fraction >= 0.45
            and (structured_count >= 1 or explicit_background)
        )
        if explicit_background or smooth_background:
            confidence = 0.76
            if observation["monotonic_ratio"] >= 0.97:
                confidence += 0.10
            if observation["peak_count"] == 0:
                confidence += 0.06
            if explicit_background:
                confidence += 0.04
            output.append({
                "curve_index": index,
                "role": "background",
                "role_label": "背景/基线",
                "peak_applicable": False,
                "role_confidence": round(min(0.96, confidence), 4),
                "basis": (
                    "explicit_background_label"
                    if explicit_background
                    else "smooth_monotonic_no_peak"
                ),
                "metrics": {
                    "peak_count": observation["peak_count"],
                    "monotonic_ratio": round(observation["monotonic_ratio"], 4),
                    "noise_ratio": round(observation["noise_ratio"], 5),
                    "x_span": round(observation["x_span"], 4),
                },
            })
            continue
        if observation["peak_count"] >= 1:
            confidence = min(
                0.95,
                0.62
                + 0.18 * min(1.0, observation["peak_count"] / 2)
                + 0.15 * min(1.0, observation["max_prominence"] / 0.30),
            )
            output.append({
                "curve_index": index,
                "role": "sample_spectrum",
                "role_label": "样品谱",
                "peak_applicable": True,
                "role_confidence": round(confidence, 4),
                "basis": "visible_local_peaks",
                "metrics": {
                    "peak_count": observation["peak_count"],
                    "monotonic_ratio": round(observation["monotonic_ratio"], 4),
                    "noise_ratio": round(observation["noise_ratio"], 5),
                    "x_span": round(observation["x_span"], 4),
                },
            })
            continue
        output.append({
            "curve_index": index,
            "role": "unresolved",
            "role_label": "待确认曲线",
            "peak_applicable": True,
            "role_confidence": 0.35,
            "basis": "no_confident_peak_or_background_evidence",
            "metrics": {
                "peak_count": observation["peak_count"],
                "monotonic_ratio": round(observation["monotonic_ratio"], 4),
                "noise_ratio": round(observation["noise_ratio"], 5),
                "x_span": round(observation["x_span"], 4),
            },
        })
    return output


def infer_x_axis_direction(calibration: dict[str, Any]) -> str | None:
    """Infer whether plotted x values increase or decrease left-to-right."""
    declared = str(calibration.get("x_direction") or "").strip().lower()
    if "increas" in declared:
        return "increasing"
    if "decreas" in declared:
        return "decreasing"
    ticks = (calibration.get("x") or {}).get("ticks") or []
    pairs: list[tuple[float, float]] = []
    for item in ticks:
        if not isinstance(item, dict):
            continue
        try:
            pairs.append((float(item["pixel"]), float(item["value"])))
        except (KeyError, TypeError, ValueError):
            continue
    if len(pairs) >= 2:
        pairs.sort(key=lambda pair: pair[0])
        delta = pairs[-1][1] - pairs[0][1]
        if abs(delta) > 1e-9:
            return "increasing" if delta > 0 else "decreasing"
    return None


def check_xps_spin_orbit_order(
    annotations: list[dict[str, Any]],
    calibration: dict[str, Any],
) -> list[dict[str, Any]]:
    """Flag OCR orbital annotations whose left/right order violates j ordering."""
    direction = infer_x_axis_direction(calibration)
    if direction is None:
        return []
    parsed_annotations: list[dict[str, Any]] = []
    for raw in annotations or []:
        if not isinstance(raw, dict):
            continue
        parsed = parse_xps_orbital(
            str(raw.get("canonical") or raw.get("text") or raw.get("raw_text") or "")
        )
        if not parsed or not parsed.get("j"):
            continue
        try:
            center_x = float(raw.get("center_x"))
        except (TypeError, ValueError):
            continue
        parsed_annotations.append({**parsed, **raw, "parsed": parsed, "center_x": center_x})
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in parsed_annotations:
        parsed = item["parsed"]
        groups.setdefault(
            (parsed["element"].casefold(), f"{parsed['principal']}{parsed['shell']}"),
            [],
        ).append(item)
    conflicts: list[dict[str, Any]] = []
    for group_items in groups.values():
        if len(group_items) < 2:
            continue
        ordered = sorted(group_items, key=lambda item: item["center_x"])
        if abs(ordered[-1]["center_x"] - ordered[0]["center_x"]) < 12.0:
            continue
        # x 从左到右递增时，左侧就是低结合能；递减轴则反过来。
        low_to_high = ordered if direction == "increasing" else list(reversed(ordered))
        j_ranks = [float(item["parsed"]["j_rank"]) for item in low_to_high]
        if j_ranks == sorted(j_ranks, reverse=True):
            continue
        expected = sorted(
            low_to_high,
            key=lambda item: float(item["parsed"]["j_rank"]),
            reverse=True,
        )
        parsed_low = low_to_high[0]["parsed"]
        parsed_high = low_to_high[-1]["parsed"]
        expected_low = expected[0]["parsed"]
        expected_high = expected[-1]["parsed"]
        conflicts.append({
            "code": "spin_orbit_label_order_conflict",
            "kind": "spin_orbit_label_order_conflict",
            "element": parsed_low["element"],
            "orbital": parsed_low["base_orbital"],
            "x_direction": direction,
            "observed_low_to_high_energy": [
                {
                    "canonical": item["parsed"]["canonical"],
                    "raw_text": item.get("raw_text") or item.get("text"),
                    "center_x": round(float(item["center_x"]), 2),
                }
                for item in low_to_high
            ],
            "expected_low_to_high_energy": [
                item["parsed"]["canonical"] for item in expected
            ],
            "message": (
                f"图内 {parsed_low['base_orbital']} 轨道标注与自旋–轨道顺序冲突："
                f"低结合能侧写作 {parsed_low['canonical']}，高结合能侧写作 "
                f"{parsed_high['canonical']}；通常低结合能侧应为 "
                f"{expected_low['canonical']}，高结合能侧应为 "
                f"{expected_high['canonical']}。系统保留原图 OCR，未自动改写，请复核。"
            ),
        })
    return conflicts


def summarize_eis_curves(
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
    *,
    axis_unit: str = "ohm",
    axis_titles: list[str] | None = None,
) -> dict[str, Any]:
    """汇总 EIS 曲线几何，并区分 Nyquist 图与 Warburg 线性图。"""
    axis_titles = [
        str(item).strip()
        for item in (axis_titles or [])
        if str(item).strip()
    ]
    joined_titles = " ".join(axis_titles).casefold()
    x_title = axis_titles[0].casefold() if axis_titles else ""
    y_title = axis_titles[1].casefold() if len(axis_titles) > 1 else ""
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # EIS 的后处理图既可能是 Nyquist（Z′–−Z″），也可能是由频率推导的
    # Warburg 线性图（Z′–ω^-0.5）。旧实现把所有 EIS 都写成 Nyquist，
    # 会把横轴单位误标成 ohm，并把斜率差异误写成界面弧/Rct。这里按
    # OCR 轴标题区分图型，不靠文件名或固定坐标。
    is_warburg_linear = bool(
        ("ω" in joined_titles or "omega" in joined_titles)
        and ("-0.5" in joined_titles or "0.5" in joined_titles or "warburg" in joined_titles)
    )
    is_nyquist = bool(
        ("z'" in x_title or "z′" in x_title)
        and ("z\"" in y_title or "z″" in y_title or "-z" in y_title)
    )
    plot_type = (
        "warburg_linear"
        if is_warburg_linear
        else "nyquist"
        if is_nyquist
        else "generic_eis"
    )
    x_unit_label = (
        "rad^0.5 S^-0.5"
        if plot_type == "warburg_linear"
        else axis_unit
    )
    coordinate_space = str(
        calibration.get("coordinate_space")
        or next(
            (
                str(curve.get("coordinate_space"))
                for curve in curves
                if curve.get("coordinate_space")
            ),
            "pixel",
        )
    )
    x_real = bool(
        coordinate_space in {"real", "x_real_y_pixel"}
        and (
            calibration.get("x_axis_calibrated")
            or calibration.get("calibrated")
            or coordinate_space == "real"
        )
    )
    y_real = bool(
        coordinate_space == "real"
        and calibration.get("y_axis_calibrated")
    )
    point_bearing_curves = [curve for curve in curves if len(_curve_points(curve))]
    marker_only_count = sum(
        1
        for curve in point_bearing_curves
        if str(curve.get("trace_kind") or "") == "marker_only"
    )
    marker_only = bool(
        point_bearing_curves
        and marker_only_count >= max(1, len(point_bearing_curves) // 2)
    )
    summaries: list[dict[str, Any]] = []
    x_ranges: list[list[float]] = []
    point_arrays: list[np.ndarray] = []
    series_names: list[str] = []
    for index, curve in enumerate(curves, start=1):
        points = _curve_points(curve)
        if not len(points):
            continue
        label = str(curve.get("label") or f"curve_{index}")
        xs = points[:, 0]
        ys = points[:, 1]
        x_range = [float(xs.min()), float(xs.max())]
        if x_real:
            x_ranges.append(x_range)
        point_arrays.append(points)
        series_names.append(label)
        summaries.append({
            "curve_index": index,
            "series": label,
            "point_count": int(len(points)),
            "x_range": [round(x_range[0], 4), round(x_range[1], 4)],
            "x_unit": x_unit_label if x_real else "pixel_x",
            "y_range": [round(float(ys.min()), 4), round(float(ys.max()), 4)],
            "y_unit": axis_unit if y_real else "pixel_y",
            "trace_kind": str(curve.get("trace_kind") or "continuous_curve"),
            "marker_count": (
                int(curve.get("marker_count") or len(points))
                if curve.get("trace_kind") == "marker_only"
                else None
            ),
            "spectral_peak_analysis": "not_applicable",
        })
    shared_x_range = None
    if len(x_ranges) >= 2:
        low = max(item[0] for item in x_ranges)
        high = min(item[1] for item in x_ranges)
        if high > low:
            shared_x_range = [round(low, 4), round(high, 4)]

    # ##20261217 qing.zhou [PROJECT-ONLY] [CHARACTERIZATION-PRIOR]
    # 不依赖固定颜色或文件名，只比较同一 x 区间内两条 Nyquist 轨迹的
    # 相对高低、低频斜率和交点。像素 y 轴同样保留方向信息（像素向下增大），
    # 因此可以给出“哪条弧更低/哪条尾部更陡”的定性关系，但不能冒充
    # 已拟合的 Rs/Rct/Warburg 数值。
    geometry_comparisons: list[dict[str, Any]] = []
    if x_real and len(point_arrays) >= 2 and not marker_only:
        for left in range(len(point_arrays)):
            for right in range(left + 1, len(point_arrays)):
                points_a = point_arrays[left]
                points_b = point_arrays[right]
                order_a = np.argsort(points_a[:, 0])
                order_b = np.argsort(points_b[:, 0])
                xs_a, ys_a = points_a[order_a, 0], points_a[order_a, 1]
                xs_b, ys_b = points_b[order_b, 0], points_b[order_b, 1]
                low = max(float(xs_a.min()), float(xs_b.min()))
                high = min(float(xs_a.max()), float(xs_b.max()))
                if high - low <= 1e-9:
                    continue
                grid = np.linspace(low, high, 160)
                interpolated_a = np.interp(grid, xs_a, ys_a)
                interpolated_b = np.interp(grid, xs_b, ys_b)
                # 统一成“数值越大概率越大”的绘图纵向量：像素 y 向下，
                # 因此取负；真实 -Z'' 坐标本身向上，直接使用。
                intensity_a = interpolated_a if y_real else -interpolated_a
                intensity_b = interpolated_b if y_real else -interpolated_b
                span = high - low
                mid_mask = (grid >= low + 0.15 * span) & (
                    grid <= low + 0.55 * span
                )
                tail_mask = grid >= low + 0.65 * span
                mid_a = float(np.median(intensity_a[mid_mask])) if mid_mask.any() else None
                mid_b = float(np.median(intensity_b[mid_mask])) if mid_mask.any() else None
                lower_mid = None
                if mid_a is not None and mid_b is not None and abs(mid_a - mid_b) > 1e-9:
                    lower_mid = (
                        series_names[left]
                        if mid_a < mid_b
                        else series_names[right]
                    )
                slope_a = slope_b = None
                steeper_tail = None
                if int(tail_mask.sum()) >= 4:
                    tail_x = grid[tail_mask]
                    slope_a = float(np.polyfit(tail_x, intensity_a[tail_mask], 1)[0])
                    slope_b = float(np.polyfit(tail_x, intensity_b[tail_mask], 1)[0])
                    if abs(slope_a - slope_b) > 1e-9:
                        steeper_tail = (
                            series_names[left]
                            if slope_a > slope_b
                            else series_names[right]
                        )
                diff = interpolated_a - interpolated_b
                raw_crossings: list[float] = []
                for index in range(len(grid) - 1):
                    d0, d1 = float(diff[index]), float(diff[index + 1])
                    if d0 == 0.0:
                        raw_crossings.append(float(grid[index]))
                    elif d0 * d1 < 0.0:
                        fraction = -d0 / (d1 - d0)
                        raw_crossings.append(float(
                            grid[index] + fraction * (grid[index + 1] - grid[index])
                        ))
                crossings: list[float] = []
                merge_gap = max(span * 0.04, 1e-6)
                for crossing in raw_crossings:
                    if not crossings or crossing - crossings[-1] > merge_gap:
                        crossings.append(crossing)
                geometry_comparisons.append({
                    "curves": [series_names[left], series_names[right]],
                    "shared_x_range": [round(low, 4), round(high, 4)],
                    "mid_band_x_range": [
                        round(low + 0.15 * span, 4),
                        round(low + 0.55 * span, 4),
                    ],
                    "lower_in_mid_band": lower_mid,
                    "steeper_low_frequency_tail": steeper_tail,
                    "approx_crossings_x": [
                        round(value, 3) for value in crossings[:5]
                    ],
                    "basis": (
                        "calibrated_y_geometry"
                        if y_real
                        else "pixel_y_direction_aware_geometry"
                    ),
                    "quantitative_claim": False,
                    "note": (
                        "仅比较同一 x 区间的相对高低、斜率和交点；"
                        "不等同于等效电路拟合的 Rs、Rct 或 Warburg 参数"
                    ),
                })
    quantitative_ready = bool(x_real and y_real)
    quantitative_limits: list[str] = []
    if marker_only:
        quantitative_limits.append(
            "离散 marker 图：只恢复 marker 中心，不把稀疏点强制连成连续轨迹，"
            "不报告 Rct、Rs、Warburg 参数或曲线交点"
        )
    if plot_type == "warburg_linear":
        quantitative_limits.append(
            "当前为 EIS 衍生 Warburg 线性图（x=ω^-0.5，y=Z′）；"
            "未做线性拟合与扩散系数换算，不能直接报告 D_Li⁺"
        )
    if not quantitative_ready:
        if not (plot_type == "warburg_linear" and x_real):
            quantitative_limits.extend([
                "当前只有 x 轴真实坐标，y 轴为像素坐标；不能可靠计算真实 Rs、Rct 或 Warburg 参数",
                "EIS 定量需双轴标定、频率/等效电路信息并进行拟合",
            ])
    return {
        "applicable": True,
        "figure_kind": "eis_spectrum",
        "plot_type": plot_type,
        "axis_titles": axis_titles,
        "trace_geometry": "marker_only" if marker_only else "continuous_curve",
        "curve_count": len(summaries),
        "coordinate_space": coordinate_space,
        "x_axis_real": x_real,
        "y_axis_real": y_real,
        "quantitative_ready": quantitative_ready,
        "spectral_peak_analysis": "not_applicable",
        "shared_x_range": shared_x_range,
        "curves": summaries,
        "geometry_comparisons": geometry_comparisons,
        "geometric_comparison_available": bool(
            x_real and len(point_arrays) >= 2 and not marker_only
        ),
        "quantitative_limits": quantitative_limits,
    }
