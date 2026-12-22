"""Chart-family-specific interpretation and deterministic question planning."""
# ##20261212 qing.zhou [OFFICIAL-DIFF] [PROJECT-ONLY]
# 官方 MatCurvs 只负责数据抽取；图型推理、QuestionPlanner、d-spacing、
# Raman D/G 和 EIS/GCD 指标是本项目新增的确定性分析层。
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


# ##20261215 qing.zhou [PROJECT-ONLY] [HARD-PATH]
# 图型不能由用户提问强行决定：用户说“提取 XRD”时，PDF 中的 DOS/GCD 依然是
# DOS/GCD。先看 OCR technique 与当前位置的轴标题，再看 caption；用户问题只
# 在没有图像证据的独立图片场景作为低置信兜底。
_TWO_THETA_AXIS_RE = re.compile(
    r"(?:2\s*[-‐–—]?\s*(?:theta|tieta|θ)"
    r"|\btwo\s+theta\b"
    r"|(?<!\d)20\s*(?:[\(\[/]\s*)?"
    r"(?:°|deg(?:ree)?s?\.?|u?egree)\s*[\)\]]?)",
    re.I,
)

_CHART_FAMILY_RULES: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    ("XRD", (
        re.compile(r"\bxrd\b|x-ray\s+diffraction|x‐?ray\s+diffraction", re.I),
        re.compile(r"powder\s+diffraction|jcpds|icdd|\bicsd\b", re.I),
        _TWO_THETA_AXIS_RE,
    )),
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # FTIR 只靠透射率/吸光度/红外等语义判断，不再仅凭 Wavenumber 下结论。
    # Raman 与 FTIR 可以共用 cm^-1，必须再结合 D/G、峰形和纵轴含义区分。
    ("FTIR", (
        re.compile(r"\bftir\b|infr[ae]red\s+spectr|红外(?:光谱|吸收)?", re.I),
        re.compile(
            r"transmittance|transmission\s+spectr|absorbance"
            r"|absorption\s+(?:band|peak|spectrum)",
            re.I,
        ),
    )),
    ("Raman", (
        re.compile(r"\braman\b|raman\s+shift", re.I),
        re.compile(
            r"\bd\s*band\b|\bg\s*band\b|raman\s+d/g"
            r"|i_?d\s*/\s*i_?g|\bd\s*/\s*g\b",
            re.I,
        ),
    )),
    ("XPS", (
        re.compile(r"\bxps\b|x-ray\s+photoelectron", re.I),
        re.compile(r"binding\s+energy|photoelectron\s+spectroscop", re.I),
    )),
    ("XAFS", (
        re.compile(
            r"\b(?:xafs|xas|xanes|exafs)\b"
            r"|x[-\s]*ray\s+absorption"
            r"|normalized\s+(?:absorption|absorbance)"
            r"|absorption\s+(?:edge|coefficient)",
            re.I,
        ),
    )),
    ("EIS", (
        re.compile(r"\beis\b|electrochemical\s+impedance|impedance\s+spectroscop", re.I),
        re.compile(
            r"nyquist|\bz\s*(?:real|imag|re|im)\b"
            r"|\bz\s*['′]\s*\(?\s*ohm|\bz\s*['′]{2}\s*\(?\s*ohm"
            r"|\bohm\b|Ω",
            re.I,
        ),
    )),
    ("DOS", (
        re.compile(r"density\s+of\s+states?|density\s+of\s+state|\bdos\b|\bpdos\b", re.I),
    )),
    ("AdsorptionEnergy", (
        re.compile(r"adsorption\s+energ(?:y|ies)|adsorption\s+energy\s+of\s+each", re.I),
    )),
    ("EnergyProfile", (
        re.compile(r"energy\s+(?:profiles?|curves?)|reaction\s+coordinate|reaction\s+pathway", re.I),
    )),
    ("BandStructure", (
        re.compile(r"band\s+structures?|electronic\s+band|spin[-\s]?up|spin[-\s]?down", re.I),
    )),
    ("Cycling", (
        re.compile(r"cycle\s+number|cycle\s+index|cycling\s+(?:performance|stability|test)|\bcycling\b", re.I),
        re.compile(r"capacity\s+retention|rate\s+capabilit", re.I),
    )),
    ("GCD", (
        re.compile(r"voltage\s+profiles?|voltage\s+plateaus?|calculated\s+voltage", re.I),
        re.compile(r"discharge\s+voltage|charge\s*/\s*discharge|\bgcd\b", re.I),
        re.compile(
            r"(?:potential|voltage).{0,48}(?:time|capacity)"
            r"|(?:time|capacity).{0,48}(?:potential|voltage)",
            re.I,
        ),
    )),
    ("CV", (
        re.compile(r"cyclic\s+voltamm|\bscan\s+rate\b|\bcv\b", re.I),
        re.compile(
            r"(?:potential|voltage).{0,36}current|current.{0,36}(?:potential|voltage)",
            re.I,
        ),
    )),
    ("UV-Vis", (
        re.compile(
            r"wavelength|reflectance|reflectivity|transmittance|transmission"
            r"|absorbance|uv[-\s]?vis",
            re.I,
        ),
    )),
)

_FAMILY_ALIASES = {
    "xrd": "XRD",
    "x-ray diffraction": "XRD",
    "raman": "Raman",
    "ftir": "FTIR",
    "infrared": "FTIR",
    "xps": "XPS",
    "xas": "XAFS",
    "xafs": "XAFS",
    "xanes": "XAFS",
    "exafs": "XAFS",
    "eis": "EIS",
    "impedance": "EIS",
    "dos": "DOS",
    "density of states": "DOS",
    "adsorptionenergy": "AdsorptionEnergy",
    "adsorption energy": "AdsorptionEnergy",
    "energyprofile": "EnergyProfile",
    "energy profile": "EnergyProfile",
    "energy curve": "EnergyProfile",
    "energy_curve": "EnergyProfile",
    "bandstructure": "BandStructure",
    "band structure": "BandStructure",
    "cycling": "Cycling",
    "gcd": "GCD",
    "voltage profile": "GCD",
    "cv": "CV",
    "uv-vis": "UV-Vis",
    "generic": "Generic",
    "chart": "Generic",
}


def normalize_chart_family(value: str | None) -> str:
    """Return a stable family key used by routing and summaries."""

    raw = str(value or "").strip()
    if not raw:
        return "Generic"
    return _FAMILY_ALIASES.get(raw.casefold(), _FAMILY_ALIASES.get(raw.lower(), raw))


def infer_chart_family_from_text(text: str) -> dict[str, Any]:
    """Detect every chart family explicitly supported by a text block.

    Compound captions often mention several families, for example a figure with
    rate capability, discharge voltage, EIS and band-structure panels. Returning
    the full list prevents the first keyword from being treated as the truth.
    """

    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    # ##20261219 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 波长轴上的 Transmittance/Reflectance 属于 UV-Vis/NIR 光学谱。
    # FTIR 规则会优先命中单独的 transmittance，因此这里先按“波长证据”
    # 解除歧义；显式 FTIR/红外语义仍优先，避免反向覆盖红外谱。
    wavelength_evidence = re.search(r"\bwavelength\b|波长", normalized, re.I)
    optical_evidence = re.search(
        r"\b(?:transmittance|transmission|reflectance|reflectivity|absorbance"
        r"|absorption|optical|uv[-\s]?vis)\b",
        normalized,
        re.I,
    )
    explicit_infrared = re.search(r"\bFTIR\b|\binfrared\b|红外", normalized, re.I)
    if wavelength_evidence and optical_evidence and not explicit_infrared:
        return {
            "family": "UV-Vis",
            "families": ["UV-Vis"],
            "confidence": 0.90,
            "evidence": [
                {"family": "UV-Vis", "term": wavelength_evidence.group(0)},
                {"family": "UV-Vis", "term": optical_evidence.group(0)},
            ],
        }
    matches: list[tuple[str, str]] = []
    if normalized:
        for family, patterns in _CHART_FAMILY_RULES:
            for pattern in patterns:
                match = pattern.search(normalized)
                if match:
                    matches.append((family, match.group(0)))
                    break
    families = list(dict.fromkeys(family for family, _ in matches))
    primary = families[0] if families else "Generic"
    confidence = 0.0
    if len(families) == 1:
        confidence = 0.88
    elif len(families) > 1:
        confidence = 0.78
    return {
        "family": primary,
        "families": families or ["Generic"],
        "confidence": confidence,
        "evidence": [
            {"family": family, "term": term}
            for family, term in matches
        ],
    }


def _semantic_text(semantics: dict[str, Any]) -> str:
    """拼接结构化的 OCR 语义，优先采用当前主图附近的局部轴标题。

    多 panel 裁剪图顶部可能残留相邻子图的 “2θ(degree)”；直接拼全部
    ``ocr_texts`` 会把这个噪声当成当前图型证据。结构化轴标题存在时只使用
    ``local_axis_titles``，没有轴标题的未知图才退回原始 OCR 文本兜底。
    """
    values: list[str] = []
    axis_titles = semantics.get("local_axis_titles")
    if axis_titles is None:
        axis_titles = semantics.get("axis_titles")
    values.extend(str(item) for item in axis_titles or [])
    for key in (
        "series_labels",
        "labels",
        "annotation_labels",
        "peak_labels",
        "orbital_labels",
        "miller_labels",
    ):
        values.extend(str(item) for item in semantics.get(key) or [])
    if not axis_titles:
        # 未知图没有可识别轴标题时，原始文本仍可作为低优先级补充证据。
        values.extend(str(item) for item in semantics.get("ocr_texts") or [])
    for item in semantics.get("phase_legend") or []:
        if isinstance(item, dict) and item.get("text"):
            values.append(str(item["text"]))
    return " ".join(values)


def _x_bounds_from_data(data: dict[str, Any]) -> tuple[float, float] | None:
    """从标定刻度或曲线统计中取得横轴范围，供图型几何兜底使用。"""
    calibration = data.get("calibration") or {}
    ticks = calibration.get("x_tick_range") or []
    try:
        if len(ticks) >= 2 and ticks[0] is not None and ticks[1] is not None:
            low, high = sorted((float(ticks[0]), float(ticks[1])))
            if math.isfinite(low) and math.isfinite(high) and high > low:
                return low, high
    except (TypeError, ValueError):
        pass

    lows: list[float] = []
    highs: list[float] = []
    for curve in data.get("curves") or []:
        if not isinstance(curve, dict):
            continue
        stats = curve.get("stats") or {}
        for key, pool in (("x_min", lows), ("x_max", highs)):
            value = stats.get(key) if isinstance(stats, dict) else None
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                pool.append(float(value))
        if lows and highs:
            continue
        points = (
            curve.get("x_real_y_pixel_points")
            or curve.get("real_points")
            or curve.get("pixel_points")
            or []
        )
        xs = [
            float(point[0])
            for point in points
            if isinstance(point, (list, tuple))
            and len(point) >= 2
            and isinstance(point[0], (int, float))
        ]
        if xs:
            lows.append(min(xs))
            highs.append(max(xs))
    if lows and highs:
        return min(lows), max(highs)
    return None


def _median_y_fraction_from_top(data: dict[str, Any]) -> float | None:
    """返回曲线中位高度相对绘图区顶部的位置，用于区分强度峰和透射谷。"""
    fractions: list[float] = []
    for curve in data.get("curves") or []:
        if not isinstance(curve, dict):
            continue
        points = (
            curve.get("x_real_y_pixel_points")
            or curve.get("pixel_points")
            or curve.get("real_points")
            or []
        )
        ys = [
            float(point[1])
            for point in points
            if isinstance(point, (list, tuple))
            and len(point) >= 2
            and isinstance(point[1], (int, float))
        ]
        if len(ys) < 4:
            continue
        low, high = min(ys), max(ys)
        span = high - low
        if span <= 1e-12:
            continue
        fractions.append((float(np.median(ys)) - low) / span)
    if not fractions:
        return None
    return float(np.median(fractions))


def _geometry_family_fallback(data: dict[str, Any]) -> dict[str, Any] | None:
    """在 OCR 只给出单位/坐标时，用稳定几何证据兜底常见图型。"""
    semantics = data.get("semantic_context") or {}
    unit = str(semantics.get("axis_unit") or "").strip().casefold()
    text = _semantic_text(semantics).casefold()
    bounds = _x_bounds_from_data(data)

    if unit in {"ohm", "ω"} or re.search(r"\bohm\b|ω|Ω", text, re.I):
        return {
            "family": "EIS",
            "families": ["EIS"],
            "confidence": 0.72,
            "evidence": [{"family": "EIS", "term": "axis_unit_ohm"}],
            "evidence_source": "axis_geometry",
        }
    if (
        unit in {"arcsec", "arc sec", "arc-second"}
        or re.search(r"\barc\s*sec|omega\s*\(", text, re.I)
    ):
        return {
            "family": "XRD",
            "families": ["XRD"],
            "confidence": 0.68,
            "evidence": [{"family": "XRD", "term": "rocking_curve_arcsec"}],
            "evidence_source": "axis_geometry",
        }
    if (
        unit in {"degree", "deg", "°"}
        or _TWO_THETA_AXIS_RE.search(text)
        or (
            len(semantics.get("miller_labels") or []) >= 2
            and bounds is not None
            and 5.0 <= bounds[0] <= 90.0
            and bounds[1] <= 100.0
        )
    ):
        return {
            "family": "XRD",
            "families": ["XRD"],
            "confidence": 0.72,
            "evidence": [{"family": "XRD", "term": "degree_axis"}],
            "evidence_source": "axis_geometry",
        }
    if "cm^-1" in unit or "cm-1" in unit:
        # 只有 wavenumber 单位时不能武断判 FTIR。结合像素方向：
        # Intensity 谱的基线通常靠下、峰向上；Transmittance 的基线靠上、谷向下。
        peak_positions: list[float] = []
        for item in data.get("peak_analysis") or []:
            if not isinstance(item, dict):
                continue
            for peak in item.get("peaks") or []:
                if not isinstance(peak, dict):
                    continue
                value = peak.get("peak_position") or peak.get("raman_shift_cm1")
                if isinstance(value, (int, float)):
                    peak_positions.append(float(value))
        baseline_fraction = _median_y_fraction_from_top(data)
        has_carbon_region = any(
            1200.0 <= value <= 1800.0 for value in peak_positions
        )
        if (
            bounds
            and bounds[1] >= 1500.0
            and has_carbon_region
            and (baseline_fraction is None or baseline_fraction >= 0.65)
        ):
            return {
                "family": "Raman",
                "families": ["Raman"],
                "confidence": 0.62,
                "evidence": [{
                    "family": "Raman",
                    "term": "wavenumber_unit+1200_1800_features",
                }],
                "evidence_source": "axis_geometry",
            }
        if (
            bounds
            and bounds[1] >= 1500.0
            and peak_positions
            and baseline_fraction is not None
            and baseline_fraction <= 0.58
        ):
            return {
                "family": "FTIR",
                "families": ["FTIR"],
                "confidence": 0.58,
                "evidence": [{
                    "family": "FTIR",
                    "term": "wavenumber_unit+top_baseline_transmittance",
                }],
                "evidence_source": "axis_geometry",
            }
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 波长轴配反射率/透过率是 UV-Vis/NIR 的稳定组合；仅在同时存在波长或
    # 光学纵轴语义时兜底，避免把任意 nm 尺度的粒径图误判成光谱。
    if (
        bounds
        and (unit in {"nm", "um", "µm", "μm"} or re.search(r"\bwavelength\b|波长", text, re.I))
        and re.search(r"reflectance|reflectivity|transmittance|transmission|absorbance|optical", text, re.I)
    ):
        return {
            "family": "UV-Vis",
            "families": ["UV-Vis"],
            "confidence": 0.74,
            "evidence": [{
                "family": "UV-Vis",
                "term": "wavelength_or_nm_axis+optical_y_semantics",
            }],
            "evidence_source": "axis_geometry",
        }
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 有些 XAFS 裁剪图只保留 Energy (eV) 与 normalized absorption；在缺少
    # XPS 轨道标注时，用单位与吸收语义兜底，避免落入 Generic。
    if (
        bounds
        and (unit == "ev" or "energy" in text)
        and re.search(r"normalized\s+(?:absorption|absorbance)|absorption\s+(?:edge|coefficient)", text, re.I)
        and not semantics.get("orbital_labels")
    ):
        return {
            "family": "XAFS",
            "families": ["XAFS"],
            "confidence": 0.68,
            "evidence": [{"family": "XAFS", "term": "ev_axis+absorption_semantics"}],
            "evidence_source": "axis_geometry",
        }
    if (
        bounds
        and bounds[1] <= 1600.0
        and bounds[0] >= -20.0
        and (unit == "ev" or "energy" in text)
        and semantics.get("orbital_labels")
    ):
        return {
            "family": "XPS",
            "families": ["XPS"],
            "confidence": 0.68,
            "evidence": [{"family": "XPS", "term": "orbital_labels+energy_range"}],
            "evidence_source": "axis_geometry",
        }
    return None


def infer_chart_family_details(
    data: dict[str, Any],
    question: str = "",
) -> dict[str, Any]:
    """Infer the chart family with provenance and without question leakage."""

    semantics = data.get("semantic_context") or {}
    technique = normalize_chart_family(semantics.get("technique"))
    direct_families = {
        "XRD",
        "Raman",
        "XPS",
        "FTIR",
        "UV-Vis",
        "EIS",
        "GCD",
        "CV",
        "Cycling",
        "XAFS",
        "EnergyProfile",
    }
    if technique in direct_families:
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # OCR 已给出 EIS/GCD/XAFS 等明确图型时直接采用；此前白名单过窄，
        # 使这些专业图型先被降成 Generic，再在问句里被随意猜成别的类型。
        return {
            "family": technique,
            "families": [technique],
            "confidence": 0.95,
            "evidence": [{"family": technique, "term": "ocr_technique"}],
            "evidence_source": "semantic_technique",
        }

    panel_text = _semantic_text(semantics)
    panel_info = infer_chart_family_from_text(panel_text)
    if panel_info["family"] != "Generic":
        return {**panel_info, "evidence_source": "panel_ocr"}

    miller_labels = semantics.get("miller_labels") or []
    caption_text = " ".join(part for part in (
        str(data.get("caption") or ""),
        panel_text,
    ) if part)
    caption_info = infer_chart_family_from_text(caption_text)
    if (
        caption_info["family"] == "Generic"
        and len(miller_labels) >= 2
        and re.search(r"intensity|counts|a\.?\s*u\.?", caption_text, re.I)
    ):
        caption_info = {
            "family": "XRD",
            "families": ["XRD"],
            "confidence": 0.82,
            "evidence": [{"family": "XRD", "term": "miller_labels+intensity_axis"}],
        }
    if caption_info["family"] != "Generic":
        return {**caption_info, "evidence_source": "caption"}

    # 最后一层仅使用横轴单位/峰区等可复核几何证据；它不读取文件名，也不
    # 根据用户希望看到什么图型来迎合。
    geometry_info = _geometry_family_fallback(data)
    if geometry_info is not None:
        return geometry_info

    # Standalone images may have no caption/OCR text. Only then may an explicit
    # user request provide a low-confidence family hint.
    if not caption_text and question:
        question_info = infer_chart_family_from_text(question)
        if question_info["family"] != "Generic":
            return {
                **question_info,
                "confidence": min(float(question_info["confidence"]), 0.6),
                "evidence_source": "question_fallback",
            }
    return {
        "family": "Generic",
        "families": ["Generic"],
        "confidence": 0.15,
        "evidence": [],
        "evidence_source": "none",
    }


def infer_chart_family(data: dict[str, Any], question: str = "") -> str:
    return str(infer_chart_family_details(data, question).get("family") or "Generic")


def _curve_points(data: dict[str, Any], index: int) -> np.ndarray:
    curves = data.get("curves") or []
    if index < 0 or index >= len(curves):
        return np.empty((0, 2), dtype=float)
    curve = curves[index]
    points = (
        curve.get("x_real_y_pixel_points")
        or curve.get("real_points")
        or curve.get("pixel_points")
        or []
    )
    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2:
        return np.empty((0, 2), dtype=float)
    return values[np.argsort(values[:, 0])]


def _series_items(data: dict[str, Any]) -> list[dict[str, Any]]:
    peak_analysis = data.get("peak_analysis") or []
    semantics = data.get("semantic_context") or {}
    legacy_labels = list(semantics.get("series_labels") or [])
    bindings = {
        int(item.get("curve_index") or 0): item
        for item in semantics.get("series_bindings") or []
        if isinstance(item, dict)
    }
    if peak_analysis:
        output = []
        for index, item in enumerate(peak_analysis):
            if not isinstance(item, dict):
                continue
            item = dict(item)
            curve_index = int(item.get("curve_index") or index + 1)
            binding = bindings.get(curve_index, {})
            if not item.get("series"):
                item["series"] = binding.get("series") or f"curve_{curve_index}"
            if (
                not bindings
                and len(legacy_labels) == len(peak_analysis)
            ):
                item["series"] = legacy_labels[index]
            if item.get("label_confidence") is None:
                item["label_confidence"] = binding.get(
                    "binding_confidence"
                )
            output.append(item)
        return output
    return [
        {
            "series": (
                bindings.get(index + 1, {}).get("series")
                or (
                    legacy_labels[index]
                    if index < len(legacy_labels)
                    else None
                )
                or f"curve_{index + 1}"
            ),
            "curve_index": index + 1,
            "label_confidence": bindings.get(index + 1, {}).get(
                "binding_confidence"
            ),
            "peaks": [],
        }
        for index in range(len(data.get("curves") or []))
    ]


def _interpolate_y(points: np.ndarray, x_query: float) -> float | None:
    if not len(points) or x_query < points[0, 0] or x_query > points[-1, 0]:
        return None
    return float(np.interp(x_query, points[:, 0], points[:, 1]))


def _main_peak_fwhm(
    points: np.ndarray,
    peak_position: float | None,
) -> tuple[float | None, float | None]:
    if len(points) < 8:
        return None, None
    x = points[:, 0]
    y = -points[:, 1]
    if peak_position is None:
        index = int(np.argmax(y))
    else:
        index = int(np.argmin(np.abs(x - peak_position)))
    peak_y = float(y[index])
    baseline = float(np.percentile(y, 10))
    half = baseline + (peak_y - baseline) * 0.5
    left = index
    while left > 0 and y[left] > half:
        left -= 1
    right = index
    while right < len(y) - 1 and y[right] > half:
        right += 1
    if right <= left:
        return None, peak_y
    return abs(float(x[right] - x[left])), peak_y


def _question_tasks(question: str) -> set[str]:
    lowered = question.lower()
    tasks = set()
    if re.search(r"\bx\s*[=:：为]\s*[-+]?\d+(?:\.\d+)?", question, re.I):
        tasks.add("y_at_x")
    if any(term in lowered for term in ("fwhm", "半高宽", "半峰宽")):
        tasks.add("fwhm")
    if any(term in lowered for term in ("峰位", "峰值", "主峰", "peak", "peaks")):
        tasks.add("peaks")
    if any(term in lowered for term in ("id/ig", "d/g", "d峰", "g峰")):
        tasks.add("raman_ratio")
    if any(term in lowered for term in ("截距", "高频", "rs")):
        tasks.add("eis_intercept")
    if any(term in lowered for term in ("振幅", "amplitude")):
        tasks.add("amplitude")
    if any(term in lowered for term in ("最大值", "最大值在哪", "argmax")):
        tasks.add("argmax")
    return tasks


def plan_questions(
    data: dict[str, Any],
    question: str,
) -> dict[str, Any]:
    tasks = _question_tasks(question)
    family = infer_chart_family(data, question)
    if family != "Raman":
        tasks.discard("raman_ratio")
    if family in {"EnergyProfile", "EIS"}:
        tasks.discard("peaks")
    if not tasks:
        return {"tasks": [], "answers": []}
    semantics = data.get("semantic_context") or {}
    unit = str(semantics.get("axis_unit") or "")
    coordinate_space = str(data.get("coordinate_space") or "")
    y_unit = (
        str(semantics.get("y_axis_unit") or "")
        if coordinate_space == "real"
        else "pixel-y"
    )
    series = _series_items(data)
    lowered = question.lower()
    selected_series = [
        item for item in series
        if str(item.get("series") or "").lower() in lowered
    ] or series
    x_match = re.search(
        r"\bx\s*[=:：为]\s*([-+]?\d+(?:\.\d+)?)",
        question,
        re.I,
    )
    x_query = float(x_match.group(1)) if x_match else None
    answers = []
    for item in selected_series:
        curve_index = int(item.get("curve_index") or 1) - 1
        points = _curve_points(data, curve_index)
        peaks = item.get("peaks") or []
        label = item.get("series") or f"curve_{curve_index + 1}"
        if "y_at_x" in tasks and x_query is not None:
            y_value = _interpolate_y(points, x_query)
            relative_intensity = None
            if y_value is not None and len(points):
                y_span = float(points[:, 1].max() - points[:, 1].min())
                relative_intensity = (
                    (float(points[:, 1].max()) - y_value) / y_span
                    if y_span > 0
                    else None
                )
            answers.append({
                "task": "y_at_x",
                "series": label,
                "x": x_query,
                "value": y_value,
                "unit": y_unit,
                "relative_intensity": relative_intensity,
            })
        if "peaks" in tasks:
            answers.append({
                "task": "peaks",
                "series": label,
                "value": [
                    peak.get("peak_position")
                    or peak.get("binding_energy_eV")
                    or peak.get("raman_shift_cm1")
                    for peak in peaks
                ],
                "unit": unit,
            })
        if "fwhm" in tasks:
            main_peak = max(
                peaks,
                key=lambda peak: float(
                    peak.get("relative_intensity") or 0
                ),
                default={},
            )
            width, peak_y = _main_peak_fwhm(
                points,
                main_peak.get("peak_position"),
            )
            answers.append({
                "task": "fwhm",
                "series": label,
                "value": width,
                "peak_y": peak_y,
                "unit": unit,
            })
        if "amplitude" in tasks and len(points):
            answers.append({
                "task": "amplitude",
                "series": label,
                "value": float(points[:, 1].max() - points[:, 1].min()),
                "unit": "pixel-y",
            })
        if "argmax" in tasks and len(points):
            index = int(np.argmax(-points[:, 1]))
            answers.append({
                "task": "argmax",
                "series": label,
                "value": float(points[index, 0]),
                "unit": unit,
            })
        if "eis_intercept" in tasks and len(points):
            answers.append({
                "task": "eis_high_freq_intercept",
                "series": label,
                "value": float(points[:, 0].min()),
                "unit": unit,
            })
        if "raman_ratio" in tasks and len(points):
            d_region = points[(points[:, 0] >= 1300) & (points[:, 0] <= 1400)]
            g_region = points[(points[:, 0] >= 1550) & (points[:, 0] <= 1650)]
            ratio = None
            if len(d_region) and len(g_region):
                d_peak = float((-d_region[:, 1]).max())
                g_peak = float((-g_region[:, 1]).max())
                ratio = d_peak / g_peak if g_peak else None
            answers.append({
                "task": "raman_id_ig_ratio",
                "series": label,
                "value": ratio,
                "unit": "ratio",
            })
    return {
        "tasks": sorted(tasks),
        "answers": answers,
    }


def analyze_chart(
    data: dict[str, Any],
    question: str = "",
) -> dict[str, Any]:
    family_info = infer_chart_family_details(data, question)
    family = str(family_info.get("family") or "Generic")
    analysis_contract = (
        data.get("analysis_contract")
        if isinstance(data.get("analysis_contract"), dict)
        else {}
    )
    contract_family = str(
        analysis_contract.get("analysis_type") or ""
    ).strip()
    # ##20261219 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Micrographs have no curve series.  Preserve their SEM contract family
    # instead of letting the curve-oriented chart classifier downgrade them
    # to Generic/insufficient_input.
    if family in {"Generic", "General"} and contract_family.upper() == "SEM":
        family = "SEM"
    semantics = data.get("semantic_context") or {}
    unit = str(
        semantics.get("axis_unit")
        or {
            "XPS": "eV",
            "Raman": "cm^-1",
            "FTIR": "cm^-1",
            "XRD": "degree",
        }.get(family, "")
    )
    series = _series_items(data)
    features: dict[str, Any] = {}
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 质量分数是所有图型共用的证据字段，不再只给 XPS/Raman/XRD/FTIR 生成。
    # 否则 Generic/EIS/CV 的回答引用了置信度，但 evidence 中找不到同值，
    # 数值溯源检查会把真实分数误判成无来源数字。
    calibration = data.get("calibration") or {}
    x_confidence = (calibration.get("x_quality") or {}).get("confidence")
    if x_confidence is None:
        x_confidence = calibration.get("calibration_confidence")
    curve_confidences = [
        float(item["confidence"])
        for item in data.get("curves", [])
        if item.get("confidence") is not None
    ]
    peak_confidences = [
        float(peak["detection_confidence"])
        for item in series
        for peak in item.get("peaks", [])
        if peak.get("detection_confidence") is not None
    ]
    features["quality_scores"] = {
        "x_axis_calibration": (
            round(float(x_confidence), 2)
            if x_confidence is not None else None
        ),
        "curve_tracking": (
            round(sum(curve_confidences) / len(curve_confidences), 2)
            if curve_confidences else None
        ),
        "peak_detection": (
            round(sum(peak_confidences) / len(peak_confidences), 2)
            if peak_confidences else None
        ),
    }
    if family in {"XPS", "Raman", "XRD", "FTIR", "UV-Vis"}:
        features["peak_series"] = series
        features["normalization_range"] = [0, 1]
        if family == "FTIR":
            # FTIR transmittance shows absorption bands as dips. Keep the
            # terminology distinct from Raman/XPS/upward intensity peaks.
            features["absorption_bands"] = [
                {
                    "series": item.get("series"),
                    "bands": item.get("peaks") or [],
                }
                for item in series
            ]
            features["analysis_mode"] = (
                "transmittance_absorption_bands"
                if str(semantics.get("figure_kind") or "")
                == "ftir_transmittance"
                else "absorbance_peaks"
            )
        if family == "UV-Vis":
            figure_kind = str(semantics.get("figure_kind") or "")
            features["analysis_mode"] = {
                "uv_vis_transmittance": "transmittance_minima",
                "uv_vis_reflectance": "reflectance_peaks_and_dips",
            }.get(figure_kind, "optical_features")
            if figure_kind == "uv_vis_transmittance":
                # Match FTIR's explicit band vocabulary. For transmittance,
                # a band minimum is the physically meaningful absorption
                # position; callers must not describe it as an upward peak.
                features["absorption_bands"] = [
                    {
                        "series": item.get("series"),
                        "bands": item.get("peaks") or [],
                    }
                    for item in series
                ]
            elif figure_kind == "uv_vis_reflectance":
                features["reflectance_extrema"] = [
                    {
                        "series": item.get("series"),
                        "extrema": item.get("peaks") or [],
                    }
                    for item in series
                ]
        if family == "XPS":
            # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # XPS survey/deconvolution are not automatically spin-orbit doublets.
            # Only high-resolution spectra with exactly two compatible peaks get
            # a candidate doublet assignment; it is never an oxidation-state
            # claim or a fitted 3:2 area ratio.
            figure_kind = str(semantics.get("figure_kind") or "")
            characterization_checks = data.get("characterization_checks") or {}
            features["xps_curve_roles"] = list(
                characterization_checks.get("xps_roles") or []
            )
            features["xps_spin_orbit_conflicts"] = list(
                characterization_checks.get("xps_spin_orbit_conflicts") or []
            )
            orbital = str(semantics.get("orbital") or "")
            orbital_match = re.match(
                r"^(?P<element>[A-Z][a-z]?)\s*"
                r"(?P<principal>\d)(?P<shell>[spdf])$",
                orbital.strip(),
                re.IGNORECASE,
            )
            doublets = []
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 两峰间距是独立的确定性派生量，即使当前规则不把它判成自旋轨道
            # 双峰，也必须进入证据；否则回答中的差值会被数值溯源器误报。
            two_peak_spacings = []
            for item in series:
                orb_peaks = sorted(
                    item.get("peaks") or [],
                    key=lambda peak: float(
                        peak.get("binding_energy_eV")
                        or peak.get("peak_position")
                        or 0.0
                    ),
                )
                if len(orb_peaks) != 2:
                    continue
                orb_values = [
                    float(
                        peak.get("binding_energy_eV")
                        or peak.get("peak_position")
                        or 0.0
                    )
                    for peak in orb_peaks
                ]
                if all(value > 0 for value in orb_values):
                    two_peak_spacings.append({
                        "series": item.get("series"),
                        "peak_spacing_eV": round(
                            orb_values[1] - orb_values[0],
                            4,
                        ),
                    })
            features["xps_peak_spacings"] = two_peak_spacings
            # Some cached/legacy payloads omit figure_kind while still carrying
            # a high-resolution orbital (for example Sn 3d).  Survey and
            # deconvolution are explicitly excluded; otherwise an orbital is
            # sufficient evidence to evaluate a two-peak candidate doublet.
            allow_doublet = (
                figure_kind == "xps_spectrum"
                or (not figure_kind and bool(orbital))
            )
            for item in (series if allow_doublet else []):
                peaks = sorted(
                    item.get("peaks") or [],
                    key=lambda peak: float(
                        peak.get("binding_energy_eV")
                        or peak.get("peak_position")
                        or 0.0
                    ),
                )
                if (
                    len(peaks) != 2
                    or not orbital_match
                    or orbital_match.group("shell").lower() not in {"p", "d", "f"}
                ):
                    continue
                positions = [
                    float(
                        peak.get("binding_energy_eV")
                        or peak.get("peak_position")
                    )
                    for peak in peaks
                ]
                element = orbital_match.group("element")
                principal = orbital_match.group("principal")
                shell = orbital_match.group("shell").lower()
                splitting = positions[1] - positions[0]
                plausible = (
                    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
                    # p 轨道分裂随原子序数显著增大：Si 2p 约 0.6 eV，
                    # Mn 2p 约 11–12 eV，Zn 2p 约 23 eV。旧上限 8.5 eV
                    # 会漏掉多数过渡金属 2p 双峰。
                    (shell == "p" and 0.2 <= splitting <= 26.0)
                    or (shell == "d" and 0.5 <= splitting <= 12.0)
                    or (shell == "f" and 3.0 <= splitting <= 22.0)
                )
                if not plausible:
                    continue
                candidate = None
                if (
                    element.casefold() == "sn"
                    and shell == "d"
                    and 7.6 <= splitting <= 9.0
                    and 486.0 <= positions[0] <= 487.8
                ):
                    candidate = "Sn(IV)/SnO2-like"
                elif (
                    element.casefold() == "ti"
                    and shell == "p"
                    and 4.5 <= splitting <= 6.8
                    and 454.0 <= positions[0] <= 461.0
                ):
                    candidate = "Ti 2p spin-orbit doublet compatible"
                low_subshell, high_subshell = {
                    "p": ("3/2", "1/2"),
                    "d": ("5/2", "3/2"),
                    "f": ("7/2", "5/2"),
                }[shell]
                doublets.append({
                    "series": item.get("series"),
                    "components": [
                        {
                            "assignment": f"{element} {principal}{shell}{low_subshell}",
                            "binding_energy_eV": round(positions[0], 3),
                        },
                        {
                            "assignment": f"{element} {principal}{shell}{high_subshell}",
                            "binding_energy_eV": round(positions[1], 3),
                        },
                    ],
                    "peak_spacing_eV": round(splitting, 4),
                    "oxidation_state_candidate": candidate,
                    "basis": "observed peak spacing only; candidate assignment, not a fitted area ratio",
                })
            features["xps_doublets"] = doublets
            features["figure_mode"] = figure_kind or "xps_spectrum"
            if figure_kind == "xps_deconvolution":
                features["deconvolution_roles"] = [
                    str(item.get("series") or "")
                    for item in series
                ]
                features["quantitative_claims"] = (
                    "not_computed_without_background_and_fit_metadata"
                )
        if family == "Raman":
            raman_metrics = []
            all_points = [
                _curve_points(data, int(item.get("curve_index") or 1) - 1)
                for item in series
            ]
            x_max = max(
                (
                    float(points[:, 0].max())
                    for points in all_points
                    if len(points)
                ),
                default=0.0,
            )
            dg_applicable = x_max >= 1500
            features["raman_dg_applicable"] = dg_applicable
            for item in series:
                if not dg_applicable:
                    continue
                peaks = item.get("peaks") or []
                points = _curve_points(
                    data,
                    int(item.get("curve_index") or 1) - 1,
                )
                d_peak = next(
                    (
                        peak for peak in peaks
                        if 1250 <= float(peak.get("peak_position") or 0) <= 1450
                    ),
                    None,
                )
                g_peak = next(
                    (
                        peak for peak in peaks
                        if 1500 <= float(peak.get("peak_position") or 0) <= 1700
                    ),
                    None,
                )
                if d_peak is None and len(points):
                    region = points[
                        (points[:, 0] >= 1250)
                        & (points[:, 0] <= 1450)
                    ]
                    if len(region):
                        index = int(np.argmin(region[:, 1]))
                        span = float(
                            points[:, 1].max() - points[:, 1].min()
                        )
                        d_peak = {
                            "peak_position": float(region[index, 0]),
                            "relative_intensity": (
                                (float(points[:, 1].max()) - float(region[index, 1]))
                                / span
                                if span > 0 else 0
                            ),
                            "_source": "band_maximum",
                        }
                if g_peak is None and len(points):
                    region = points[
                        (points[:, 0] >= 1500)
                        & (points[:, 0] <= 1700)
                    ]
                    if len(region):
                        index = int(np.argmin(region[:, 1]))
                        span = float(
                            points[:, 1].max() - points[:, 1].min()
                        )
                        g_peak = {
                            "peak_position": float(region[index, 0]),
                            "relative_intensity": (
                                (float(points[:, 1].max()) - float(region[index, 1]))
                                / span
                                if span > 0 else 0
                            ),
                            "_source": "band_maximum",
                        }
                ratio = None
                if d_peak and g_peak:
                    g_intensity = float(
                        g_peak.get("relative_intensity") or 0
                    )
                    if g_intensity:
                        ratio = (
                            float(d_peak.get("relative_intensity") or 0)
                            / g_intensity
                        )
                raman_metrics.append({
                    "series": item.get("series"),
                    "d_peak_cm1": (
                        d_peak.get("peak_position") if d_peak else None
                    ),
                    "g_peak_cm1": (
                        g_peak.get("peak_position") if g_peak else None
                    ),
                    "id_ig_relative": (
                        round(ratio, 4) if ratio is not None else None
                    ),
                    "d_source": (
                        d_peak.get("_source", "detected_peak")
                        if d_peak else None
                    ),
                    "g_source": (
                        g_peak.get("_source", "detected_peak")
                        if g_peak else None
                    ),
                })
            features["raman"] = raman_metrics
        if family == "XRD" and unit == "degree":
            wavelength_angstrom = 1.5406
            for item in series:
                for peak in item.get("peaks", []):
                    two_theta = float(peak.get("peak_position") or 0)
                    if two_theta <= 0:
                        continue
                    d_spacing = (
                        wavelength_angstrom
                        / (2 * math.sin(math.radians(two_theta / 2)))
                    )
                    peak["d_spacing_angstrom"] = round(d_spacing, 5)
    elif family == "EIS":
        features["eis"] = []
        eis_summary = data.get("eis_analysis") or {}
        eis_plot_type = str(eis_summary.get("plot_type") or "generic_eis")
        coordinate_space = str(
            eis_summary.get("coordinate_space")
            or data.get("coordinate_space")
            or "pixel"
        )
        x_real = bool(eis_summary.get("x_axis_real")) or coordinate_space in {
            "real", "x_real_y_pixel",
        }
        y_real = bool(eis_summary.get("y_axis_real")) or coordinate_space == "real"
        for index, item in enumerate(series):
            points = _curve_points(data, int(item.get("curve_index") or 1) - 1)
            if len(points):
                eis_item: dict[str, Any] = {
                    "series": item.get("series"),
                    "real_x_range": [
                        float(points[:, 0].min()),
                        float(points[:, 0].max()),
                    ],
                    "x_unit": (
                        "rad^0.5 S^-0.5"
                        if eis_plot_type == "warburg_linear"
                        else unit
                    ) if x_real else "pixel_x",
                    "y_unit": unit if y_real else "pixel_y",
                    "quantitative_ready": bool(x_real and y_real),
                }
                if eis_plot_type in {"nyquist", "generic_eis"}:
                    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
                    # 该值只是可见轨迹的最左端，不等于经等效电路拟合的 Rs。
                    # 显式附带可用性标记，避免 UI 把几何估计讲成定量结果。
                    eis_item.update({
                        "high_frequency_intercept": float(points[:, 0].min()),
                        "high_frequency_intercept_is_geometric_estimate": True,
                        "note": (
                            "最左端 x 值仅作高频起点的几何估计；"
                            "真实 Rs/Rct 需要双轴标定和等效电路拟合"
                        ),
                    })
                elif eis_plot_type == "warburg_linear":
                    eis_item["note"] = (
                        "Z′–ω^-0.5 线性图只描述可见几何斜率；"
                        "扩散系数还需拟合及温度、面积等参数"
                    )
                features["eis"].append(eis_item)
        feature_mode = (
            "warburg_linear_geometry_only"
            if eis_plot_type == "warburg_linear"
            else "nyquist_geometry_only"
            if eis_plot_type == "nyquist"
            else "eis_geometry_only"
        )
        features["eis_analysis_mode"] = feature_mode
        features["eis_plot_type"] = eis_plot_type
        features["spectral_peak_analysis"] = "not_applicable"
        features["eis_geometry_comparisons"] = list(
            eis_summary.get("geometry_comparisons") or []
        )
        features["eis_quantitative_limits"] = list(
            eis_summary.get("quantitative_limits") or []
        )
    elif family in {"CV", "GCD", "Cycling", "UV-Vis", "EnergyProfile"}:
        features["curve_metrics"] = []
        coordinate_space = str(
            (
                (data.get("curves") or [{}])[0].get("coordinate_space")
                if data.get("curves")
                else None
            )
            or data.get("coordinate_space")
            or "pixel"
        )
        for item in series:
            points = _curve_points(data, int(item.get("curve_index") or 1) - 1)
            if not len(points):
                continue
            features["curve_metrics"].append({
                "series": item.get("series"),
                "x_range": [float(points[:, 0].min()), float(points[:, 0].max())],
                "y_range": [float(points[:, 1].min()), float(points[:, 1].max())],
                "x_at_highest_curve_point": float(
                    points[int(np.argmin(points[:, 1])), 0]
                ),
                "x_at_lowest_curve_point": float(
                    points[int(np.argmax(points[:, 1])), 0]
                ),
                "coordinate_space": coordinate_space,
                "unit": unit,
            })
    else:
        features["series"] = [
            {
                "series": item.get("series"),
                "peaks": item.get("peaks") or [],
            }
            for item in series
        ]
    if family == "SEM":
        from .research_readiness import assess_analysis_contract

        research_readiness = (
            data.get("research_readiness")
            or analysis_contract.get("research_readiness")
            or assess_analysis_contract(analysis_contract, family="SEM")
        )
    else:
        from .research_readiness import assess_extraction_result

        research_readiness = assess_extraction_result(
            data,
            family=family,
            envelope_status=str(data.get("status") or ""),
        )
    # ##20261220 qing.zhou [PROJECT-ONLY] [MODULARIZATION]
    # Family-specific input requirements, computed metrics, refusal conditions
    # and limitations live in agent/analyzers/.  Legacy flat feature keys stay
    # unchanged for backward compatibility with existing Web/CLI consumers.
    from .analyzers import analyze_family_profile

    analysis_profile = analyze_family_profile(
        family=family,
        data=data,
        features=features,
        semantics=semantics,
        calibration=calibration,
        series=series,
        unit=unit,
        readiness=research_readiness,
        family_info=family_info,
    )
    return {
        "chart_family": family,
        "chart_families": family_info.get("families") or [family],
        "family_confidence": family_info.get("confidence"),
        "family_evidence": family_info.get("evidence") or [],
        "family_evidence_source": family_info.get("evidence_source"),
        "axis_unit": unit,
        "series": [item.get("series") for item in series],
        "features": features,
        "question_plan": plan_questions(data, question),
        "analysis_profile": analysis_profile,
        "research_readiness": research_readiness,
        "caveat": (
            "ChartAnalyzer metrics are deterministic from extracted coordinates; "
            "they do not infer unobserved material mechanisms."
        ),
    }
