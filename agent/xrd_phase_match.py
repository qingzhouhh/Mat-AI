"""Match observed XRD peak positions against the reviewed local CIF phase library.

##20261220 qing.zhou [PROJECT-ONLY] [SCIENTIFIC-ANALYSIS]
Official MatCurvs does not perform phase identification.  The local codebase
computes ideal Cu-K alpha patterns with pymatgen only for CIF structures that
already passed local provenance/review.  Candidates are evidence, never an
unqualified identification claim.
"""
from __future__ import annotations

import math
import re
from typing import Any


SCHEMA_VERSION = "materials-agent/xrd-phase-match/v1"
DEFAULT_TOLERANCE_DEG = 0.35
TASK_DEFINITION = (
    "以真实标定的 2θ 峰位（可选相对强度、候选化学式和波长）为输入，"
    "比较本地已验证 CIF 的理想粉末参考谱，输出排序后的候选物相及其峰匹配证据。"
)


_PEAK_CUE_RE = re.compile(
    r"(?:2\s*[θΘ]|2\s*theta|two[-\s]?theta|实测(?:XRD|衍射)?峰位|"
    r"observed\s+peaks?|observed\s+2theta|XRD\s*(?:实测)?峰(?:位)?|"
    r"衍射峰(?:位)?|这些峰(?:位)?|上述峰(?:位)?|以下峰(?:位)?|"
    r"峰位|peak\s+positions?)",
    flags=re.IGNORECASE,
)
_SCREEN_INTENT_RE = re.compile(
    r"(?:筛查|筛选|匹配|候选物相|物相候选|哪些物相|哪种物相|对应.{0,8}物相|"
    r"本地库|已验证\s*CIF|local\s+CIF|match_xrd_phases|"
    r"phase\s+(?:screening|matching|identification)|identify\s+phases?)",
    flags=re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(?![A-Za-z0-9.])"
)
_NUMBER = r"\d+(?:\.\d+)?"
_ANGLE_UNIT = r"(?:°|度|º|deg(?:ree)?s?)?"
_RANGE_SPAN_RE = re.compile(
    rf"(?<![A-Za-z0-9.]){_NUMBER}\s*{_ANGLE_UNIT}\s*"
    rf"(?:-|–|—|~|～|至|到|\bto\b)\s*"
    rf"{_NUMBER}\s*{_ANGLE_UNIT}",
    flags=re.IGNORECASE,
)
_TECHNICAL_SPAN_RE = re.compile(
    r"(?:2\s*[θΘ]|2\s*theta|two[-\s]?theta|mp-[A-Za-z0-9]+|"
    r"Cu\s*K\S*|wavelength|波长|辐射源|"
    rf"{_NUMBER}\s*(?:Å|angstroms?|nm|eV|keV|%)|"
    rf"(?:FWHM|半峰宽)\s*[:：=]?\s*{_NUMBER}\s*{_ANGLE_UNIT})",
    flags=re.IGNORECASE,
)


def _span_overlaps(
    start: int,
    end: int,
    blocked: list[tuple[int, int]],
) -> bool:
    return any(start < block_end and end > block_start for block_start, block_end in blocked)


def _blocked_numeric_spans(text: str) -> list[tuple[int, int]]:
    """Return spans whose numbers are ranges or technical metadata, not peaks."""
    spans = [
        (match.start(), match.end())
        for pattern in (_RANGE_SPAN_RE, _TECHNICAL_SPAN_RE)
        for match in pattern.finditer(text)
    ]
    return sorted(spans)


def _numbers_in_segment(
    text: str,
    start: int,
    end: int,
    *,
    blocked: list[tuple[int, int]] | None = None,
    require_degree: bool = False,
) -> list[float]:
    blocked = blocked if blocked is not None else _blocked_numeric_spans(text)
    values: list[float] = []
    for match in _NUMBER_TOKEN_RE.finditer(text, start, end):
        if _span_overlaps(match.start(), match.end(), blocked):
            continue
        if require_degree:
            suffix = text[match.end():end]
            if not re.match(rf"\s*{_ANGLE_UNIT}", suffix, flags=re.IGNORECASE):
                continue
            matched_unit = re.match(
                rf"\s*{_ANGLE_UNIT}",
                suffix,
                flags=re.IGNORECASE,
            )
            if not matched_unit or not matched_unit.group(0).strip():
                continue
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        if 0.0 < value < 180.0:
            values.append(value)
    return values


def _observed_peaks_from_question(question: str) -> list[float]:
    """Parse an explicit observed 2θ peak list without grabbing unrelated numbers."""
    text = str(question or "")
    blocked = _blocked_numeric_spans(text)

    # Prefer the numeric list immediately associated with a peak cue.
    for cue in _PEAK_CUE_RE.finditer(text):
        tail = text[cue.end():]
        tail = re.split(
            r"[。；;\n]|(?:请|并|然后|用于|与本地|再|可|能否|是否)"
            r"(?:筛查|匹配|筛选|比较|识别|查找|判断)",
            tail,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        values = _numbers_in_segment(
            text,
            cue.end(),
            cue.end() + len(tail),
            blocked=blocked,
        )
        if len(values) >= 2:
            return values

        # Some phrasing places the list before the cue, for example
        # "20.8°, 26.6° 这些峰位 ...".  Limit the prefix to the current sentence.
        prefix_start = max(
            text.rfind(mark, 0, cue.start()) for mark in ("。", "；", ";", "\n")
        ) + 1
        values = _numbers_in_segment(
            text,
            prefix_start,
            cue.start(),
            blocked=blocked,
        )
        if len(values) >= 2:
            return values

    # Degree-marked values are unambiguous after excluding scan ranges and
    # wavelength/energy metadata, regardless of where the cue appears.
    degree_values = _numbers_in_segment(
        text,
        0,
        len(text),
        blocked=blocked,
        require_degree=True,
    )
    if len(degree_values) >= 2:
        return degree_values

    # Last-resort unmarked list (for example "20.8, 26.6, 36.5").
    values = _numbers_in_segment(
        text,
        0,
        len(text),
        blocked=blocked,
    )
    if len(values) >= 2 and any(value >= 10.0 for value in values):
        return values
    return []


def plan_local_xrd_match_request(question: str) -> dict[str, Any] | None:
    """Route explicit observed-peak requests to reviewed local CIF matching."""
    text = str(question or "")
    if not text or not _SCREEN_INTENT_RE.search(text):
        return None
    observed = _observed_peaks_from_question(text)
    if len(observed) < 2:
        return None
    args: dict[str, Any] = {"observed_peaks": observed}
    formula = re.search(
        r"(?:候选化学式|限定化学式|仅考虑|candidate_formula)\s*[:：=]?\s*"
        r"([A-Z][A-Za-z0-9.]*)",
        text,
        flags=re.IGNORECASE,
    )
    if formula:
        args["candidate_formula"] = formula.group(1)
    tolerance = re.search(
        r"(?:峰位?容差|peak_tolerance_deg|tolerance)\s*[:：=]?\s*"
        r"([0-9]+(?:\.[0-9]+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if tolerance:
        args["peak_tolerance_deg"] = float(tolerance.group(1))
    top_k = re.search(
        r"(?:前|top|返回|列出)\s*([0-9]+)\s*(?:个|条)?",
        text,
        flags=re.IGNORECASE,
    )
    if top_k:
        args["top_k"] = max(1, min(20, int(top_k.group(1))))
    return {"tool": "match_xrd_phases", "args": args}


def format_local_xrd_match_answer(envelope: dict[str, Any]) -> str:
    """Render candidate ranking with local-library and identification limits."""
    if envelope.get("status") == "error":
        error = envelope.get("error") or {}
        detail = error.get("detail") or error.get("message") or error.get("code")
        return (
            f"本地 XRD 候选物相匹配失败：{detail or '未知错误'}。"
            "[来源: match_xrd_phases]"
        )
    data = envelope.get("result") or {}
    if not isinstance(data, dict):
        return "本地 XRD 物相匹配未返回有效结果。[来源: match_xrd_phases]"
    if data.get("error"):
        return (
            f"本地 XRD 候选物相匹配失败：{data.get('error')}。"
            "[来源: match_xrd_phases]"
        )
    observed = data.get("observed_peaks") or []
    library = data.get("library_scope") or {}
    candidates = data.get("candidates") or []
    available = library.get("available_phase_count")
    scope = (
        f"仅比较本地已验证 CIF {available} 个"
        if available is not None
        else "仅比较本地已验证 CIF"
    )
    lines = [
        f"本地 XRD 候选物相筛查：使用 {len(observed)} 个观测峰位，{scope}；"
        "结果为候选排序，不是最终物相鉴定。"
    ]
    if data.get("candidate_formula_filter"):
        lines.append(f"候选化学式过滤：{data.get('candidate_formula_filter')}。")
    if not candidates:
        lines.append("本地库没有可用的匹配候选；零候选不代表样品无晶体相。")
    else:
        for item in candidates[:5]:
            coverage = (
                f"{item.get('matched_observed_count', 0)}/{len(observed)}"
            )
            strong = item.get("strong_reference_count", 0)
            strong_coverage = item.get("matched_strong_reference_count", 0)
            lines.append(
                f"{item.get('rank', '?')}. {item.get('formula')} "
                f"{item.get('phase') or ''}（phase_id={item.get('phase_id')}；"
                f"{item.get('candidate_label')}；"
                f"score={float(item.get('score') or 0.0):.3f}；观测峰覆盖 {coverage}；"
                f"强参考峰覆盖 {strong_coverage}/{strong}）"
            )
        if data.get("ambiguity_reason"):
            lines.append(
                f"歧义提示：{data.get('ambiguity_reason')}，需要结合原始谱和参考卡片复核。"
            )
    lines.append(
        "边界：参考峰来自理想 CIF 衍射，未包含真实峰宽、择优取向、应变、杂相和仪器展宽；"
        "未收录物相不会被自动发现，也不默认联网查询 Materials Project。"
        "[来源: match_xrd_phases]"
    )
    return "\n".join(lines)


def _normalize_observed_peaks(values: Any) -> tuple[list[float], list[dict[str, Any]]]:
    peaks: list[float] = []
    details: list[dict[str, Any]] = []
    for item in values or []:
        if isinstance(item, dict):
            raw = item.get("two_theta")
            if raw is None:
                raw = item.get("x")
            if raw is None:
                raw = item.get("position")
            intensity = item.get("relative_intensity", item.get("intensity"))
        else:
            raw = item
            intensity = None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or not 0.0 < value < 180.0:
            continue
        peaks.append(value)
        details.append({
            "two_theta_deg": round(value, 6),
            "relative_intensity": (
                round(float(intensity), 6)
                if isinstance(intensity, (int, float))
                else None
            ),
        })
    return sorted(peaks), details


def _pattern_peaks(
    structure: Any,
    *,
    low: float,
    high: float,
    wavelength: str,
) -> list[dict[str, Any]]:
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    calculator = XRDCalculator(wavelength=wavelength)
    pattern = calculator.get_pattern(
        structure,
        two_theta_range=(max(1.0, low), min(179.0, high)),
        scaled=True,
    )
    output: list[dict[str, Any]] = []
    for angle, intensity, d_hkl, groups in zip(
        pattern.x,
        pattern.y,
        pattern.d_hkls,
        pattern.hkls,
    ):
        reflection = groups[0] if groups else {}
        output.append({
            "two_theta_deg": float(angle),
            "intensity": float(intensity),
            "d_spacing_angstrom": float(d_hkl),
            "hkl": list(reflection.get("hkl") or []),
        })
    return output


def _best_match(value: float, references: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, float | None]:
    best = None
    best_error = None
    for reference in references:
        error = abs(float(reference["two_theta_deg"]) - value)
        if best_error is None or error < best_error:
            best = reference
            best_error = error
    return best, best_error


def _score_candidate(
    observed: list[float],
    reference_peaks: list[dict[str, Any]],
    *,
    tolerance_deg: float,
    min_relative_intensity: float,
) -> dict[str, Any]:
    observed_matches = []
    errors = []
    for position in observed:
        nearest, error = _best_match(position, reference_peaks)
        if nearest is not None and error is not None and error <= tolerance_deg:
            observed_matches.append({
                "observed_two_theta_deg": round(position, 6),
                "reference_two_theta_deg": round(float(nearest["two_theta_deg"]), 6),
                "abs_error_deg": round(float(error), 6),
                "reference_intensity": round(float(nearest["intensity"]), 3),
                "hkl": nearest.get("hkl") or [],
            })
            errors.append(float(error))

    max_intensity = max(
        (float(item.get("intensity") or 0.0) for item in reference_peaks),
        default=0.0,
    )
    strong_threshold = max(float(min_relative_intensity), max_intensity * 0.05)
    strong_reference = [
        item for item in reference_peaks
        if float(item.get("intensity") or 0.0) >= strong_threshold
    ]
    strong_matches = []
    for reference in strong_reference:
        reference_position = float(reference["two_theta_deg"])
        nearest_observed_value = min(
            observed,
            key=lambda value: abs(float(value) - reference_position),
            default=None,
        )
        error = (
            abs(float(nearest_observed_value) - reference_position)
            if nearest_observed_value is not None
            else None
        )
        if nearest_observed_value is not None and error is not None and error <= tolerance_deg:
            strong_matches.append({
                "reference_two_theta_deg": round(reference_position, 6),
                "observed_two_theta_deg": round(float(nearest_observed_value), 6),
                "abs_error_deg": round(float(error), 6),
                "reference_intensity": round(float(reference["intensity"]), 3),
                "hkl": reference.get("hkl") or [],
            })

    observed_coverage = len(observed_matches) / max(1, len(observed))
    reference_coverage = len(strong_matches) / max(1, len(strong_reference))
    mean_error = sum(errors) / len(errors) if errors else None
    accuracy = (
        math.exp(-float(mean_error) / max(tolerance_deg, 1e-9))
        if mean_error is not None else 0.0
    )
    score = 0.55 * observed_coverage + 0.35 * reference_coverage + 0.10 * accuracy
    return {
        "score": round(score, 6),
        "observed_coverage": round(observed_coverage, 6),
        "strong_reference_coverage": round(reference_coverage, 6),
        "matched_observed_count": len(observed_matches),
        "matched_strong_reference_count": len(strong_matches),
        "strong_reference_count": len(strong_reference),
        "mean_abs_position_error_deg": round(mean_error, 6) if mean_error is not None else None,
        "matched_pairs": observed_matches,
        "unmatched_strong_reference": [
            {
                "two_theta_deg": round(float(item["two_theta_deg"]), 6),
                "intensity": round(float(item["intensity"]), 3),
                "hkl": item.get("hkl") or [],
            }
            for item in strong_reference
            if not any(
                abs(float(item["two_theta_deg"]) - float(match["reference_two_theta_deg"])) < 1e-6
                for match in strong_matches
            )
        ][:10],
    }


def match_local_xrd_phases(
    observed_peaks: list[Any],
    *,
    candidate_formula: str | None = None,
    peak_tolerance_deg: float = DEFAULT_TOLERANCE_DEG,
    min_relative_intensity: float = 5.0,
    max_two_theta: float = 90.0,
    wavelength: str = "CuKa",
    top_k: int = 5,
) -> dict[str, Any]:
    """Rank reviewed local CIF phases by matched observed/reference peaks."""
    from agent.xrd_phase_db import (
        XRDPhaseError,
        canonical_formula,
        load_local_structure,
        load_phase_catalog,
    )

    observed, observed_detail = _normalize_observed_peaks(observed_peaks)
    if not observed:
        return {
            "schema_version": SCHEMA_VERSION,
            "task": "xrd_phase_candidate_screening",
            "task_definition": TASK_DEFINITION,
            "status": "insufficient_input",
            "identification_status": "insufficient_input",
            "final_identification": False,
            "error": "no_valid_observed_peaks",
            "message": "至少需要一个 0–180° 范围内的有效 2θ 峰位。",
            "observed_peaks": [],
            "candidates": [],
            "refusals": [{
                "code": "xrd_observed_peaks_missing",
                "message": "缺少可用的实验峰位，无法进行本地 CIF 物相匹配。",
                "blocking": True,
            }],
        }
    try:
        tolerance = float(peak_tolerance_deg)
    except (TypeError, ValueError):
        tolerance = DEFAULT_TOLERANCE_DEG
    tolerance = max(0.05, min(2.0, tolerance))

    formula_filter = None
    if candidate_formula:
        formula_filter = canonical_formula(candidate_formula)
        if formula_filter is None:
            return {
                "schema_version": SCHEMA_VERSION,
                    "task": "xrd_phase_candidate_screening",
                    "task_definition": TASK_DEFINITION,
                "status": "insufficient_input",
                    "identification_status": "insufficient_input",
                    "final_identification": False,
                "error": "invalid_candidate_formula",
                "message": "candidate_formula 无法规范化。",
                "observed_peaks": observed_detail,
                "candidates": [],
            }

    catalog = load_phase_catalog()
    phases = []
    for entry in catalog.get("phases", []):
        if not entry.get("available") or not entry.get("cif_file"):
            continue
        if formula_filter and str(entry.get("formula")) != formula_filter:
            continue
        phases.append(entry)

    candidates: list[dict[str, Any]] = []
    evaluation_errors: list[dict[str, Any]] = []
    low = max(1.0, min(observed) - tolerance)
    high = min(179.0, max(max(observed) + tolerance, float(max_two_theta)))
    for entry in phases:
        try:
            structure, provenance = load_local_structure(entry)
            reference = _pattern_peaks(
                structure,
                low=low,
                high=high,
                wavelength=wavelength,
            )
            if not reference:
                raise ValueError("no_reference_peaks_in_observed_range")
            scoring = _score_candidate(
                observed,
                reference,
                tolerance_deg=tolerance,
                min_relative_intensity=float(min_relative_intensity),
            )
            candidates.append({
                "phase_id": entry.get("id") or entry.get("phase_id"),
                "formula": entry.get("formula") or structure.composition.reduced_formula,
                "phase": entry.get("phase"),
                "space_group": entry.get("space_group"),
                "reference_peak_count": len(reference),
                "provenance": provenance,
                **scoring,
            })
        except Exception as exc:
            evaluation_errors.append({
                "phase_id": entry.get("id") or entry.get("phase_id"),
                "formula": entry.get("formula"),
                "phase": entry.get("phase"),
                "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            })

    candidates.sort(
        key=lambda item: (
            -float(item.get("score") or 0.0),
            float(item.get("mean_abs_position_error_deg") or 999.0),
            str(item.get("phase_id") or ""),
        )
    )
    ranked = candidates[:max(1, min(20, int(top_k)))]
    for index, item in enumerate(ranked, 1):
        item["rank"] = index
        item["candidate_label"] = "候选物相（需人工确认）"
    margin = None
    if len(ranked) >= 2:
        margin = round(
            float(ranked[0]["score"]) - float(ranked[1]["score"]),
            6,
        )
    status = "ok"
    ambiguity = None
    if not ranked:
        status = "insufficient_input"
        ambiguity = "local_phase_library_has_no_candidate"
    elif float(ranked[0]["score"]) < 0.5 or (margin is not None and margin < 0.08):
        status = "needs_review"
        ambiguity = "low_score_or_close_candidates"

    library_limited = len(phases) < 10
    library_coverage_status = (
        "small_local_subset" if library_limited else "reviewed_local_subset"
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "task": "xrd_phase_candidate_screening",
        "task_definition": TASK_DEFINITION,
        "status": status,
        "identification_status": (
            "insufficient_input"
            if not ranked
            else "candidate_requires_confirmation"
        ),
        "final_identification": False,
        "output_semantics": {
            "result_type": "ranked_candidate_phases",
            "final_phase_identification": False,
            "candidate_requires_confirmation": True,
            "reason": (
                "当前只依据本地 CIF 的理想粉末峰位进行候选排序；"
                "不是完整实验物相鉴定或定量相分析。"
            ),
        },
        "observed_peaks": observed_detail,
        "candidate_formula_filter": formula_filter,
        "peak_tolerance_deg": tolerance,
        "wavelength": "Cu Kα (1.5406 Å)" if wavelength == "CuKa" else wavelength,
        "library_scope": {
            "catalog_id": catalog.get("catalog_id"),
            "available_phase_count": len(phases),
            "coverage_status": library_coverage_status,
            "note": "仅比较本地已验证 CIF；未收录相不会被自动发现，也不默认查询 Materials Project。",
        },
        "candidates": ranked,
        "top_candidate": ranked[0] if ranked else None,
        "top_score_margin": margin,
        "ambiguity_reason": ambiguity,
        "evaluation_errors": evaluation_errors,
        "refusals": [
            {
                "code": "xrd_phase_identification_not_unique",
                "message": "匹配分数只表示与本地理想粉末峰位的一致性，不能代替实验物相鉴定。",
                "blocking": False,
            }
        ],
        "limitations": [
            "参考谱由理想晶体学 CIF 计算，未包含晶粒尺寸、应变、择优取向、仪器展宽和固溶体。",
            "本地库规模和收录范围有限；零候选不等于样品无晶体相。",
            "若需使用 Materials Project，必须由用户显式指定数据源与 material_id。",
        ],
        "confirmation_requirements": [
            "使用完整的实验峰表和参考卡片复核 top candidates，而不仅检查最强峰。",
            "确认 X 射线波长、零漂、择优取向、仪器展宽、背景和可能的杂相。",
            "定量相含量、晶胞和微应变需原始全谱及 Rietveld/Le Bail/Williamson-Hall 流程。",
        ],
        # Candidate ranking is useful evidence, but never a final phase
        # identification claim from a small local library.
        "review_required": True,
    }
