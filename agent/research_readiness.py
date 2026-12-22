"""Deterministic research-readiness triage for materials analysis results.

The score is intentionally *not* a scientific probability.  It answers a
small, practical question for a researcher: can this result be used as a
candidate quantitative input, does it need review first, is it only useful
for relative trends, or is the required input missing?
"""
# ##20261219 qing.zhou [PROJECT-ONLY] [HARD-PATH]
# MatCurvs and OpenCV can return coordinates even when a chart is not ready for
# quantitative research use.  This module turns the existing deterministic
# evidence into one explicit decision plus next actions, without asking an LLM
# to guess whether a number is trustworthy.
from __future__ import annotations

from typing import Any


SCHEMA_VERSION = "materials-research-readiness/v1"

LEVEL_LABELS = {
    "usable_with_limits": "可辅助分析（需遵守边界）",
    "needs_review": "需人工复核",
    "trend_only": "仅适合趋势分析",
    "insufficient_input": "输入不足",
}

LEVEL_SUMMARIES = {
    "usable_with_limits": (
        "关键坐标与结构检查已通过，可在所列边界内用于候选科研分析；"
        "不能据此替代原始数据、标准样品或最终定量结论。"
    ),
    "needs_review": (
        "存在标签、曲线数、坐标或物理规则冲突，"
        "复核后才能进入定量结论。"
    ),
    "trend_only": (
        "横轴未可靠恢复到物理坐标，只能查看曲线形状和相对趋势。"
    ),
    "insufficient_input": (
        "缺少必要曲线或计算条件，当前结果不能支撑有效科研结论。"
    ),
}

_REVIEW_CODES = {
    "curve_count_unconfirmed",
    "curve_count_disagreement",
    "legend_binding_unconfirmed",
    "curve_completeness_failed",
    "axis_semantic_conflict",
    "xps_spin_orbit_order_conflict",
    "xps_background_label_misbinding",
    "spin_orbit_label_order_conflict",
    "series_binding_unresolved",
    "duplicate_series_names",
    "unresolved_peak_curves",
    "chart_family_conflict",
    "image_route_conflict",
}

_FAMILY_USE = {
    "XRD": (
        ["候选 2θ 峰位与 Bragg d 间距（需确认波长）"],
        ["未匹配 CIF/JCPDS 卡片时直接定相", "把渲染图当作完整 Rietveld 精修结果"],
    ),
    "XPS": (
        ["候选结合能、峰形与可分辨双峰间距"],
        ["未扣基线时报告价态比例、原子百分比或严格面积比"],
    ),
    "Raman": (
        ["候选峰位与相对 D/G 比值"],
        ["未经样品和文献核验的唯一振动模式归属", "跨曲线绝对强度比较"],
    ),
    "EIS": (
        ["Nyquist 曲线几何形态、起止位置与高频起点估计"],
        ["没有频率轴和等效电路时报告正式 Rs/Rct 拟合值"],
    ),
    "FTIR": (
        ["透射谷/吸收带的候选位置与相对变化"],
        ["未确认基线和样品厚度时做绝对吸收定量"],
    ),
    "UV-Vis": (
        ["透过率/反射率曲线趋势与候选光学特征位置"],
        ["未做合适 Tauc 转换和线性区校验时直接报告带隙"],
    ),
    "GCD": (
        ["电压-时间/容量曲线形状与相对趋势"],
        ["缺少电流、活性物质质量和真实时间轴时报告比容量"],
    ),
    "CV": (
        ["电流-电位曲线形状、峰位候选与相对变化"],
        ["未做扫描速率系列和峰对分析时声称反应机理或可逆性"],
    ),
    "Cycling": (
        ["循环曲线趋势与相对变化"],
        ["测试条件或归一化基准不一致时跨样品比较保持率"],
    ),
    "SEM": (
        ["像素域颗粒/轮廓统计与形貌比较"],
        ["没有可靠比例尺时报告微米或纳米尺寸"],
    ),
    "General": (
        ["曲线坐标、候选峰位和相对趋势"],
        ["未经图型和原始数据核验的绝对物理量或机理结论"],
    ),
}

_FAMILY_ACTIONS = {
    "XRD": "物相鉴定前绑定 CIF/JCPDS 卡片并确认 X 射线波长",
    "XPS": "若要定量价态或组分，请导入原始谱并做基线扣除与分峰拟合",
    "Raman": "振动模式归属需结合已知样品与文献，不由单张图唯一确定",
    "EIS": "定量 Rs/Rct 需要频率轴与显式等效电路拟合",
    "FTIR": "定量吸收需确认基线、样品厚度和制样条件",
    "UV-Vis": "带隙计算需选择合适 Tauc 模型并校验线性拟合区",
    "GCD": "比容量计算需补充电流、活性物质质量和真实时间轴",
    "CV": "机理判断需补充不同扫描速率与峰对分析",
    "Cycling": "跨样品比较前确认倍率、温度和质量归一化条件",
    "SEM": "物理尺寸换算需可靠比例尺与像素长度",
    "Rietveld": "Rwp、GOF 和相含量需原始精修输出，不能从渲染图反算",
}

_ACTION_BY_REASON = {
    "x_axis_calibration_failed": "补充或复核横轴刻度后再计算真实峰位",
    "coordinate_calibration_missing": "补充横轴刻度与单位",
    "axis_calibration_unavailable": "补充横轴刻度与单位",
    "curve_count_unconfirmed": "确认曲线条数以及遮挡/重合曲线是否完整",
    "curve_count_disagreement": "人工确认曲线计数后重新提取",
    "legend_binding_unconfirmed": "核对图例、线型和曲线顺序绑定",
    "curve_completeness_failed": "复核遮挡区、虚线和断线是否被正确追踪",
    "xps_spin_orbit_order_conflict": "核对轨道标签和低/高结合能侧顺序",
    "xps_background_label_misbinding": "确认背景线未与样品谱或化学态标签混绑",
    "spin_orbit_label_order_conflict": "核对自旋–轨道标签顺序",
    "series_binding_unresolved": "确认每个峰对应的曲线名称",
    "duplicate_series_names": "为不同曲线补充互不冲突的样品名或图例",
}


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _normalize_family(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "General"
    lowered = text.casefold()
    if "rietveld" in lowered:
        return "Rietveld"
    if lowered in {"sem", "tem", "micrograph", "microscopy"}:
        return "SEM"
    if lowered in {"uv-vis", "uvvis", "ultraviolet-visible"}:
        return "UV-Vis"
    return {
        "xrd": "XRD",
        "x-ray diffraction": "XRD",
        "xps": "XPS",
        "raman": "Raman",
        "ftir": "FTIR",
        "eis": "EIS",
        "gcd": "GCD",
        "cv": "CV",
        "cycling": "Cycling",
        "generic": "General",
        "general": "General",
    }.get(lowered, text)


def _truthy(value: Any) -> bool:
    return value is True or str(value).strip().lower() in {"true", "1", "yes", "ok", "calibrated"}


def _family_guidance(family: str) -> tuple[list[str], list[str], list[str]]:
    normalized = _normalize_family(family)
    can_use, do_not_use = _FAMILY_USE.get(
        normalized,
        _FAMILY_USE["General"],
    )
    actions = []
    if normalized in _FAMILY_ACTIONS:
        actions.append(_FAMILY_ACTIONS[normalized])
    return list(can_use), list(do_not_use), actions


def _coordinate_readiness(data: dict[str, Any]) -> tuple[str, bool, bool, dict[str, Any]]:
    calibration = data.get("calibration") if isinstance(data.get("calibration"), dict) else {}
    provenance = data.get("provenance") if isinstance(data.get("provenance"), dict) else {}
    coordinate_space = str(
        data.get("coordinate_space")
        or provenance.get("coordinate_space")
        or calibration.get("coordinate_space")
        or "pixel"
    )
    x_quality = calibration.get("x_quality") if isinstance(calibration.get("x_quality"), dict) else {}
    y_quality = calibration.get("y_quality") if isinstance(calibration.get("y_quality"), dict) else {}

    has_explicit_x = (
        "x_axis_calibrated" in calibration
        or "x_calibrated" in provenance
    )
    has_explicit_y = (
        "y_axis_calibrated" in calibration
        or "y_calibrated" in provenance
    )
    x_ready = (
        _truthy(calibration.get("x_axis_calibrated"))
        if "x_axis_calibrated" in calibration
        else _truthy(provenance.get("x_calibrated"))
        if "x_calibrated" in provenance
        else _truthy(x_quality.get("calibrated"))
        if x_quality
        else coordinate_space in {"real", "x_real_y_pixel"}
    )
    y_ready = (
        _truthy(calibration.get("y_axis_calibrated"))
        if "y_axis_calibrated" in calibration
        else _truthy(provenance.get("y_calibrated"))
        if "y_calibrated" in provenance
        else _truthy(y_quality.get("calibrated"))
        if y_quality
        else coordinate_space == "real"
    )
    if not has_explicit_x and coordinate_space == "pixel":
        x_ready = False
    if not has_explicit_y and coordinate_space != "real":
        y_ready = False

    evidence = {
        "coordinate_space": coordinate_space,
        "x_axis_calibrated": bool(x_ready),
        "y_axis_calibrated": bool(y_ready),
        "calibration_confidence": (
            calibration.get("calibration_confidence")
            or provenance.get("calibration_confidence")
        ),
        "x_calibration_confidence": (
            x_quality.get("confidence")
            or calibration.get("calibration_confidence")
        ),
    }
    return coordinate_space, bool(x_ready), bool(y_ready), evidence


def _make_payload(
    *,
    level: str,
    family: str,
    can_use_for: list[str],
    do_not_use_for: list[str],
    next_actions: list[str],
    issues: list[dict[str, str]],
    evidence: dict[str, Any],
    summary: str | None = None,
) -> dict[str, Any]:
    normalized_level = level if level in LEVEL_LABELS else "needs_review"
    return {
        "schema_version": SCHEMA_VERSION,
        "level": normalized_level,
        "label": LEVEL_LABELS[normalized_level],
        "summary": summary or LEVEL_SUMMARIES[normalized_level],
        "confidence_model": "rule_based_triage_not_calibrated_probability",
        "family": _normalize_family(family),
        "can_use_for": _dedupe(can_use_for),
        "do_not_use_for": _dedupe(do_not_use_for),
        "next_actions": _dedupe(next_actions)[:4],
        "issues": issues[:8],
        "evidence": evidence,
    }


def _usable_extraction_summary(
    family: str,
    *,
    figure_kind: str,
    n_curves: int,
    y_ready: bool,
    can_use_for: list[str],
) -> str:
    """Return a bounded summary that does not overstate rendered-image use."""
    normalized = _normalize_family(family)
    if normalized == "XPS" and figure_kind == "xps_survey":
        scope = "单条全谱" if n_curves <= 1 else "全谱"
        if not y_ready:
            return (
                "x 轴已标定，可用于全谱候选结合能定位与元素初筛；"
                f"{scope}且 y 轴未标定为相对/像素坐标，不能据此判断"
                "价态比例、面积比或元素定量。"
            )
        return (
            "x/y 轴已标定，可用于全谱候选结合能定位与元素初筛；"
            f"{scope}未做窄扫、基线扣除和灵敏度校正，仍不能据此判断"
            "价态比例、面积比或元素定量。"
        )
    if normalized == "XPS":
        return (
            "横轴已标定，可用于候选结合能、峰形和双峰间距初筛；"
            "未做基线扣除与分峰拟合前，不能据此报告价态比例或元素定量。"
        )
    if not y_ready:
        uses = "、".join(item for item in can_use_for[:2] if item)
        if not uses:
            uses = "候选特征与相对趋势"
        return (
            f"横轴已标定，可用于{uses}；纵轴未标定为相对/像素坐标，"
            "不能据此报告绝对强度或定量含量。"
        )
    return LEVEL_SUMMARIES["usable_with_limits"]


def assess_extraction_result(
    data: dict[str, Any],
    *,
    family: str | None = None,
    envelope_status: str | None = None,
    degradation_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Assess one curve-extraction/chart-analysis payload."""
    data = data if isinstance(data, dict) else {}
    semantics = data.get("semantic_context") if isinstance(data.get("semantic_context"), dict) else {}
    calibration = data.get("calibration") if isinstance(data.get("calibration"), dict) else {}
    curves = data.get("curves") if isinstance(data.get("curves"), list) else []
    contract = data.get("analysis_contract") if isinstance(data.get("analysis_contract"), dict) else {}
    figure_kind = str(semantics.get("figure_kind") or data.get("figure_kind") or "")
    resolved_family = _normalize_family(
        family
        or semantics.get("technique")
        or data.get("analysis_type")
        or ("Rietveld" if "rietveld" in figure_kind.casefold() else "")
    )
    coordinate_space, x_ready, y_ready, coordinate_evidence = _coordinate_readiness(data)
    try:
        n_curves = int(data.get("n_curves") if data.get("n_curves") is not None else len(curves))
    except (TypeError, ValueError):
        n_curves = len(curves)

    status = str(envelope_status or data.get("status") or "").strip().lower()
    raw_reasons = _dedupe(
        [str(item) for item in (data.get("review_reasons") or [])]
        + [str(item) for item in (degradation_reasons or [])]
        + [str(item) for item in (data.get("degradation_reasons") or [])]
    )
    review_required = bool(data.get("review_required"))
    contract_passed = contract.get("passed") if "passed" in contract else None
    contract_status = str(contract.get("status") or "").strip().lower()

    issues: list[dict[str, str]] = []
    next_actions: list[str] = []

    def add_issue(code: str, label: str) -> None:
        if not any(item["code"] == code for item in issues):
            issues.append({"code": code, "label": label})

    if contract_passed is False:
        add_issue("analysis_contract_failed", "分析合同未通过")
        next_actions.append("先核对曲线名称、峰所属曲线及越界峰")
    for reason in raw_reasons:
        if reason in _REVIEW_CODES or "conflict" in reason or "unconfirmed" in reason:
            add_issue(reason, reason.replace("_", " "))
        if reason in _ACTION_BY_REASON:
            next_actions.append(_ACTION_BY_REASON[reason])
    if not x_ready:
        next_actions.append("补充或复核横轴刻度与单位后再计算真实峰位")
    if x_ready and not y_ready:
        next_actions.append("若需绝对强度或积分面积，请补充 y 轴刻度或原始谱表")

    label_confidence = semantics.get("series_label_confidence")
    try:
        low_label_confidence = (
            label_confidence is not None
            and float(label_confidence) < 0.55
            and bool(semantics.get("series_bindings") or semantics.get("series_labels"))
        )
    except (TypeError, ValueError):
        low_label_confidence = False
    if low_label_confidence:
        add_issue("low_label_binding_confidence", "样品名/图例绑定置信度较低")
        next_actions.append("复核图例文字、线型和曲线顺序")

    can_use_for, do_not_use_for, family_actions = _family_guidance(resolved_family)
    next_actions.extend(family_actions)

    evidence = {
        **coordinate_evidence,
        "n_curves": n_curves,
        "figure_kind": figure_kind or None,
        "status": status or None,
        "review_required": review_required,
        "contract_passed": contract_passed,
        "review_reason_count": len(raw_reasons),
    }

    if status == "error" or bool(data.get("error")):
        add_issue("tool_error", "工具执行错误")
        return _make_payload(
            level="insufficient_input",
            family=resolved_family,
            can_use_for=[],
            do_not_use_for=["任何定量或趋势结论"],
            next_actions=next_actions + ["修复输入或工具错误后重新分析"],
            issues=issues,
            evidence=evidence,
        )
    if resolved_family != "SEM" and n_curves <= 0:
        add_issue("no_curves", "未提取到可用曲线")
        return _make_payload(
            level="insufficient_input",
            family=resolved_family,
            can_use_for=[],
            do_not_use_for=["峰位、积分和材料机理结论"],
            next_actions=next_actions + ["确认图像清晰度、曲线与背景对比度后重试"],
            issues=issues,
            evidence=evidence,
        )
    if contract_status in {"insufficient_input", "error"}:
        add_issue(contract_status, "专业计算输入不足")
        return _make_payload(
            level="insufficient_input",
            family=resolved_family,
            can_use_for=[],
            do_not_use_for=do_not_use_for,
            next_actions=next_actions,
            issues=issues,
            evidence=evidence,
        )
    if not x_ready:
        if "x_axis_calibration_failed" not in {item["code"] for item in issues}:
            add_issue("x_axis_not_calibrated", "横轴未恢复到物理坐标")
        return _make_payload(
            level="trend_only",
            family=resolved_family,
            can_use_for=["曲线形状、峰数量级位置和相对趋势"],
            do_not_use_for=do_not_use_for + ["真实物理单位和跨样品绝对定量"],
            next_actions=next_actions,
            issues=issues,
            evidence=evidence,
        )

    blocking = bool(
        review_required
        or contract_passed is False
        or status in {"degraded", "partial", "needs_review"}
        or any(item["code"] in _REVIEW_CODES for item in issues)
        or low_label_confidence
    )
    if blocking:
        return _make_payload(
            level="needs_review",
            family=resolved_family,
            can_use_for=can_use_for,
            do_not_use_for=do_not_use_for,
            next_actions=next_actions or ["确认曲线、标签和坐标后标记复核结论"],
            issues=issues,
            evidence=evidence,
        )
    return _make_payload(
        level="usable_with_limits",
        family=resolved_family,
        can_use_for=can_use_for,
        do_not_use_for=do_not_use_for,
        next_actions=next_actions,
        issues=issues,
        evidence=evidence,
        summary=_usable_extraction_summary(
            resolved_family,
            figure_kind=figure_kind,
            n_curves=n_curves,
            y_ready=y_ready,
            can_use_for=can_use_for,
        ),
    )


def assess_analysis_contract(
    contract: dict[str, Any],
    *,
    family: str | None = None,
) -> dict[str, Any]:
    """Assess a materials-analysis/v1 contract returned by calculation tools."""
    contract = contract if isinstance(contract, dict) else {}
    analysis_type = _normalize_family(
        family or contract.get("analysis_type") or "General"
    )
    provenance = contract.get("provenance") if isinstance(contract.get("provenance"), dict) else {}
    coordinate_space, x_ready, y_ready, coordinate_evidence = _coordinate_readiness({
        "coordinate_space": provenance.get("coordinate_space"),
        "provenance": provenance,
    })
    status = str(contract.get("status") or "").strip().lower()
    metrics = contract.get("metrics") if isinstance(contract.get("metrics"), list) else []
    warnings = [str(item) for item in (contract.get("warnings") or []) if str(item).strip()]
    can_use_for, do_not_use_for, next_actions = _family_guidance(analysis_type)
    issues: list[dict[str, str]] = []
    if status == "error":
        issues.append({"code": "tool_error", "label": "计算工具返回错误"})
    elif status == "insufficient_input":
        issues.append({"code": "insufficient_input", "label": "缺少必要计算输入"})
    if not x_ready and analysis_type not in {"SEM", "General"}:
        issues.append({"code": "x_axis_not_calibrated", "label": "横轴未恢复到物理坐标"})
        next_actions.append("补充或复核横轴刻度、单位后再计算真实物理量")
    if x_ready and not y_ready and analysis_type != "SEM":
        next_actions.append("若需绝对强度或积分面积，请补充 y 轴刻度或原始数据")
    if warnings:
        next_actions.extend(warnings[:2])

    evidence = {
        **coordinate_evidence,
        "analysis_type": analysis_type,
        "status": status or None,
        "metric_count": len(metrics),
        "review_required": bool(contract.get("review_required")),
        "contract_schema": contract.get("schema_version"),
    }
    if status in {"error", "insufficient_input"} or (
        analysis_type != "SEM" and not metrics
    ):
        return _make_payload(
            level="insufficient_input",
            family=analysis_type,
            can_use_for=[],
            do_not_use_for=do_not_use_for,
            next_actions=next_actions or ["补充缺失参数后重新计算"],
            issues=issues,
            evidence=evidence,
        )
    if analysis_type == "SEM":
        inputs = contract.get("inputs") if isinstance(contract.get("inputs"), dict) else {}
        sem_calibrated = bool(inputs.get("physical_size_available")) or status == "ok"
        if status != "ok" or not sem_calibrated:
            return _make_payload(
                level="trend_only",
                family=analysis_type,
                can_use_for=["像素域形态、数量与相对比较"],
                do_not_use_for=do_not_use_for,
                next_actions=next_actions or ["补充可靠比例尺后再换算真实尺寸"],
                issues=issues,
                evidence=evidence,
            )
        return _make_payload(
            level="usable_with_limits",
            family=analysis_type,
            can_use_for=can_use_for,
            do_not_use_for=do_not_use_for,
            next_actions=next_actions,
            issues=issues,
            evidence=evidence,
        )
    if not x_ready:
        return _make_payload(
            level="trend_only",
            family=analysis_type,
            can_use_for=["曲线形状与相对趋势"],
            do_not_use_for=do_not_use_for + ["真实物理单位和跨样品绝对定量"],
            next_actions=next_actions,
            issues=issues,
            evidence=evidence,
        )
    if status == "degraded" or bool(contract.get("review_required")):
        return _make_payload(
            level="needs_review",
            family=analysis_type,
            can_use_for=can_use_for,
            do_not_use_for=do_not_use_for,
            next_actions=next_actions,
            issues=issues,
            evidence=evidence,
        )
    return _make_payload(
        level="usable_with_limits",
        family=analysis_type,
        can_use_for=can_use_for,
        do_not_use_for=do_not_use_for,
        next_actions=next_actions,
        issues=issues,
        evidence=evidence,
    )


def summarize_readiness(
    payload: Any,
    *,
    max_items: int = 64,
) -> dict[str, Any] | None:
    """Summarize nested panel/item readiness for batch training records.

    ##20261219 qing.zhou [PROJECT-ONLY] [HARD-PATH]
    PDF and batch outputs contain one readiness object per panel while images
    normally contain one at the top level.  Keep one compact, deterministic
    summary in the training manifest instead of copying every full object.
    """
    if not isinstance(payload, (dict, list)):
        return None
    records: list[dict[str, Any]] = []
    seen: set[int] = set()
    seen_records: set[tuple[Any, ...]] = set()
    skip_keys = {
        "curves",
        "points",
        "pixel_points",
        "real_points",
        "x_real_y_pixel_points",
        "normalized_points",
        "trace",
    }

    def add_record(value: Any, fallback_level: str = "") -> None:
        if not isinstance(value, dict):
            return
        level = str(value.get("level") or fallback_level or "").strip().lower()
        if level not in LEVEL_LABELS:
            return
        payload_record = {
            "level": level,
            "issues": [
                str(item.get("code") or item.get("label") or "")
                if isinstance(item, dict)
                else str(item)
                for item in (value.get("issues") or [])
                if str(item).strip()
            ],
            "next_actions": [
                str(item)
                for item in (value.get("next_actions") or [])
                if str(item).strip()
            ],
        }
        signature = (
            payload_record["level"],
            tuple(payload_record["issues"]),
            tuple(payload_record["next_actions"]),
        )
        if signature in seen_records:
            return
        seen_records.add(signature)
        records.append(payload_record)

    def visit(value: Any, depth: int) -> None:
        if depth > 9 or len(records) >= max_items:
            return
        if isinstance(value, dict):
            identity = id(value)
            if identity in seen:
                return
            seen.add(identity)
            add_record(value.get("research_readiness"))
            analysis_summary = value.get("analysis_summary")
            if isinstance(analysis_summary, dict):
                add_record(
                    analysis_summary,
                    str(analysis_summary.get("research_readiness_level") or ""),
                )
            for key, child in value.items():
                if key in skip_keys or key in {
                    "research_readiness",
                    "analysis_summary",
                }:
                    continue
                visit(child, depth + 1)
        elif isinstance(value, list):
            for child in value[:max_items]:
                visit(child, depth + 1)

    visit(payload, 0)
    if not records:
        return None
    counts: dict[str, int] = {}
    issues: list[str] = []
    actions: list[str] = []
    for record in records:
        level = record["level"]
        counts[level] = counts.get(level, 0) + 1
        issues.extend(record["issues"])
        actions.extend(record["next_actions"])
    severity = {
        "usable_with_limits": 0,
        "trend_only": 1,
        "needs_review": 2,
        "insufficient_input": 3,
    }
    worst = max(counts, key=lambda item: severity.get(item, 0))
    return {
        "level": worst,
        "label": LEVEL_LABELS[worst],
        "count": len(records),
        "levels": counts,
        "issues": _dedupe(issues)[:12],
        "next_actions": _dedupe(actions)[:6],
    }

