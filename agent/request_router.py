"""Fast, pure request routing used before durable job enqueue.

The router never opens an attachment and never calls a model. Its resource
class is a queue hint; MaterialsAgent still performs the authoritative route
after a worker claims the job.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .spectrum_intent import (
    attachment_analysis_requested,
    has_illustrative_spectrum_cue,
    spectrum_template_families,
)


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
PDF_SUFFIXES = {".pdf"}

_KNOWLEDGE_TERMS = (
    "为什么", "原理", "机理", "机制", "实验意义", "物理意义",
    "解释", "怎么看", "说明什么", "知识库", "扩展", "文献解释",
)
_FORMULA_RE = re.compile(
    r"(?<![A-Za-z])(?:[A-Z][a-z]?\d*){1,8}(?![A-Za-z])"
)
_BARE_UPPERCASE_ACRONYM_RE = re.compile(r"^[A-Z]{3,}$")
_ATTACHMENT_ANALYSIS_ACTION_RE = re.compile(
    r"(?:分析|提取|解析|识别|读取|处理|检查).{0,18}"
    r"(?:上传|附件|这张|该|此|当前|图谱|谱图|曲线|图表|图片|图像|pdf|figure)"
    r"|(?:分析|看看|看一下).{0,4}(?:这个|这张|该|这幅)?图",
    re.IGNORECASE,
)
_ATTACHMENT_ANALYSIS_ADVICE_RE = re.compile(
    r"如何|怎么|怎样|原理|方法|区别|是什么|为什么|作用|步骤|流程",
    re.IGNORECASE,
)
_EXPLICIT_UPLOAD_ACTION_RE = re.compile(
    r"(?:分析|提取|解析|识别|读取|处理|检查).{0,10}"
    r"(?:上传|附件|这张|该|当前|图中|图上)",
    re.IGNORECASE,
)


def _wants_knowledge(message: str, answer_mode: str) -> bool:
    if answer_mode == "knowledge":
        return True
    if answer_mode == "deterministic":
        return False
    text = str(message or "").lower()
    return any(term in text for term in _KNOWLEDGE_TERMS)


def _needs_attachment_analysis(message: str) -> bool:
    """Return True when the request asks to analyze a missing attachment.

    General questions such as "如何提取曲线" remain ordinary knowledge
    questions.  Explicit requests such as "分析上传的图谱，提取曲线" require
    an attachment and must not fall through to the model queue.
    """
    text = str(message or "").strip()
    if not text or not _ATTACHMENT_ANALYSIS_ACTION_RE.search(text):
        return False
    if _EXPLICIT_UPLOAD_ACTION_RE.search(text):
        return True
    return not bool(_ATTACHMENT_ANALYSIS_ADVICE_RE.search(text))


def _contains_formula_token(text: str) -> bool:
    """Return True when text contains a formula-like token that is not a bare acronym."""
    for token in _FORMULA_RE.findall(text):
        if _BARE_UPPERCASE_ACRONYM_RE.fullmatch(token):
            continue
        return True
    return False


def route_request(
    message: str,
    attachment_path: str | None = None,
    answer_mode: str = "auto",
) -> dict[str, Any]:
    """Return a conservative resource class for a new chat job."""
    text = str(message or "").strip()
    lowered = text.lower()
    suffix = (
        Path(str(attachment_path)).suffix.lower()
        if attachment_path else ""
    )
    template_families = spectrum_template_families(text)
    attachment_analysis = attachment_analysis_requested(
        text,
        has_attachment=bool(attachment_path),
    )
    template_requested = (
        bool(template_families)
        and not attachment_analysis
        and (not attachment_path or has_illustrative_spectrum_cue(text))
    )
    if template_requested:
        return {
            "route": "illustrative_spectrum_template",
            "resource_class": "cpu",
            "requires_model": False,
            "requires_vision": False,
            "reason": "explicit_illustrative_spectrum_request",
            "confidence": 0.98,
            "families": template_families,
        }
    if suffix in IMAGE_SUFFIXES:
        if _wants_knowledge(text, answer_mode):
            return {
                "route": "image_with_explanation",
                "resource_class": "model",
                "requires_model": True,
                "requires_vision": True,
                "reason": "image_plus_explicit_knowledge_expansion",
                "confidence": 0.95,
            }
        return {
            "route": "deterministic_image",
            "resource_class": "vision",
            "requires_model": False,
            "requires_vision": True,
            "reason": "image_attachment_deterministic_route",
            "confidence": 0.98,
        }
    if suffix in PDF_SUFFIXES:
        if answer_mode == "knowledge":
            return {
                "route": "pdf_with_explanation",
                "resource_class": "model",
                "requires_model": True,
                "requires_vision": True,
                "reason": "pdf_plus_explicit_knowledge_mode",
                "confidence": 0.92,
            }
        return {
            "route": "deterministic_pdf",
            "resource_class": "vision",
            "requires_model": False,
            "requires_vision": True,
            "reason": "pdf_attachment_chart_workflow",
            "confidence": 0.95,
        }

    if _needs_attachment_analysis(text):
        return {
            "route": "attachment_required",
            "resource_class": "cpu",
            "requires_model": False,
            "requires_vision": False,
            "reason": "attachment_analysis_request_without_attachment",
            "confidence": 0.97,
        }

    if answer_mode != "knowledge":
        from .materials_data_route import plan_materials_data_request

        data_plan = plan_materials_data_request(text)
        if data_plan:
            return {
                "route": "structured_materials_data",
                "resource_class": "cpu",
                "requires_model": False,
                "requires_vision": False,
                "reason": "deterministic_materials_data_tool_plan",
                "confidence": 0.96,
                "planned_tool": str(data_plan.get("tool") or ""),
                "source": str(data_plan.get("source") or ""),
            }

        from .xrd_phase_match import plan_local_xrd_match_request

        if plan_local_xrd_match_request(text):
            return {
                "route": "local_xrd_phase_match",
                "resource_class": "cpu",
                "requires_model": False,
                "requires_vision": False,
                "reason": "explicit_observed_xrd_peaks_local_cif_match",
                "confidence": 0.96,
            }

        from .xrd_prediction_route import plan_xrd_prediction_request

        if plan_xrd_prediction_request(text):
            return {
                "route": "structured_xrd",
                "resource_class": "cpu",
                "requires_model": False,
                "requires_vision": False,
                "reason": "explicit_text_xrd_prediction",
                "confidence": 0.95,
                "planned_tool": "predict_xrd_peaks",
            }

        from .materials_project_route import plan_materials_project_request

        mp_plan = plan_materials_project_request(text)
        if mp_plan:
            return {
                "route": "structured_materials_project",
                "resource_class": "cpu",
                "requires_model": False,
                "requires_vision": False,
                "reason": "deterministic_materials_project_tool_plan",
                "confidence": 0.95,
                "planned_tool": str(mp_plan.get("tool") or ""),
            }
    has_formula = bool(
        _contains_formula_token(text)
        or re.search(r"\b(?:NaCl|LiCoO2|SiO2|LiFePO4)\b", text, re.I)
    )
    if has_formula and any(term in lowered for term in (
        "摩尔质量", "组成", "原子分数", "质量分数", "结构", "晶胞",
    )):
        return {
            "route": "structured_material",
            "resource_class": "cpu",
            "requires_model": False,
            "requires_vision": False,
            "reason": "formula_plus_structured_material_task",
            "confidence": 0.92,
        }

    # Ambiguous text stays on the model queue rather than blocking a CPU
    # worker when the Agent later needs the planner or answer model.
    return {
        "route": "model_chat",
        "resource_class": "model",
        "requires_model": True,
        "requires_vision": False,
        "reason": "open_ended_or_ambiguous_chat",
        "confidence": 0.80,
    }


def route_batch(
    items: list[dict[str, Any]],
    answer_mode: str = "deterministic",
    message: str = "",
) -> dict[str, Any]:
    """Classify a batch conservatively from its attachment suffixes."""
    suffixes = [
        Path(str(item.get("attachment_path") or "")).suffix.lower()
        for item in items
        if isinstance(item, dict)
    ]
    template_families = spectrum_template_families(message)
    attachment_analysis = attachment_analysis_requested(
        message,
        has_attachment=bool(suffixes),
    )
    if (
        template_families
        and not attachment_analysis
        and (not suffixes or has_illustrative_spectrum_cue(message))
    ):
        return {
            "route": "illustrative_spectrum_template_batch",
            "resource_class": "cpu",
            "requires_model": False,
            "requires_vision": False,
            "reason": "explicit_illustrative_spectrum_batch",
            "confidence": 0.98,
            "families": template_families,
        }
    if suffixes and all(
        suffix in IMAGE_SUFFIXES | PDF_SUFFIXES for suffix in suffixes
    ) and answer_mode == "deterministic":
        return {
            "route": "deterministic_vision_batch",
            "resource_class": "vision",
            "requires_model": False,
            "requires_vision": True,
            "reason": "all_attachments_image_or_pdf_deterministic",
            "confidence": 0.96,
        }
    return {
        "route": "model_batch",
        "resource_class": "model",
        "requires_model": True,
        "requires_vision": False,
        "reason": "mixed_batch_or_non_deterministic_mode",
        "confidence": 0.85,
    }
