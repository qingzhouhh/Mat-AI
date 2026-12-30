"""Evidence provenance verification and category classification."""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Literal, Mapping

from agent.verification.unit_validator import validate_evidence_units


EvidenceCategory = Literal[
    "literature_fact",
    "image_extraction",
    "model_prediction",
    "deterministic_tool_result",
    "agent_inference",
    "unknown_or_pending_review",
]

EVIDENCE_CATEGORIES: tuple[EvidenceCategory, ...] = (
    "literature_fact",
    "image_extraction",
    "model_prediction",
    "deterministic_tool_result",
    "agent_inference",
    "unknown_or_pending_review",
)

LITERATURE_TOOLS = frozenset({
    "search_literature",
    "search_online_literature",
    "extract_pdf_document",
    "extract_pdf_recipe",
    "extract_pdf_document_mineru",
    "extract_pdf_document_docling",
    "search_pdf_document",
    "find_pdf_figures",
    "process_pdf_chart_workflow",
    "process_pdf_document_figures",
    "process_paper",
})
IMAGE_TOOLS = frozenset({
    "extract_curves",
    "extract_curves_precision",
    "count_chart_curves",
    "count_chart_curves_consensus",
    "count_chart_curves_cv",
    "classify_chart_panel",
    "analyze_image",
    "detect_image_type",
    "analyze_xrd_image",
    "extract_pdf_figure_curves",
})
PREDICTION_TOOLS = frozenset({
    "predict_property",
    "predict_xrd_peaks",
    "dft_interface",
    "md_interface",
})
GENERAL_KNOWLEDGE_MARKERS = (
    "qwen3-14b",
    "qwen3",
    "general_knowledge",
    "通用知识",
)


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


_SOURCE_TREE_KEYS = (
    "results",
    "items",
    "documents",
    "rows",
    "chunks",
    "matches",
    "result",
    "data",
    "meta",
    "metadata",
    "provenance",
)


def _source_from_tree(value: Any, *, depth: int = 0) -> str | None:
    """Find a cited source without assuming the tool's display envelope shape."""
    if depth > 6:
        return None
    if isinstance(value, Mapping):
        provenance = value.get("provenance")
        if isinstance(provenance, Mapping):
            source = provenance.get("source")
            if isinstance(source, str) and source.strip():
                return source.strip()
        source = value.get("source")
        if isinstance(source, str) and source.strip():
            return source.strip()
        for key in _SOURCE_TREE_KEYS:
            candidate = value.get(key)
            if candidate is None:
                continue
            found = _source_from_tree(candidate, depth=depth + 1)
            if found:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _source_from_tree(item, depth=depth + 1)
            if found:
                return found
    return None


def _first_source(*candidates: Any) -> str | None:
    for candidate in candidates:
        if isinstance(candidate, Mapping):
            source = _source_from_tree(candidate)
            if source:
                return source
        elif candidate:
            return str(candidate)
    return None


def _classify_origin(tool: str, source: str | None) -> EvidenceCategory:
    haystack = f"{tool} {source or ''}".lower()
    if any(marker in haystack for marker in GENERAL_KNOWLEDGE_MARKERS):
        return "agent_inference"
    if tool in PREDICTION_TOOLS or (source or "").lower().startswith("local_model:"):
        return "model_prediction"
    if tool in IMAGE_TOOLS:
        return "image_extraction"
    if tool in LITERATURE_TOOLS:
        return "literature_fact"
    if tool:
        return "deterministic_tool_result"
    if source:
        return "agent_inference"
    return "unknown_or_pending_review"


class EvidenceVerifier:
    """Check numeric traceability and label evidence without overstating proof."""

    def verify(
        self,
        answer: str,
        evidence: list[dict[str, Any]] | list[Any],
    ) -> dict[str, Any]:
        number_pattern = (
            r"(?<![A-Za-z0-9_./:])"
            r"\d+(?:\.\d+)?"
            r"(?![A-Za-z0-9_./:])"
        )
        answer_nums = {
            float(value)
            for value in re.findall(number_pattern, str(answer or ""))
        }
        evidence_text = json.dumps(evidence, ensure_ascii=False, default=str)
        evidence_nums = {
            float(value)
            for value in re.findall(number_pattern, evidence_text)
        }
        evidence_nums |= {
            value * 100.0
            for value in tuple(evidence_nums)
            if 0.0 <= value <= 1.0
        }

        def collect_array_lengths(value: Any) -> None:
            if isinstance(value, list):
                evidence_nums.add(float(len(value)))
                for item in value:
                    collect_array_lengths(item)
            elif isinstance(value, dict):
                for item in value.values():
                    collect_array_lengths(item)

        collect_array_lengths(evidence)
        unsupported = sorted(
            value
            for value in answer_nums
            if value not in {2024.0, 2025.0}
            and not any(
                abs(value - supported)
                <= max(1e-6, abs(value) * 1e-2)
                for supported in evidence_nums
            )
        )

        items = self._classify_evidence(answer, evidence)
        counts = Counter(item["category"] for item in items)
        category_counts = {
            category: int(counts.get(category, 0))
            for category in EVIDENCE_CATEGORIES
        }
        unit_issues = validate_evidence_units(evidence)
        provenance_issues = [
            {
                "index": item["index"],
                "tool": item["tool"],
                "code": "missing_source",
                "message": "证据条目没有可引用的 source 字段",
            }
            for item in items
            if item["tool"] and not item["source"]
        ]
        return {
            "schema_version": "evidence-verification/v1",
            "passed": len(unsupported) == 0,
            "unsupported_numbers": [f"{value:g}" for value in unsupported[:10]],
            "note": "数值溯源检查（启发式）",
            "evidence_items": items,
            "category_counts": category_counts,
            "review_required_count": sum(
                bool(item["review_required"])
                for item in items
            ),
            "provenance_issues": provenance_issues,
            "unit_issues": unit_issues[:20],
            "boundary": (
                "证据类别和数值溯源是规则检查，不代表科学结论或工具结果本身正确。"
            ),
        }

    @staticmethod
    def _classify_evidence(
        answer: str,
        evidence: list[Any],
    ) -> list[dict[str, Any]]:
        entries = list(evidence or [])
        if not entries:
            return [{
                "index": 0,
                "tool": None,
                "category": "agent_inference" if str(answer or "").strip() else "unknown_or_pending_review",
                "origin_category": "agent_inference",
                "status": None,
                "source": None,
                "confidence": None,
                "review_required": False,
            }]

        output: list[dict[str, Any]] = []
        for index, raw_item in enumerate(entries):
            item = _mapping(raw_item)
            envelope = _mapping(item.get("result"))
            inner = _mapping(envelope.get("result"))
            tool = str(
                item.get("tool")
                or envelope.get("tool")
                or inner.get("tool")
                or ""
            ).strip() or None
            source = _first_source(
                item,
                envelope,
                inner,
            )
            status = (
                str(envelope.get("status") or item.get("status") or "").strip()
                or None
            )
            review_required = bool(
                item.get("review_required")
                or envelope.get("review_required")
                or inner.get("review_required")
                or status in {"error", "needs_review"}
            )
            confidence = (
                envelope.get("confidence")
                if envelope.get("confidence") is not None
                else item.get("confidence")
                if item.get("confidence") is not None
                else inner.get("confidence")
            )
            origin = _classify_origin(tool or "", source)
            missing_provenance = bool(tool and not source)
            category = (
                "unknown_or_pending_review"
                if review_required or status == "error" or missing_provenance
                else origin
            )
            output.append({
                "index": index,
                "tool": tool,
                "category": category,
                "origin_category": origin,
                "status": status,
                "source": source,
                "confidence": confidence,
                "review_required": review_required,
            })
        return output
