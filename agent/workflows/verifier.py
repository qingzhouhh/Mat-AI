"""Agent-level verification over tool results, evidence and workflow artifacts."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from agent.tool_contracts import ToolResultEnvelope, normalize_tool_result
from agent.verification.evidence_verifier import EvidenceVerifier
from agent.quality_contract import quality_from_verification
from agent.verification.unit_validator import validate_evidence_units
from agent.workflows.contracts import TaskRoute


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    return {}


def _normalized_envelope(entry: Mapping[str, Any]) -> dict[str, Any]:
    nested = entry.get("envelope")
    if isinstance(nested, ToolResultEnvelope):
        return nested.model_dump(mode="json")
    if isinstance(nested, Mapping):
        return dict(nested)
    if entry.get("tool") and (
        "schema_version" in entry
        or "outcome_class" in entry
        or entry.get("status") in {
            "ok", "degraded", "partial", "needs_review", "error",
        }
    ):
        return dict(entry)
    tool = str(entry.get("tool") or "")
    payload = entry.get("result") if "result" in entry else entry
    return normalize_tool_result(tool, payload).model_dump(mode="json")


def _nested_source(envelope: Mapping[str, Any]) -> str | None:
    direct = envelope.get("source")
    if isinstance(direct, str) and direct.strip():
        return direct
    result = envelope.get("result")
    if not isinstance(result, Mapping):
        return None
    direct = result.get("source")
    if isinstance(direct, str) and direct.strip():
        return direct
    for key in ("results", "evidence", "sources", "items"):
        values = result.get(key)
        if not isinstance(values, list):
            continue
        for item in values:
            if isinstance(item, Mapping):
                source = item.get("source")
                if source:
                    return str(source)
    return None


def _walk_structured_quantities(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, Mapping):
        property_name = (
            value.get("property")
            or value.get("property_name")
            or value.get("target")
        )
        entity = (
            value.get("material_id")
            or value.get("formula")
            or value.get("material")
        )
        quantity = value.get("value")
        if (
            property_name
            and entity
            and isinstance(quantity, (int, float))
            and not isinstance(quantity, bool)
        ):
            found.append({
                "entity": str(entity),
                "property": str(property_name),
                "unit": str(value.get("unit") or value.get("units") or ""),
                "value": float(quantity),
                "source": value.get("source"),
            })
        for nested in value.values():
            found.extend(_walk_structured_quantities(nested))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            found.extend(_walk_structured_quantities(nested))
    return found


def _detect_conflicts(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    explicit_conflicts: list[Any] = []

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            raw = value.get("conflicts")
            if isinstance(raw, (list, tuple)) and raw:
                explicit_conflicts.extend(raw)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                visit(nested)

    for item in evidence:
        visit(item)
        for quantity in _walk_structured_quantities(item):
            key = (
                quantity["entity"],
                quantity["property"],
                quantity["unit"],
            )
            grouped[key].append(quantity)

    if explicit_conflicts:
        conflicts.append({
            "code": "explicit_evidence_conflict",
            "details": explicit_conflicts[:10],
        })

    for (entity, property_name, unit), values in grouped.items():
        unique: list[float] = []
        for item in values:
            value = item["value"]
            if not any(
                abs(value - existing)
                <= max(1e-9, abs(existing) * 1e-6)
                for existing in unique
            ):
                unique.append(value)
        if len(unique) > 1:
            conflicts.append({
                "code": "structured_value_conflict",
                "entity": entity,
                "property": property_name,
                "unit": unit,
                "values": unique[:10],
                "sources": [
                    item.get("source") for item in values
                ][:10],
            })
    return conflicts


class AgentTaskVerifier:
    """Verify executed workflow evidence without replacing scientific review."""

    def __init__(self, evidence_verifier: EvidenceVerifier | None = None) -> None:
        self.evidence_verifier = evidence_verifier or EvidenceVerifier()

    def verify(
        self,
        route: TaskRoute,
        tool_calls: list[dict[str, Any]],
        *,
        answer: str = "",
        citations: list[dict[str, Any]] | None = None,
        artifacts: list[str] | None = None,
        execution_mode: str = "live",
    ) -> dict[str, Any]:
        calls = [dict(item) for item in tool_calls if isinstance(item, Mapping)]
        envelopes = [_normalized_envelope(item) for item in calls]
        executed_tools = [
            str(
                item.get("tool")
                or envelope.get("tool")
                or ""
            )
            for item, envelope in zip(calls, envelopes)
        ]
        missing_tools = [
            tool
            for tool in route.required_tools
            if tool not in executed_tools
        ]

        error_items: list[dict[str, Any]] = []
        degraded_items: list[dict[str, Any]] = []
        no_match_items: list[dict[str, Any]] = []
        review_items: list[dict[str, Any]] = []
        fallback_attempts: list[dict[str, Any]] = []
        evidence_items: list[dict[str, Any]] = []

        for index, (call, envelope) in enumerate(zip(calls, envelopes)):
            tool = str(call.get("tool") or envelope.get("tool") or "")
            status = str(envelope.get("status") or "error").lower()
            evidence_items.append({
                "index": index,
                "tool": tool,
                "args": call.get("args") or {},
                "result": envelope,
                "source": _nested_source(envelope),
            })
            if status == "error":
                error_items.append({
                    "tool": tool,
                    "status": status,
                    "error": envelope.get("error"),
                })
            if status in {"degraded", "partial"}:
                degraded_items.append({"tool": tool, "status": status})
            if str(envelope.get("outcome_class") or "") == "no_match":
                no_match_items.append({"tool": tool, "status": status})
            if status == "needs_review" or (
                envelope.get("review_required")
                and status not in {"degraded", "partial"}
            ):
                review_items.append({"tool": tool, "status": status})
            fallback = envelope.get("fallback")
            if isinstance(fallback, Mapping) and fallback.get("used"):
                fallback_attempts.append({
                    "tool": tool,
                    "fallback": dict(fallback),
                    "status": status,
                })

        evidence_verification = self.evidence_verifier.verify(
            answer,
            evidence_items,
        )
        unit_issues = validate_evidence_units(evidence_items)
        conflicts = _detect_conflicts(evidence_items)
        citation_list = [
            dict(item) for item in (citations or []) if isinstance(item, Mapping)
        ]
        citation_issues: list[dict[str, Any]] = []
        if answer.strip() and not citation_list:
            citation_issues.append({
                "code": "answer_without_citations",
                "message": "有最终回答但未给出可定位引用",
            })
        if any(
            citation.get("source") in {None, ""}
            or citation.get("locator") in {None, ""}
            for citation in citation_list
        ):
            citation_issues.append({
                "code": "citation_missing_source_or_locator",
                "message": "引用必须同时保留 source 与 locator",
            })

        provenance_issues = list(
            evidence_verification.get("provenance_issues") or []
        )
        unsupported_numbers = list(
            evidence_verification.get("unsupported_numbers") or []
        )
        issues: list[dict[str, Any]] = []
        if missing_tools:
            issues.append({
                "code": "required_tool_not_executed",
                "tools": missing_tools,
            })
        if no_match_items:
            issues.append({
                "code": "tool_returned_no_match",
                "tools": [item["tool"] for item in no_match_items],
            })
        issues.extend({"code": "tool_error", **item} for item in error_items)
        issues.extend({"code": "unit_issue", **item} for item in unit_issues[:20])
        issues.extend(provenance_issues)
        issues.extend({
            "code": "unsupported_numeric_claim",
            "value": value,
        } for value in unsupported_numbers[:10])
        issues.extend(citation_issues)
        issues.extend({"code": "evidence_conflict", **item} for item in conflicts)

        if missing_tools or error_items:
            status = "failed"
        elif (
            issues
            or review_items
            or not executed_tools and route.required_tools
        ):
            status = "needs_review"
        elif degraded_items or fallback_attempts:
            status = "degraded"
        elif execution_mode == "contract":
            status = "contract_verified"
        elif route.required_tools and all(
            tool in executed_tools for tool in route.required_tools
        ):
            status = "verified"
        else:
            status = "contract_verified"

        result = {
            "schema_version": "mat-ai/agent-verification/v1",
            "status": status,
            "passed": status in {
                "verified", "contract_verified", "degraded",
            },
            "execution_mode": execution_mode,
            "required_tools": list(route.required_tools),
            "executed_tools": executed_tools,
            "missing_tools": missing_tools,
            "issues": issues,
            "error_count": len(error_items),
            "degraded_count": len(degraded_items),
            "no_match_count": len(no_match_items),
            "review_required": status in {
                "degraded", "needs_review", "failed",
            },
            "review_items": review_items,
            "degraded_items": degraded_items,
            "no_match_items": no_match_items,
            "conflicts": conflicts,
            "unit_issues": unit_issues[:20],
            "provenance_issues": provenance_issues[:20],
            "unsupported_numbers": unsupported_numbers[:10],
            "citation_issues": citation_issues,
            "evidence_category_counts": evidence_verification.get(
                "category_counts", {}
            ),
            "fallback_attempts": fallback_attempts,
            "artifact_count": len(list(artifacts or [])),
            "boundary": (
                "验证器检查执行、来源、单位、冲突与引用；"
                "不代表科学结论已经过领域专家确认。"
            ),
        }
        result["quality_contract"] = quality_from_verification(result).as_dict()
        return result
