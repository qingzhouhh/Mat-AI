"""Replayable task-level Trace Bundle built on the existing trace store."""
from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.secret_safety import sanitize_value
from agent.workflows.contracts import TRACE_BUNDLE_SCHEMA, TaskRoute


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    return {}


def collect_artifacts(value: Any) -> list[str]:
    output: list[str] = []

    def add(candidate: Any) -> None:
        if isinstance(candidate, str) and candidate.strip():
            text = candidate.strip()
            if text not in output and len(text) <= 2048:
                output.append(text)
        elif isinstance(candidate, Mapping):
            for key in (
                "path", "file", "file_path", "output_path", "output_dir",
                "image", "overlay", "artifact",
            ):
                nested = candidate.get(key)
                if isinstance(nested, str) and nested.strip():
                    add(nested)
        elif isinstance(candidate, (list, tuple)):
            for nested in candidate:
                add(nested)

    def visit(candidate: Any) -> None:
        if isinstance(candidate, Mapping):
            for key, nested in candidate.items():
                if "artifact" in str(key).lower() or str(key).lower() in {
                    "figure_image_files", "panel_image_files", "overlay_files",
                    "manifest_file", "output_dir", "output_path",
                }:
                    add(nested)
                visit(nested)
        elif isinstance(candidate, (list, tuple)):
            for nested in candidate:
                visit(nested)

    visit(value)
    return output


class TraceBundleBuilder:
    """Aggregate one research task without creating another trace database."""

    def build(
        self,
        *,
        task_id: str,
        trace_id: str,
        user_intent: str,
        route: TaskRoute | Mapping[str, Any] | None = None,
        task_plan: Any = None,
        tool_calls: list[dict[str, Any]] | None = None,
        model_calls: list[dict[str, Any]] | None = None,
        input_artifacts: list[Any] | None = None,
        output_artifacts: list[Any] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        citations: list[dict[str, Any]] | None = None,
        verification: Mapping[str, Any] | None = None,
        errors: list[Any] | None = None,
        fallback_attempts: list[Any] | None = None,
        final_status: str | None = None,
    ) -> dict[str, Any]:
        calls = [dict(item) for item in (tool_calls or []) if isinstance(item, Mapping)]
        models = [dict(item) for item in (model_calls or []) if isinstance(item, Mapping)]
        bundle_trace_id = str(trace_id)
        trace_mismatches: list[dict[str, Any]] = []
        for kind, collection in (("tool", calls), ("model", models)):
            for index, item in enumerate(collection):
                item_trace_id = str(item.get("trace_id") or "").strip()
                if not item_trace_id:
                    item["trace_id"] = bundle_trace_id
                elif item_trace_id != bundle_trace_id:
                    trace_mismatches.append({
                        "kind": kind,
                        "index": index,
                        "expected": bundle_trace_id,
                        "observed": item_trace_id,
                    })
        verification_payload = dict(verification or {})
        collected_artifacts = collect_artifacts(calls)
        collected_artifacts.extend(output_artifacts or [])
        deduplicated_artifacts: list[Any] = []
        seen: set[str] = set()
        for item in collected_artifacts:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            deduplicated_artifacts.append(item)

        call_errors = [
            {
                "tool": call.get("tool"),
                "status": (
                    call.get("status")
                    or _mapping(call.get("envelope")).get("status")
                ),
                "error": (
                    call.get("error")
                    or _mapping(call.get("envelope")).get("error")
                ),
            }
            for call in calls
            if (
                str(
                    call.get("status")
                    or _mapping(call.get("envelope")).get("status")
                    or ""
                ).lower() == "error"
            )
        ]
        call_fallbacks = []
        for call in calls:
            envelope = _mapping(call.get("envelope"))
            fallback = _mapping(envelope.get("fallback"))
            if fallback.get("used"):
                call_fallbacks.append({
                    "tool": call.get("tool") or envelope.get("tool"),
                    "fallback": fallback,
                })
            elif envelope.get("status") in {"error", "degraded", "partial"}:
                call_fallbacks.append({
                    "tool": call.get("tool") or envelope.get("tool"),
                    "status": envelope.get("status"),
                    "fallback": fallback or None,
                })

        route_payload = (
            route.as_dict()
            if isinstance(route, TaskRoute)
            else dict(route or {})
        )
        plan_payload = (
            task_plan.to_dict()
            if hasattr(task_plan, "to_dict")
            else dict(task_plan or {})
            if isinstance(task_plan, Mapping)
            else task_plan
        )
        status = str(
            final_status
            or verification_payload.get("status")
            or "needs_review"
        )
        payload = {
            "schema_version": TRACE_BUNDLE_SCHEMA,
            "created_at": _now(),
            "task_id": str(task_id),
            "trace_id": bundle_trace_id,
            "user_intent": str(user_intent),
            "task_plan": plan_payload,
            "route": route_payload,
            "tool_calls": calls,
            "model_calls": models,
            "input_artifacts": list(input_artifacts or []),
            "output_artifacts": deduplicated_artifacts,
            "evidence": list(evidence or []),
            "citations": list(citations or []),
            "verification": verification_payload,
            "errors": (
                list(errors or [])
                + call_errors
                + ([{
                    "code": "trace_id_mismatch",
                    "mismatches": trace_mismatches,
                }] if trace_mismatches else [])
            ),
            "fallback_attempts": (
                list(fallback_attempts or [])
                + call_fallbacks
            ),
            "final_status": status,
            "review_required": bool(
                verification_payload.get("review_required")
                or status in {"needs_review", "degraded", "failed"}
                or trace_mismatches
            ),
        }
        return sanitize_value(payload)

    def from_trace_store(
        self,
        store: Any,
        trace_id: str,
        *,
        task_id: str | None = None,
        user_intent: str = "",
        route: TaskRoute | Mapping[str, Any] | None = None,
        task_plan: Any = None,
        input_artifacts: list[Any] | None = None,
        verification: Mapping[str, Any] | None = None,
        citations: list[dict[str, Any]] | None = None,
        final_status: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Read existing tool/model traces and aggregate them into one bundle."""
        invocations = store.get_trace(trace_id, user_id=user_id)
        tool_calls = [
            {
                "step_id": item.get("step_id"),
                "invocation_id": item.get("invocation_id"),
                "tool": item.get("tool_name"),
                "tool_version": item.get("tool_version"),
                "args": None,
                "attempt": item.get("attempt"),
                "max_attempts": item.get("max_attempts"),
                "started_at": item.get("started_at"),
                "duration_ms": item.get("duration_ms"),
                "status": item.get("status"),
                "outcome_class": item.get("outcome_class"),
                "source": None,
                "review_required": item.get("review_required"),
                "fallback_used": bool(item.get("fallback_tool")),
                "result": item.get("result_json") or {},
            }
            for item in invocations
        ]
        model_trace = store.get_model_trace(trace_id)
        model_calls = [model_trace] if isinstance(model_trace, Mapping) else []
        evidence = [
            {
                "tool": call.get("tool"),
                "result": call.get("result"),
            }
            for call in tool_calls
        ]
        return self.build(
            task_id=task_id or trace_id,
            trace_id=trace_id,
            user_intent=user_intent,
            route=route,
            task_plan=task_plan,
            tool_calls=tool_calls,
            model_calls=model_calls,
            input_artifacts=input_artifacts,
            evidence=evidence,
            citations=citations,
            verification=verification,
            final_status=final_status,
        )

    @staticmethod
    def write(bundle: Mapping[str, Any], path: str | Path) -> str:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        safe = sanitize_value(dict(bundle))
        destination.write_text(
            json.dumps(safe, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return str(destination)
