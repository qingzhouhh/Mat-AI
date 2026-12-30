"""Stage 18 acceptance for real Agent/MCP end-to-end workflows.

The acceptance executes seven representative chains through the registered
tool set, persists attempt traces in a temporary SQLite store, and validates
job recovery plus human-review revision materialization in isolated fixtures.
It preserves degraded and review-required tool boundaries instead of treating
every successful contract exchange as a scientific result.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import uuid
from typing import Any, Callable, Mapping, Sequence

from agent.contracts import TaskContext
from agent.execution.timeout_policy import ToolCallTimeout
from agent.execution.tool_executor import ToolAttemptEvent, ToolExecutor
from agent.job_store import (
    claim_next_job,
    connect as connect_job_db,
    create_job,
    get_job,
    get_job_policy,
    job_events,
    request_cancel,
    requeue_stale_jobs,
    set_job_progress,
    update_job,
)
from agent.review_revision import materialize_review_corrections
from agent.review_store import decide_review, get_review, register_review
from agent.secret_safety import sanitize_value
from agent.tool_contracts import (
    ToolCallPolicy,
    hash_tool_input,
    hash_tool_output,
)
from agent.tool_registry import (
    load_callable_tools,
    load_tool_contracts,
    load_tool_policies,
)
from agent.trace_store import ToolTraceStore
from agent.workflows.contracts import TRACE_BUNDLE_SCHEMA, TaskRoute
from agent.workflows.trace_bundle import TraceBundleBuilder
from agent.workflows.verifier import AgentTaskVerifier
from materials_data_service.entity_alignment import (
    align_material_candidates,
    candidate_from_source_record,
)
from materials_data_service.unit_comparison import assess_property_comparability
from mcp_servers.materials_data_tools import clear_materials_data_service_cache


ACCEPTANCE_SCHEMA = "mat-ai/stage18-acceptance/v1"
MATRIX_SCHEMA = "mat-ai/stage18-e2e-matrix/v1"
TRACE_SCHEMA = "mat-ai/stage18-trace-audit/v1"
JOB_SCHEMA = "mat-ai/stage18-job-recovery-audit/v1"
REVIEW_SCHEMA = "mat-ai/stage18-review-revision-audit/v1"
REPORT_DIR_REL = Path("data/reports/stage18")
PAPER_REL = Path("data/papers/P06_Wang2017_STAM_Li-ion结构性能关系.pdf")
USER_ID = "stage18-acceptance"
SESSION_ID = "stage18-session"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _check(
    name: str,
    passed: bool,
    *,
    detail: str,
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "evidence": dict(evidence or {}),
    }


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    return {}


def _envelope_result(call: Mapping[str, Any]) -> dict[str, Any]:
    envelope = _mapping(call.get("envelope"))
    result = envelope.get("result")
    return dict(result) if isinstance(result, Mapping) else {}


def _envelope_status(call: Mapping[str, Any]) -> str:
    return str(_mapping(call.get("envelope")).get("status") or "error")


def _coordinate_space_evidence_consistent(extraction: Mapping[str, Any]) -> bool:
    """Return whether the exported coordinate space matches axis evidence.

    A chart may legitimately have fully calibrated x and y axes while still
    remaining degraded for an unrelated reason (for example an unconfirmed
    legend binding).  Conversely, ``real`` must never appear when either axis
    lacked reliable numeric ticks.  This helper checks the calibration itself
    instead of treating every degraded result as pixel-only.
    """
    space = str(extraction.get("coordinate_space") or "")
    calibration = _mapping(extraction.get("calibration"))
    x_axis = _mapping(calibration.get("x"))
    y_axis = _mapping(calibration.get("y"))
    x_calibrated = bool(calibration.get("x_axis_calibrated"))
    y_calibrated = bool(calibration.get("y_axis_calibrated"))
    x_tick_count = len(x_axis.get("ticks") or [])
    y_tick_count = len(y_axis.get("ticks") or [])
    if space == "real":
        return x_calibrated and y_calibrated and x_tick_count >= 3 and y_tick_count >= 3
    if space == "x_real_y_pixel":
        return x_calibrated and not y_calibrated and x_tick_count >= 3
    return space in {"pixel", "normalized_pixel", "normalized_manual"}


def _safe_report_value(
    value: Any,
    *,
    root: Path,
    temp_root: Path | None = None,
) -> Any:
    """Remove local-root and temporary-root prefixes before report writes."""
    clean = sanitize_value(value)
    root_text = str(root.resolve()).rstrip("/")
    temp_text = str(temp_root.resolve()).rstrip("/") if temp_root else None

    def replace(text: str) -> str:
        output = text
        if root_text:
            output = output.replace(root_text, "<project>")
        if temp_text:
            output = output.replace(temp_text, "<temp>")
        output = re.sub(r"/tmp/(?=[A-Za-z0-9_.-])", "<temp>/", output)
        output = re.sub(r"/root/(?=[A-Za-z0-9_.-])", "<local>/", output)
        return output

    def visit(candidate: Any) -> Any:
        if isinstance(candidate, str):
            return replace(candidate)
        if isinstance(candidate, Mapping):
            return {
                str(key): visit(item)
                for key, item in candidate.items()
            }
        if isinstance(candidate, (list, tuple, set, frozenset)):
            return [visit(item) for item in candidate]
        return candidate

    return visit(clean)


def sanitize_report_value(
    value: Any,
    *,
    root: Path,
    temp_root: Path | None = None,
) -> Any:
    """Public wrapper used by tests and report writers."""
    return _safe_report_value(value, root=root, temp_root=temp_root)


def _artifact_label(
    path: Path,
    *,
    base: Path | None,
    root: Path,
    temp_root: Path,
    prefix: str,
) -> str:
    resolved = path.expanduser().resolve()
    if base is not None:
        try:
            relative = resolved.relative_to(base.resolve())
            return f"{prefix}/{relative.as_posix()}"
        except ValueError:
            pass
    try:
        return f"<project>/{resolved.relative_to(root.resolve()).as_posix()}"
    except ValueError:
        pass
    if temp_root is not None:
        try:
            return f"<temp>/{resolved.relative_to(temp_root.resolve()).as_posix()}"
        except ValueError:
            pass
    return f"<external>/{resolved.name}"


def _artifact_inventory(
    entries: Sequence[tuple[str, Any]],
    *,
    base: Path | None,
    root: Path,
    temp_root: Path,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for label, raw_path in entries:
        if not raw_path or not str(raw_path).strip():
            continue
        path = Path(str(raw_path))
        if not path.is_absolute():
            path = root / path
        label_text = _artifact_label(
            path,
            base=base,
            root=root,
            temp_root=temp_root,
            prefix=label,
        )
        if label_text in seen:
            continue
        seen.add(label_text)
        if path.is_file():
            items.append({
                "label": label_text,
                "exists": True,
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            })
        else:
            items.append({
                "label": label_text,
                "exists": False,
            })
    digest_entries = [
        {
            "label": item["label"],
            "sha256": item.get("sha256"),
            "exists": item["exists"],
        }
        for item in items
    ]
    return {
        "total": len(items),
        "verified": sum(bool(item.get("exists")) for item in items),
        "missing": sum(not bool(item.get("exists")) for item in items),
        "total_bytes": sum(int(item.get("bytes") or 0) for item in items),
        "aggregate_sha256": _stable_sha256(digest_entries),
        "items": items,
    }


def _tool_summary(call: Mapping[str, Any]) -> dict[str, Any]:
    envelope = _mapping(call.get("envelope"))
    error = _mapping(envelope.get("error"))
    fallback = _mapping(envelope.get("fallback"))
    return {
        "tool": str(call.get("tool") or envelope.get("tool") or ""),
        "status": str(envelope.get("status") or "error"),
        "outcome_class": str(envelope.get("outcome_class") or ""),
        "attempts": int(envelope.get("attempts") or 0),
        "duration_ms": round(float(envelope.get("duration_ms") or 0.0), 3),
        "review_required": bool(envelope.get("review_required")),
        "confidence": envelope.get("confidence"),
        "fallback_used": bool(fallback.get("used")),
        "error_code": error.get("code"),
    }


class TraceToolCaller:
    """Execute registered tools and persist every attempt to a trace store."""

    def __init__(
        self,
        *,
        chain_id: str,
        trace_id: str,
        tools: Mapping[str, Callable[..., Any]],
        policies: Mapping[str, ToolCallPolicy],
        versions: Mapping[str, str],
        store: ToolTraceStore,
        user_id: str,
        session_id: str,
        task_id: str,
    ) -> None:
        self.chain_id = chain_id
        self.trace_id = trace_id
        self.user_id = user_id
        self.session_id = session_id
        self.task_id = task_id
        self.store = store
        self.versions = dict(versions)
        self.calls: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []
        self._step_id = 0
        self._active_step = 0
        self._executor = ToolExecutor(
            tools=tools,
            policies=policies,
            versions=versions,
            default_timeout_seconds=900,
            observer=self._observe,
            retry_sleep=lambda _attempt, _backoff: None,
        )

    def _observe(self, event: ToolAttemptEvent) -> None:
        result = dict(event.result)
        error = _mapping(result.get("error"))
        fallback = _mapping(result.get("fallback"))
        version = self.versions.get(event.tool_name, "1.0")
        input_hash = hash_tool_input(
            {"tool": event.tool_name, "kwargs": event.kwargs}
        )
        output_hash = hash_tool_output(result)
        invocation_id = self.store.record(
            trace_id=self.trace_id,
            user_id=self.user_id,
            session_id=self.session_id,
            task_id=self.task_id,
            step_id=self._active_step,
            tool_name=event.tool_name,
            tool_version=version,
            attempt=event.attempt,
            max_attempts=event.max_attempts,
            started_at=event.started_at,
            duration_ms=float(result.get("duration_ms") or 0.0),
            status=str(result.get("status") or "error"),
            outcome_class=str(result.get("outcome_class") or "internal_failure"),
            error_code=str(error.get("code")) if error.get("code") else None,
            error_class=str(error.get("error_class")) if error.get("error_class") else None,
            retryable=bool(error.get("retryable")),
            retry_reason=event.retry_reason,
            fallback_tool=str(fallback.get("tool")) if fallback.get("tool") else None,
            fallback_reason=str(fallback.get("reason")) if fallback.get("reason") else None,
            confidence=(
                float(result["confidence"])
                if result.get("confidence") is not None
                else None
            ),
            review_required=bool(result.get("review_required")),
            input_hash=input_hash,
            output_hash=output_hash,
            result=result,
        )
        self.attempts.append({
            "invocation_id": invocation_id,
            "tool": event.tool_name,
            "attempt": event.attempt,
            "max_attempts": event.max_attempts,
            "status": result.get("status"),
            "outcome_class": result.get("outcome_class"),
            "retry_reason": event.retry_reason,
            "input_hash": input_hash,
            "output_hash": output_hash,
        })

    def execute(self, tool_name: str, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        self._step_id += 1
        self._active_step = self._step_id
        arguments = dict(kwargs)
        envelope = self._executor.execute(tool_name, arguments)
        call = {
            "step_id": self._step_id,
            "tool": tool_name,
            "args": arguments,
            "envelope": envelope,
        }
        self.calls.append(call)
        return call


def _model_trace_for_prediction(
    *,
    trace_id: str,
    root: Path,
    call: Mapping[str, Any],
    formula: str,
) -> dict[str, Any]:
    env = _mapping(call.get("envelope"))
    result = _envelope_result(call)
    model_path = root / "models" / "band_gap_rf.pkl"
    return {
        "schema_version": "mat-ai/model-trace/v1",
        "trace_id": trace_id,
        "model_id": "bandgap-random-forest",
        "model_file": "models/band_gap_rf.pkl",
        "model_sha256": _sha256_file(model_path) if model_path.is_file() else None,
        "task": "band_gap_prediction",
        "status": str(env.get("status") or "error"),
        "latency_ms": round(float(env.get("duration_ms") or 0.0), 3),
        "cache_hit": False,
        "fallback": {"used": bool(_mapping(env.get("fallback")).get("used"))},
        "input": {"formula": formula, "target": result.get("target") or "band_gap"},
        "output": {
            "value": result.get("value"),
            "unit": result.get("unit"),
            "model": result.get("model"),
            "source": result.get("source"),
            "test_r2": result.get("test_r2"),
            "test_mae": result.get("test_mae"),
        },
        "linked_tool_call": {
            "trace_id": trace_id,
            "step_id": call.get("step_id"),
            "tool": call.get("tool"),
            "status": env.get("status"),
        },
        "review_required": bool(env.get("review_required")),
        "boundary": "模型输出是成分随机森林预测，不是实验测量或DFT结果。",
    }


def _classify_chain_status(
    calls: Sequence[Mapping[str, Any]],
    verification: Mapping[str, Any],
    *,
    extra_review_boundary: bool = False,
) -> str:
    envs = [_mapping(call.get("envelope")) for call in calls]
    if (
        any(str(env.get("status") or "") == "error" for env in envs)
        or int(verification.get("error_count") or 0) > 0
        or verification.get("missing_tools")
    ):
        return "failed"
    if (
        any(str(env.get("status") or "") in {"degraded", "partial"} for env in envs)
        or int(verification.get("degraded_count") or 0) > 0
    ):
        return "degraded_behavior"
    if (
        extra_review_boundary
        or any(str(env.get("status") or "") == "needs_review" for env in envs)
        or any(bool(env.get("review_required")) for env in envs)
        or bool(verification.get("review_required"))
        or str(verification.get("status") or "") == "needs_review"
    ):
        return "needs_review_boundary"
    if str(verification.get("status") or "") in {"verified", "contract_verified"}:
        return "verified_behavior"
    return "needs_review_boundary"


def _finish_chain(
    *,
    chain_id: str,
    title: str,
    intent: str,
    input_summary: Mapping[str, Any],
    required_tools: Sequence[str],
    caller: TraceToolCaller,
    checks: Sequence[dict[str, Any]],
    evidence_summary: Mapping[str, Any] | None,
    artifact_summary: Mapping[str, Any] | None,
    model_calls: Sequence[Mapping[str, Any]],
    store: ToolTraceStore,
    root: Path,
    temp_root: Path,
    extra_review_boundary: bool = False,
    execution_plan: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    route = TaskRoute(
        task_type=(
            "pdf_parse"
            if chain_id == "e2e_1"
            else "curve_extraction"
            if chain_id in {"e2e_4", "e2e_5"}
            else "material_structure"
            if chain_id == "e2e_6"
            else "material_property"
        ),
        required_tools=tuple(required_tools),
        required_inputs=tuple(input_summary.keys()),
        execution_plan=tuple(dict(item) for item in (execution_plan or [])),
        verification_requirements=(
            "required_tools_executed",
            "tool_status_preserved",
            "provenance_present",
            "trace_persisted",
        ),
        expected_artifacts=tuple(
            key for key, value in (artifact_summary or {}).items()
            if key.endswith("_count") and int(value or 0) > 0
        ),
        status="needs_review",
        route_source="stage18_acceptance",
        reason="deterministic_stage18_chain",
        workflow_id=chain_id,
        metadata={"acceptance_scope": "real_registered_tools"},
    )
    verifier = AgentTaskVerifier()
    verification = verifier.verify(
        route,
        caller.calls,
        answer="",
        citations=[],
        artifacts=[],
        execution_mode="live",
    )
    persisted = store.get_trace(caller.trace_id, user_id=USER_ID)
    trace_chain = store.get_trace_chain(caller.trace_id, user_id=USER_ID)
    model_trace = store.get_model_trace(caller.trace_id)
    builder = TraceBundleBuilder()
    bundle = builder.from_trace_store(
        store,
        caller.trace_id,
        task_id=chain_id,
        user_intent=intent,
        route=route,
        task_plan={
            "chain_id": chain_id,
            "tool_sequence": list(required_tools),
        },
        input_artifacts=[dict(input_summary)],
        verification=verification,
        citations=[],
        final_status=verification.get("status"),
        user_id=USER_ID,
    )
    status = _classify_chain_status(
        caller.calls,
        verification,
        extra_review_boundary=extra_review_boundary,
    )
    all_checks = list(checks)
    all_checks.append(_check(
        "required_tools_executed",
        not verification.get("missing_tools"),
        detail="所有必需工具均完成真实调用。",
        evidence={"missing_tools": list(verification.get("missing_tools") or [])},
    ))
    all_checks.append(_check(
        "no_tool_execution_errors",
        int(verification.get("error_count") or 0) == 0,
        detail="链路工具无执行级错误；degraded 与 review 边界单独保留。",
        evidence={"error_count": int(verification.get("error_count") or 0)},
    ))
    if any(not item["passed"] for item in all_checks):
        status = "failed"
    behavioral_verified = status != "failed"

    hashes_complete = bool(persisted) and all(
        re.fullmatch(r"[0-9a-f]{64}", str(item.get("input_hash") or ""))
        and re.fullmatch(r"[0-9a-f]{64}", str(item.get("output_hash") or ""))
        for item in persisted
    )
    persisted_statuses = sorted({
        str(item.get("status") or "unknown")
        for item in persisted
    })
    expected_model_count = len(model_calls)
    actual_model_count = 1 if isinstance(model_trace, Mapping) else 0
    model_linkage_verified = expected_model_count == actual_model_count
    if expected_model_count:
        linked = _mapping(_mapping(model_trace).get("linked_tool_call"))
        model_linkage_verified = bool(
            model_linkage_verified
            and linked.get("trace_id") == caller.trace_id
            and linked.get("tool") == "predict_property"
            and linked.get("status") == "ok"
            and _mapping(model_trace).get("model_sha256")
        )

    trace_bundle_ok = bool(
        bundle.get("schema_version") == TRACE_BUNDLE_SCHEMA
        and isinstance(bundle.get("verification"), Mapping)
        and len(bundle.get("tool_calls") or []) == len(persisted)
        and hashes_complete
        and model_linkage_verified
    )

    boundaries: list[str] = []
    if any(str(_mapping(call.get("envelope")).get("status")) in {"degraded", "partial"} for call in caller.calls):
        boundaries.append("degraded_tool_result")
    if any(bool(_mapping(call.get("envelope")).get("review_required")) for call in caller.calls):
        boundaries.append("review_required_by_tool")
    if extra_review_boundary:
        boundaries.append("scientific_or_access_boundary_pending")
    if int(verification.get("degraded_count") or 0):
        boundaries.append("verifier_degraded_count")
    if int(verification.get("review_required") or 0):
        boundaries.append("verifier_review_required")

    issue_codes = sorted({
        str(item.get("code") or "unknown")
        for item in (verification.get("issues") or [])
        if isinstance(item, Mapping)
    })
    matrix_record = {
        "chain_id": chain_id,
        "title": title,
        "status": status,
        "behavioral_verified": behavioral_verified,
        "input": dict(input_summary),
        "required_tools": list(required_tools),
        "executed_tools": list(verification.get("executed_tools") or []),
        "tool_summaries": [_tool_summary(call) for call in caller.calls],
        "verification": {
            "status": verification.get("status"),
            "passed": bool(verification.get("passed")),
            "missing_tools": list(verification.get("missing_tools") or []),
            "error_count": int(verification.get("error_count") or 0),
            "degraded_count": int(verification.get("degraded_count") or 0),
            "review_required": bool(verification.get("review_required")),
            "issue_codes": issue_codes,
            "unit_issue_count": len(verification.get("unit_issues") or []),
            "provenance_issue_count": len(verification.get("provenance_issues") or []),
            "conflict_count": len(verification.get("conflicts") or []),
            "boundary": verification.get("boundary"),
        },
        "checks": all_checks,
        "evidence_summary": dict(evidence_summary or {}),
        "artifacts": dict(artifact_summary or {"total": 0, "verified": 0, "missing": 0}),
        "boundaries": boundaries,
        "trace_id": caller.trace_id,
    }

    trace_record = {
        "chain_id": chain_id,
        "trace_id": caller.trace_id,
        "tool_call_count": len(caller.calls),
        "persisted_attempt_count": len(persisted),
        "trace_chain_step_count": int(trace_chain.get("step_count") or 0),
        "persisted_statuses": persisted_statuses,
        "all_hashes_present": hashes_complete,
        "model_call_count": actual_model_count,
        "model_linkage_verified": model_linkage_verified,
        "bundle_schema_version": bundle.get("schema_version"),
        "bundle_tool_call_count": len(bundle.get("tool_calls") or []),
        "bundle_has_verification": isinstance(bundle.get("verification"), Mapping),
        "bundle_final_status": bundle.get("final_status"),
        "bundle_review_required": bool(bundle.get("review_required")),
        "trace_bundle_verified": trace_bundle_ok,
        "raw_bundle_written_to_workspace": False,
    }
    return matrix_record, trace_record


def _create_caller(
    *,
    chain_id: str,
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> TraceToolCaller:
    trace_id = f"trace_stage18_{chain_id}_{uuid.uuid4().hex[:10]}"
    return TraceToolCaller(
        chain_id=chain_id,
        trace_id=trace_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
        user_id=USER_ID,
        session_id=SESSION_ID,
        task_id=chain_id,
    )


def _run_e2e_1(
    *,
    root: Path,
    temp_root: Path,
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    chain_id = "e2e_1"
    paper_dir = temp_root / "paper_e2e"
    caller = _create_caller(
        chain_id=chain_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
    )
    pdf_path = root / PAPER_REL
    doc_call = caller.execute(
        "extract_pdf_document",
        {"pdf_path": str(pdf_path), "output_dir": str(paper_dir)},
    )
    recipe_call = caller.execute(
        "extract_pdf_recipe",
        {"pdf_path": str(pdf_path), "output_dir": str(paper_dir)},
    )
    figures_call = caller.execute(
        "find_pdf_figures",
        {"pdf_path": str(pdf_path), "output_dir": str(paper_dir)},
    )
    document = _envelope_result(doc_call)
    recipe = _envelope_result(recipe_call)
    figure_result = _envelope_result(figures_call)
    page_text = list(document.get("page_text") or [])
    pages = int(document.get("pages") or 0)
    images = list(document.get("images") or [])
    figures = list(figure_result.get("figures") or [])
    panels = [
        panel
        for figure in figures
        for panel in (figure.get("panels") or [])
        if isinstance(panel, Mapping)
    ]
    line_panels = [
        panel
        for figure in figures
        for panel in (figure.get("line_panels") or [])
        if isinstance(panel, Mapping)
    ]
    recipe_evidence = list(recipe.get("evidence") or [])
    captions = [
        figure for figure in figures
        if str(figure.get("caption") or "").strip()
    ]
    selected_panel: dict[str, Any] | None = None
    selected_figure: dict[str, Any] | None = None
    for figure in figures:
        for panel in figure.get("line_panels") or []:
            if isinstance(panel, Mapping) and Path(str(panel.get("path") or "")).is_file():
                selected_panel = dict(panel)
                selected_figure = dict(figure)
                break
        if selected_panel is not None:
            break
    if selected_panel is None and line_panels:
        selected_panel = dict(line_panels[0])
        selected_id = selected_panel.get("figure_id")
        selected_figure = next(
            (dict(fig) for fig in figures if fig.get("figure_id") == selected_id),
            None,
        )

    artifact_entries: list[tuple[str, Any]] = [
        ("paper", document.get("text_file")),
        ("paper", document.get("manifest_file")),
    ]
    for image in images:
        artifact_entries.append(("paper", image.get("path")))
    for figure in figures:
        artifact_entries.append(("paper", figure.get("path")))
        for panel in figure.get("panels") or []:
            artifact_entries.append(("paper", panel.get("path")))
    artifact_entries.append(("paper", recipe.get("output_file")))
    artifacts = _artifact_inventory(
        artifact_entries,
        base=paper_dir,
        root=root,
        temp_root=temp_root,
    )

    checks = [
        _check(
            "pdf_pages_extracted",
            pages >= 1 and len(page_text) == pages,
            detail="真实 PDF 页数与 page_text 覆盖一致。",
            evidence={"pages": pages, "page_text_entries": len(page_text)},
        ),
        _check(
            "recipe_evidence_present_with_review_boundary",
            bool(recipe_evidence)
            and bool(_mapping(recipe_call.get("envelope")).get("review_required")),
            detail="实验条件草稿包含可追溯证据并保持人工审核边界。",
            evidence={"evidence_count": len(recipe_evidence)},
        ),
        _check(
            "figures_captions_and_panels_linked",
            bool(figures)
            and len(captions) == len(figures)
            and bool(panels)
            and bool(line_panels),
            detail="Figure 具备 Caption、Panel 与折线图路由记录。",
            evidence={
                "figures": len(figures),
                "captions": len(captions),
                "panels": len(panels),
                "line_panels": len(line_panels),
            },
        ),
        _check(
            "real_panel_selected_for_curve_chain",
            bool(selected_panel and Path(str(selected_panel.get("path") or "")).is_file()),
            detail="从真实论文 Figure 中选择可用的折线 Panel。",
            evidence={
                "figure_id": (selected_panel or {}).get("figure_id"),
                "classification": (
                    (selected_panel or {}).get("classification") or {}
                ).get("chart_type"),
            },
        ),
        _check(
            "artifacts_materialized",
            artifacts["missing"] == 0 and artifacts["verified"] > 0,
            detail="文本、图像、Figure 与 Panel 文件均真实落盘。",
            evidence={
                "verified": artifacts["verified"],
                "missing": artifacts["missing"],
            },
        ),
    ]
    record, trace = _finish_chain(
        chain_id=chain_id,
        title="论文分析",
        intent="解析 PDF 页文本、实验条件证据，并提取 Figure、Caption 与 Panel。",
        input_summary={"paper": PAPER_REL.as_posix()},
        required_tools=(
            "extract_pdf_document",
            "extract_pdf_recipe",
            "find_pdf_figures",
        ),
        caller=caller,
        checks=checks,
        evidence_summary={
            "pages": pages,
            "embedded_images": len(images),
            "figures": len(figures),
            "captions": len(captions),
            "panels": len(panels),
            "line_panels": len(line_panels),
            "recipe_evidence": len(recipe_evidence),
            "recipe_degraded": _envelope_status(recipe_call) == "degraded",
            "selected_figure_id": (selected_figure or {}).get("figure_id"),
            "selected_chart_family": (selected_figure or {}).get("chart_family"),
        },
        artifact_summary=artifacts,
        model_calls=[],
        store=store,
        root=root,
        temp_root=temp_root,
        extra_review_boundary=True,
    )
    shared = {
        "panel_path": str(selected_panel.get("path")) if selected_panel else None,
        "figure_id": (selected_panel or {}).get("figure_id"),
        "figure_caption": (selected_figure or {}).get("caption"),
        "paper_dir": str(paper_dir),
    }
    return record, trace, shared


def _run_e2e_2(
    *,
    root: Path,
    temp_root: Path,
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chain_id = "e2e_2"
    caller = _create_caller(
        chain_id=chain_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
    )
    parse_call = caller.execute("parse_composition", {"formula": "Si"})
    resolve_call = caller.execute("resolve_material", {"query": "Si"})
    data_call = caller.execute(
        "query_materials_data",
        {
            "identifier": "Si",
            "operation": "get_material_properties",
            "sources": ["materials_project"],
            "properties": ["band_gap", "density"],
            "limit": 4,
        },
    )
    predict_call = caller.execute(
        "predict_property",
        {"formula": "Si", "target": "band_gap"},
    )
    composition = _envelope_result(parse_call)
    resolution = _envelope_result(resolve_call)
    data = _envelope_result(data_call)
    prediction = _envelope_result(predict_call)
    records = list(data.get("records") or [])
    properties = {
        str(record.get("property"))
        for record in records
        if isinstance(record, Mapping) and record.get("property")
    }
    model_trace = _model_trace_for_prediction(
        trace_id=caller.trace_id,
        root=root,
        call=predict_call,
        formula="Si",
    )
    store.record_model_trace(model_trace)
    prediction_value = prediction.get("value")
    numeric_prediction = isinstance(prediction_value, (int, float)) and not isinstance(prediction_value, bool)
    checks = [
        _check(
            "composition_parsed",
            composition.get("formula") == "Si" and "Si" in (composition.get("elements") or []),
            detail="化学式解析返回真实元素组成。",
        ),
        _check(
            "material_resolution_available",
            _envelope_status(resolve_call) == "ok" and bool(resolution.get("composition")),
            detail="材料解析返回规范化组成与物相候选边界。",
            evidence={"resolution": resolution.get("resolution")},
        ),
        _check(
            "materials_project_properties_returned",
            len(records) >= 2 and {"band_gap", "density"}.issubset(properties),
            detail="本地 MP 查询返回带隙与密度记录，同时保留 local_audit 边界。",
            evidence={"record_count": len(records), "properties": sorted(properties)},
        ),
        _check(
            "local_property_model_inference",
            prediction.get("target") == "band_gap"
            and numeric_prediction
            and prediction.get("unit") == "eV",
            detail="本地随机森林模型完成真实带隙推理。",
            evidence={
                "value": prediction_value,
                "unit": prediction.get("unit"),
                "model": prediction.get("model"),
            },
        ),
    ]
    record, trace = _finish_chain(
        chain_id=chain_id,
        title="材料查询",
        intent="将 Si 从组成解析、材料解析连接到 MP 属性查询和本地性质模型。",
        input_summary={"formula": "Si"},
        required_tools=(
            "parse_composition",
            "resolve_material",
            "query_materials_data",
            "predict_property",
        ),
        caller=caller,
        checks=checks,
        evidence_summary={
            "canonical_formula": resolution.get("canonical_formula"),
            "mp_record_count": len(records),
            "mp_properties": sorted(properties),
            "model_value": prediction_value,
            "model_unit": prediction.get("unit"),
            "model_source": prediction.get("source"),
        },
        artifact_summary={"total": 0, "verified": 0, "missing": 0},
        model_calls=[model_trace],
        store=store,
        root=root,
        temp_root=temp_root,
        extra_review_boundary=True,
    )
    return record, trace


def _run_e2e_3(
    *,
    root: Path,
    temp_root: Path,
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chain_id = "e2e_3"
    caller = _create_caller(
        chain_id=chain_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
    )
    mp_call = caller.execute(
        "query_materials_data",
        {
            "identifier": "TiO2",
            "operation": "get_material_properties",
            "sources": ["materials_project"],
            "properties": ["band_gap", "density"],
            "limit": 10,
        },
    )
    jarvis_call = caller.execute(
        "query_jarvis_material",
        {
            "identifier": "TiO2",
            "properties": ["optb88vdw_bandgap", "density"],
            "limit": 10,
        },
    )
    mp_records = list(_envelope_result(mp_call).get("records") or [])
    jarvis_records = list(_envelope_result(jarvis_call).get("records") or [])
    records = [*mp_records, *jarvis_records]
    alignment = align_material_candidates(records)
    matched_clusters = [
        cluster
        for cluster in alignment.get("clusters", [])
        if int(cluster.get("member_count") or 0) > 1
    ]
    mp_by_id = {
        f"{record.get('source')}:{record.get('material_id')}": record
        for record in mp_records
        if isinstance(record, Mapping)
    }
    jarvis_by_id = {
        f"{record.get('source')}:{record.get('material_id')}": record
        for record in jarvis_records
        if isinstance(record, Mapping)
    }
    comparison_rows: list[dict[str, Any]] = []
    for cluster in matched_clusters:
        member_ids = set(cluster.get("member_candidate_ids") or [])
        for left_id, left in mp_by_id.items():
            if left_id not in member_ids:
                continue
            for right_id, right in jarvis_by_id.items():
                if right_id not in member_ids:
                    continue
                assessment = assess_property_comparability(left, right)
                comparison_rows.append({
                    "left": left_id,
                    "right": right_id,
                    "status": assessment.get("status"),
                    "comparable": bool(assessment.get("comparable")),
                    "reasons": list(assessment.get("reasons") or []),
                    "canonical_unit": (
                        (assessment.get("quantity_comparison") or {}).get("canonical_unit")
                    ),
                })
    checks = [
        _check(
            "mp_and_jarvis_candidates_returned",
            len(mp_records) >= 2 and len(jarvis_records) >= 2,
            detail="两个计算材料源均返回多个 TiO2 候选记录。",
            evidence={
                "materials_project_records": len(mp_records),
                "jarvis_records": len(jarvis_records),
            },
        ),
        _check(
            "structure_supported_clusters_found",
            bool(matched_clusters),
            detail="跨源候选在确定性规则下形成结构证据支持的聚类。",
            evidence={
                "matched_clusters": len(matched_clusters),
                "pair_assessments": len(alignment.get("pair_assessments") or []),
            },
        ),
        _check(
            "property_comparison_keeps_method_boundary",
            bool(comparison_rows)
            and all(not row["comparable"] for row in comparison_rows)
            and all(row["status"] == "needs_review" for row in comparison_rows)
            and all(row["canonical_unit"] in {"eV", "g/cm^3"} for row in comparison_rows),
            detail="单位可对齐，但计算方法未核验等价，性质对比保持 needs_review。",
            evidence={
                "comparison_count": len(comparison_rows),
                "statuses": sorted({str(row["status"]) for row in comparison_rows}),
                "canonical_units": sorted({
                    str(row["canonical_unit"]) for row in comparison_rows
                }),
            },
        ),
    ]
    record, trace = _finish_chain(
        chain_id=chain_id,
        title="跨库材料查询",
        intent="查询 TiO2 的 MP 与 JARVIS 候选，完成结构规则关联和方法边界审查。",
        input_summary={"formula": "TiO2"},
        required_tools=("query_materials_data", "query_jarvis_material"),
        caller=caller,
        checks=checks,
        evidence_summary={
            "mp_record_count": len(mp_records),
            "jarvis_record_count": len(jarvis_records),
            "matched_cluster_count": len(matched_clusters),
            "comparison_count": len(comparison_rows),
            "comparison_statuses": sorted({str(row["status"]) for row in comparison_rows}),
            "canonical_units": sorted({
                str(row["canonical_unit"]) for row in comparison_rows
            }),
            "first_comparisons": comparison_rows[:4],
            "property_comparison_verified": False,
        },
        artifact_summary={"total": 0, "verified": 0, "missing": 0},
        model_calls=[],
        store=store,
        root=root,
        temp_root=temp_root,
        extra_review_boundary=True,
    )
    return record, trace


def _run_e2e_4(
    *,
    root: Path,
    temp_root: Path,
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chain_id = "e2e_4"
    caller = _create_caller(
        chain_id=chain_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
    )
    query_call = caller.execute(
        "query_starrydata2_curves",
        {"material": "Li|S", "limit": 1},
    )
    query_result = _envelope_result(query_call)
    records = list(query_result.get("records") or [])
    first = dict(records[0]) if records and isinstance(records[0], Mapping) else {}
    details = _mapping(first.get("details"))
    axes = _mapping(details.get("axes"))
    x_axis = _mapping(axes.get("x"))
    y_axis = _mapping(axes.get("y"))
    x_values = list(x_axis.get("values") or [])
    y_values = list(y_axis.get("values") or [])
    curve_csv = temp_root / "analysis" / "starry_li_s_curve.csv"
    curve_csv.parent.mkdir(parents=True, exist_ok=True)
    with curve_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "series",
            "x",
            "y",
            "coordinate_space",
            "x_name",
            "x_unit",
            "y_name",
            "y_unit",
        ])
        for x_value, y_value in zip(x_values, y_values):
            writer.writerow([
                str(first.get("property") or "curve"),
                x_value,
                y_value,
                "real",
                x_axis.get("name"),
                x_axis.get("unit"),
                y_axis.get("name"),
                y_axis.get("unit"),
            ])
    analysis_call = caller.execute(
        "analyze_curve_file",
        {
            "curve_file": str(curve_csv),
            "task": "summary",
            "curve_label": str(first.get("property") or "Discharge capacity"),
        },
    )
    analysis = _envelope_result(analysis_call)
    readiness = _mapping(analysis.get("research_readiness"))
    artifacts = _artifact_inventory(
        [("analysis", curve_csv)],
        base=temp_root,
        root=root,
        temp_root=temp_root,
    )
    checks = [
        _check(
            "starrydata2_curve_returned",
            len(records) == 1
            and bool(x_values)
            and len(x_values) == len(y_values),
            detail="Starrydata2 返回带样品、DOI 和单位的真实实验曲线。",
            evidence={
                "record_count": len(records),
                "point_count": len(x_values),
                "x_unit": x_axis.get("unit"),
                "y_unit": y_axis.get("unit"),
            },
        ),
        _check(
            "curve_analysis_uses_real_coordinates",
            _envelope_status(analysis_call) == "ok"
            and analysis.get("coordinate_space") == "real"
            and int(analysis.get("n_points") or 0) == len(x_values),
            detail="实验曲线以 real 坐标写入并完成可追溯数值分析。",
            evidence={
                "coordinate_space": analysis.get("coordinate_space"),
                "n_points": analysis.get("n_points"),
            },
        ),
        _check(
            "scientific_readiness_boundary_preserved",
            readiness.get("level") in {"insufficient_input", "needs_review", "not_applicable"}
            or bool(_mapping(analysis_call.get("envelope")).get("review_required")),
            detail="通用曲线摘要不冒充专门实验结论，保留证据不足边界。",
            evidence={"research_readiness": readiness.get("level")},
        ),
        _check(
            "curve_csv_artifact_verified",
            artifacts["missing"] == 0 and artifacts["verified"] == 1,
            detail="数字化曲线 CSV 已真实落盘并计算摘要。",
        ),
    ]
    record, trace = _finish_chain(
        chain_id=chain_id,
        title="实验曲线查询",
        intent="查询 Starrydata2 的 Li|S 实验曲线并执行带单位边界的确定性分析。",
        input_summary={"material": "Li|S", "source": "starrydata2"},
        required_tools=("query_starrydata2_curves", "analyze_curve_file"),
        caller=caller,
        checks=checks,
        evidence_summary={
            "record_count": len(records),
            "point_count": len(x_values),
            "property": first.get("property"),
            "x_unit": x_axis.get("unit"),
            "y_unit": y_axis.get("unit"),
            "doi": _mapping(details.get("sample")).get("DOI"),
            "coordinate_space": analysis.get("coordinate_space"),
            "analysis_n_points": analysis.get("n_points"),
            "research_readiness": readiness.get("level"),
        },
        artifact_summary=artifacts,
        model_calls=[],
        store=store,
        root=root,
        temp_root=temp_root,
        extra_review_boundary=True,
    )
    return record, trace


def _run_e2e_5(
    *,
    root: Path,
    temp_root: Path,
    shared: Mapping[str, Any],
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chain_id = "e2e_5"
    caller = _create_caller(
        chain_id=chain_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
    )
    panel_path = str(shared.get("panel_path") or "")
    if not panel_path or not Path(panel_path).is_file():
        record, trace = _finish_chain(
            chain_id=chain_id,
            title="论文图表提取",
            intent="对真实论文 Panel 执行图型分类、曲线计数和 MatCurvs 曲线提取。",
            input_summary={
                "source": PAPER_REL.as_posix(),
                "figure_id": shared.get("figure_id"),
                "shared_panel_from": "e2e_1",
            },
            required_tools=(
                "detect_image_type",
                "count_chart_curves_cv",
                "extract_curves",
            ),
            caller=caller,
            checks=[_check(
                "real_panel_available",
                False,
                detail="阶段 18 论文链路没有产出可用 Panel。",
            )],
            evidence_summary={"panel_available": False},
            artifact_summary={"total": 0, "verified": 0, "missing": 0},
            model_calls=[],
            store=store,
            root=root,
            temp_root=temp_root,
            extra_review_boundary=True,
        )
        return record, trace

    detect_call = caller.execute(
        "detect_image_type",
        {"image_path": panel_path},
    )
    count_call = caller.execute(
        "count_chart_curves_cv",
        {"image_path": panel_path},
    )
    extract_call = caller.execute(
        "extract_curves",
        {
            "image_path": panel_path,
            "curve_count": 2,
            "output_id": "stage18_panel_e2e",
        },
    )
    detection = _envelope_result(detect_call)
    count_result = _envelope_result(count_call)
    extraction = _envelope_result(extract_call)
    curves = list(extraction.get("curves") or [])
    csv_files = list(extraction.get("csv_files") or [])
    xlsx_files = list(extraction.get("excel_files") or [])
    extraction_file = extraction.get("extraction_file")
    overlay_file = extraction.get("overlay_file")
    artifact_entries: list[tuple[str, Any]] = [
        ("matcurvs", csv_files[0] if csv_files else None),
        ("matcurvs", csv_files[1] if len(csv_files) > 1 else None),
        ("matcurvs", xlsx_files[0] if xlsx_files else None),
        ("matcurvs", xlsx_files[1] if len(xlsx_files) > 1 else None),
        ("matcurvs", extraction_file),
        ("matcurvs", overlay_file),
    ]
    matcurvs_root = temp_root / "matcurvs_runtime"
    artifacts = _artifact_inventory(
        artifact_entries,
        base=matcurvs_root,
        root=root,
        temp_root=temp_root,
    )
    checks = [
        _check(
            "chart_type_classified",
            detection.get("primary_class") == "line_chart"
            or detection.get("type") == "line_chart",
            detail="真实 Panel 经确定性启发式识别为折线图。",
            evidence={
                "primary_class": detection.get("primary_class") or detection.get("type"),
            },
        ),
        _check(
            "cv_curve_count_available",
            isinstance(count_result.get("curve_count"), int)
            and int(count_result.get("curve_count") or 0) >= 1,
            detail="CV 独立计数返回曲线数及其置信度边界。",
            evidence={
                "curve_count": count_result.get("curve_count"),
                "confidence": count_result.get("confidence"),
                "status": _envelope_status(count_call),
            },
        ),
        _check(
            "matcurvs_curves_extracted",
            int(extraction.get("n_curves") or 0) == 2
            and len(curves) == 2
            and all(list(curve.get("pixel_points") or []) for curve in curves),
            detail="MatCurvs 返回两条带像素轨迹的曲线。",
            evidence={
                "n_curves": extraction.get("n_curves"),
                "curve_count_requested": 2,
            },
        ),
        _check(
            "curve_artifacts_materialized",
            len(csv_files) >= 2
            and len(xlsx_files) >= 2
            and bool(extraction_file)
            and bool(overlay_file)
            and artifacts["missing"] == 0,
            detail="CSV、XLSX、JSON 与 overlay 文件均真实生成。",
            evidence={
                "csv_files": len(csv_files),
                "xlsx_files": len(xlsx_files),
                "verified_artifacts": artifacts["verified"],
            },
        ),
        _check(
            "degraded_status_preserved",
            (
                (
                    _envelope_status(count_call) == "degraded"
                    and bool(count_result.get("degradation_reasons"))
                )
                or (
                    _envelope_status(extract_call) == "degraded"
                    and bool(extraction.get("degradation_reasons"))
                )
            )
            and _coordinate_space_evidence_consistent(extraction),
            detail=(
                "曲线计数或提取的降级原因保持可见；坐标空间与 x/y 轴刻度及标定"
                "证据一致，未无依据提升为 real。"
            ),
            evidence={
                "count_status": _envelope_status(count_call),
                "count_degradation_reasons": list(
                    count_result.get("degradation_reasons") or []
                )[:10],
                "extraction_status": _envelope_status(extract_call),
                "coordinate_space": extraction.get("coordinate_space"),
                "x_axis_calibrated": bool(
                    _mapping(extraction.get("calibration")).get(
                        "x_axis_calibrated"
                    )
                ),
                "y_axis_calibrated": bool(
                    _mapping(extraction.get("calibration")).get(
                        "y_axis_calibrated"
                    )
                ),
                "x_tick_count": len(
                    (_mapping(extraction.get("calibration")).get("x") or {}).get(
                        "ticks"
                    )
                    or []
                ),
                "y_tick_count": len(
                    (_mapping(extraction.get("calibration")).get("y") or {}).get(
                        "ticks"
                    )
                    or []
                ),
                "degradation_reasons": list(extraction.get("degradation_reasons") or [])[:10],
            },
        ),
    ]
    record, trace = _finish_chain(
        chain_id=chain_id,
        title="论文图表提取",
        intent="对真实论文 Panel 执行图型分类、曲线计数、MatCurvs 轨迹提取和产物落盘。",
        input_summary={
            "source": PAPER_REL.as_posix(),
            "figure_id": shared.get("figure_id"),
            "shared_panel_from": "e2e_1",
        },
        required_tools=(
            "detect_image_type",
            "count_chart_curves_cv",
            "extract_curves",
        ),
        caller=caller,
        checks=checks,
        evidence_summary={
            "chart_type": detection.get("primary_class") or detection.get("type"),
            "cv_curve_count": count_result.get("curve_count"),
            "cv_confidence": count_result.get("confidence"),
            "extracted_curve_count": extraction.get("n_curves"),
            "coordinate_space": extraction.get("coordinate_space"),
            "extraction_status": _envelope_status(extract_call),
            "degradation_reasons": list(extraction.get("degradation_reasons") or [])[:10],
        },
        artifact_summary=artifacts,
        model_calls=[],
        store=store,
        root=root,
        temp_root=temp_root,
        extra_review_boundary=True,
    )
    return record, trace


def _run_e2e_6(
    *,
    root: Path,
    temp_root: Path,
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chain_id = "e2e_6"
    caller = _create_caller(
        chain_id=chain_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
    )
    parse_call = caller.execute("parse_composition", {"formula": "SiO2"})
    resolve_call = caller.execute("resolve_material", {"query": "SiO2"})
    structure_call = caller.execute("analyze_structure", {"formula": "SiO2"})
    predict_call = caller.execute(
        "predict_property",
        {"formula": "SiO2", "target": "band_gap"},
    )
    mp_call = caller.execute(
        "query_materials_data",
        {
            "identifier": "SiO2",
            "operation": "get_material_properties",
            "sources": ["materials_project"],
            "properties": ["band_gap", "density"],
            "limit": 5,
        },
    )
    literature_call = caller.execute(
        "search_literature",
        {"query": "SiO2 二氧化硅 XRD", "top_k": 3},
    )
    starry_call = caller.execute(
        "query_starrydata2_curves",
        {"material": "SiO2", "limit": 1},
    )
    composition = _envelope_result(parse_call)
    resolution = _envelope_result(resolve_call)
    structure = _envelope_result(structure_call)
    prediction = _envelope_result(predict_call)
    mp_result = _envelope_result(mp_call)
    literature = _envelope_result(literature_call)
    starry = _envelope_result(starry_call)
    mp_records = list(mp_result.get("records") or [])
    literature_results = list(literature.get("results") or [])
    starry_records = list(starry.get("records") or [])
    phase_candidates = list(resolution.get("phase_candidates") or [])
    model_trace = _model_trace_for_prediction(
        trace_id=caller.trace_id,
        root=root,
        call=predict_call,
        formula="SiO2",
    )
    store.record_model_trace(model_trace)
    prediction_value = prediction.get("value")
    checks = [
        _check(
            "composition_and_structure_available",
            composition.get("formula") == "SiO2"
            and float(structure.get("molar_mass_g_mol") or 0.0) > 0
            and bool(phase_candidates),
            detail="组成、摩尔质量与本地已验证物相候选均可追溯。",
            evidence={
                "molar_mass_g_mol": structure.get("molar_mass_g_mol"),
                "phase_candidates": len(phase_candidates),
            },
        ),
        _check(
            "model_and_computed_property_evidence_returned",
            _envelope_status(predict_call) == "ok"
            and isinstance(prediction_value, (int, float))
            and len(mp_records) >= 2,
            detail="本地性质模型与 MP 计算属性分别返回证据。",
            evidence={
                "model_value": prediction_value,
                "model_unit": prediction.get("unit"),
                "mp_records": len(mp_records),
            },
        ),
        _check(
            "literature_and_experimental_curve_evidence_returned",
            bool(literature_results) and bool(starry_records),
            detail="本地文献检索与 Starrydata2 实验曲线均返回可追溯记录。",
            evidence={
                "literature_results": len(literature_results),
                "starry_records": len(starry_records),
            },
        ),
    ]
    record, trace = _finish_chain(
        chain_id=chain_id,
        title="材料科学分析",
        intent="联合 SiO2 组成、结构、性质模型、MP、文献与实验曲线证据。",
        input_summary={"formula": "SiO2"},
        required_tools=(
            "parse_composition",
            "resolve_material",
            "analyze_structure",
            "predict_property",
            "query_materials_data",
            "search_literature",
            "query_starrydata2_curves",
        ),
        caller=caller,
        checks=checks,
        evidence_summary={
            "molar_mass_g_mol": structure.get("molar_mass_g_mol"),
            "phase_candidates": len(phase_candidates),
            "model_value": prediction_value,
            "model_unit": prediction.get("unit"),
            "mp_record_count": len(mp_records),
            "literature_result_count": len(literature_results),
            "starry_record_count": len(starry_records),
            "scientific_conclusion_verified": False,
        },
        artifact_summary={"total": 0, "verified": 0, "missing": 0},
        model_calls=[model_trace],
        store=store,
        root=root,
        temp_root=temp_root,
        extra_review_boundary=True,
    )
    return record, trace


def _run_e2e_7(
    *,
    root: Path,
    temp_root: Path,
    shared: Mapping[str, Any],
    tools: Mapping[str, Callable[..., Any]],
    policies: Mapping[str, ToolCallPolicy],
    versions: Mapping[str, str],
    store: ToolTraceStore,
) -> tuple[dict[str, Any], dict[str, Any]]:
    chain_id = "e2e_7"
    caller = _create_caller(
        chain_id=chain_id,
        tools=tools,
        policies=policies,
        versions=versions,
        store=store,
    )
    panel_path = str(shared.get("panel_path") or "")
    paper_dir = Path(str(shared.get("paper_dir") or (temp_root / "paper_e2e")))
    pdf_path = root / PAPER_REL
    literature_call = caller.execute(
        "search_literature",
        {"query": "SiO2 二氧化硅 XRD", "top_k": 3},
    )
    recipe_call = caller.execute(
        "extract_pdf_recipe",
        {"pdf_path": str(pdf_path), "output_dir": str(paper_dir)},
    )
    resolve_call = caller.execute("resolve_material", {"query": "SiO2"})
    mp_call = caller.execute(
        "query_materials_data",
        {
            "identifier": "SiO2",
            "operation": "get_material_properties",
            "sources": ["materials_project"],
            "properties": ["band_gap", "density"],
            "limit": 5,
        },
    )
    jarvis_call = caller.execute(
        "query_jarvis_material",
        {
            "identifier": "SiO2",
            "properties": ["optb88vdw_bandgap", "density"],
            "limit": 5,
        },
    )
    starry_call = caller.execute(
        "query_starrydata2_curves",
        {"material": "SiO2", "limit": 1},
    )
    artifact_entries: list[tuple[str, Any]] = []
    extraction_file: Any = None
    if panel_path and Path(panel_path).is_file():
        extract_call = caller.execute(
            "extract_curves",
            {
                "image_path": panel_path,
                "curve_count": 2,
                "output_id": "stage18_comprehensive",
            },
        )
        extraction = _envelope_result(extract_call)
        extraction_file = extraction.get("extraction_file")
        csv_files = list(extraction.get("csv_files") or [])
        xlsx_files = list(extraction.get("excel_files") or [])
        artifact_entries.extend([
            ("matcurvs", csv_files[0] if csv_files else None),
            ("matcurvs", csv_files[1] if len(csv_files) > 1 else None),
            ("matcurvs", xlsx_files[0] if xlsx_files else None),
            ("matcurvs", xlsx_files[1] if len(xlsx_files) > 1 else None),
            ("matcurvs", extraction_file),
            ("matcurvs", extraction.get("overlay_file")),
        ])
    else:
        extract_call = None
        extraction = {}
    literature = _envelope_result(literature_call)
    recipe = _envelope_result(recipe_call)
    resolution = _envelope_result(resolve_call)
    mp_records = list(_envelope_result(mp_call).get("records") or [])
    jarvis_records = list(_envelope_result(jarvis_call).get("records") or [])
    starry_records = list(_envelope_result(starry_call).get("records") or [])
    literature_results = list(literature.get("results") or [])
    recipe_evidence = list(recipe.get("evidence") or [])
    artifacts = _artifact_inventory(
        artifact_entries,
        base=temp_root / "matcurvs_runtime",
        root=root,
        temp_root=temp_root,
    )
    local_audit_calls = [mp_call, jarvis_call, starry_call]
    checks = [
        _check(
            "paper_and_literature_evidence_returned",
            bool(literature_results) and bool(recipe_evidence),
            detail="本地文献与论文实验条件证据均返回。",
            evidence={
                "literature_results": len(literature_results),
                "recipe_evidence": len(recipe_evidence),
            },
        ),
        _check(
            "material_entity_and_cross_source_records_returned",
            resolution.get("canonical_formula") == "SiO2"
            and bool(mp_records)
            and bool(jarvis_records)
            and bool(starry_records),
            detail="SiO2 实体解析后可访问 MP、JARVIS 与 Starrydata2 本地记录。",
            evidence={
                "mp_records": len(mp_records),
                "jarvis_records": len(jarvis_records),
                "starry_records": len(starry_records),
            },
        ),
        _check(
            "matcurvs_curve_analysis_executed",
            extract_call is not None
            and int(extraction.get("n_curves") or 0) >= 1
            and artifacts["missing"] == 0
            and artifacts["verified"] >= 1,
            detail="真实论文 Panel 经 MatCurvs 提取，并验证输出产物存在。",
            evidence={
                "extracted_curves": extraction.get("n_curves"),
                "verified_artifacts": artifacts["verified"],
                "extraction_status": _envelope_status(extract_call) if extract_call else "missing",
            },
        ),
        _check(
            "local_audit_boundary_retained",
            all(
                bool(_mapping(call.get("envelope")).get("review_required"))
                for call in local_audit_calls
            ),
            detail="外部材料数据只在 local_audit 下查询，未提升为生产暴露。",
        ),
    ]
    record, trace = _finish_chain(
        chain_id=chain_id,
        title="综合材料研究任务",
        intent=(
            "围绕 SiO2 联合论文证据、材料实体解析、MP/JARVIS/Starrydata2 "
            "本地记录与真实论文 Panel 的 MatCurvs 曲线提取。"
        ),
        input_summary={
            "question": "SiO2 的结构、性质、文献与实验曲线证据",
            "shared_panel_from": "e2e_1",
            "figure_id": shared.get("figure_id"),
        },
        required_tools=(
            "search_literature",
            "extract_pdf_recipe",
            "resolve_material",
            "query_materials_data",
            "query_jarvis_material",
            "query_starrydata2_curves",
            "extract_curves",
        ),
        caller=caller,
        checks=checks,
        evidence_summary={
            "literature_results": len(literature_results),
            "recipe_evidence": len(recipe_evidence),
            "mp_records": len(mp_records),
            "jarvis_records": len(jarvis_records),
            "starry_records": len(starry_records),
            "extracted_curves": extraction.get("n_curves"),
            "extraction_status": _envelope_status(extract_call) if extract_call else "missing",
            "scientific_conclusion_verified": False,
            "production_data_exposure_verified": False,
        },
        artifact_summary=artifacts,
        model_calls=[],
        store=store,
        root=root,
        temp_root=temp_root,
        extra_review_boundary=True,
        execution_plan=(
            {"stage": "literature_and_paper_evidence", "tools": ["search_literature", "extract_pdf_recipe"]},
            {"stage": "entity_and_data_queries", "tools": ["resolve_material", "query_materials_data", "query_jarvis_material", "query_starrydata2_curves"]},
            {"stage": "curve_extraction", "tools": ["extract_curves"]},
        ),
    )
    return record, trace


def run_stage18_job_recovery_audit(temp_dir: str | Path) -> dict[str, Any]:
    """Validate durable job transitions, cancellation and retry behavior."""
    db_path = Path(temp_dir) / "stage18_jobs.sqlite3"
    checks: list[dict[str, Any]] = []
    context = TaskContext(
        user_id="stage18-job-user",
        session_id="stage18-job-session",
        task_id="stage18-job-audit",
        workflow_id="stage18-job-audit",
        request_id="stage18-idempotent-request",
    )

    first = create_job(
        context,
        "agent.chat",
        {"question": "idempotency"},
        db_path=db_path,
    )
    second = create_job(
        context,
        "agent.chat",
        {"question": "idempotency"},
        db_path=db_path,
    )
    conflict_raised = False
    try:
        create_job(
            context,
            "agent.chat",
            {"question": "different payload"},
            db_path=db_path,
        )
    except ValueError as exc:
        conflict_raised = str(exc) == "request_id_conflict"
    checks.append(_check(
        "idempotent_create_and_request_conflict",
        first.get("created") is True
        and second.get("created") is False
        and first["job"]["job_id"] == second["job"]["job_id"]
        and conflict_raised,
        detail="同一 request_id 与相同输入幂等；不同输入触发 request_id_conflict。",
    ))

    claimed = claim_next_job(db_path=db_path)
    job_id = str((claimed or {}).get("job_id") or first["job"]["job_id"])
    set_job_progress(
        job_id,
        progress=0.4,
        checkpoint={"phase": "parse", "page": 2},
        emit_event=True,
        db_path=db_path,
    )
    progressed = get_job(job_id, db_path=db_path) or {}
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        checkpoint={"phase": "done"},
        result={"answer": "fixture"},
        db_path=db_path,
    )
    events = job_events(job_id, db_path=db_path)
    event_types = [str(item.get("event_type")) for item in events]
    event_ids = [int(item.get("event_id") or 0) for item in events]
    checks.append(_check(
        "claim_progress_checkpoint_and_event_order",
        bool(claimed)
        and str((claimed or {}).get("status")) == "running"
        and int((claimed or {}).get("attempt_count") or 0) == 1
        and float(progressed.get("progress") or 0.0) == 0.4
        and _mapping(progressed.get("checkpoint_json")) == {"phase": "parse", "page": 2}
        and event_ids == sorted(event_ids)
        and {"queued", "claimed", "progress", "succeeded"}.issubset(set(event_types)),
        detail="队列领取、进度/checkpoint 与有序事件持久化一致。",
        evidence={"event_types": event_types},
    ))

    queued_context = TaskContext(
        user_id=context.user_id,
        session_id=context.session_id,
        task_id="stage18-cancel-queued",
        request_id="stage18-cancel-queued",
    )
    queued = create_job(
        queued_context,
        "agent.chat",
        {"question": "cancel queued"},
        db_path=db_path,
    )
    cancelled = request_cancel(queued["job"]["job_id"], db_path=db_path)
    checks.append(_check(
        "queued_cancellation",
        str(cancelled.get("status")) == "cancelled"
        and bool(cancelled.get("cancel_requested")),
        detail="queued 任务可直接取消并记录 cancelled 事件。",
    ))

    running_context = TaskContext(
        user_id=context.user_id,
        session_id=context.session_id,
        task_id="stage18-cancel-running",
        request_id="stage18-cancel-running",
    )
    running = create_job(
        running_context,
        "matcurvs.extract",
        {"image": "fixture"},
        db_path=db_path,
    )
    running_id = running["job"]["job_id"]
    claim_next_job(db_path=db_path)
    requested = request_cancel(running_id, db_path=db_path)
    _backdate_job(db_path, running_id, age_seconds=3600)
    requeued_count = requeue_stale_jobs(stale_after_seconds=5, db_path=db_path)
    recovered = get_job(running_id, db_path=db_path) or {}
    checks.append(_check(
        "cooperative_running_cancellation",
        str(requested.get("status")) == "running"
        and bool(requested.get("cancel_requested"))
        and requeued_count == 0
        and str(recovered.get("status")) == "cancelled",
        detail="running 任务先记录 cancel_requested，租约恢复时转为 cancelled。",
    ))

    retry_context = TaskContext(
        user_id=context.user_id,
        session_id=context.session_id,
        task_id="stage18-stale-retry",
        request_id="stage18-stale-retry",
    )
    retry_job = create_job(
        retry_context,
        "matcurvs.extract",
        {"image": "fixture"},
        db_path=db_path,
    )
    retry_id = retry_job["job"]["job_id"]
    first_claim = claim_next_job(db_path=db_path)
    _backdate_job(db_path, retry_id, age_seconds=3600)
    first_requeue = requeue_stale_jobs(stale_after_seconds=5, db_path=db_path)
    after_requeue = get_job(retry_id, db_path=db_path) or {}
    second_claim = claim_next_job(db_path=db_path)
    _backdate_job(db_path, retry_id, age_seconds=3600)
    second_requeue = requeue_stale_jobs(stale_after_seconds=5, db_path=db_path)
    exhausted = get_job(retry_id, db_path=db_path) or {}
    retry_events = job_events(retry_id, db_path=db_path)
    retry_event_types = [str(item.get("event_type")) for item in retry_events]
    checks.append(_check(
        "stale_lease_requeue_and_max_attempt_exhaustion",
        str((first_claim or {}).get("job_id")) == retry_id
        and first_requeue == 1
        and str(after_requeue.get("status")) == "queued"
        and str((second_claim or {}).get("job_id")) == retry_id
        and int((second_claim or {}).get("attempt_count") or 0) == 2
        and second_requeue == 0
        and str(exhausted.get("status")) == "failed"
        and str(exhausted.get("error_code")) == "stale_attempts_exhausted"
        and "lease_expired" in retry_event_types,
        detail="过期租约在一次重排后耗尽 max_attempts，并记录失败原因。",
        evidence={"event_types": retry_event_types},
    ))

    policy = get_job_policy("matcurvs.extract")
    checks.append(_check(
        "job_timeout_retry_and_deadline_policy",
        policy.timeout_seconds > 0
        and policy.max_attempts >= 2
        and bool(policy.retryable_classes)
        and int(policy.total_deadline_seconds or 0) > policy.timeout_seconds
        and int(policy.stale_after_seconds or 0) > 0,
        detail="任务策略显式记录 timeout、max_attempts、可重试类别、总 deadline 与 stale lease。",
        evidence={
            "timeout_seconds": policy.timeout_seconds,
            "max_attempts": policy.max_attempts,
            "retryable_classes": sorted(policy.retryable_classes),
            "total_deadline_seconds": policy.total_deadline_seconds,
            "stale_after_seconds": policy.stale_after_seconds,
        },
    ))

    tool_fixture = _tool_executor_fault_fixture()
    checks.append(_check(
        "tool_timeout_retry_and_degradation_fixture",
        tool_fixture["retry_attempts"] == 2
        and tool_fixture["retry_final_status"] == "ok"
        and tool_fixture["first_retry_reason"].startswith("model_failure:")
        and tool_fixture["degraded_status"] == "degraded"
        and tool_fixture["fallback_used"] is True,
        detail="隔离 ToolExecutor 夹具验证 timeout 重试、max_attempts 上限与 degraded fallback 记录。",
        evidence=tool_fixture,
    ))

    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": JOB_SCHEMA,
        "generated_at": _utc_now(),
        "ok": not failed,
        "scope": "temporary_sqlite_state_machine_and_tool_executor_fixture",
        "checks": checks,
        "failed_checks": failed,
        "summary": {
            "jobs_created": 4,
            "events_observed": len(events) + len(retry_events),
            "max_attempts_exhaustion_code": "stale_attempts_exhausted",
        },
        "flags": {
            "worker_process_execution_verified": False,
            "persisted_state_machine_verified": not failed,
            "production_job_db_modified": False,
            "production_services_modified": False,
        },
    }


def _backdate_job(db_path: Path, job_id: str, *, age_seconds: int) -> None:
    past = (
        datetime.now(timezone.utc) - timedelta(seconds=max(1, int(age_seconds)))
    ).isoformat()
    connection = connect_job_db(db_path)
    try:
        connection.execute(
            "UPDATE jobs SET updated_at=? WHERE job_id=?",
            (past, job_id),
        )
        connection.commit()
    finally:
        connection.close()


def _tool_executor_fault_fixture() -> dict[str, Any]:
    attempts_seen = 0
    events: list[ToolAttemptEvent] = []

    def flaky_tool(**_kwargs: Any) -> dict[str, Any]:
        nonlocal attempts_seen
        attempts_seen += 1
        return {"status": "ok", "value": 7}

    def timeout_runner(
        function: Callable[..., Any],
        kwargs: dict[str, Any],
        *,
        tool_name: str,
        timeout_seconds: float,
    ) -> Any:
        nonlocal attempts_seen
        if attempts_seen == 0:
            attempts_seen += 1
            raise ToolCallTimeout(tool_name, timeout_seconds)
        return function(**kwargs)

    policy = ToolCallPolicy(
        timeout_seconds=1,
        max_attempts=2,
        retry_backoff_seconds=0.0,
        retryable_outcomes=frozenset({"model_failure"}),
        read_only=True,
        idempotent=True,
    )
    executor = ToolExecutor(
        tools={"fixture_flaky": flaky_tool},
        policies={"fixture_flaky": policy},
        observer=events.append,
        retry_sleep=lambda _attempt, _backoff: None,
        timeout_runner=timeout_runner,
    )
    retry_result = executor.execute("fixture_flaky", {"x": 1})
    first_retry_reason = (
        events[0].retry_reason
        if events and events[0].retry_reason
        else ""
    )

    degraded_executor = ToolExecutor(
        tools={
            "fixture_degraded": lambda **_kwargs: {
                "status": "degraded",
                "result": {"value": 1, "fallback_tool": "fixture_fallback"},
                "review_required": True,
                "caveat": "fixture degraded response",
            }
        },
        policies={},
        retry_sleep=lambda _attempt, _backoff: None,
    )
    degraded = degraded_executor.execute("fixture_degraded", {})
    return {
        "retry_attempts": int(retry_result.get("attempts") or 0),
        "retry_final_status": retry_result.get("status"),
        "first_retry_reason": first_retry_reason,
        "degraded_status": degraded.get("status"),
        "fallback_used": bool((degraded.get("fallback") or {}).get("used")),
    }


def run_stage18_review_revision_audit(temp_dir: str | Path) -> dict[str, Any]:
    """Validate immutable correction materialization and repeated-call idempotency."""
    temp_root = Path(temp_dir)
    project_root = temp_root / "review_project"
    db_path = temp_root / "stage18_reviews.sqlite3"
    parent_path = project_root / "data" / "extractions" / "stage18_parent.json"
    parent_path.parent.mkdir(parents=True, exist_ok=True)
    parent_document = {
        "schema_version": "materials-agent/extraction/v1",
        "result": {
            "curves": [
                {
                    "curve_index": 1,
                    "label": "curve_1",
                    "coordinate_space": "pixel",
                    "pixel_points": [[0.0, 10.0], [1.0, 20.0]],
                    "x_real_y_pixel_points": [],
                },
                {
                    "curve_index": 2,
                    "label": "curve_2",
                    "coordinate_space": "pixel",
                    "pixel_points": [[0.0, 5.0], [1.0, 15.0]],
                    "x_real_y_pixel_points": [],
                },
            ],
            "peak_analysis": [],
            "semantic_context": {
                "series_labels": ["curve_1", "curve_2"],
                "series_bindings": [],
            },
        },
    }
    parent_path.write_text(
        json.dumps(parent_document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    parent_sha_before = _sha256_file(parent_path)
    review = register_review(
        user_id="stage18-review-user",
        job_id="stage18-review-job",
        operation="matcurvs.extract",
        item_key="stage18_curve_review",
        scope="fixture_review",
        display_name="stage18 fixture",
        result_file=str(parent_path),
        source="stage18_acceptance",
        reasons=["axis_and_label_need_review"],
        caveat="stage18 fixture only",
        payload={"curve_count": 2},
        db_path=db_path,
    )
    corrections = {
        "legend_bindings": [
            {"curve_index": 1, "label": "sample_A"},
            {"curve_index": 2, "label": "sample_B"},
        ],
        "peaks": [
            {
                "curve_index": 1,
                "peaks": [
                    {"peak_position": 25.0, "relative_intensity": 1.0},
                ],
            }
        ],
        "family": "XRD",
        "material_context": {"formula": "LiFePO4"},
        "notes": "stage18 isolated review fixture",
    }
    decided = decide_review(
        str(review["review_id"]),
        decision="request_changes",
        reviewer="stage18-reviewer",
        notes="fixture correction",
        corrections=corrections,
        user_id="stage18-review-user",
        db_path=db_path,
    )
    persisted_review = get_review(str(review["review_id"]), db_path=db_path) or {}
    first = materialize_review_corrections(
        decided or persisted_review,
        corrections,
        reviewer="stage18-reviewer",
        root=project_root,
    )
    corrected_file = Path(str(first.get("corrected_file") or ""))
    corrected_document = json.loads(corrected_file.read_text(encoding="utf-8"))
    training_record_path = Path(str(first.get("training_record") or ""))
    training_manifest_path = Path(str(first.get("training_manifest") or ""))
    training_record = json.loads(training_record_path.read_text(encoding="utf-8"))
    first_line_count = len([
        line for line in training_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ])
    second = materialize_review_corrections(
        decided or persisted_review,
        corrections,
        reviewer="stage18-reviewer",
        root=project_root,
    )
    second_line_count = len([
        line for line in training_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ])
    parent_sha_after = _sha256_file(parent_path)
    artifact_id = str(first.get("artifact_id") or "")
    artifact_metadata = (
        project_root / "data" / "artifacts" / artifact_id[:2] / f"{artifact_id}.json"
        if artifact_id
        else Path("")
    )
    corrected_review_meta = _mapping(corrected_document.get("review_revision"))
    corrected_curves = list((corrected_document.get("curves") or []))
    checks = [
        _check(
            "review_decision_recorded",
            str(persisted_review.get("status")) == "changes_requested"
            and str(persisted_review.get("decision")) == "request_changes",
            detail="审核决定与提交的修正内容持久化到临时审核数据库。",
        ),
        _check(
            "parent_artifact_unchanged",
            parent_sha_before == parent_sha_after
            and str(first.get("parent_sha256")) == parent_sha_before
            and bool(first.get("parent_unchanged")),
            detail="修订不修改父提取 JSON，父 SHA-256 前后一致。",
            evidence={"parent_sha256": parent_sha_before},
        ),
        _check(
            "corrected_artifact_materialized",
            corrected_file.is_file()
            and corrected_file.resolve() != parent_path.resolve()
            and corrected_review_meta.get("review_id") == review["review_id"]
            and len(corrected_curves) == 2
            and corrected_curves[0].get("label") == "sample_A"
            and corrected_curves[1].get("label") == "sample_B"
            and (corrected_document.get("material_context") or {}).get("formula") == "LiFePO4",
            detail="修正后的曲线标签、峰和材料上下文写入独立 revision JSON。",
        ),
        _check(
            "training_record_and_manifest_materialized",
            training_record_path.is_file()
            and training_manifest_path.is_file()
            and training_record.get("source_type") == "human_review"
            and training_record.get("use_for_training") is True
            and first_line_count == 1,
            detail="人工修订生成 training record 并写入训练清单。",
            evidence={"manifest_lines": first_line_count},
        ),
        _check(
            "revision_artifact_registered",
            bool(artifact_id) and artifact_metadata.is_file(),
            detail="修正产物登记到临时 content-addressed artifact store。",
        ),
        _check(
            "repeated_correction_is_idempotent",
            second.get("revision_id") == first.get("revision_id")
            and second.get("corrected_file") == first.get("corrected_file")
            and second_line_count == first_line_count,
            detail="相同父产物与相同修正重复提交返回同一 revision，不追加重复训练记录。",
            evidence={"manifest_lines": second_line_count},
        ),
    ]
    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": REVIEW_SCHEMA,
        "generated_at": _utc_now(),
        "ok": not failed,
        "scope": "isolated_temporary_project_root",
        "checks": checks,
        "failed_checks": failed,
        "summary": {
            "review_id": review["review_id"],
            "revision_id": first.get("revision_id"),
            "parent_sha256": parent_sha_before,
            "corrected_sha256": first.get("corrected_sha256"),
            "training_manifest_lines": second_line_count,
            "idempotent_repeat": second.get("revision_id") == first.get("revision_id"),
        },
        "flags": {
            "production_review_db_modified": False,
            "production_artifacts_modified": False,
            "parent_extraction_immutable": parent_sha_before == parent_sha_after,
        },
    }


def _targets(output: Path) -> dict[str, Path]:
    return {
        "acceptance": output / "stage18_acceptance.json",
        "acceptance_md": output / "stage18_acceptance.md",
        "matrix": output / "stage18_e2e_matrix.json",
        "trace": output / "stage18_trace_audit.json",
        "job": output / "stage18_job_recovery_audit.json",
        "review": output / "stage18_review_revision_audit.json",
    }


def run_stage18_acceptance(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_DIR_REL
    )
    targets = _targets(output)
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        relative = ", ".join(
            path.relative_to(root).as_posix()
            if path.is_relative_to(root)
            else path.name
            for path in existing
        )
        raise FileExistsError(f"Stage 18 outputs already exist: {relative}")

    tools = load_callable_tools()
    policies = load_tool_policies()
    contracts = load_tool_contracts()
    versions = {
        name: str(contract.version)
        for name, contract in contracts.items()
    }
    required_registry_tools = {
        "extract_pdf_document",
        "extract_pdf_recipe",
        "find_pdf_figures",
        "parse_composition",
        "resolve_material",
        "query_materials_data",
        "predict_property",
        "query_jarvis_material",
        "query_starrydata2_curves",
        "analyze_curve_file",
        "detect_image_type",
        "count_chart_curves_cv",
        "extract_curves",
        "analyze_structure",
        "search_literature",
    }

    original_access_mode = os.environ.get("MATERIALS_DATA_ACCESS_MODE")
    original_output_root = os.environ.get("MATCURVS_OUTPUT_ROOT")
    original_cache_root = os.environ.get("MATCURVS_CACHE_ROOT")
    original_disable_trajectory_cache = os.environ.get(
        "MATCURVS_DISABLE_TRAJECTORY_CACHE"
    )
    chains: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    shared: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="mat_ai_stage18_") as temp_text:
        temp_root = Path(temp_text)
        trace_store = ToolTraceStore(temp_root / "stage18_trace.sqlite3")
        os.environ["MATERIALS_DATA_ACCESS_MODE"] = "local_audit"
        os.environ["MATCURVS_OUTPUT_ROOT"] = str(temp_root / "matcurvs_runtime")
        os.environ["MATCURVS_CACHE_ROOT"] = str(temp_root / "matcurvs_cache")
        os.environ["MATCURVS_DISABLE_TRAJECTORY_CACHE"] = "1"
        clear_materials_data_service_cache()
        try:
            runners = [
                ("e2e_1", _run_e2e_1),
                ("e2e_2", _run_e2e_2),
                ("e2e_3", _run_e2e_3),
                ("e2e_4", _run_e2e_4),
                ("e2e_5", _run_e2e_5),
                ("e2e_6", _run_e2e_6),
                ("e2e_7", _run_e2e_7),
            ]
            for chain_id, runner in runners:
                try:
                    if chain_id in {"e2e_5", "e2e_7"}:
                        result = runner(
                            root=root,
                            temp_root=temp_root,
                            shared=shared,
                            tools=tools,
                            policies=policies,
                            versions=versions,
                            store=trace_store,
                        )
                    else:
                        result = runner(
                            root=root,
                            temp_root=temp_root,
                            tools=tools,
                            policies=policies,
                            versions=versions,
                            store=trace_store,
                        )
                    if chain_id == "e2e_1":
                        chain_record, trace_record, shared_value = result
                        shared.update(shared_value)
                    else:
                        chain_record, trace_record = result
                    chains.append(chain_record)
                    traces.append(trace_record)
                except Exception as exc:
                    trace_id = f"trace_stage18_{chain_id}_failed_{uuid.uuid4().hex[:8]}"
                    failure = {
                        "chain_id": chain_id,
                        "title": chain_id,
                        "status": "failed",
                        "behavioral_verified": False,
                        "input": {},
                        "required_tools": [],
                        "executed_tools": [],
                        "tool_summaries": [],
                        "verification": {
                            "status": "failed",
                            "passed": False,
                            "missing_tools": [],
                            "error_count": 1,
                            "degraded_count": 0,
                            "review_required": True,
                            "issue_codes": ["chain_exception"],
                        },
                        "checks": [_check(
                            "chain_execution",
                            False,
                            detail=f"{type(exc).__name__}: {exc}",
                        )],
                        "evidence_summary": {},
                        "artifacts": {"total": 0, "verified": 0, "missing": 0},
                        "boundaries": ["chain_exception"],
                        "trace_id": trace_id,
                    }
                    chains.append(failure)
                    traces.append({
                        "chain_id": chain_id,
                        "trace_id": trace_id,
                        "tool_call_count": 0,
                        "persisted_attempt_count": 0,
                        "trace_chain_step_count": 0,
                        "persisted_statuses": [],
                        "all_hashes_present": False,
                        "model_call_count": 0,
                        "model_linkage_verified": False,
                        "bundle_schema_version": None,
                        "bundle_tool_call_count": 0,
                        "bundle_has_verification": False,
                        "bundle_final_status": "failed",
                        "bundle_review_required": True,
                        "trace_bundle_verified": False,
                        "raw_bundle_written_to_workspace": False,
                    })
        finally:
            if original_access_mode is None:
                os.environ.pop("MATERIALS_DATA_ACCESS_MODE", None)
            else:
                os.environ["MATERIALS_DATA_ACCESS_MODE"] = original_access_mode
            if original_output_root is None:
                os.environ.pop("MATCURVS_OUTPUT_ROOT", None)
            else:
                os.environ["MATCURVS_OUTPUT_ROOT"] = original_output_root
            if original_cache_root is None:
                os.environ.pop("MATCURVS_CACHE_ROOT", None)
            else:
                os.environ["MATCURVS_CACHE_ROOT"] = original_cache_root
            if original_disable_trajectory_cache is None:
                os.environ.pop("MATCURVS_DISABLE_TRAJECTORY_CACHE", None)
            else:
                os.environ["MATCURVS_DISABLE_TRAJECTORY_CACHE"] = (
                    original_disable_trajectory_cache
                )
            clear_materials_data_service_cache()

        job_audit = run_stage18_job_recovery_audit(temp_root / "job_audit")
        review_audit = run_stage18_review_revision_audit(temp_root / "review_audit")

    registered = bool(required_registry_tools.issubset(set(tools)))
    status_counts: dict[str, int] = {}
    for chain in chains:
        status_counts[chain["status"]] = status_counts.get(chain["status"], 0) + 1
    trace_ok = all(item.get("trace_bundle_verified") for item in traces)
    model_trace_chains = [
        item for item in traces if item.get("model_call_count")
    ]
    model_linkage_ok = (
        len(model_trace_chains) == 2
        and all(item.get("model_linkage_verified") for item in model_trace_chains)
    )
    degraded_preserved = sum(
        item["status"] == "degraded_behavior" for item in chains
    ) >= 2
    review_preserved = sum(
        "review_required_by_tool" in item.get("boundaries", [])
        or "scientific_or_access_boundary_pending" in item.get("boundaries", [])
        for item in chains
    ) >= 4
    checks = [
        _check(
            "required_tools_registered",
            registered,
            detail="七条链路使用的 15 个工具均在统一 Tool Registry 中登记。",
            evidence={"required_tool_count": len(required_registry_tools)},
        ),
        _check(
            "seven_real_e2e_chains_behaviorally_verified",
            len(chains) == 7
            and all(item.get("behavioral_verified") for item in chains),
            detail="七类任务均使用真实本地输入完成行为验证，未用 mock 替代。",
            evidence={"status_counts": status_counts},
        ),
        _check(
            "real_trace_persistence_and_replay_verified",
            trace_ok and bool(traces),
            detail="每次工具尝试写入临时 Trace Store，并可重建任务级 Trace Bundle。",
            evidence={"trace_count": len(traces)},
        ),
        _check(
            "model_to_tool_trace_linkage_verified",
            model_linkage_ok,
            detail="E2E 2 与 E2E 6 的本地 BandGap 模型推理与实际工具调用通过 trace_id 关联。",
        ),
        _check(
            "degraded_and_review_boundaries_preserved",
            degraded_preserved and review_preserved,
            detail="MatCurvs/PDF/外部数据链路保留 degraded 或 needs_review 边界。",
            evidence={
                "degraded_chains": sum(
                    item["status"] == "degraded_behavior" for item in chains
                ),
                "review_boundary_chains": sum(
                    bool(set(item.get("boundaries", [])) & {
                        "review_required_by_tool",
                        "scientific_or_access_boundary_pending",
                    })
                    for item in chains
                ),
            },
        ),
        _check(
            "job_recovery_verified_in_temp_db",
            bool(job_audit.get("ok")),
            detail="临时 SQLite 验证幂等、冲突、取消、租约恢复、重试上限和策略值。",
        ),
        _check(
            "review_revision_verified_in_isolated_root",
            bool(review_audit.get("ok")),
            detail="隔离项目根验证父产物不变、修订落盘、训练清单与幂等重复。",
        ),
        _check(
            "environment_restored_after_acceptance",
            os.environ.get("MATERIALS_DATA_ACCESS_MODE") == original_access_mode
            and os.environ.get("MATCURVS_OUTPUT_ROOT") == original_output_root
            and os.environ.get("MATCURVS_CACHE_ROOT") == original_cache_root
            and os.environ.get("MATCURVS_DISABLE_TRAJECTORY_CACHE")
            == original_disable_trajectory_cache,
            detail="数据访问模式与 MatCurvs 临时输出、缓存环境变量在验收后恢复。",
        ),
    ]
    failed_checks = [item["name"] for item in checks if not item["passed"]]

    matrix = {
        "schema_version": MATRIX_SCHEMA,
        "generated_at": _utc_now(),
        "ok": all(item.get("behavioral_verified") for item in chains),
        "chain_count": len(chains),
        "status_counts": status_counts,
        "chains": chains,
    }
    trace_audit = {
        "schema_version": TRACE_SCHEMA,
        "generated_at": _utc_now(),
        "ok": trace_ok,
        "trace_store_scope": "temporary_sqlite",
        "trace_count": len(traces),
        "total_tool_calls": sum(int(item.get("tool_call_count") or 0) for item in traces),
        "total_persisted_attempts": sum(
            int(item.get("persisted_attempt_count") or 0) for item in traces
        ),
        "model_trace_count": sum(int(item.get("model_call_count") or 0) for item in traces),
        "chains": traces,
    }
    report = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": _utc_now(),
        "ok": not failed_checks,
        "status": (
            "verified_with_explicit_boundaries"
            if not failed_checks
            else "failed"
        ),
        "acceptance_levels": {
            "seven_e2e_behavior_verified": matrix["ok"],
            "real_registered_tool_chain_verified": matrix["ok"],
            "trace_persistence_and_replay_verified": trace_audit["ok"],
            "model_to_tool_trace_linkage_verified": model_linkage_ok,
            "job_recovery_verified": bool(job_audit.get("ok")),
            "review_revision_verified": bool(review_audit.get("ok")),
            "degraded_boundaries_preserved": degraded_preserved,
            "review_boundaries_preserved": review_preserved,
            "production_exposure_verified": False,
            "science_verified": False,
            "release_ready": False,
        },
        "checks": checks,
        "failed_checks": failed_checks,
        "blockers": [
            "scientific_accuracy_requires_domain_review",
            "external_material_data_production_exposure_not_authorized",
            "pdf_and_matcurvs_axis_calibration_remain_degraded",
            "stage8_release_gate_still_open",
        ],
        "flags": {
            "local_audit_mode_used": True,
            "production_data_exposed": False,
            "downloads_performed": False,
            "training_started": False,
            "holdout_modified": False,
            "holdout_executed": False,
            "production_models_modified": False,
            "production_services_modified": False,
            "formal_release_manifest_created": False,
            "git_commit_or_push_performed": False,
            "science_verified": False,
            "production_exposure_verified": False,
            "release_ready": False,
            "raw_trace_bundle_written_to_workspace": False,
        },
        "summary": {
            "chain_count": len(chains),
            "behaviorally_verified_chains": sum(
                bool(item.get("behavioral_verified")) for item in chains
            ),
            "chain_status_counts": status_counts,
            "tool_calls": trace_audit["total_tool_calls"],
            "persisted_attempts": trace_audit["total_persisted_attempts"],
            "model_traces": trace_audit["model_trace_count"],
            "job_checks_passed": sum(
                bool(item.get("passed")) for item in job_audit.get("checks", [])
            ),
            "review_checks_passed": sum(
                bool(item.get("passed")) for item in review_audit.get("checks", [])
            ),
        },
        "report_files": {
            "acceptance": targets["acceptance"].name,
            "acceptance_markdown": targets["acceptance_md"].name,
            "e2e_matrix": targets["matrix"].name,
            "trace_audit": targets["trace"].name,
            "job_recovery_audit": targets["job"].name,
            "review_revision_audit": targets["review"].name,
        },
    }

    serialized_reports = {
        "acceptance": _safe_report_value(report, root=root),
        "matrix": _safe_report_value(matrix, root=root),
        "trace": _safe_report_value(trace_audit, root=root),
        "job": _safe_report_value(job_audit, root=root),
        "review": _safe_report_value(review_audit, root=root),
    }
    report_bytes = json.dumps(
        serialized_reports,
        ensure_ascii=False,
        sort_keys=True,
    )
    if str(root) in report_bytes or "/tmp/" in report_bytes or "/root/" in report_bytes:
        raise RuntimeError("stage18 report contains an unsanitized local absolute path")

    rendered_markdown = _render_acceptance_markdown(
        serialized_reports["acceptance"],
        serialized_reports["matrix"],
        serialized_reports["trace"],
        serialized_reports["job"],
        serialized_reports["review"],
    )
    targets["acceptance"].parent.mkdir(parents=True, exist_ok=True)
    targets["acceptance"].write_text(
        json.dumps(serialized_reports["acceptance"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    targets["acceptance_md"].write_text(rendered_markdown, encoding="utf-8")
    for key in ("matrix", "trace", "job", "review"):
        targets[key].write_text(
            json.dumps(serialized_reports[key], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return serialized_reports["acceptance"]


def _render_acceptance_markdown(
    report: Mapping[str, Any],
    matrix: Mapping[str, Any],
    trace: Mapping[str, Any],
    job: Mapping[str, Any],
    review: Mapping[str, Any],
) -> str:
    lines = [
        "# Stage 18：材料智能 Agent 端到端工作流验收",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 结论：`ok={str(report.get('ok')).lower()}`，"
        f"七类真实链路行为验证 {report.get('summary', {}).get('behaviorally_verified_chains')}/7",
        f"- 科学结论已验证：`{str(report.get('acceptance_levels', {}).get('science_verified')).lower()}`",
        f"- 生产数据暴露已验证：`{str(report.get('acceptance_levels', {}).get('production_exposure_verified')).lower()}`",
        f"- 发布就绪：`{str(report.get('acceptance_levels', {}).get('release_ready')).lower()}`",
        "",
        "## 七类真实工作流",
        "",
        "| 链路 | 任务 | 状态 | 工具数 | Trace 尝试数 | 主要边界 |",
        "|---|---|---|---:|---:|---|",
    ]
    trace_by_chain = {
        item.get("chain_id"): item
        for item in trace.get("chains", [])
        if isinstance(item, Mapping)
    }
    for chain in matrix.get("chains", []):
        if not isinstance(chain, Mapping):
            continue
        boundaries = ", ".join(chain.get("boundaries") or []) or "none"
        trace_item = trace_by_chain.get(chain.get("chain_id"), {})
        lines.append(
            f"| {chain.get('chain_id')} | {chain.get('title')} | "
            f"`{chain.get('status')}` | {len(chain.get('executed_tools') or [])} | "
            f"{trace_item.get('persisted_attempt_count', 0)} | {boundaries} |"
        )
    lines.extend([
        "",
        "## 可靠性与恢复",
        "",
        f"- 临时 Trace Store：`{trace.get('trace_count')}` 条任务 trace，"
        f"`{trace.get('total_persisted_attempts')}` 次持久化尝试，"
        f"`{trace.get('model_trace_count')}` 条模型推理 trace。",
        f"- 异步任务状态机：`ok={str(job.get('ok')).lower()}`，"
        "覆盖幂等、请求冲突、领取、进度/checkpoint、取消、租约恢复、"
        "`max_attempts` 耗尽与 ToolExecutor 降级夹具。",
        f"- 人工审核与修订：`ok={str(review.get('ok')).lower()}`，"
        "父提取 JSON 保持不变，修正产物、训练记录和 revision manifest 分离落盘，"
        "重复提交保持幂等。",
        f"- Worker 进程实跑：`{str(job.get('flags', {}).get('worker_process_execution_verified')).lower()}`；"
        "本阶段验证的是持久化状态机，不宣称完整 Worker 进程调度已经实跑。",
        "",
        "## 保留的边界",
        "",
    ])
    for blocker in report.get("blockers") or []:
        lines.append(f"- `{blocker}`")
    lines.extend([
        "",
        "## 复现",
        "",
        "```bash",
        "\"$MATERIAL_AGENT_PYTHON\" scripts/run_stage18_acceptance.py --overwrite --json",
        "\"$MATERIAL_AGENT_PYTHON\" -m pytest -q agent/tests/test_stage18_agent_e2e.py",
        "```",
        "",
        "输出位于 `data/reports/stage18/`：验收摘要、七链矩阵、Trace 审计、"
        "任务恢复审计与人工修订审计。报告不保存原始工具结果中的本机绝对路径。",
        "",
    ])
    return "\n".join(lines)


__all__ = [
    "ACCEPTANCE_SCHEMA",
    "TraceToolCaller",
    "run_stage18_acceptance",
    "run_stage18_job_recovery_audit",
    "run_stage18_review_revision_audit",
    "sanitize_report_value",
]
