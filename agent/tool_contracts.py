"""Uniform MCP tool envelope, result normalization and per-tool call policy."""
# ##20261211 qing.zhou [PROJECT-ONLY]
# 官方 MatCurvs 没有 Agent 工具协议。ToolResultEnvelope、failure taxonomy、
# retryable outcome 和统一 policy 是本项目为 MCP/Agent 可靠性新增的契约。
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.errors import classify_exception
from agent.secret_safety import sanitize_value


ToolStatus = Literal["ok", "degraded", "partial", "needs_review", "error"]
OutcomeClass = Literal[
    "success",
    "degraded",
    "model_failure",
    "recognition_failure",
    "low_confidence",
    "no_match",
    "validation_failure",
    "internal_failure",
]


class ToolErrorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    error_class: str
    retryable: bool = False
    detail: str = ""


class ToolFallbackInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    used: bool = False
    tool: str | None = None
    reason: str | None = None
    caveat: str | None = None


class ToolResultEnvelope(BaseModel):
    """Stable output contract shared by all registered MCP tools."""
    # ##20261211 qing.zhou [HARD-PATH]
    # domain result 可以变化，但 status/source/error/fallback/attempt 字段固定；
    # 下游重试、trace 和 UI 都依赖这个稳定外层。

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    tool: str
    status: ToolStatus = "ok"
    outcome_class: OutcomeClass = "success"
    result: dict[str, Any] = Field(default_factory=dict)
    source: str | None = None
    caveat: str | None = None
    error: ToolErrorInfo | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    review_required: bool = False
    fallback: ToolFallbackInfo | None = None
    attempts: int = Field(default=0, ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)


@dataclass(frozen=True)
class ToolCallPolicy:
    timeout_seconds: int
    max_attempts: int
    retry_backoff_seconds: float
    retryable_outcomes: frozenset[str]
    read_only: bool
    idempotent: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_seconds": self.timeout_seconds,
            "max_attempts": self.max_attempts,
            "retry_backoff_seconds": self.retry_backoff_seconds,
            "retryable_outcomes": sorted(self.retryable_outcomes),
            "read_only": self.read_only,
            "idempotent": self.idempotent,
        }


CATEGORY_TIMEOUTS = {
    "retrieval": 180,
    "property": 120,
    "structure": 30,
    "calculation": 120,
    "validation": 30,
    "simulation": 120,
    "image": 300,
    "document": 900,
    "chart": 900,
    "workflow": 3600,
    "vision": 300,
    "qa": 120,
    "eln": 30,
}
MODEL_CATEGORIES = {
    "retrieval",
    "property",
    "image",
    "document",
    "chart",
    "workflow",
    "vision",
}


def policy_for_tool(spec: dict[str, Any]) -> ToolCallPolicy:
    """Derive an explicit policy for every registered tool.

    Side-effecting tools are never retried automatically unless the registry
    explicitly marks them idempotent.
    """
    category = str(spec.get("category") or "calculation")
    read_only = bool(spec.get("read_only", True))
    idempotent = bool(spec.get("idempotent", False))
    retryable = category in MODEL_CATEGORIES and read_only
    max_attempts = 2 if retryable else 1
    if not read_only and idempotent:
        max_attempts = 2
    return ToolCallPolicy(
        timeout_seconds=max(1, int(spec.get("timeout_seconds") or CATEGORY_TIMEOUTS.get(category, 120))),
        max_attempts=max(1, int(spec.get("max_attempts") or max_attempts)),
        retry_backoff_seconds=max(
            0.0,
            float(spec.get("retry_backoff_seconds", 1.0)),
        ),
        retryable_outcomes=(
            frozenset({"model_failure"}) if retryable or idempotent else frozenset()
        ),
        read_only=read_only,
        idempotent=idempotent,
    )


def _json_safe(value: Any) -> Any:
    # ##20261220 qing.zhou [PROJECT-ONLY] [SECURITY]
    # Every tool envelope passes through this boundary before traces, jobs or
    # artifacts are written. Redaction prevents an upstream credential from
    # leaking through an error body or caveat.
    serializable = json.loads(
        json.dumps(value, ensure_ascii=False, default=str)
    )
    return sanitize_value(serializable)


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _error_text(payload: dict[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        return str(
            error.get("detail")
            or error.get("message")
            or error.get("code")
            or ""
        )
    return str(error or payload.get("detail") or payload.get("message") or "")


def _normalize_status(payload: dict[str, Any]) -> tuple[ToolStatus, str | None]:
    raw = str(payload.get("status") or "ok").lower()
    if raw in {"ok", "degraded", "partial", "needs_review", "error"}:
        return raw, None  # type: ignore[return-value]
    mapping: dict[str, tuple[ToolStatus, str]] = {
        "not_found": ("error", "not_found"),
        "not_trained": ("error", "model_not_trained"),
        "model_missing": ("error", "model_missing"),
        "needs_selection": ("needs_review", "needs_selection"),
    }
    return mapping.get(raw, ("error", raw))


def _classify_error(error_class: str, code: str, detail: str) -> str:
    lowered = f"{code} {detail}".lower()
    if error_class in {"timeout", "model_unavailable"}:
        return "model_failure"
    if any(token in lowered for token in (
        "not_found",
        "no_curve",
        "empty",
        "retrieval_miss",
        "image_unreadable",
        "recognition",
    )):
        return "recognition_failure"
    if error_class in {"input_invalid", "not_found", "permission_denied"}:
        return "validation_failure"
    return "internal_failure"


def normalize_tool_result(
    tool: str,
    payload: Any,
    *,
    duration_ms: float = 0.0,
    attempts: int = 0,
) -> ToolResultEnvelope:
    """Convert legacy tool responses into the common output contract."""
    if isinstance(payload, ToolResultEnvelope):
        return payload.model_copy(update={
            "tool": tool,
            "duration_ms": duration_ms,
            "attempts": attempts or payload.attempts,
        })
    raw_payload = _json_safe(payload)
    if not isinstance(raw_payload, dict):
        raw_payload = {"value": raw_payload}

    status, status_code = _normalize_status(raw_payload)
    if "result" in raw_payload:
        result = _json_safe(raw_payload.get("result") or {})
    elif "data" in raw_payload:
        result = _json_safe(raw_payload.get("data") or {})
    else:
        reserved = {
            "status",
            "source",
            "caveat",
            "error",
            "error_code",
            "error_class",
            "retryable",
            "attempts",
            "confidence",
            "review_required",
            "fallback_used",
            "fallback_tool",
            "fallback_result",
            "schema_version",
            "outcome_class",
            "duration_ms",
        }
        result = {
            key: value for key, value in raw_payload.items()
            if key not in reserved
        }
    if not isinstance(result, dict):
        result = {"value": result}

    confidence_value = (
        raw_payload.get("confidence")
        if raw_payload.get("confidence") is not None
        else result.get("confidence")
        if result.get("confidence") is not None
        else result.get("overall_confidence")
        if result.get("overall_confidence") is not None
        else result.get("mean_confidence")
        if result.get("mean_confidence") is not None
        else result.get("calibration_confidence")
        if result.get("calibration_confidence") is not None
        else (result.get("calibration") or {}).get("calibration_confidence")
    )
    try:
        confidence = (
            None
            if confidence_value is None
            else max(0.0, min(1.0, float(confidence_value)))
        )
    except (TypeError, ValueError):
        confidence = None

    review_required = bool(
        raw_payload.get("review_required")
        or result.get("review_required")
        or status in {"degraded", "partial", "needs_review"}
    )
    error_detail = _error_text(raw_payload) or str(
        result.get("error") or ""
    )
    error_code = str(
        raw_payload.get("error_code")
        or status_code
        or result.get("error")
        or ("error" if status == "error" else "")
    )[:160]
    error_class = str(raw_payload.get("error_class") or "")
    if not error_class:
        lowered = error_detail.lower()
        error_class = (
            "model_unavailable"
            if any(token in lowered for token in ("timeout", "connection", "unavailable", "out of memory"))
            else "timeout"
            if "timeout" in lowered
            else "not_found"
            if any(token in lowered for token in ("not_found", "not found", "no such file"))
            else "recognition"
            if status in {"error", "needs_review"}
            else "internal"
        )
    retryable = bool(raw_payload.get("retryable", False))
    error = None
    # `needs_review` is a successful tool execution whose result needs human
    # review, not a runtime failure. Only status=error (or a non-review
    # response that explicitly reports an error) populates ToolErrorInfo.
    if status == "error" or (status != "needs_review" and error_detail):
        error = ToolErrorInfo(
            code=error_code or status_code or "tool_error",
            error_class=error_class,
            retryable=retryable,
            detail=error_detail[-2000:],
        )

    fallback_tool = (
        raw_payload.get("fallback_tool")
        or result.get("fallback_tool")
    )
    fallback_used = bool(
        raw_payload.get("fallback_used")
        or result.get("fallback_used")
        or fallback_tool
    )
    fallback = ToolFallbackInfo(
        used=fallback_used,
        tool=str(fallback_tool) if fallback_tool else None,
        reason=str(
            raw_payload.get("fallback_reason")
            or result.get("fallback_reason")
            or result.get("fallback_error")
            or ""
        ) or None,
        caveat=raw_payload.get("caveat"),
    ) if fallback_used else None

    if status == "error":
        outcome_class = _classify_error(error_class, error_code, error_detail)
    elif status == "needs_review":
        outcome_class = "low_confidence"
    elif status in {"degraded", "partial"}:
        outcome_class = "degraded"
    elif not result or (
        "results" in result and not result.get("results")
    ):
        outcome_class = "no_match"
    else:
        outcome_class = "success"

    return ToolResultEnvelope(
        tool=tool,
        status=status,
        outcome_class=outcome_class,  # type: ignore[arg-type]
        result=result,
        source=(
            str(raw_payload.get("source"))
            if raw_payload.get("source") is not None
            else None
        ),
        caveat=(
            str(raw_payload.get("caveat"))
            if raw_payload.get("caveat") is not None
            else None
        ),
        error=error,
        confidence=confidence,
        review_required=review_required,
        fallback=fallback,
        attempts=max(0, int(attempts or raw_payload.get("attempts") or 0)),
        duration_ms=max(0.0, float(duration_ms)),
    )


def hash_tool_input(value: Any) -> str:
    return _hash(value)


def hash_tool_output(value: Any) -> str:
    return _hash(value)


def wrap_tool_callable(
    function: Callable[..., Any],
    *,
    name: str,
    version: str = "1.0",
) -> Callable[..., ToolResultEnvelope]:
    """Wrap a raw function while preserving its MCP input signature."""

    @functools.wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> ToolResultEnvelope:
        started = time.monotonic()
        try:
            raw = function(*args, **kwargs)
            return normalize_tool_result(
                name,
                raw,
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
        except Exception as exc:
            classified = classify_exception(exc)
            return normalize_tool_result(
                name,
                {
                    "status": "error",
                    **classified.to_dict(),
                },
                duration_ms=(time.monotonic() - started) * 1000.0,
            )

    wrapped.__name__ = name
    wrapped.__signature__ = inspect.signature(function).replace(
        return_annotation=ToolResultEnvelope
    )
    return wrapped
