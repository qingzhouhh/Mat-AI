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
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Literal, Union, get_args, get_origin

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
RiskLevel = Literal["low", "medium", "high", "critical"]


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
    trace_id: str | None = None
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


class ToolRegistryContract(BaseModel):
    """Complete registry metadata required before a plan step may execute."""

    model_config = ConfigDict(extra="allow")

    schema_version: Literal["1.0"] = "1.0"
    tool_name: str
    version: str = "1.0"
    category: str = "calculation"
    server: str | None = None
    source: str | None = None
    read_only: bool = True
    idempotent: bool = False
    risk_level: RiskLevel = "low"
    requires_confirmation: bool = False
    permissions: list[str] = Field(default_factory=list)
    timeout_seconds: int = Field(default=120, ge=1)
    max_attempts: int = Field(default=1, ge=1)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.0)
    retryable_outcomes: list[str] = Field(default_factory=list)
    retry_policy: dict[str, Any] = Field(default_factory=dict)
    input_schema: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    required_predecessors: list[str] = Field(default_factory=list)


def requires_explicit_confirmation(contract: ToolRegistryContract) -> bool:
    """Return whether direct execution needs an explicit confirmation flag."""
    return bool(
        contract.requires_confirmation
        or contract.risk_level in {"high", "critical"}
    )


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


def _normalize_risk_level(
    value: Any,
    *,
    read_only: bool,
    category: str,
    idempotent: bool,
) -> RiskLevel:
    raw = str(value or "").strip().lower()
    if raw in {"low", "medium", "high", "critical"}:
        return raw  # type: ignore[return-value]
    if read_only:
        return "low"
    if category in {"eln", "write", "mutation"}:
        return "high" if not idempotent else "medium"
    return "medium"


def _normalize_permissions(
    value: Any,
    *,
    read_only: bool,
    requires_confirmation: bool,
) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        explicit = [str(item).strip() for item in value if str(item).strip()]
        if explicit:
            return explicit
    permissions = ["read"] if read_only else ["write"]
    if requires_confirmation:
        permissions.append("confirm")
    return permissions


def contract_for_tool(spec: dict[str, Any]) -> ToolRegistryContract:
    """Build a complete tool contract from static or runtime registry metadata."""
    policy = policy_for_tool(spec)
    category = str(spec.get("category") or "calculation")
    read_only = bool(spec.get("read_only", True))
    idempotent = bool(spec.get("idempotent", False))
    risk_level = _normalize_risk_level(
        spec.get("risk_level"),
        read_only=read_only,
        category=category,
        idempotent=idempotent,
    )
    explicit_confirmation = spec.get("requires_confirmation")
    if explicit_confirmation is None:
        requires_confirmation = not read_only and category in {"eln", "write", "mutation"}
    else:
        requires_confirmation = bool(explicit_confirmation)
    retry_policy = {
        "max_attempts": policy.max_attempts,
        "retry_backoff_seconds": policy.retry_backoff_seconds,
        "retryable_outcomes": sorted(policy.retryable_outcomes),
    }
    return ToolRegistryContract(
        tool_name=str(spec.get("name") or spec.get("tool_name") or ""),
        version=str(spec.get("version") or spec.get("tool_version") or "1.0"),
        category=category,
        server=(
            str(spec.get("server"))
            if spec.get("server") is not None
            else None
        ),
        source=(
            str(spec.get("source"))
            if spec.get("source") is not None
            else (
                f"mcp:{spec['server']}"
                if spec.get("server")
                else None
            )
        ),
        read_only=read_only,
        idempotent=idempotent,
        risk_level=risk_level,
        requires_confirmation=requires_confirmation,
        permissions=_normalize_permissions(
            spec.get("permissions"),
            read_only=read_only,
            requires_confirmation=requires_confirmation,
        ),
        timeout_seconds=policy.timeout_seconds,
        max_attempts=policy.max_attempts,
        retry_backoff_seconds=policy.retry_backoff_seconds,
        retryable_outcomes=sorted(policy.retryable_outcomes),
        retry_policy=retry_policy,
        input_schema=(
            dict(spec["input_schema"])
            if isinstance(spec.get("input_schema"), dict)
            else None
        ),
        output_schema=(
            dict(spec["output_schema"])
            if isinstance(spec.get("output_schema"), dict)
            else None
        ),
        required_predecessors=[
            str(item)
            for item in (spec.get("required_predecessors") or [])
            if str(item).strip()
        ],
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
        "prediction_available": ("ok", "prediction_available"),
        "prediction_degraded": ("degraded", "prediction_degraded"),
        "prediction_failed": ("error", "prediction_failed"),
        "model_unavailable": ("error", "model_unavailable"),
        "unsupported_input": ("error", "unsupported_input"),
        "invalid_formula": ("error", "invalid_formula"),
        "missing_feature": ("needs_review", "missing_feature"),
        "out_of_scope": ("needs_review", "out_of_scope"),
        "accepted": ("ok", "accepted"),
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
            "trace_id",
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
    nested_error = (
        raw_payload.get("error")
        if isinstance(raw_payload.get("error"), dict)
        else {}
    )
    error_code = str(
        raw_payload.get("error_code")
        or nested_error.get("code")
        or status_code
        or result.get("error")
        or ("error" if status == "error" else "")
    )[:160]
    error_class = str(
        raw_payload.get("error_class")
        or nested_error.get("error_class")
        or ""
    )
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
    retryable = bool(
        raw_payload.get("retryable", nested_error.get("retryable", False))
    )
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

    trace_id_value = (
        raw_payload.get("trace_id")
        if raw_payload.get("trace_id") is not None
        else result.get("trace_id")
        if result.get("trace_id") is not None
        else None
    )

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
        trace_id=str(trace_id_value) if trace_id_value else None,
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


def _type_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect.Parameter.empty:
        return {}
    if annotation in {str, int, float, bool}:
        return {"type": {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
        }[annotation]}
    if annotation is None or annotation is type(None):
        return {"type": "null"}
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        return {"enum": list(args)}
    if origin in {list, tuple, set}:
        item_schema = _type_schema(args[0]) if args else {}
        return {"type": "array", **({"items": item_schema} if item_schema else {})}
    if origin is dict:
        return {"type": "object"}
    if origin in {Union, types.UnionType}:
        alternatives = [
            _type_schema(item)
            for item in args
            if item is not type(None)
        ]
        alternatives = [item for item in alternatives if item]
        if len(alternatives) == 1:
            return alternatives[0]
        if alternatives:
            return {"anyOf": alternatives}
    return {}


def callable_input_schema(function: Callable[..., Any]) -> dict[str, Any]:
    """Derive a compact JSON Schema from a wrapped Python callable signature."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return {"type": "object", "additionalProperties": True}
    properties: dict[str, Any] = {}
    required: list[str] = []
    allows_extra = False
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            allows_extra = True
            continue
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        schema = _type_schema(parameter.annotation)
        if parameter.default is not inspect.Parameter.empty:
            default = parameter.default
            if isinstance(default, (str, int, float, bool)) or default is None:
                schema.setdefault("default", default)
        elif parameter.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }:
            required.append(parameter.name)
        properties[parameter.name] = schema
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": True if allows_extra else False,
    }


def callable_accepts_trace_id(function: Callable[..., Any]) -> bool:
    """Return whether a tool explicitly declares a ``trace_id`` argument.

    Registry-backed lazy tools expose their input schema through a callable.
    We require an explicit property instead of injecting into arbitrary
    ``**kwargs`` wrappers, which avoids breaking strict MCP input schemas.
    """
    resolver = getattr(function, "input_schema", None)
    if callable(resolver):
        try:
            schema = resolver()
        except Exception:
            schema = None
        if isinstance(schema, Mapping):
            properties = schema.get("properties")
            if isinstance(properties, Mapping) and "trace_id" in properties:
                return True
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get("trace_id")
    return bool(
        parameter is not None
        and parameter.kind
        not in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }
    )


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
