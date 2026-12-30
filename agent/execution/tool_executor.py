"""Uniform tool execution: timeout, retry, normalization and attempt events."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from agent.errors import classify_exception
from agent.execution.governance import (
    ToolExecutionGovernor,
    extract_idempotency_key,
    idempotency_fingerprint,
    idempotency_key_digest,
)
from agent.execution.retry_policy import (
    MAX_RETRY_BACKOFF_SECONDS,
    RetryDecision,
    decide_retry,
    effective_max_attempts,
    monotonic_elapsed,
)
from agent.execution.timeout_policy import ToolCallTimeout, invoke_with_timeout
from agent.tool_contracts import (
    ToolCallPolicy,
    callable_accepts_trace_id,
    normalize_tool_result,
)


@dataclass(frozen=True)
class ToolAttemptEvent:
    tool_name: str
    kwargs: dict[str, Any]
    attempt: int
    max_attempts: int
    started_at: str
    result: dict[str, Any]
    retry_reason: str | None
    trace_id: str | None = None
    execution_kind: str = "executed"
    execution_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolExecutionResult:
    envelope: dict[str, Any]
    metadata: dict[str, Any]


EXECUTION_META_SCHEMA = "materials-agent/tool-execution-meta/v1"


def _has_idempotency_key(kwargs: Mapping[str, Any]) -> bool:
    record = kwargs.get("record")
    return bool(
        kwargs.get("idempotency_key")
        or (
            isinstance(record, Mapping)
            and record.get("idempotency_key")
        )
    )


class ToolExecutor:
    """Execute one registered tool under its explicit call policy."""

    def __init__(
        self,
        *,
        tools: Mapping[str, Callable[..., Any]],
        policies: Mapping[str, ToolCallPolicy] | None = None,
        versions: Mapping[str, str] | None = None,
        default_timeout_seconds: float = 300,
        fallback_max_tries: int = 3,
        default_backoff_seconds: float = 1.0,
        observer: Callable[[ToolAttemptEvent], None] | None = None,
        retry_sleep: Callable[[int, float], None] | None = None,
        timeout_runner: Callable[..., Any] = invoke_with_timeout,
        governor: ToolExecutionGovernor | None = None,
        max_total_retry_seconds: float | None = 120.0,
        max_backoff_seconds: float = MAX_RETRY_BACKOFF_SECONDS,
    ) -> None:
        self.tools = tools
        self.policies = policies or {}
        self.versions = versions or {}
        self.default_timeout_seconds = max(0.0, float(default_timeout_seconds))
        self.fallback_max_tries = max(1, int(fallback_max_tries or 1))
        self.default_backoff_seconds = max(0.0, float(default_backoff_seconds))
        self.observer = observer
        self.retry_sleep = retry_sleep
        self.timeout_runner = timeout_runner
        self.governor = governor or ToolExecutionGovernor()
        self.max_total_retry_seconds = (
            None
            if max_total_retry_seconds is None
            else max(0.0, float(max_total_retry_seconds))
        )
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))

    def _default_policy(self) -> ToolCallPolicy:
        return ToolCallPolicy(
            timeout_seconds=self.default_timeout_seconds,  # type: ignore[arg-type]
            max_attempts=1,
            retry_backoff_seconds=self.default_backoff_seconds,
            retryable_outcomes=frozenset(),
            read_only=True,
            idempotent=True,
        )

    def execute(
        self,
        name: str,
        kwargs: dict[str, Any],
        *,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        return self.execute_with_metadata(
            name,
            kwargs,
            trace_id=trace_id,
        ).envelope

    def _emit_event(self, event: ToolAttemptEvent) -> None:
        if self.observer is None:
            return
        try:
            self.observer(event)
        except Exception:
            # Observability must not change a completed tool result.
            pass

    def _error_envelope(
        self,
        *,
        name: str,
        trace_id: str | None,
        payload: dict[str, Any],
        attempts: int = 0,
    ) -> dict[str, Any]:
        envelope = normalize_tool_result(
            name,
            payload,
            attempts=attempts,
        ).model_dump()
        if trace_id:
            envelope["trace_id"] = trace_id
        return envelope

    def execute_with_metadata(
        self,
        name: str,
        kwargs: dict[str, Any],
        *,
        trace_id: str | None = None,
    ) -> ToolExecutionResult:
        total_started = time.monotonic()
        self.governor.metrics.increment("tool_calls")
        effective_trace_id = str(trace_id or "").strip() or None
        started_at = datetime.now(timezone.utc).isoformat()
        function = self.tools.get(name)
        if function is None:
            envelope = self._error_envelope(
                name=name,
                trace_id=effective_trace_id,
                payload={
                    "status": "error",
                    "error": f"工具未在 Registry 中登记：{name}",
                    "error_code": "tool_not_found",
                    "error_class": "input_invalid",
                    "retryable": False,
                },
            )
            metadata = {
                "schema_version": EXECUTION_META_SCHEMA,
                "execution_kind": "tool_not_found",
                "idempotency_supported": False,
                "idempotency_replayed": False,
                "elapsed_ms": round(monotonic_elapsed(total_started) * 1000.0, 3),
            }
            self._emit_event(ToolAttemptEvent(
                tool_name=name,
                kwargs=dict(kwargs),
                attempt=0,
                max_attempts=0,
                started_at=started_at,
                result=envelope,
                retry_reason=None,
                trace_id=effective_trace_id,
                execution_kind="tool_not_found",
                execution_meta=metadata,
            ))
            return ToolExecutionResult(envelope, metadata)

        inject_trace_id = bool(
            effective_trace_id
            and "trace_id" not in kwargs
            and callable_accepts_trace_id(function)
        )

        policy = self.policies.get(name) or self._default_policy()
        raw_key = extract_idempotency_key(kwargs)
        key_digest = idempotency_key_digest(raw_key) if raw_key else None
        idempotency_supported = bool(
            raw_key and (policy.idempotent or policy.read_only)
        )
        reservation_token: str | None = None
        fingerprint = idempotency_fingerprint(kwargs) if raw_key else None
        if idempotency_supported and raw_key and fingerprint:
            decision = self.governor.idempotency.reserve(
                raw_key,
                tool_name=name,
                fingerprint=fingerprint,
            )
            if decision.state == "conflict":
                envelope = self._error_envelope(
                    name=name,
                    trace_id=effective_trace_id,
                    payload={
                        "status": "error",
                        "error": "idempotency_conflict",
                        "error_code": "idempotency_conflict",
                        "error_class": "input_invalid",
                        "retryable": False,
                    },
                )
                metadata = {
                    "schema_version": EXECUTION_META_SCHEMA,
                    "execution_kind": "idempotency_conflict",
                    "idempotency_supported": True,
                    "idempotency_replayed": False,
                    "idempotency_key_digest": key_digest,
                    "conflicting_tool": (
                        decision.record.tool_name
                        if decision.record is not None
                        else None
                    ),
                    "elapsed_ms": round(
                        monotonic_elapsed(total_started) * 1000.0,
                        3,
                    ),
                }
                self._emit_event(ToolAttemptEvent(
                    tool_name=name,
                    kwargs=dict(kwargs),
                    attempt=0,
                    max_attempts=1,
                    started_at=started_at,
                    result=envelope,
                    retry_reason=None,
                    trace_id=effective_trace_id,
                    execution_kind="idempotency_conflict",
                    execution_meta=metadata,
                ))
                return ToolExecutionResult(envelope, metadata)
            if decision.state == "in_progress":
                envelope = self._error_envelope(
                    name=name,
                    trace_id=effective_trace_id,
                    payload={
                        "status": "error",
                        "error": "idempotency_in_progress",
                        "error_code": "idempotency_in_progress",
                        "error_class": "timeout",
                        "retryable": True,
                    },
                )
                metadata = {
                    "schema_version": EXECUTION_META_SCHEMA,
                    "execution_kind": "idempotency_in_progress",
                    "idempotency_supported": True,
                    "idempotency_replayed": False,
                    "idempotency_key_digest": key_digest,
                    "elapsed_ms": round(
                        monotonic_elapsed(total_started) * 1000.0,
                        3,
                    ),
                }
                self._emit_event(ToolAttemptEvent(
                    tool_name=name,
                    kwargs=dict(kwargs),
                    attempt=0,
                    max_attempts=1,
                    started_at=started_at,
                    result=envelope,
                    retry_reason=None,
                    trace_id=effective_trace_id,
                    execution_kind="idempotency_in_progress",
                    execution_meta=metadata,
                ))
                return ToolExecutionResult(envelope, metadata)
            if decision.state == "replay" and decision.record is not None:
                replay_source = copy.deepcopy(decision.record.result or {})
                if effective_trace_id:
                    replay_source["trace_id"] = effective_trace_id
                metadata = {
                    "schema_version": EXECUTION_META_SCHEMA,
                    "execution_kind": "idempotency_replay",
                    "idempotency_supported": True,
                    "idempotency_replayed": True,
                    "idempotency_key_digest": key_digest,
                    "saved_duration_ms": round(
                        decision.record.stored_duration_ms,
                        3,
                    ),
                    "original_replays": decision.record.replayed,
                    "elapsed_ms": round(
                        monotonic_elapsed(total_started) * 1000.0,
                        3,
                    ),
                }
                self._emit_event(ToolAttemptEvent(
                    tool_name=name,
                    kwargs=dict(kwargs),
                    attempt=int(replay_source.get("attempts") or 0),
                    max_attempts=int(replay_source.get("attempts") or 0),
                    started_at=started_at,
                    result=replay_source,
                    retry_reason=None,
                    trace_id=effective_trace_id,
                    execution_kind="idempotency_replay",
                    execution_meta=metadata,
                ))
                return ToolExecutionResult(replay_source, metadata)
            if decision.state == "reserved":
                reservation_token = decision.token

        max_attempts = effective_max_attempts(
            policy,
            fallback_max_tries=self.fallback_max_tries,
            has_idempotency_key=bool(raw_key),
        )
        last: dict[str, Any] | None = None
        last_decision: RetryDecision | None = None
        execution_started = time.monotonic()
        for attempt in range(1, max_attempts + 1):
            attempt_started_at = datetime.now(timezone.utc).isoformat()
            started = time.monotonic()
            duration_ms = 0.0
            self.governor.metrics.increment("attempts")
            try:
                call_kwargs = dict(kwargs)
                if inject_trace_id and effective_trace_id:
                    call_kwargs["trace_id"] = effective_trace_id
                raw = self.timeout_runner(
                    function,
                    call_kwargs,
                    tool_name=name,
                    timeout_seconds=float(policy.timeout_seconds),
                )
                duration_ms = (time.monotonic() - started) * 1000.0
                envelope = normalize_tool_result(
                    name,
                    raw,
                    duration_ms=duration_ms,
                    attempts=attempt,
                ).model_dump()
            except ToolCallTimeout:
                duration_ms = (time.monotonic() - started) * 1000.0
                envelope = normalize_tool_result(
                    name,
                    {
                        "status": "error",
                        "error": "tool_timeout",
                        "error_code": "tool_timeout",
                        "error_class": "timeout",
                        "retryable": True,
                    },
                    duration_ms=duration_ms,
                    attempts=attempt,
                ).model_dump()
            except Exception as exc:
                duration_ms = (time.monotonic() - started) * 1000.0
                classified = classify_exception(exc)
                envelope = normalize_tool_result(
                    name,
                    {
                        "status": "error",
                        "error": classified.detail or classified.code,
                        "error_code": classified.code,
                        "error_class": classified.error_class,
                        "retryable": classified.retryable,
                    },
                    duration_ms=duration_ms,
                    attempts=attempt,
                ).model_dump()

            if effective_trace_id:
                envelope["trace_id"] = effective_trace_id
            last = envelope
            retry_decision = decide_retry(
                policy,
                envelope,
                attempt=attempt,
                max_attempts=max_attempts,
                elapsed_seconds=monotonic_elapsed(execution_started),
                max_total_retry_seconds=self.max_total_retry_seconds,
                max_backoff_seconds=self.max_backoff_seconds,
            )
            last_decision = retry_decision
            if retry_decision.should_retry:
                self.governor.metrics.increment("retries")
            elif retry_decision.terminal_reason == "retry_exhausted":
                self.governor.metrics.increment("retry_exhausted")
            elif retry_decision.budget_exhausted:
                self.governor.metrics.increment("retry_budget_exhausted")
            metadata = {
                "schema_version": EXECUTION_META_SCHEMA,
                "execution_kind": "executed",
                "idempotency_supported": idempotency_supported,
                "idempotency_replayed": False,
                "idempotency_key_digest": key_digest,
                "retry_decision": retry_decision.to_dict(),
                "retry_exhausted": (
                    retry_decision.terminal_reason == "retry_exhausted"
                ),
                "retry_budget_exhausted": retry_decision.budget_exhausted,
                "terminal_reason": retry_decision.terminal_reason,
                "elapsed_ms": round(
                    monotonic_elapsed(total_started) * 1000.0,
                    3,
                ),
            }
            self._emit_event(ToolAttemptEvent(
                tool_name=name,
                kwargs=dict(kwargs),
                attempt=attempt,
                max_attempts=max_attempts,
                started_at=attempt_started_at,
                result=envelope,
                retry_reason=retry_decision.reason,
                trace_id=effective_trace_id,
                execution_kind="executed",
                execution_meta=metadata,
            ))
            if retry_decision.should_retry:
                if self.retry_sleep is not None:
                    self.retry_sleep(attempt, policy.retry_backoff_seconds)
                continue
            break

        final = last or normalize_tool_result(
            name,
            {
                "status": "error",
                "error": "tool_call_failed",
                "error_code": "tool_call_failed",
                "error_class": "internal",
                "retryable": False,
            },
            attempts=max_attempts,
        ).model_dump()
        if effective_trace_id:
            final["trace_id"] = effective_trace_id

        error = final.get("error") if isinstance(final.get("error"), Mapping) else {}
        replayable = not (
            str(final.get("status") or "") == "error"
            and bool(error.get("retryable"))
        )
        if reservation_token:
            if replayable:
                self.governor.idempotency.complete(
                    reservation_token,
                    result=final,
                    duration_ms=float(final.get("duration_ms") or 0.0),
                )
            else:
                self.governor.idempotency.abort(reservation_token)

        metadata = {
            "schema_version": EXECUTION_META_SCHEMA,
            "execution_kind": "executed",
            "idempotency_supported": idempotency_supported,
            "idempotency_replayed": False,
            "idempotency_stored": bool(reservation_token and replayable),
            "idempotency_key_digest": key_digest,
            "retry_decision": last_decision.to_dict() if last_decision else None,
            "retry_exhausted": bool(
                last_decision
                and last_decision.terminal_reason == "retry_exhausted"
            ),
            "retry_budget_exhausted": bool(
                last_decision and last_decision.budget_exhausted
            ),
            "terminal_reason": (
                last_decision.terminal_reason if last_decision else None
            ),
            "elapsed_ms": round(
                monotonic_elapsed(total_started) * 1000.0,
                3,
            ),
        }
        return ToolExecutionResult(final, metadata)
