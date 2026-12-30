"""Shared retry decisions for tools and model calls."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping

from agent.tool_contracts import ToolCallPolicy


MAX_RETRY_BACKOFF_SECONDS = 30.0


@dataclass(frozen=True)
class RetryDecision:
    """One normalized retry decision used by execution and observability."""

    should_retry: bool
    reason: str | None
    attempt: int
    max_attempts: int
    backoff_seconds: float
    terminal_reason: str | None = None
    budget_exhausted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_retry": self.should_retry,
            "reason": self.reason,
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "backoff_seconds": self.backoff_seconds,
            "terminal_reason": self.terminal_reason,
            "budget_exhausted": self.budget_exhausted,
        }


def effective_max_attempts(
    policy: ToolCallPolicy,
    *,
    fallback_max_tries: int,
    has_idempotency_key: bool,
) -> int:
    attempts = max(1, int(policy.max_attempts or fallback_max_tries or 1))
    if not policy.read_only and not (policy.idempotent and has_idempotency_key):
        return 1
    return attempts


def should_retry(
    policy: ToolCallPolicy,
    envelope: Mapping[str, Any],
    *,
    attempt: int,
    max_attempts: int,
) -> bool:
    outcome = str(envelope.get("outcome_class") or "")
    return (
        outcome in policy.retryable_outcomes
        and int(attempt) < int(max_attempts)
    )


def retry_reason(
    envelope: Mapping[str, Any],
    *,
    should_retry_value: bool,
) -> str | None:
    if not should_retry_value:
        return None
    error = envelope.get("error") or {}
    code = error.get("code") if isinstance(error, Mapping) else "unknown"
    return f"{envelope.get('outcome_class') or 'unknown'}:{code or 'unknown'}"


def backoff_delay_seconds(
    attempt: int,
    base_seconds: float,
    *,
    max_seconds: float = MAX_RETRY_BACKOFF_SECONDS,
) -> float:
    """Compute capped exponential backoff for the attempt just completed."""
    base = max(0.0, float(base_seconds or 0.0))
    cap = max(0.0, float(max_seconds))
    if base <= 0.0:
        return 0.0
    return min(cap, base * (2 ** max(0, int(attempt) - 1)))


def classify_exception_retryable(exc: BaseException) -> tuple[bool, str | None]:
    """Classify transport/model exceptions without leaking raw details."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(token in text for token in ("timeout", "timed out")):
        return True, "model_unavailable:timeout"
    if any(
        token in text
        for token in (
            "connection",
            "temporar",
            "unavailable",
            "reset by peer",
            "broken pipe",
            "rate limit",
            "429",
        )
    ):
        return True, "model_unavailable:transient"
    return False, None


def decide_retry(
    policy: ToolCallPolicy,
    envelope: Mapping[str, Any],
    *,
    attempt: int,
    max_attempts: int,
    elapsed_seconds: float = 0.0,
    max_total_retry_seconds: float | None = None,
    max_backoff_seconds: float = MAX_RETRY_BACKOFF_SECONDS,
) -> RetryDecision:
    """Decide whether to retry and explain the terminal/budget outcome."""
    current_attempt = max(1, int(attempt))
    limit = max(1, int(max_attempts))
    outcome = str(envelope.get("outcome_class") or "unknown")
    error = envelope.get("error") if isinstance(envelope.get("error"), Mapping) else {}
    code = str(error.get("code") or "unknown")
    reason = f"{outcome}:{code}"
    eligible = outcome in policy.retryable_outcomes
    delay = backoff_delay_seconds(
        current_attempt,
        policy.retry_backoff_seconds,
        max_seconds=max_backoff_seconds,
    )

    if not eligible:
        return RetryDecision(
            should_retry=False,
            reason=None,
            attempt=current_attempt,
            max_attempts=limit,
            backoff_seconds=0.0,
            terminal_reason=f"non_retryable_outcome:{outcome}",
        )
    if current_attempt >= limit:
        return RetryDecision(
            should_retry=False,
            reason=None,
            attempt=current_attempt,
            max_attempts=limit,
            backoff_seconds=0.0,
            terminal_reason="retry_exhausted",
        )
    budget = (
        None
        if max_total_retry_seconds is None
        else max(0.0, float(max_total_retry_seconds))
    )
    if budget is not None and (
        float(elapsed_seconds) + delay > budget
    ):
        return RetryDecision(
            should_retry=False,
            reason=None,
            attempt=current_attempt,
            max_attempts=limit,
            backoff_seconds=0.0,
            terminal_reason="retry_budget_exhausted",
            budget_exhausted=True,
        )
    return RetryDecision(
        should_retry=True,
        reason=reason,
        attempt=current_attempt,
        max_attempts=limit,
        backoff_seconds=delay,
    )


def monotonic_elapsed(started: float) -> float:
    return max(0.0, time.monotonic() - float(started))
