"""Structured Agent failures and retry classification."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any

from agent.secret_safety import redact_text


def exception_leaves(exc: BaseException) -> list[BaseException]:
    """Return leaf exceptions without losing the actionable sub-cause.

    Python 3.11+ wraps failures from asyncio/anyio task groups in
    ``ExceptionGroup``. Those wrappers are transport bookkeeping, not a useful
    user-facing error. Unwrapping them at one shared boundary keeps Web API,
    worker, MCP adapters and tool envelopes consistent.
    """

    pending = [exc]
    leaves: list[BaseException] = []
    while pending:
        current = pending.pop(0)
        nested = getattr(current, "exceptions", None)
        if isinstance(current, BaseExceptionGroup) and nested:
            pending[0:0] = list(nested)
        else:
            leaves.append(current)
    return leaves or [exc]


def root_exception(exc: BaseException) -> BaseException:
    """Choose the most actionable leaf from a possibly grouped exception."""

    leaves = exception_leaves(exc)
    for leaf in leaves:
        if isinstance(leaf, Exception):
            return leaf
    return leaves[0]


@dataclass
class AgentError(Exception):
    code: str
    error_class: str
    retryable: bool
    detail: str

    def __post_init__(self) -> None:
        super().__init__(self.detail)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "error_class": self.error_class,
            "retryable": self.retryable,
            "error_detail": self.detail,
        }


def classify_exception(exc: BaseException) -> AgentError:
    """Map implementation exceptions to stable API and retry semantics."""
    if isinstance(exc, AgentError):
        return exc
    root = root_exception(exc)
    if isinstance(root, AgentError):
        return root
    detail = redact_text(
        f"{type(root).__name__}: {root}"
        if str(root).strip()
        else type(root).__name__
    )
    lowered = f"{type(root).__module__} {type(root).__name__} {root}".lower()
    if isinstance(root, (TimeoutError, subprocess.TimeoutExpired)) or any(
        token in lowered
        for token in (
            "timeout",
            "timed out",
            "timed_out",
            "readtimeout",
            "connecttimeout",
        )
    ):
        return AgentError("timeout", "timeout", True, detail)
    if isinstance(root, FileNotFoundError):
        return AgentError("not_found", "not_found", False, detail)
    if isinstance(root, PermissionError):
        return AgentError("permission_denied", "input_invalid", False, detail)
    if isinstance(root, (ValueError, KeyError, TypeError)):
        return AgentError("invalid_input", "input_invalid", False, detail)
    if isinstance(root, ConnectionError) or any(
        token in lowered
        for token in (
            "connecterror",
            "connection refused",
            "connection reset",
            "connection closed",
            "server disconnected",
            "remoteprotocolerror",
            "brokenpipe",
            "broken pipe",
            "service unavailable",
            "service_unavailable",
            "backend unavailable",
            "without a response",
        )
    ):
        return AgentError(
            "service_unavailable", "model_unavailable", True, detail
        )
    if isinstance(root, MemoryError):
        return AgentError(
            "out_of_memory", "model_unavailable", False, detail
        )
    return AgentError("handler_error", "internal", False, detail)
