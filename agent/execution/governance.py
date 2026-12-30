"""Idempotency ledger and execution metrics for registered tool calls.

The tool executor already enforces timeouts and per-attempt retries.  This
module adds the missing tool-level execution contract:

* an idempotency key is bound to one canonical tool+arguments fingerprint;
* the same key and arguments replay the completed result without invoking the
  tool again;
* the same key with different arguments fails closed as a conflict;
* bounded TTL/LRU storage prevents unbounded growth in long-lived workers.

Only tools whose registered policy explicitly marks ``idempotent=True`` are
eligible.  Read-only tools with an explicit key can opt into replay on a call
by call basis because replaying a read has no side effects.
"""
from __future__ import annotations

import copy
import hashlib
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from agent.tool_contracts import hash_tool_input


IDEMPOTENCY_SCHEMA = "materials-agent/tool-idempotency/v1"
EXECUTION_METRICS_SCHEMA = "materials-agent/tool-execution-metrics/v1"


def extract_idempotency_key(kwargs: Mapping[str, Any]) -> str | None:
    """Read a caller supplied key from top-level args or nested ELN record."""
    raw = kwargs.get("idempotency_key")
    if raw is None:
        record = kwargs.get("record")
        if isinstance(record, Mapping):
            raw = record.get("idempotency_key")
    if raw is None:
        return None
    text = str(raw).strip()
    return text[:256] if text else None


def idempotency_fingerprint(kwargs: Mapping[str, Any]) -> str:
    """Hash business arguments while excluding transport/idempotency fields."""
    payload: dict[str, Any] = dict(kwargs)
    payload.pop("idempotency_key", None)
    payload.pop("trace_id", None)
    payload.pop("progress_file", None)
    record = payload.get("record")
    if isinstance(record, Mapping):
        record_copy = dict(record)
        record_copy.pop("idempotency_key", None)
        payload["record"] = record_copy
    return hash_tool_input(payload)


def idempotency_key_digest(key: str) -> str:
    """Return a non-reversible key tag safe for traces and metrics."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass
class IdempotencyRecord:
    key_digest: str
    tool_name: str
    fingerprint: str
    result: dict[str, Any] | None
    expires_at: float
    token: str | None
    created_at: float
    replayed: int = 0
    stored_duration_ms: float = 0.0

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "key_digest": self.key_digest,
            "tool_name": self.tool_name,
            "fingerprint": self.fingerprint,
            "completed": self.result is not None,
            "replayed": self.replayed,
            "stored_duration_ms": round(self.stored_duration_ms, 3),
        }


@dataclass(frozen=True)
class IdempotencyDecision:
    state: str  # miss | reserved | replay | conflict | in_progress
    record: IdempotencyRecord | None = None
    token: str | None = None

    @property
    def replay(self) -> bool:
        return self.state == "replay" and self.record is not None


@dataclass
class ToolExecutionMetrics:
    """Thread-safe cumulative counters shared by all executor instances."""

    tool_calls: int = 0
    attempts: int = 0
    retries: int = 0
    retry_exhausted: int = 0
    retry_budget_exhausted: int = 0
    idempotency_reserved: int = 0
    idempotency_replays: int = 0
    idempotency_conflicts: int = 0
    idempotency_in_progress: int = 0
    idempotency_stores: int = 0
    idempotency_evictions: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def increment(self, name: str, value: int = 1) -> None:
        with self._lock:
            setattr(self, name, int(getattr(self, name, 0)) + int(value))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": EXECUTION_METRICS_SCHEMA,
                "tool_calls": self.tool_calls,
                "attempts": self.attempts,
                "retries": self.retries,
                "retry_exhausted": self.retry_exhausted,
                "retry_budget_exhausted": self.retry_budget_exhausted,
                "idempotency_reserved": self.idempotency_reserved,
                "idempotency_replays": self.idempotency_replays,
                "idempotency_conflicts": self.idempotency_conflicts,
                "idempotency_in_progress": self.idempotency_in_progress,
                "idempotency_stores": self.idempotency_stores,
                "idempotency_evictions": self.idempotency_evictions,
            }


class IdempotencyStore:
    """Bounded, TTL-aware in-process ledger of completed tool executions."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
        metrics: ToolExecutionMetrics | None = None,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self._clock = clock
        self._entries: OrderedDict[str, IdempotencyRecord] = OrderedDict()
        self._lock = threading.RLock()
        self.metrics = metrics or ToolExecutionMetrics()

    def _purge_expired_locked(self) -> None:
        now = self._clock()
        for key, record in list(self._entries.items()):
            if record.expires_at <= now:
                self._entries.pop(key, None)

    def reserve(
        self,
        key: str,
        *,
        tool_name: str,
        fingerprint: str,
    ) -> IdempotencyDecision:
        """Atomically look up or reserve one idempotency key."""
        digest = idempotency_key_digest(key)
        with self._lock:
            self._purge_expired_locked()
            existing = self._entries.get(digest)
            if existing is not None:
                if (
                    existing.tool_name != tool_name
                    or existing.fingerprint != fingerprint
                ):
                    self.metrics.increment("idempotency_conflicts")
                    return IdempotencyDecision("conflict", existing)
                if existing.result is None:
                    self.metrics.increment("idempotency_in_progress")
                    return IdempotencyDecision("in_progress", existing)
                existing.replayed += 1
                self._entries.move_to_end(digest)
                self.metrics.increment("idempotency_replays")
                return IdempotencyDecision("replay", existing)

            token = uuid.uuid4().hex
            now = self._clock()
            self._entries[digest] = IdempotencyRecord(
                key_digest=digest,
                tool_name=tool_name,
                fingerprint=fingerprint,
                result=None,
                expires_at=now + self.ttl_seconds,
                token=token,
                created_at=now,
            )
            self._entries.move_to_end(digest)
            self.metrics.increment("idempotency_reserved")
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.metrics.increment("idempotency_evictions")
            return IdempotencyDecision("reserved", token=token)

    def complete(
        self,
        token: str | None,
        *,
        result: Mapping[str, Any],
        duration_ms: float = 0.0,
    ) -> bool:
        if not token:
            return False
        with self._lock:
            for digest, record in self._entries.items():
                if record.token != token:
                    continue
                record.result = copy.deepcopy(dict(result))
                record.stored_duration_ms = max(0.0, float(duration_ms))
                record.token = None
                record.expires_at = self._clock() + self.ttl_seconds
                self._entries.move_to_end(digest)
                self.metrics.increment("idempotency_stores")
                return True
        return False

    def abort(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            for digest, record in list(self._entries.items()):
                if record.token == token and record.result is None:
                    self._entries.pop(digest, None)
                    return

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._purge_expired_locked()
            return {
                "schema_version": IDEMPOTENCY_SCHEMA,
                "entries": len(self._entries),
                "pending": sum(
                    1 for record in self._entries.values() if record.result is None
                ),
                "completed": sum(
                    1 for record in self._entries.values() if record.result is not None
                ),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "metrics": self.metrics.snapshot(),
            }


class ToolExecutionGovernor:
    """Shared execution state owned by one Agent facade/runtime instance."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.metrics = ToolExecutionMetrics()
        self.idempotency = IdempotencyStore(
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
            clock=clock,
            metrics=self.metrics,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics.snapshot(),
            "idempotency": self.idempotency.stats(),
        }


__all__ = [
    "EXECUTION_METRICS_SCHEMA",
    "IDEMPOTENCY_SCHEMA",
    "IdempotencyDecision",
    "IdempotencyRecord",
    "IdempotencyStore",
    "ToolExecutionGovernor",
    "ToolExecutionMetrics",
    "extract_idempotency_key",
    "idempotency_fingerprint",
    "idempotency_key_digest",
]
