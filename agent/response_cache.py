"""Small bounded in-process cache for deterministic Agent responses."""
from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class _CacheEntry:
    value: dict[str, Any]
    expires_at: float
    compute_duration_ms: float = 0.0
    model_calls: int = 0
    usage: dict[str, Any] | None = None


class ResponseCache:
    """LRU + TTL cache that keeps immutable copies of deterministic results.

    The cache is deliberately process-local and bounded.  It is only meant for
    responses derived from checked-in/static material data; live APIs,
    attachments and conversation-dependent answers must not be inserted.
    """

    def __init__(
        self,
        *,
        max_entries: int = 128,
        ttl_seconds: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self._clock = clock
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.saved_latency_ms = 0.0
        self.skipped_model_calls = 0
        self.saved_input_tokens = 0
        self.saved_output_tokens = 0
        self.saved_total_tokens = 0
        self.usage_measured_hits = 0
        self.usage_unavailable_hits = 0

    @staticmethod
    def _as_token_count(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if number >= 0 else None

    def _record_hit(self, entry: _CacheEntry) -> dict[str, Any]:
        self.hits += 1
        self.saved_latency_ms += max(0.0, float(entry.compute_duration_ms))
        self.skipped_model_calls += max(0, int(entry.model_calls))
        usage = entry.usage if isinstance(entry.usage, dict) else None
        input_tokens = self._as_token_count((usage or {}).get("input_tokens"))
        output_tokens = self._as_token_count((usage or {}).get("output_tokens"))
        total_tokens = self._as_token_count((usage or {}).get("total_tokens"))
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        measured = bool(
            usage is not None
            and usage.get("estimated") is False
            and (
                total_tokens is not None
                or input_tokens is not None
                or output_tokens is not None
            )
        )
        saved_usage: dict[str, Any] | None = None
        if measured:
            self.usage_measured_hits += 1
            self.saved_input_tokens += int(input_tokens or 0)
            self.saved_output_tokens += int(output_tokens or 0)
            self.saved_total_tokens += int(total_tokens or 0)
            saved_usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "estimated": False,
                "source": "provider_reported_on_compute",
            }
        elif entry.model_calls > 0:
            self.usage_unavailable_hits += 1
        token_source = (
            "measured"
            if measured
            else "unavailable"
            if entry.model_calls > 0
            else "not_applicable"
        )
        return {
            "hit": True,
            "ttl_seconds": self.ttl_seconds,
            "saved_latency_ms": round(max(0.0, float(entry.compute_duration_ms)), 3),
            "skipped_model_calls": max(0, int(entry.model_calls)),
            "saved_token_usage": saved_usage,
            "token_usage_source": token_source,
        }

    def get(self, key: str) -> dict[str, Any] | None:
        value, _ = self.get_with_metadata(key)
        return value

    def get_with_metadata(
        self,
        key: str,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None, {"hit": False, "reason": "not_found"}
            if entry.expires_at <= self._clock():
                self._entries.pop(key, None)
                self.misses += 1
                return None, {"hit": False, "reason": "expired"}
            self._entries.move_to_end(key)
            metadata = self._record_hit(entry)
            return copy.deepcopy(entry.value), metadata

    def set(
        self,
        key: str,
        value: dict[str, Any],
        *,
        compute_duration_ms: float = 0.0,
        model_calls: int = 0,
        usage: dict[str, Any] | None = None,
    ) -> None:
        if self.max_entries <= 0:
            return
        with self._lock:
            self._entries[key] = _CacheEntry(
                value=copy.deepcopy(value),
                expires_at=self._clock() + self.ttl_seconds,
                compute_duration_ms=max(0.0, float(compute_duration_ms)),
                model_calls=max(0, int(model_calls)),
                usage=copy.deepcopy(usage) if isinstance(usage, dict) else None,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            # Drop expired entries lazily so diagnostics do not report stale size.
            for key, entry in list(self._entries.items()):
                if entry.expires_at <= now:
                    self._entries.pop(key, None)
            return {
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": (
                    round(self.hits / (self.hits + self.misses), 4)
                    if (self.hits + self.misses)
                    else None
                ),
                "saved_latency_ms": round(self.saved_latency_ms, 3),
                "skipped_model_calls": self.skipped_model_calls,
                "saved_token_usage": (
                    {
                        "input_tokens": self.saved_input_tokens,
                        "output_tokens": self.saved_output_tokens,
                        "total_tokens": self.saved_total_tokens,
                        "estimated": False,
                        "source": "provider_reported_on_compute",
                    }
                    if self.usage_measured_hits
                    else None
                ),
                "usage_measured_hits": self.usage_measured_hits,
                "usage_unavailable_hits": self.usage_unavailable_hits,
                "benefit_basis": "observed_compute_latency_and_provider_usage",
            }
