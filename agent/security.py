"""Shared authentication identity, API keys and in-process rate limiting."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Mapping

from agent.contracts import safe_identifier
from agent.runtime_contract import runtime_profile


@dataclass(frozen=True)
class Identity:
    user_id: str
    role: str = "user"
    requests_per_minute: int = 120


class RateLimitExceeded(RuntimeError):
    pass


class RateLimiter:
    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, now: float | None = None) -> None:
        limit = max(1, int(limit))
        current = time.monotonic() if now is None else float(now)
        cutoff = current - 60.0
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and events[0] < cutoff:
                events.popleft()
            if len(events) >= limit:
                raise RateLimitExceeded(key)
            events.append(current)


def _keys() -> dict[str, Identity]:
    raw = os.environ.get("MATERIAL_AGENT_API_KEYS_JSON", "").strip()
    if raw:
        payload = json.loads(raw)
        output = {}
        for token, value in payload.items():
            if isinstance(value, str):
                output[str(token)] = Identity(
                    safe_identifier(value, "user_id")
                )
            elif isinstance(value, Mapping):
                user_id = safe_identifier(
                    str(value.get("user") or value.get("user_id")),
                    "user_id",
                )
                output[str(token)] = Identity(
                    user_id=user_id,
                    role=str(value.get("role", "user")),
                    requests_per_minute=int(
                        value.get("requests_per_minute", 120)
                    ),
                )
            else:
                raise ValueError("invalid API key identity mapping")
        return output
    static = os.environ.get("MATERIAL_AGENT_API_KEY", "").strip()
    if not static:
        return {}
    user_id = safe_identifier(
        os.environ.get("MATERIAL_AGENT_API_KEY_USER", "local-user"),
        "user_id",
    )
    return {
        static: Identity(
            user_id=user_id,
            role=os.environ.get("MATERIAL_AGENT_API_KEY_ROLE", "admin"),
            requests_per_minute=int(
                os.environ.get(
                    "MATERIAL_AGENT_RATE_LIMIT_PER_MIN",
                    "120",
                )
            ),
        )
    }


def bearer_token(headers: Mapping[str, str]) -> str:
    authorization = headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return headers.get("x-api-key", "").strip()


def authenticate(
    headers: Mapping[str, str],
    *,
    requested_user: str = "local-user",
) -> Identity:
    # Runtime profile is the authoritative access boundary.  Local mode is
    # always credential-free even if a developer shell leaks public tokens;
    # public mode is always authenticated even if a launcher omits the legacy
    # REQUIRE_AUTH flag.  Business routes below this layer remain identical.
    profile = runtime_profile()
    if profile == "local":
        return Identity(
            user_id=safe_identifier(requested_user, "user_id"),
            role="local",
            requests_per_minute=int(
                os.environ.get("MATERIAL_AGENT_RATE_LIMIT_PER_MIN", "120")
            ),
        )

    keys = _keys()
    if not keys:
        raise PermissionError("authentication_required")
    token = bearer_token(headers)
    identity = keys.get(token)
    if identity is None:
        raise PermissionError("invalid_api_key")
    return identity
