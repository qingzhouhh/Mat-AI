"""Contracts and validation helpers for the isolated Memory prototype."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal


SCHEMA_VERSION = "mat-ai/agent-memory/v1"
ITEM_SCHEMA_VERSION = "mat-ai/memory-item/v1"
CONTEXT_PACK_SCHEMA_VERSION = "mat-ai/memory-context-pack/v1"
LIST_SCHEMA_VERSION = "mat-ai/memory-list/v1"
STORE_SCHEMA_VERSION = "mat-ai/agent-memory-store/v1"

MemoryType = Literal["episodic", "semantic", "procedural"]
MemoryScope = Literal["user", "project", "session"]
MemoryStatus = Literal[
    "candidate",
    "accepted",
    "rejected",
    "contested",
    "superseded",
    "revoked",
]

MEMORY_TYPES = frozenset({"episodic", "semantic", "procedural"})
MEMORY_SCOPES = frozenset({"user", "project", "session"})
MEMORY_STATUSES = frozenset(
    {"candidate", "accepted", "rejected", "contested", "superseded", "revoked"}
)
ACTIVE_STATUSES = frozenset({"accepted", "contested"})
SCIENTIFIC_VALIDITY_STATUSES = frozenset(
    {"verified", "not_verified", "not_applicable", "contested"}
)
SENSITIVITY_LEVELS = frozenset(
    {"public", "user_private", "project_private", "restricted"}
)
SOURCE_TYPES = frozenset(
    {
        "user_confirmed",
        "job",
        "trace",
        "artifact",
        "eln",
        "literature",
        "materials_database",
        "tool_result",
        "manual",
    }
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class MemoryServiceError(Exception):
    """Base exception with a stable machine-readable error code."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        self.detail = message or code
        super().__init__(self.detail)

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.detail}


class MemoryValidationError(MemoryServiceError):
    """Invalid input or lifecycle transition."""


class MemoryNotFoundError(MemoryServiceError):
    """Memory does not exist inside the caller's visible scope."""

    def __init__(self, memory_id: str) -> None:
        super().__init__("memory_not_found", f"memory not found: {memory_id}")


@dataclass(frozen=True)
class MemorySource:
    """A stable pointer to evidence that supports a memory version."""

    source_type: str
    source_id: str
    locator: str | None = None
    sha256: str | None = None

    def __post_init__(self) -> None:
        source_type = str(self.source_type or "").strip()
        if source_type not in SOURCE_TYPES:
            raise MemoryValidationError(
                "invalid_source_type",
                f"unsupported source_type: {source_type or '<empty>'}",
            )
        source_id = str(self.source_id or "").strip()
        if not source_id or len(source_id) > 256:
            raise MemoryValidationError(
                "invalid_source_id", "source_id must contain 1-256 characters"
            )
        locator = str(self.locator).strip() if self.locator is not None else None
        if locator == "":
            locator = None
        if locator is not None and len(locator) > 512:
            raise MemoryValidationError(
                "invalid_source_locator", "locator exceeds 512 characters"
            )
        sha256 = str(self.sha256).strip().lower() if self.sha256 is not None else None
        if sha256 == "":
            sha256 = None
        if sha256 is not None and not _SHA256_RE.fullmatch(sha256):
            raise MemoryValidationError(
                "invalid_source_sha256", "sha256 must be 64 lowercase hex characters"
            )
        object.__setattr__(self, "source_type", source_type)
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "locator", locator)
        object.__setattr__(self, "sha256", sha256)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "source_id": self.source_id,
            "locator": self.locator,
            "sha256": self.sha256,
        }

    @classmethod
    def from_value(cls, value: "MemorySource | dict[str, Any]") -> "MemorySource":
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise MemoryValidationError(
                "invalid_source", "source must be MemorySource or mapping"
            )
        return cls(
            source_type=str(value.get("source_type") or ""),
            source_id=str(value.get("source_id") or ""),
            locator=value.get("locator"),
            sha256=value.get("sha256"),
        )


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def validate_identifier(value: str, field_name: str) -> str:
    text = str(value or "").strip()
    if not _IDENTIFIER_RE.fullmatch(text):
        raise MemoryValidationError(
            f"invalid_{field_name}",
            f"{field_name} must match {_IDENTIFIER_RE.pattern}",
        )
    return text


def normalize_text(value: Any, *, field_name: str, max_length: int) -> str:
    text = " ".join(str(value or "").strip().split())
    if len(text) > max_length:
        raise MemoryValidationError(
            f"invalid_{field_name}", f"{field_name} exceeds {max_length} characters"
        )
    return text


def normalize_key(value: str) -> str:
    return " ".join(value.casefold().split())


def normalize_timestamp(value: str | None, *, field_name: str) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise MemoryValidationError(
            f"invalid_{field_name}",
            f"{field_name} must be an ISO-8601 timestamp",
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (
        parsed.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def validate_confidence(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise MemoryValidationError(
            "invalid_confidence", "confidence must be between 0 and 1"
        ) from exc
    if not 0.0 <= parsed <= 1.0:
        raise MemoryValidationError(
            "invalid_confidence", "confidence must be between 0 and 1"
        )
    return parsed


def canonical_json(value: Any, *, field_name: str = "object") -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise MemoryValidationError(
            f"invalid_{field_name}", f"{field_name} must be JSON serializable"
        ) from exc


def json_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def load_json(value: str) -> Any:
    return json.loads(value)


def normalize_sources(values: Any) -> tuple[MemorySource, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise MemoryValidationError(
            "invalid_sources", "sources must be an iterable of MemorySource"
        )
    unique: dict[tuple[str, str, str, str | None], MemorySource] = {}
    for raw in values:
        source = MemorySource.from_value(raw)
        key = (
            source.source_type,
            source.source_id,
            source.locator or "",
            source.sha256,
        )
        unique.setdefault(key, source)
    return tuple(unique.values())


def memory_fingerprint(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        canonical_json(payload, field_name="fingerprint_payload").encode("utf-8")
    ).hexdigest()
