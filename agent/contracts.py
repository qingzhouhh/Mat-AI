"""Shared runtime contracts for the Agent API, MCP tools and workers."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_identifier(value: str, field_name: str) -> str:
    """Validate identifiers before using them in storage paths."""
    if not value or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", value):
        raise ValueError(f"invalid {field_name}")
    return value


def resolve_within_root(
    root: Path,
    candidate: str | Path,
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve a path and reject traversal outside the configured root."""
    resolved_root = root.expanduser().resolve()
    path = Path(candidate).expanduser()
    resolved = (
        path.resolve()
        if path.is_absolute()
        else (resolved_root / path).resolve()
    )
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"path escapes configured root: {resolved}") from exc
    if must_exist and not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved


@dataclass(frozen=True)
class TaskContext:
    user_id: str
    session_id: str
    task_id: str
    workflow_id: str | None = None
    request_id: str | None = None

    def __post_init__(self) -> None:
        safe_identifier(self.user_id, "user_id")
        safe_identifier(self.session_id, "session_id")
        safe_identifier(self.task_id, "task_id")
        if self.workflow_id is not None:
            safe_identifier(self.workflow_id, "workflow_id")
        if self.request_id is not None:
            safe_identifier(self.request_id, "request_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "workflow_id": self.workflow_id,
            "request_id": self.request_id,
        }


@dataclass
class ArtifactEnvelope:
    artifact_type: str
    producer: str
    context: TaskContext
    status: str = "ok"
    source: str | None = None
    parent_ids: list[str] = field(default_factory=list)
    coordinate_space: str | None = None
    units: dict[str, str] = field(default_factory=dict)
    confidence: float | None = None
    caveats: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    path: str | None = None
    sha256: str | None = None
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        if self.status not in {
            "ok", "degraded", "partial", "needs_review", "error"
        }:
            raise ValueError(f"unsupported artifact status: {self.status}")
        artifact_id = self.context.task_id
        if self.sha256:
            identity_hash = hashlib.sha256(
                dumps_compact({
                    "sha256": self.sha256,
                    "user_id": self.context.user_id,
                    "task_id": self.context.task_id,
                }).encode("utf-8")
            ).hexdigest()[:8]
            artifact_id = f"{self.sha256[:16]}_{identity_hash}"
        return {
            "schema_version": "1.0",
            "artifact_id": artifact_id,
            "artifact_type": self.artifact_type,
            "producer": self.producer,
            "task": self.context.to_dict(),
            "status": self.status,
            "source": self.source,
            "parent_ids": self.parent_ids,
            "coordinate_space": self.coordinate_space,
            "units": self.units,
            "confidence": self.confidence,
            "caveats": self.caveats,
            "metadata": self.metadata,
            "path": self.path,
            "sha256": self.sha256,
            "created_at": self.created_at,
        }

    @classmethod
    def from_file(
        cls,
        path: Path,
        *,
        artifact_type: str,
        producer: str,
        context: TaskContext,
        digest: str | None = None,
        **kwargs: Any,
    ) -> "ArtifactEnvelope":
        digest = digest or sha256_file(path)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid artifact sha256 digest")
        return cls(
            artifact_type=artifact_type,
            producer=producer,
            context=context,
            path=str(path),
            sha256=digest,
            **kwargs,
        )

def dumps_compact(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
