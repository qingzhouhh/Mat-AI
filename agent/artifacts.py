"""Local content-addressed artifact store matching the deployment contract."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from agent.contracts import (
    ArtifactEnvelope,
    TaskContext,
    resolve_within_root,
    sha256_file,
)
from agent.secret_safety import sanitize_value

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "data" / "artifacts"


class LocalArtifactStore:
    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _metadata_path(self, artifact_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-zA-Z_-]{1,64}", artifact_id):
            raise ValueError("invalid artifact_id")
        return self.root / artifact_id[:2] / f"{artifact_id}.json"

    def _blob_path(self, digest: str, suffix: str) -> Path:
        return self.root / digest[:2] / f"{digest}{suffix}"

    def register(
        self,
        source_path: Path,
        *,
        artifact_type: str,
        producer: str,
        context: TaskContext,
        user_root: Path,
        expected_sha256: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        candidate = Path(source_path).expanduser()
        relative_candidate = user_root / candidate
        project_candidate = ROOT / candidate
        if candidate.is_absolute():
            source = resolve_within_root(
                user_root, candidate, must_exist=True
            )
        elif relative_candidate.exists():
            source = resolve_within_root(
                user_root, relative_candidate, must_exist=True
            )
        elif project_candidate.exists():
            source = resolve_within_root(
                user_root, project_candidate, must_exist=True
            )
        else:
            source = resolve_within_root(
                user_root, candidate, must_exist=True
            )
        if not source.is_file():
            raise IsADirectoryError(source)
        digest = expected_sha256 or sha256_file(source)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid expected_sha256")
        suffix = source.suffix.lower()
        blob = self._blob_path(digest, suffix)
        blob.parent.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            shutil.copy2(source, blob)
        # ##20261220 qing.zhou [PROJECT-ONLY] [SECURITY]
        # Long-lived downloadable metadata must never retain credentials.
        safe_kwargs = sanitize_value(kwargs)
        envelope = ArtifactEnvelope.from_file(
            blob,
            artifact_type=artifact_type,
            producer=producer,
            context=context,
            source=str(source),
            digest=digest,
            **(safe_kwargs if isinstance(safe_kwargs, dict) else {}),
        ).to_dict()
        metadata = self._metadata_path(envelope["artifact_id"])
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(
            json.dumps(envelope, ensure_ascii=False, indent=2)
        )
        return envelope

    def get(self, artifact_id: str) -> dict[str, Any] | None:
        metadata = self._metadata_path(artifact_id)
        if not metadata.is_file():
            return None
        return json.loads(metadata.read_text())

    def count(self, *, user_id: str | None = None) -> int:
        """Count artifacts without decoding metadata when no user filter is set."""
        metadata_files = self.root.glob("*/*.json")
        if user_id is None:
            return sum(1 for _ in metadata_files)
        count = 0
        for metadata in metadata_files:
            try:
                payload = json.loads(metadata.read_text())
            except Exception:
                continue
            if payload.get("task", {}).get("user_id") == user_id:
                count += 1
        return count

    def list(
        self,
        *,
        user_id: str | None = None,
        artifact_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        records = []
        for metadata in self.root.glob("*/*.json"):
            try:
                payload = json.loads(metadata.read_text())
            except Exception:
                continue
            if user_id and payload.get("task", {}).get("user_id") != user_id:
                continue
            if artifact_type and payload.get("artifact_type") != artifact_type:
                continue
            records.append(payload)
        records.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return records[: max(1, min(int(limit), 500))]
