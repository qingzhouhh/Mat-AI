"""Shared schemas and deterministic JSON helpers for dataset governance."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


DATA_GOVERNANCE_SCHEMA = "mat-ai/data-governance/v1"
SAMPLE_MANIFEST_SCHEMA = "mat-ai/sample-manifest/v1"
LABEL_MANIFEST_SCHEMA = "mat-ai/label-manifest/v1"
SPLIT_MANIFEST_SCHEMA = "mat-ai/split-manifest/v1"
HOLDOUT_LOCK_SCHEMA = "mat-ai/holdout-lock/v1"
DUPLICATE_REPORT_SCHEMA = "mat-ai/duplicate-report/v1"
ANNOTATION_SCHEMA = "mat-ai/normalized-annotation/v1"
LICENSE_REGISTRY_SCHEMA = "mat-ai/data-license-registry/v1"
IMAGE_QUALITY_SCHEMA = "mat-ai/image-quality/v1"
SYNTHETIC_SCHEMA = "mat-ai/synthetic-chart/v1"
SYNTHETIC_DATASET_SCHEMA = "mat-ai/synthetic-dataset/v1"
VALIDATION_REPORT_SCHEMA = "mat-ai/data-governance-validation/v1"

DATA_GOVERNANCE_VERSION = "1.0.0"
MANIFEST_BUILDER_VERSION = "matcurvs-manifest-builder-v1"
SPLITTER_VERSION = "group-splitter-v1"
SYNTHETIC_GENERATOR_VERSION = "synthetic-chart-generator-v2"

VALID_SPLITS = frozenset({"train", "val", "holdout"})
VALID_REVIEW_STATUS = frozenset({
    "approved",
    "pending",
    "rejected",
    "not_required",
})

REQUIRED_SAMPLE_FIELDS = (
    "schema_version",
    "sample_id",
    "source",
    "source_version",
    "source_id",
    "paper_id",
    "base_id",
    "group_id",
    "image_path",
    "image_relpath",
    "image_sha256",
    "annotation_path",
    "annotation_sha256",
    "annotation_version",
    "label_origin",
    "quality_level",
    "review_status",
    "license_status",
    "split",
    "task_labels",
    "tool_versions",
    "created_at",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def json_document_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def compact_json_document_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: str | Path, value: Any) -> None:
    _atomic_write(Path(path), json_document_text(value))


def iter_jsonl(path: str | Path):
    source = Path(path)
    if not source.is_file():
        return
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{source}:{line_number}: expected object")
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Stream JSONL rows to an atomically replaced file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(dict(row), ensure_ascii=False, sort_keys=True)
                + "\n"
            )
    temporary.replace(destination)


def missing_required_fields(record: Mapping[str, Any]) -> list[str]:
    return [name for name in REQUIRED_SAMPLE_FIELDS if name not in record]
