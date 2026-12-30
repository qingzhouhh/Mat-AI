"""Shared contracts and helpers for the materials data query layer."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import uuid


DATA_SERVICE_SCHEMA = "mat-ai/materials-data-service/v1"
RESULT_SCHEMA = "mat-ai/materials-data-service-result/v1"
RECORD_SCHEMA = "mat-ai/materials-data-record/v1"

PRODUCTION_ACCESS_MODE = "production"
LOCAL_AUDIT_ACCESS_MODE = "local_audit"
VALID_ACCESS_MODES = frozenset({PRODUCTION_ACCESS_MODE, LOCAL_AUDIT_ACCESS_MODE})

DEFAULT_REGISTRY_REL = "data/external/registry/stage9_2_3_external_dataset_registry.json"
DEFAULT_DERIVED_REL = "data/external/derived/stage9_3"


class MaterialsDataError(ValueError):
    """Structured error raised for invalid data-service requests."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AdapterResult:
    """Result returned by an individual source adapter."""

    records: list[dict[str, Any]]
    warnings: list[str]
    status: str = "ok"
    metadata: dict[str, Any] | None = None


def new_trace_id() -> str:
    return f"mds-{uuid.uuid4().hex[:20]}"


def normalize_trace_id(trace_id: str | None) -> str:
    text = str(trace_id or "").strip()
    return text or new_trace_id()


def relative_project_path(path: str | Path, project_root: str | Path) -> str:
    """Return a stable project-relative path and never leak absolute paths."""
    root = Path(project_root).expanduser().resolve()
    candidate = Path(path).expanduser().resolve()
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        return candidate.name


def finite_number(value: Any) -> float | int | None:
    """Return a JSON-safe finite numeric value, preserving bools as None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return value if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"na", "n/a", "none", "null", "nan"}:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        return int(number) if number.is_integer() and "." not in text else number
    return None


def source_value_unavailable(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in {
        "",
        "na",
        "n/a",
        "none",
        "null",
        "nan",
    }


def ensure_limit(value: int, *, maximum: int = 500) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MaterialsDataError("invalid_limit", "limit must be an integer")
    if value < 1 or value > maximum:
        raise MaterialsDataError(
            "invalid_limit",
            f"limit must be between 1 and {maximum}",
        )
    return value


def normalize_sources(sources: Iterable[str] | str | None) -> list[str]:
    if sources is None:
        return []
    if isinstance(sources, str):
        values = [sources]
    else:
        values = list(sources)
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def make_record(
    *,
    material_id: str,
    source: str,
    source_version: str | None,
    property_name: str | None,
    value: Any,
    unit: str | None,
    structure: Any,
    calculation_method: str | None,
    experimental_conditions: Any,
    provenance: Mapping[str, Any],
    warnings: Iterable[str] = (),
    trace_id: str,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": RECORD_SCHEMA,
        "material_id": material_id,
        "source": source,
        "source_version": source_version,
        "property": property_name,
        "value": value,
        "unit": unit,
        "structure": structure,
        "calculation_method": calculation_method,
        "experimental_conditions": experimental_conditions,
        "provenance": dict(provenance),
        "warnings": list(dict.fromkeys(str(item) for item in warnings if str(item))),
        "trace_id": trace_id,
        "details": dict(details or {}),
    }


def make_response(
    *,
    ok: bool,
    status: str,
    access_mode: str,
    trace_id: str,
    query: Mapping[str, Any],
    records: Iterable[Mapping[str, Any]] = (),
    warnings: Iterable[str] = (),
    provenance: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": RESULT_SCHEMA,
        "ok": bool(ok),
        "status": str(status),
        "access_mode": str(access_mode),
        "trace_id": str(trace_id),
        "query": dict(query),
        "records": [dict(item) for item in records],
        "warnings": list(dict.fromkeys(str(item) for item in warnings if str(item))),
        "provenance": dict(provenance or {}),
        "metadata": dict(metadata or {}),
    }
