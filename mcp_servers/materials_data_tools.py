"""MCP tool adapters for the fail-closed local materials data service.

The registered tools intentionally do not expose ``access_mode`` as a caller
argument.  Production access is controlled by the server-side
``MATERIALS_DATA_ACCESS_MODE`` environment variable and defaults to the
fail-closed ``production`` policy in the shared External Dataset Registry.
"""
from __future__ import annotations

import functools
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from materials_data_service.contracts import (
    LOCAL_AUDIT_ACCESS_MODE,
    PRODUCTION_ACCESS_MODE,
    VALID_ACCESS_MODES,
    MaterialsDataError,
)
from materials_data_service.service import MaterialsDataService


ROOT = Path(__file__).resolve().parents[1]
ACCESS_MODE_ENV = "MATERIALS_DATA_ACCESS_MODE"
_SOURCE_ALIASES = {
    "materials_project": "materials_project",
    "materials-project": "materials_project",
    "materials project": "materials_project",
    "mp": "materials_project",
    "jarvis": "jarvis",
    "mat-jarvis": "jarvis",
    "mat_jarvis": "jarvis",
    "starrydata2": "starrydata2",
    "starrydata": "starrydata2",
    "starry2": "starrydata2",
}
_VALID_OPERATIONS = frozenset({
    "query_material",
    "get_material_properties",
    "get_crystal_structure",
})


def _access_mode() -> str:
    value = os.environ.get(ACCESS_MODE_ENV, PRODUCTION_ACCESS_MODE).strip().lower()
    if value not in VALID_ACCESS_MODES:
        raise MaterialsDataError(
            "invalid_access_mode",
            f"{ACCESS_MODE_ENV} must be one of {sorted(VALID_ACCESS_MODES)}",
        )
    return value


@functools.lru_cache(maxsize=8)
def _cached_service(project_root: str, access_mode: str) -> MaterialsDataService:
    return MaterialsDataService(
        project_root=project_root,
        access_mode=access_mode,
    )


def clear_materials_data_service_cache() -> None:
    """Clear cached service instances after an environment/root change."""
    _cached_service.cache_clear()


def _service() -> MaterialsDataService:
    return _cached_service(
        str(ROOT.expanduser().resolve()),
        _access_mode(),
    )


def _normalize_source_list(
    sources: Iterable[str] | str | None,
) -> list[str] | None:
    if sources is None:
        return None
    if isinstance(sources, str):
        text = sources.strip()
        if not text:
            return None
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise MaterialsDataError(
                    "invalid_sources",
                    f"sources is not valid JSON: {exc.msg}",
                ) from exc
            if not isinstance(parsed, list):
                raise MaterialsDataError("invalid_sources", "sources must be a list")
            raw_values = [str(item) for item in parsed]
        elif "," in text:
            raw_values = [item.strip() for item in text.split(",")]
        else:
            raw_values = [text]
    else:
        raw_values = [str(item) for item in sources]

    normalized: list[str] = []
    for value in raw_values:
        key = value.strip().casefold()
        if not key:
            continue
        canonical = _SOURCE_ALIASES.get(key)
        if canonical is None:
            raise MaterialsDataError(
                "unsupported_source",
                f"unsupported materials data source: {value}",
            )
        if canonical not in normalized:
            normalized.append(canonical)
    return normalized or None


def _normalize_property_list(
    properties: Iterable[str] | str | None,
) -> list[str] | None:
    if properties is None:
        return None
    if isinstance(properties, str):
        raw = properties.strip()
        if not raw:
            raise MaterialsDataError("invalid_property_query", "properties is empty")
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise MaterialsDataError(
                    "invalid_property_query",
                    f"properties is not valid JSON: {exc.msg}",
                ) from exc
            if not isinstance(parsed, list):
                raise MaterialsDataError(
                    "invalid_property_query",
                    "properties must be a list",
                )
            values = [str(item) for item in parsed]
        else:
            values = [item.strip() for item in raw.split(",")]
    else:
        values = [str(item) for item in properties]
    result: list[str] = []
    for value in values:
        name = value.strip()
        if name and name not in result:
            result.append(name)
    if not result:
        raise MaterialsDataError("invalid_property_query", "properties is empty")
    return result


def _normalize_identifier(identifier: str) -> str:
    text = str(identifier or "").strip()
    if re.fullmatch(r"jvasp-[A-Za-z0-9]+", text, flags=re.IGNORECASE):
        return "JVASP-" + text.split("-", 1)[1]
    if re.fullmatch(r"mp-[A-Za-z0-9]+", text, flags=re.IGNORECASE):
        return "mp-" + text.split("-", 1)[1]
    return text


def _error_payload(exc: MaterialsDataError) -> dict[str, Any]:
    return {
        "status": "error",
        "ok": False,
        "error": str(exc),
        "error_code": exc.code,
        "error_class": "input_invalid",
        "retryable": False,
        "source": "materials-data-service",
    }


def _tool_payload(response: dict[str, Any]) -> dict[str, Any]:
    """Convert the shared service contract into a strict tool envelope."""
    payload = dict(response)
    service_status = str(response.get("status") or "ok")
    payload["service_status"] = service_status
    payload["source"] = "materials-data-service"
    payload["review_required"] = bool(
        service_status == "needs_review"
        or response.get("access_mode") == LOCAL_AUDIT_ACCESS_MODE
    )
    if service_status == "blocked_by_access_policy":
        payload.update({
            "status": "error",
            "error": "materials data access blocked by the shared registry policy",
            "error_code": "materials_data_access_blocked",
            "error_class": "permission_denied",
            "retryable": False,
        })
    elif service_status == "not_found":
        payload.update({
            "status": "error",
            "error": "material or experimental data was not found",
            "error_code": "materials_data_not_found",
            "error_class": "not_found",
            "retryable": False,
        })
    elif service_status == "unsupported":
        payload.update({
            "status": "error",
            "error": "materials data operation is unsupported for the selected source",
            "error_code": "materials_data_unsupported",
            "error_class": "input_invalid",
            "retryable": False,
        })
    return payload


def query_materials_data(
    identifier: str,
    *,
    operation: str = "query_material",
    sources: list[str] | str | None = None,
    properties: list[str] | str | None = None,
    source: str | None = None,
    limit: int = 20,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Query local MP/JARVIS/Starrydata2 records through one access-controlled contract.

    ``operation`` supports material metadata lookup, scalar property lookup,
    and crystal-structure lookup.  Starrydata2 curve arrays use the dedicated
    ``query_starrydata2_curves`` tool.  The service runs in production mode by
    default and is blocked unless the External Dataset Registry approves both
    license verification and service exposure.
    """
    try:
        normalized_operation = str(operation or "").strip().lower()
        if normalized_operation not in _VALID_OPERATIONS:
            raise MaterialsDataError(
                "invalid_operation",
                f"operation must be one of {sorted(_VALID_OPERATIONS)}",
            )
        normalized_identifier = _normalize_identifier(identifier)
        if not normalized_identifier:
            raise MaterialsDataError(
                "invalid_material_query",
                "material identifier is empty",
            )
        selected_sources = _normalize_source_list(sources)
        explicit_source = (
            _normalize_source_list([source])[0] if source else None
        )
        service = _service()

        if normalized_operation == "query_material":
            if explicit_source and selected_sources is None:
                selected_sources = [explicit_source]
            response = service.query_material(
                normalized_identifier,
                sources=selected_sources,
                limit=limit,
                trace_id=trace_id,
            )
        elif normalized_operation == "get_material_properties":
            normalized_properties = _normalize_property_list(properties)
            if explicit_source and selected_sources is None:
                selected_sources = [explicit_source]
            elif explicit_source and selected_sources is not None and (
                explicit_source not in selected_sources
            ):
                raise MaterialsDataError(
                    "conflicting_sources",
                    "source must be included in sources",
                )
            response = service.get_material_properties(
                normalized_identifier,
                properties=normalized_properties,
                sources=selected_sources,
                limit=limit,
                trace_id=trace_id,
            )
        else:
            if explicit_source:
                structure_source = explicit_source
            elif selected_sources and len(selected_sources) == 1:
                structure_source = selected_sources[0]
            elif selected_sources and len(selected_sources) > 1:
                raise MaterialsDataError(
                    "multiple_sources_for_structure",
                    "get_crystal_structure requires one source",
                )
            elif normalized_identifier.lower().startswith("jvasp-"):
                structure_source = "jarvis"
            elif normalized_identifier.lower().startswith("mp-"):
                structure_source = "materials_project"
            else:
                raise MaterialsDataError(
                    "source_required",
                    "get_crystal_structure requires an explicit source for this identifier",
                )
            response = service.get_crystal_structure(
                normalized_identifier,
                source=structure_source,
                limit=limit,
                trace_id=trace_id,
            )
        return _tool_payload(response)
    except MaterialsDataError as exc:
        return _error_payload(exc)


def query_jarvis_material(
    identifier: str,
    *,
    properties: list[str] | str | None = None,
    limit: int = 20,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Query JARVIS-DFT metadata or selected properties from the audited local archive.

    ``identifier`` may be a JVASP id or an exact JARVIS formula.  ``ehull`` is
    intentionally returned with an empty normalized value and
    ``unit=pending_review`` because its unit semantics have not been approved.
    """
    try:
        normalized_identifier = _normalize_identifier(identifier)
        if not normalized_identifier:
            raise MaterialsDataError(
                "invalid_material_query",
                "material identifier is empty",
            )
        requested = _normalize_property_list(properties)
        service = _service()
        if requested is None:
            response = service.query_material(
                normalized_identifier,
                sources=["jarvis"],
                limit=limit,
                trace_id=trace_id,
            )
            return _tool_payload(response)

        response = service.get_material_properties(
            normalized_identifier,
            properties=requested,
            sources=["jarvis"],
            limit=limit,
            trace_id=trace_id,
        )
        return _tool_payload(response)
    except MaterialsDataError as exc:
        return _error_payload(exc)


def query_starrydata2_curves(
    material: str | None = None,
    *,
    paper: str | None = None,
    doi: str | None = None,
    property_name: str | None = None,
    limit: int = 20,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Query Starrydata2 experimental curves by material, sample, paper SID, or DOI.

    Exactly one selector is required.  Returned curve arrays retain the source
    property names, x/y units, figure/sample/paper links and quality warnings;
    the tool does not fit peaks, convert units, or turn a curve into a scalar.
    """
    try:
        selectors = {
            "material": str(material or "").strip(),
            "paper": str(paper or "").strip(),
            "doi": str(doi or "").strip(),
        }
        non_empty = [name for name, value in selectors.items() if value]
        if not non_empty:
            raise MaterialsDataError(
                "invalid_material_query",
                "one of material, paper, or doi is required",
            )
        if len(non_empty) > 1:
            raise MaterialsDataError(
                "ambiguous_starrydata2_query",
                "provide exactly one of material, paper, or doi",
            )

        if selectors["doi"]:
            identifier = "doi:" + selectors["doi"]
        elif selectors["paper"]:
            paper_value = selectors["paper"]
            lowered = paper_value.casefold()
            if lowered.startswith(("sid:", "paper:", "doi:", "starrydata2:")):
                identifier = paper_value
            else:
                identifier = "sid:" + paper_value
        else:
            identifier = _normalize_identifier(selectors["material"])

        service = _service()
        response = service.query_experimental_curves(
            identifier,
            property=property_name,
            source="starrydata2",
            limit=limit,
            trace_id=trace_id,
        )
        return _tool_payload(response)
    except MaterialsDataError as exc:
        return _error_payload(exc)


__all__ = [
    "ACCESS_MODE_ENV",
    "clear_materials_data_service_cache",
    "query_jarvis_material",
    "query_materials_data",
    "query_starrydata2_curves",
]
