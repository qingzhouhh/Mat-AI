"""Resolve explicit step-result references in structured plan arguments."""
from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any


STEP_REFERENCE = re.compile(
    r"^\$(?P<step_id>[A-Za-z0-9_-]+)(?:\.(?P<path>[A-Za-z0-9_.-]+))?$"
)


def iter_step_references(value: Any) -> Iterator[str]:
    """Yield every step id referenced by exact ``$step_id.path`` values."""
    if isinstance(value, str):
        match = STEP_REFERENCE.match(value)
        if match:
            yield match.group("step_id")
        return
    if isinstance(value, Mapping):
        for nested in value.values():
            yield from iter_step_references(nested)
        return
    if isinstance(value, (list, tuple, set)):
        for nested in value:
            yield from iter_step_references(nested)


def _lookup_path(payload: Any, path: str | None) -> tuple[bool, Any]:
    if not path:
        return True, payload
    current = payload
    for segment in path.split("."):
        if isinstance(current, Mapping) and segment in current:
            current = current[segment]
            continue
        if isinstance(current, list) and segment.isdigit():
            index = int(segment)
            if 0 <= index < len(current):
                current = current[index]
                continue
        return False, None
    return True, current


def _resolve_string(
    value: str,
    step_results: Mapping[str, Any],
) -> Any:
    match = STEP_REFERENCE.match(value)
    if not match:
        return value
    step_id = match.group("step_id")
    if step_id not in step_results:
        return value
    payload = step_results[step_id]
    path = match.group("path")
    found, resolved = _lookup_path(payload, path)
    if found:
        return resolved
    # Convenience for tool payloads: ``$step.field`` may mean
    # ``$step.result.field`` when the parent is a normalized envelope.
    if isinstance(payload, Mapping) and isinstance(payload.get("result"), Mapping):
        found, resolved = _lookup_path(payload["result"], path)
        if found:
            return resolved
    return value


def resolve_step_references(
    value: Any,
    step_results: Mapping[str, Any],
) -> Any:
    """Recursively resolve exact ``$step_id.path`` references."""
    if isinstance(value, str):
        return _resolve_string(value, step_results)
    if isinstance(value, Mapping):
        return {
            key: resolve_step_references(nested, step_results)
            for key, nested in value.items()
        }
    if isinstance(value, list):
        return [
            resolve_step_references(nested, step_results)
            for nested in value
        ]
    return value
