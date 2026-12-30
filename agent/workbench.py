"""Read-only Job Research Workbench aggregation.

The workbench combines already persisted Job, Event, Artifact, Trace and
Review evidence.  It never runs tools, creates Jobs, registers Artifacts or
mutates the stores it reads.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from agent.artifacts import DEFAULT_ROOT as DEFAULT_ARTIFACT_ROOT
from agent.artifacts import LocalArtifactStore
from agent.job_store import (
    OPERATION_RESOURCES,
    RESOURCE_CLASSES,
    STATES,
    JobDataCorrupt,
    get_job_policy,
    job_events_page_readonly,
)
from agent.review_revision import (
    ReviewRevisionError,
    list_review_revisions_readonly,
)
from agent.review_store import REVIEW_DB_PATH, list_reviews_readonly
from agent.secret_safety import redact_text, sanitize_value
from agent.sqlite_readonly import ReadOnlyDatabaseUnavailable
from agent.trace_store import ToolTraceStore, build_trace_chain


ROOT = Path(__file__).resolve().parents[1]
# Review revision discovery expects the project root and resolves
# data/reviews/corrected/<review_id>/<revision_id>/ from it.
DEFAULT_REVIEW_ROOT = ROOT
SCHEMA_VERSION = "materials-agent/job-workbench/v1"
MAX_RESULT_REFERENCES = 200
MAX_TRACE_STEPS = 25
MAX_REVIEW_SCAN = 500

_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9:/])/(?:[^/\s\"'<>|]+/)*[^/\s\"'<>|]+"
)
_WINDOWS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:\\(?:[^\\\s\"'<>|]+\\)*[^\\\s\"'<>|]+"
)
_HOME_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9])~/(?:[^/\s\"'<>|]+/)*[^/\s\"'<>|]+"
)

_BULK_KEYS = {
    "curves",
    "pixel_points",
    "x_real_y_pixel_points",
    "points",
    "raw_curves",
    "full_peak_points",
    "peak_points",
    "raw_points",
    "image_base64",
    "image_b64",
}
_RESULT_SUMMARY_KEYS = {
    "status",
    "outcome_class",
    "review_required",
    "summary",
    "answer",
    "readiness",
    "research_readiness",
}
_RESULT_REFERENCE_KEYS = {
    "artifact_ids",
    "artifacts",
    "trace_id",
    "trace_ids",
    "review_ids",
}
_ARTIFACT_REF_KEYS = (
    "artifact_type",
    "producer",
    "status",
    "created_at",
    "sha256",
    "coordinate_space",
    "units",
    "confidence",
    "caveats",
    "parent_ids",
    "review_id",
    "revision_id",
)
_PATH_KEY_HINTS = {
    "path",
    "file",
    "filename",
    "source",
    "root",
    "directory",
    "dir",
    "db",
    "database",
    "checkpoint",
    "artifact_path",
    "result_file",
    "parent_artifact",
    "corrected_file",
    "training_record",
    "training_manifest",
}
_EVENT_DROP_KEYS = {
    "delta",
    "content",
    "raw",
    "result",
    "results",
    "curves",
    "points",
    "pixel_points",
    "x_real_y_pixel_points",
    "data",
}
_REVIEW_STATUSES = {"pending", "accepted", "rejected", "changes_requested"}
_REVIEW_DECISIONS = {"accept", "reject", "request_changes", None}


def _dedupe(values: Iterable[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)
    return output


def _valid_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if _ID_RE.fullmatch(text) else None


def _valid_sha256(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return text if _SHA256_RE.fullmatch(text) else None


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _nonnegative_number(value: Any) -> float | None:
    number = _finite_number(value)
    if number is None or number < 0:
        return None
    return round(number, 3)


def _integer_value(
    value: Any,
    *,
    default: int,
    minimum: int | None = None,
) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = int(default)
    if minimum is not None:
        number = max(int(minimum), number)
    return number


def _valid_timestamp(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return text


def _fold_path_value(text: str) -> str:
    path = text.strip()
    parts = [part for part in re.split(r"[\\/]", path) if part]
    basename = parts[-1] if parts else ""
    basename = re.sub(r"[^A-Za-z0-9._-]", "_", basename)[:64]
    return f"<path:{basename}>" if basename else "<path>"


def _looks_like_path(text: str) -> bool:
    value = text.strip()
    if not value:
        return False
    return bool(
        value.startswith(("/", "~/", "\\\\"))
        or re.match(r"^[A-Za-z]:[\\/]", value)
        or "/" in value
        or "\\" in value
    )


def _replace_path_match(match: re.Match[str]) -> str:
    return _fold_path_value(match.group(0))


def _fold_paths(text: str, *, path_value: bool = False) -> str:
    if path_value and _looks_like_path(text):
        return _fold_path_value(text)
    folded = _UNIX_PATH_RE.sub(_replace_path_match, text)
    folded = _WINDOWS_PATH_RE.sub(_replace_path_match, folded)
    folded = _HOME_PATH_RE.sub(_replace_path_match, folded)
    return folded


def _clean_text(
    value: Any,
    *,
    limit: int = 500,
    path_value: bool = False,
) -> tuple[str, bool]:
    text = redact_text(value)
    text = _fold_paths(text, path_value=path_value)
    truncated = len(text) > limit
    if truncated:
        text = text[: max(0, limit - 1)] + "…"
    return text, truncated


def _safe_text(
    value: Any,
    *,
    limit: int = 500,
    path_value: bool = False,
) -> str:
    return _clean_text(value, limit=limit, path_value=path_value)[0]


def _optional_text(
    value: Any,
    *,
    limit: int = 500,
    path_value: bool = False,
) -> str | None:
    if value is None:
        return None
    text = _safe_text(value, limit=limit, path_value=path_value)
    return text if text != "" else None


def _is_path_key(key: Any) -> bool:
    normalized = str(key or "").strip().lower()
    return (
        normalized in _PATH_KEY_HINTS
        or normalized.endswith(("_path", "_file", "_dir", "_root"))
    )


def _bound_value(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 4,
    max_items: int = 20,
    max_keys: int = 24,
    text_limit: int = 500,
    path_value: bool = False,
) -> tuple[Any, bool]:
    if depth > max_depth:
        return "[TRUNCATED]", True
    if value is None or isinstance(value, bool):
        return value, False
    if isinstance(value, int):
        return value, False
    if isinstance(value, float):
        return (value, False) if math.isfinite(value) else (None, True)
    if isinstance(value, str):
        return _clean_text(value, limit=text_limit, path_value=path_value)
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        truncated = len(value) > max_keys
        for index, (raw_key, item) in enumerate(value.items()):
            if index >= max_keys:
                break
            key_text = _safe_text(raw_key, limit=120) or "field"
            if str(raw_key).strip().lower() in _BULK_KEYS:
                truncated = True
                continue
            bounded, child_truncated = _bound_value(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                max_keys=max_keys,
                text_limit=text_limit,
                path_value=_is_path_key(raw_key),
            )
            output[key_text] = bounded
            truncated = truncated or child_truncated
        return output, truncated
    if isinstance(value, (list, tuple, set, frozenset)):
        values = list(value)
        truncated = len(values) > max_items
        return (
            [
                _bound_value(
                    item,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_keys=max_keys,
                    text_limit=text_limit,
                    path_value=path_value,
                )[0]
                for item in values[:max_items]
            ],
            truncated,
        )
    if isinstance(value, bytes):
        return _clean_text(
            value.decode("utf-8", errors="replace"),
            limit=text_limit,
            path_value=path_value,
        )
    return _clean_text(value, limit=text_limit, path_value=path_value)


def _bounded_object(value: Any) -> tuple[dict[str, Any], bool]:
    if value is None:
        return {}, False
    sanitized = sanitize_value(value, max_depth=8, max_items=200)
    if isinstance(value, dict):
        bounded, truncated = _bound_value(sanitized)
        return (bounded if isinstance(bounded, dict) else {}), truncated
    bounded, truncated = _bound_value(sanitized)
    return {"value": bounded}, truncated


def _string_list(value: Any, *, limit: int = 20) -> list[str]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return []
    output: list[str] = []
    for item in list(value)[:limit]:
        if item is None:
            continue
        text = _safe_text(item, limit=300)
        if text:
            output.append(text)
    return output


def _sanitize_units(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    output: dict[str, str] = {}
    for index, (key, item) in enumerate(value.items()):
        if index >= 32:
            break
        if not isinstance(item, str):
            continue
        safe_key = _safe_text(key, limit=80)
        if safe_key:
            output[safe_key] = _safe_text(item, limit=80)
    return output


def _compact_artifact_ref(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value[key]
        for key in _ARTIFACT_REF_KEYS
        if key in value
    }


def _extract_result_references(result: dict[str, Any]) -> dict[str, Any]:
    artifact_refs: dict[str, dict[str, Any]] = {}
    trace_ids: list[str] = []
    review_ids: list[str] = []
    seen_artifacts: set[str] = set()
    seen_traces: set[str] = set()
    seen_reviews: set[str] = set()
    warnings: list[str] = []
    truncated = False
    nodes = 0

    def add_id(
        value: Any,
        *,
        seen: set[str],
        output: list[str],
        warning: str,
    ) -> str | None:
        nonlocal truncated
        valid = _valid_id(value)
        if valid is None:
            if value not in (None, ""):
                warnings.append(warning)
            return None
        if valid in seen:
            return valid
        if len(output) >= MAX_RESULT_REFERENCES:
            truncated = True
            return None
        seen.add(valid)
        output.append(valid)
        return valid

    def visit(node: Any, depth: int = 0) -> None:
        nonlocal nodes, truncated
        if depth > 8 or nodes >= 2000:
            truncated = True
            return
        if isinstance(node, dict):
            nodes += 1
            raw_artifact_ids = node.get("artifact_ids")
            if isinstance(raw_artifact_ids, list):
                for value in raw_artifact_ids:
                    valid = _valid_id(value)
                    if valid is None:
                        if value not in (None, ""):
                            warnings.append("result_artifact_id_invalid")
                        continue
                    if valid in seen_artifacts:
                        continue
                    if len(artifact_refs) >= MAX_RESULT_REFERENCES:
                        truncated = True
                        continue
                    seen_artifacts.add(valid)
                    artifact_refs[valid] = {}

            raw_artifacts = node.get("artifacts")
            if isinstance(raw_artifacts, list):
                for item in raw_artifacts:
                    if not isinstance(item, dict):
                        continue
                    valid = _valid_id(item.get("artifact_id"))
                    if valid is None:
                        if item.get("artifact_id") not in (None, ""):
                            warnings.append("result_artifact_id_invalid")
                        continue
                    if valid not in artifact_refs:
                        if len(artifact_refs) >= MAX_RESULT_REFERENCES:
                            truncated = True
                            continue
                        artifact_refs[valid] = {}
                        seen_artifacts.add(valid)
                    compact = _compact_artifact_ref(item)
                    existing = artifact_refs[valid]
                    for key, value in compact.items():
                        existing.setdefault(key, value)

            raw_trace_id = node.get("trace_id")
            if isinstance(raw_trace_id, str) and raw_trace_id.strip():
                add_id(
                    raw_trace_id,
                    seen=seen_traces,
                    output=trace_ids,
                    warning="result_trace_id_invalid",
                )
            raw_trace_ids = node.get("trace_ids")
            if isinstance(raw_trace_ids, list):
                for value in raw_trace_ids:
                    add_id(
                        value,
                        seen=seen_traces,
                        output=trace_ids,
                        warning="result_trace_id_invalid",
                    )
            raw_review_ids = node.get("review_ids")
            if isinstance(raw_review_ids, list):
                for value in raw_review_ids:
                    add_id(
                        value,
                        seen=seen_reviews,
                        output=review_ids,
                        warning="result_review_id_invalid",
                    )

            for key, value in node.items():
                if (
                    key in _BULK_KEYS
                    or key in _RESULT_REFERENCE_KEYS
                ):
                    continue
                if isinstance(value, (dict, list)):
                    visit(value, depth + 1)
        elif isinstance(node, list):
            nodes += 1
            for item in node[:200]:
                if isinstance(item, (dict, list)):
                    visit(item, depth + 1)

    visit(result)
    return {
        "artifact_refs": artifact_refs,
        "trace_ids": trace_ids,
        "review_ids": review_ids,
        "warnings": _dedupe(warnings),
        "truncated": truncated,
    }


def _is_large_result_value(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) > 500
    if isinstance(value, (list, tuple, set, frozenset)):
        values = list(value)
        return len(values) > 20 or any(
            isinstance(item, (dict, list)) for item in values[:20]
        )
    if isinstance(value, dict):
        return len(value) > 24 or any(
            isinstance(item, (dict, list)) for item in list(value.values())[:24]
        )
    return False


def _find_readiness(result: dict[str, Any]) -> dict[str, Any] | None:
    candidates: list[Any] = [
        result.get("readiness"),
        result.get("research_readiness"),
    ]
    seen_nodes = 0

    def collect(node: Any, depth: int = 0) -> None:
        nonlocal seen_nodes
        if depth > 5 or seen_nodes >= 100 or len(candidates) > 12:
            return
        if isinstance(node, dict):
            seen_nodes += 1
            for key, value in node.items():
                if key in {"curves", "pixel_points", "x_real_y_pixel_points", "points"}:
                    continue
                if key in {"readiness", "research_readiness"} and isinstance(value, dict):
                    candidates.append(value)
                elif isinstance(value, (dict, list)):
                    collect(value, depth + 1)
        elif isinstance(node, list):
            seen_nodes += 1
            for value in node[:50]:
                if isinstance(value, (dict, list)):
                    collect(value, depth + 1)

    collect(result)
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        if "level" not in candidate and "label" not in candidate:
            continue
        candidate = sanitize_value(candidate, max_depth=6, max_items=100)
        if not isinstance(candidate, dict):
            continue
        output: dict[str, Any] = {}
        for key in (
            "level",
            "label",
            "summary",
            "family",
            "can_use_for",
            "do_not_use_for",
            "next_actions",
            "issues",
            "count",
            "levels",
        ):
            if key not in candidate:
                continue
            value, _ = _bound_value(
                candidate[key],
                max_depth=3,
                max_items=12,
                max_keys=16,
                text_limit=300,
            )
            output[key] = value
        if output.get("level") is not None:
            output["level"] = _safe_text(output["level"], limit=80)
        if output.get("label") is not None:
            output["label"] = _safe_text(output["label"], limit=120)
        if "level" in output or "label" in output:
            return output
    return None


def _build_job_section(job: dict[str, Any]) -> dict[str, Any]:
    operation = _safe_text(job.get("operation") or "", limit=160)
    if not operation:
        raise JobDataCorrupt("operation")
    status = str(job.get("status") or "")
    if status not in STATES:
        raise JobDataCorrupt("status")
    created_at = _valid_timestamp(job.get("created_at"))
    updated_at = _valid_timestamp(job.get("updated_at"))
    if created_at is None:
        raise JobDataCorrupt("created_at")
    if updated_at is None:
        raise JobDataCorrupt("updated_at")

    resource_class = str(
        job.get("resource_class")
        or OPERATION_RESOURCES.get(operation, "cpu")
    )
    if resource_class not in RESOURCE_CLASSES:
        resource_class = "cpu"

    input_hash = _valid_sha256(job.get("input_hash"))
    if input_hash is None:
        raise JobDataCorrupt("input_hash")
    input_summary, input_truncated = _bounded_object(job.get("input_json"))
    checkpoint_summary, checkpoint_truncated = _bounded_object(
        job.get("checkpoint_json")
    )

    progress = _finite_number(job.get("progress"))
    progress = 0.0 if progress is None else max(0.0, min(1.0, progress))
    attempt_count = _integer_value(
        job.get("attempt_count"),
        default=0,
        minimum=0,
    )
    max_attempts = _integer_value(
        job.get("max_attempts"),
        default=1,
        minimum=1,
    )

    error_code = str(job.get("error_code") or "").strip()
    error_class = str(job.get("error_class") or "").strip()
    error_detail = job.get("error_detail")
    error: dict[str, Any] | None = None
    if error_code or error_detail:
        retryable = False
        if error_class:
            try:
                retryable = error_class in get_job_policy(operation).retryable_classes
            except Exception:
                retryable = False
        error = {
            "code": _safe_text(error_code or "job_error", limit=120),
            "class": _optional_text(error_class, limit=120),
            "detail": _optional_text(error_detail, limit=500),
            "retryable": bool(retryable),
        }

    return {
        "job_id": _safe_text(job.get("job_id") or "", limit=160),
        "request_id": _optional_text(job.get("request_id"), limit=160),
        "session_id": _safe_text(job.get("session_id") or "", limit=160),
        "workflow_id": _optional_text(job.get("workflow_id"), limit=160),
        "operation": operation,
        "status": status,
        "progress": round(progress, 6),
        "resource_class": resource_class,
        "priority": _integer_value(job.get("priority"), default=100),
        "attempt_count": attempt_count,
        "max_attempts": max_attempts,
        "cancel_requested": bool(job.get("cancel_requested")),
        "created_at": created_at,
        "updated_at": updated_at,
        "started_at": _valid_timestamp(job.get("started_at")),
        "finished_at": _valid_timestamp(job.get("finished_at")),
        "heartbeat_at": _valid_timestamp(job.get("heartbeat_at")),
        "retry_at": _valid_timestamp(job.get("retry_at")),
        "input": {
            "sha256": input_hash,
            "summary": input_summary,
            "truncated": bool(input_truncated),
        },
        "checkpoint": {
            "summary": checkpoint_summary,
            "truncated": bool(checkpoint_truncated),
        },
        "error": error,
    }


def _unavailable_result() -> dict[str, Any]:
    return {
        "available": False,
        "status": None,
        "outcome_class": None,
        "review_required": None,
        "summary": None,
        "readiness": None,
        "counts": {"artifact_ids": 0, "trace_ids": 0, "review_ids": 0},
        "artifact_ids": [],
        "trace_ids": [],
        "review_ids": [],
        "omitted_fields": [],
        "truncated": False,
    }


def _build_result_section(
    raw_result: Any,
    references: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(raw_result, dict) or not raw_result:
        return _unavailable_result(), []

    summary: str | None = None
    for key in ("summary", "message", "answer"):
        value = raw_result.get(key)
        if isinstance(value, str) and value.strip():
            summary = _safe_text(value, limit=500)
            break
    status = _optional_text(raw_result.get("status"), limit=80)
    outcome_class = _optional_text(raw_result.get("outcome_class"), limit=80)
    review_required = (
        bool(raw_result["review_required"])
        if "review_required" in raw_result and raw_result["review_required"] is not None
        else None
    )
    readiness = _find_readiness(raw_result)

    omitted: list[str] = []
    for key, value in raw_result.items():
        if key in _RESULT_SUMMARY_KEYS or key in _RESULT_REFERENCE_KEYS:
            continue
        if str(key).strip().lower() in _BULK_KEYS or _is_large_result_value(value):
            omitted.append(_safe_text(key, limit=80))
            if len(omitted) >= 20:
                break
    omitted_fields = _dedupe(omitted)
    artifact_ids = list(references["artifact_refs"].keys())
    trace_ids = list(references["trace_ids"])
    review_ids = list(references["review_ids"])
    truncated = bool(references["truncated"] or omitted_fields)
    result = {
        "available": True,
        "status": status,
        "outcome_class": outcome_class,
        "review_required": review_required,
        "summary": summary,
        "readiness": readiness,
        "counts": {
            "artifact_ids": len(artifact_ids),
            "trace_ids": len(trace_ids),
            "review_ids": len(review_ids),
        },
        "artifact_ids": artifact_ids,
        "trace_ids": trace_ids,
        "review_ids": review_ids,
        "omitted_fields": omitted_fields,
        "truncated": truncated,
    }
    warnings = list(references["warnings"])
    if truncated:
        warnings.append("result_summary_truncated")
    return result, _dedupe(warnings)


def _event_summary(event_type: str, payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("summary", "label", "detail", "message"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return _safe_text(value, limit=300)
        stage = payload.get("stage")
        progress = _finite_number(payload.get("progress"))
        if stage and progress is not None:
            return _safe_text(
                f"{stage} · {round(max(0.0, min(1.0, progress)) * 100)}%",
                limit=300,
            )
    defaults = {
        "queued": "任务已进入队列",
        "running": "任务开始执行",
        "needs_review": "任务等待人工复核",
        "succeeded": "任务执行成功",
        "failed": "任务执行失败",
        "cancelled": "任务已取消",
        "progress": "任务进度已更新",
        "answer_delta": "模型回答片段已记录",
    }
    return defaults.get(event_type, _safe_text(event_type or "event", limit=160))


def _build_event_payload(value: Any) -> tuple[dict[str, Any], bool]:
    if not isinstance(value, dict):
        bounded, truncated = _bounded_object(value)
        return bounded, truncated
    value = sanitize_value(value, max_depth=6, max_items=100)
    if not isinstance(value, dict):
        bounded, truncated = _bounded_object(value)
        return bounded, truncated
    output: dict[str, Any] = {}
    truncated = False
    for index, (key, item) in enumerate(value.items()):
        if index >= 24:
            truncated = True
            break
        if str(key).strip().lower() in _EVENT_DROP_KEYS:
            truncated = True
            continue
        safe_key = _safe_text(key, limit=80) or "field"
        bounded, child_truncated = _bound_value(
            item,
            max_depth=3,
            max_items=16,
            max_keys=16,
            text_limit=300,
            path_value=_is_path_key(key),
        )
        output[safe_key] = bounded
        truncated = truncated or child_truncated
    return output, truncated


def _section(
    *,
    status: str,
    items: list[dict[str, Any]],
    total: int | None,
    limit: int,
    truncated: bool,
    warnings: Iterable[str],
    missing_reference_ids: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": status,
        "items": items,
        "returned": len(items),
        "total": total,
        "limit": int(limit),
        "truncated": bool(truncated),
        "warnings": _dedupe(warnings),
    }
    if missing_reference_ids is not None:
        payload["missing_reference_ids"] = list(missing_reference_ids)
    return payload


def _build_events_section(
    *,
    job_id: str,
    limit: int,
    db_path: Path,
) -> dict[str, Any]:
    try:
        page = job_events_page_readonly(job_id, limit=limit, db_path=db_path)
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
        return _section(
            status="unavailable",
            items=[],
            total=None,
            limit=limit,
            truncated=False,
            warnings=["events_store_unavailable"],
        )

    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    partial = False
    for row in page["items"]:
        raw_payload = row.get("payload_json")
        if row.get("payload_error") == "invalid_json":
            payload = {"data_corrupt": True}
            warnings.append("event_payload_corrupt")
            partial = True
            payload_truncated = False
        else:
            payload, payload_truncated = _build_event_payload(raw_payload)
        event_type = _safe_text(row.get("event_type") or "event", limit=120)
        item = {
            "event_id": int(row.get("event_id") or 0),
            "event_type": event_type,
            "created_at": _safe_text(row.get("created_at") or "", limit=80),
            "summary": _event_summary(event_type, raw_payload),
            "payload": payload if isinstance(payload, dict) else {},
        }
        items.append(item)
        if payload_truncated:
            warnings.append("event_payload_truncated")
            partial = True

    total = int(page["total"])
    truncated = total > len(items)
    if truncated:
        warnings.append("events_truncated")
        partial = True
    return _section(
        status="partial" if partial else "ok",
        items=items,
        total=total,
        limit=limit,
        truncated=truncated,
        warnings=warnings,
    )


def _load_reviews(
    *,
    job_id: str,
    user_id: str,
    limit: int,
    db_path: Path,
    review_root: Path,
) -> dict[str, Any]:
    try:
        listed = list_reviews_readonly(
            user_id=user_id,
            job_id=job_id,
            limit=MAX_REVIEW_SCAN,
            offset=0,
            db_path=db_path,
        )
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
        return {
            "available": False,
            "total": None,
            "fetched": [],
            "display_limit": limit,
            "revisions": {},
            "revision_artifact_ids": [],
            "warnings": ["reviews_store_unavailable"],
            "partial": True,
        }

    fetched = [
        item for item in listed.get("items", [])
        if isinstance(item, dict)
    ]
    total = int(listed.get("count") or 0)
    revisions: dict[str, list[dict[str, Any]]] = {}
    revision_artifact_ids: list[str] = []
    seen_revision_artifacts: set[str] = set()
    warnings: list[str] = []
    partial = False
    if total > len(fetched):
        warnings.append("review_scan_truncated")
        partial = True

    for review in fetched:
        review_id = _valid_id(review.get("review_id"))
        if review_id is None:
            warnings.append("review_id_invalid")
            partial = True
            continue
        try:
            revision_page = list_review_revisions_readonly(
                review_id,
                root=review_root,
            )
        except ReviewRevisionError:
            warnings.append("review_revision_unreadable")
            partial = True
            revisions[review_id] = []
            continue
        if revision_page["corrupt"]:
            warnings.append("review_revision_unreadable")
            partial = True
        revision_items = [
            item for item in revision_page["items"]
            if isinstance(item, dict)
        ]
        revisions[review_id] = revision_items
        for revision in revision_items:
            artifact_id = _valid_id(revision.get("artifact_id"))
            if artifact_id and artifact_id not in seen_revision_artifacts:
                seen_revision_artifacts.add(artifact_id)
                revision_artifact_ids.append(artifact_id)

    return {
        "available": True,
        "total": total,
        "fetched": fetched,
        "display_limit": limit,
        "revisions": revisions,
        "revision_artifact_ids": revision_artifact_ids,
        "warnings": _dedupe(warnings),
        "partial": partial,
    }


def _scan_artifact_metadata(
    *,
    artifact_root: Path,
    job_id: str,
    user_id: str,
    wanted_ids: set[str],
) -> dict[str, Any]:
    store = LocalArtifactStore(artifact_root, create_root=False)
    if not store.root.is_dir():
        return {
            "available": False,
            "store": store,
            "metadata_by_id": {},
            "job_metadata_ids": [],
            "owner_mismatch_ids": [],
            "corrupt": 0,
        }
    metadata_by_id: dict[str, dict[str, Any]] = {}
    job_metadata_ids: list[str] = []
    seen_job_metadata: set[str] = set()
    owner_mismatch: list[str] = []
    corrupt = 0
    try:
        paths = sorted(store.root.glob("*/*.json"))
    except OSError:
        return {
            "available": False,
            "store": store,
            "metadata_by_id": {},
            "job_metadata_ids": [],
            "owner_mismatch_ids": [],
            "corrupt": 0,
        }
    for metadata_path in paths:
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            corrupt += 1
            continue
        if not isinstance(payload, dict):
            corrupt += 1
            continue
        artifact_id = _valid_id(payload.get("artifact_id")) or _valid_id(metadata_path.stem)
        if artifact_id is None:
            corrupt += 1
            continue
        task = payload.get("task") if isinstance(payload.get("task"), dict) else {}
        owner = str(task.get("user_id") or "")
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        matches_job = str(metadata.get("job_id") or "") == job_id
        referenced = artifact_id in wanted_ids
        if not matches_job and not referenced:
            continue
        if owner != user_id:
            owner_mismatch.append(artifact_id)
            continue
        metadata_by_id[artifact_id] = payload
        if matches_job and artifact_id not in seen_job_metadata:
            seen_job_metadata.add(artifact_id)
            job_metadata_ids.append(artifact_id)
    return {
        "available": True,
        "store": store,
        "metadata_by_id": metadata_by_id,
        "job_metadata_ids": job_metadata_ids,
        "owner_mismatch_ids": _dedupe(owner_mismatch),
        "corrupt": corrupt,
    }


def _artifact_file(
    metadata: dict[str, Any] | None,
) -> tuple[bool, int | None]:
    if not metadata:
        return False, None
    raw_path = metadata.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False, None
    try:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            return False, None
        return True, int(path.stat().st_size)
    except OSError:
        return False, None


def _build_artifact_item(
    *,
    artifact_id: str,
    source: str,
    metadata: dict[str, Any] | None,
    reference: dict[str, Any] | None,
    revision_manifest: dict[str, Any] | None,
) -> dict[str, Any]:
    ref = reference if isinstance(reference, dict) else {}
    manifest = revision_manifest if isinstance(revision_manifest, dict) else {}
    file_exists, size_bytes = _artifact_file(metadata)
    availability = (
        "available"
        if metadata and file_exists
        else "metadata_only"
        if metadata
        else "missing"
    )
    metadata_payload = (
        metadata.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("metadata"), dict)
        else {}
    )

    def choose(key: str, *, source_manifest: bool = False) -> Any:
        if isinstance(metadata, dict) and metadata.get(key) is not None:
            return metadata.get(key)
        if ref.get(key) is not None:
            return ref.get(key)
        if source_manifest and manifest.get(key) is not None:
            return manifest.get(key)
        return None

    sha256 = _valid_sha256(choose("sha256"))
    if sha256 is None and source == "review_revision":
        sha256 = _valid_sha256(manifest.get("corrected_sha256"))
    created_at = _valid_timestamp(choose("created_at", source_manifest=True))
    review_id = _valid_id(
        choose("review_id", source_manifest=True)
        or metadata_payload.get("review_id")
        or manifest.get("review_id")
    )
    revision_id = _valid_id(
        choose("revision_id", source_manifest=True)
        or metadata_payload.get("revision_id")
        or manifest.get("revision_id")
    )
    parent_ids = list(metadata.get("parent_ids") or []) if isinstance(metadata, dict) else []
    if not parent_ids:
        parent_ids = list(ref.get("parent_ids") or [])
    parent_ids = [
        valid for item in parent_ids
        if (valid := _valid_id(item)) is not None
    ][:50]

    return {
        "artifact_id": artifact_id,
        "artifact_type": _optional_text(choose("artifact_type"), limit=160),
        "producer": _optional_text(choose("producer"), limit=160),
        "status": _optional_text(choose("status"), limit=80),
        "created_at": created_at,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "availability": availability,
        "association_source": source,
        "download_url": (
            f"/v1/artifacts/{artifact_id}/download"
            if availability == "available"
            else None
        ),
        "parent_ids": parent_ids,
        "coordinate_space": _optional_text(choose("coordinate_space"), limit=120),
        "units": _sanitize_units(choose("units")),
        "confidence": _finite_number(choose("confidence")),
        "caveats": _string_list(choose("caveats")),
        "review_id": review_id,
        "revision_id": revision_id,
    }


def _build_artifacts_section(
    *,
    artifact_root: Path,
    job_id: str,
    user_id: str,
    job_result_refs: dict[str, dict[str, Any]],
    revision_artifact_ids: list[str],
    revision_manifests: dict[str, dict[str, Any]],
    limit: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    wanted_ids = set(job_result_refs) | set(revision_artifact_ids)
    scanned = _scan_artifact_metadata(
        artifact_root=artifact_root,
        job_id=job_id,
        user_id=user_id,
        wanted_ids=wanted_ids,
    )

    associated_ids: list[str] = []
    association_sources: dict[str, str] = {}

    def add_associated(artifact_id: str, source: str) -> None:
        if artifact_id not in association_sources:
            associated_ids.append(artifact_id)
            association_sources[artifact_id] = source

    for artifact_id in job_result_refs:
        add_associated(artifact_id, "job_result")
    for artifact_id in scanned["job_metadata_ids"]:
        add_associated(artifact_id, "metadata_job_id")
    for artifact_id in revision_artifact_ids:
        add_associated(artifact_id, "review_revision")

    metadata_by_id = scanned["metadata_by_id"]
    built: list[dict[str, Any]] = []
    missing_reference_ids: list[str] = []
    warnings: list[str] = []
    if not scanned["available"]:
        warnings.append("artifact_store_unavailable")
    if scanned["corrupt"]:
        warnings.append("artifact_metadata_corrupt_skipped")
    if scanned["owner_mismatch_ids"]:
        warnings.append("artifact_owner_mismatch")

    for artifact_id in associated_ids:
        metadata = metadata_by_id.get(artifact_id)
        if metadata is None:
            missing_reference_ids.append(artifact_id)
        item = _build_artifact_item(
            artifact_id=artifact_id,
            source=association_sources[artifact_id],
            metadata=metadata,
            reference=job_result_refs.get(artifact_id),
            revision_manifest=revision_manifests.get(artifact_id),
        )
        built.append(item)

    built.sort(
        key=lambda item: (
            str(item.get("created_at") or ""),
            str(item.get("artifact_id") or ""),
        ),
        reverse=True,
    )
    total = len(built)
    items = built[:limit]
    truncated = total > len(items)
    if missing_reference_ids:
        warnings.append("artifact_reference_missing")
    if truncated:
        warnings.append("artifacts_truncated")

    if not scanned["available"]:
        status = "unavailable"
    elif missing_reference_ids or scanned["corrupt"] or truncated:
        status = "partial"
    else:
        status = "ok"
    section = _section(
        status=status,
        items=items,
        total=total,
        limit=limit,
        truncated=truncated,
        warnings=warnings,
        missing_reference_ids=_dedupe(missing_reference_ids),
    )
    return section, {item["artifact_id"]: item for item in built}


def _unique_artifact_id_for_sha(
    artifacts_by_id: dict[str, dict[str, Any]],
    sha256: str | None,
) -> str | None:
    if not sha256:
        return None
    matches = [
        artifact_id
        for artifact_id, item in artifacts_by_id.items()
        if item.get("sha256") == sha256
    ]
    return matches[0] if len(matches) == 1 else None


def _build_revision_item(
    manifest: dict[str, Any],
    *,
    artifacts_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, bool]:
    revision_id = _valid_id(
        manifest.get("revision_id") or manifest.get("revisionId")
    )
    if revision_id is None:
        return None, True
    artifact_id = _valid_id(manifest.get("artifact_id"))
    artifact = artifacts_by_id.get(artifact_id) if artifact_id else None
    availability = (
        str(artifact.get("availability"))
        if artifact and artifact.get("availability") in {"available", "metadata_only", "missing"}
        else "missing"
    )
    parent_sha256 = _valid_sha256(manifest.get("parent_sha256"))
    parent_artifact_id = _valid_id(manifest.get("parent_artifact_id"))
    if parent_artifact_id is None:
        parent_artifact_id = _unique_artifact_id_for_sha(
            artifacts_by_id,
            parent_sha256,
        )
    corrected_sha256 = _valid_sha256(manifest.get("corrected_sha256"))
    if corrected_sha256 is None and artifact:
        corrected_sha256 = _valid_sha256(artifact.get("sha256"))
    return {
        "revision_id": revision_id,
        "artifact_id": artifact_id,
        "created_at": _valid_timestamp(manifest.get("created_at")),
        "corrected_by": _optional_text(manifest.get("corrected_by"), limit=160),
        "parent_artifact_id": parent_artifact_id,
        "parent_sha256": parent_sha256,
        "corrected_sha256": corrected_sha256,
        "availability": availability,
        "download_url": (
            f"/v1/artifacts/{artifact_id}/download"
            if availability == "available" and artifact_id
            else None
        ),
    }, False


def sanitize_review_record(review: dict[str, Any]) -> dict[str, Any]:
    """Return one persisted Review as a bounded, path-folded API object."""
    bounded, _ = _bounded_object(review)
    safe: dict[str, Any] = dict(bounded)
    if "reasons" in review:
        safe["reasons"] = _string_list(review.get("reasons"), limit=20)
    if "result_file" in review:
        safe["result_file"] = _optional_text(
            review.get("result_file"),
            limit=240,
            path_value=True,
        )
    return safe


def sanitize_review_revision(
    manifest: dict[str, Any],
    *,
    artifact_store: LocalArtifactStore | None = None,
) -> dict[str, Any]:
    """Project an immutable revision manifest without exposing local paths."""
    revision_id = _valid_id(
        manifest.get("revision_id") or manifest.get("revisionId")
    )
    artifact_id = _valid_id(manifest.get("artifact_id"))
    availability = "missing"
    if artifact_store is not None and artifact_id:
        try:
            artifact = artifact_store.get(artifact_id)
        except (OSError, ValueError):
            artifact = None
        if isinstance(artifact, dict):
            availability = (
                "available"
                if artifact_store.resolve_blob(artifact) is not None
                else "metadata_only"
            )
    safe_corrections, corrections_truncated = _bounded_object(
        manifest.get("corrections")
    )
    return {
        "revision_id": revision_id,
        "review_id": _valid_id(manifest.get("review_id")),
        "artifact_id": artifact_id,
        "created_at": _valid_timestamp(manifest.get("created_at")),
        "corrected_by": _optional_text(
            manifest.get("corrected_by"),
            limit=160,
        ),
        "parent_sha256": _valid_sha256(manifest.get("parent_sha256")),
        "corrected_sha256": _valid_sha256(manifest.get("corrected_sha256")),
        "corrections_schema_version": _optional_text(
            manifest.get("corrections_schema_version"),
            limit=120,
        ),
        "corrections": safe_corrections,
        "corrections_truncated": bool(corrections_truncated),
        "parent_unchanged": bool(manifest.get("parent_unchanged")),
        "source": _optional_text(manifest.get("source"), limit=120),
        "availability": availability,
        "download_url": (
            f"/v1/artifacts/{artifact_id}/download"
            if availability == "available" and artifact_id
            else None
        ),
    }


def _build_reviews_section(
    *,
    loaded: dict[str, Any],
    artifacts_by_id: dict[str, dict[str, Any]],
    expected_review_ids: list[str],
) -> dict[str, Any]:
    if not loaded["available"]:
        return _section(
            status="unavailable",
            items=[],
            total=None,
            limit=int(loaded["display_limit"]),
            truncated=False,
            warnings=loaded["warnings"],
        )

    fetched = loaded["fetched"]
    limit = int(loaded["display_limit"])
    total = int(loaded["total"] or 0)
    warnings = list(loaded["warnings"])
    partial = bool(loaded["partial"])
    items: list[dict[str, Any]] = []

    if total <= len(fetched):
        fetched_ids = {
            str(item.get("review_id"))
            for item in fetched
            if isinstance(item, dict)
        }
        if any(review_id not in fetched_ids for review_id in expected_review_ids):
            warnings.append("review_reference_missing")
            partial = True

    for review in fetched[:limit]:
        review_id = _valid_id(review.get("review_id"))
        status = str(review.get("status") or "")
        created_at = _valid_timestamp(review.get("created_at"))
        updated_at = _valid_timestamp(review.get("updated_at"))
        if (
            review_id is None
            or status not in _REVIEW_STATUSES
            or created_at is None
            or updated_at is None
        ):
            warnings.append("review_record_invalid")
            partial = True
            continue
        decision = review.get("decision")
        if decision not in _REVIEW_DECISIONS:
            warnings.append("review_decision_invalid")
            partial = True
            decision = None

        revision_items: list[dict[str, Any]] = []
        for manifest in loaded["revisions"].get(review_id, []):
            revision, invalid = _build_revision_item(
                manifest,
                artifacts_by_id=artifacts_by_id,
            )
            if invalid or revision is None:
                warnings.append("review_revision_invalid")
                partial = True
                continue
            if revision["availability"] != "available":
                warnings.append("review_revision_artifact_missing")
                partial = True
            revision_items.append(revision)

        items.append({
            "review_id": review_id,
            "status": status,
            "scope": _safe_text(review.get("scope") or "", limit=120),
            "operation": _optional_text(review.get("operation"), limit=160),
            "display_name": _optional_text(review.get("display_name"), limit=240),
            "panel_id": _optional_text(review.get("panel_id"), limit=160),
            "source": _optional_text(review.get("source"), limit=160),
            "reasons": _string_list(review.get("reasons"), limit=20),
            "caveat": _optional_text(review.get("caveat"), limit=500),
            "decision": decision,
            "reviewer": _optional_text(review.get("reviewer"), limit=160),
            "notes": _optional_text(review.get("notes"), limit=500),
            "created_at": created_at,
            "updated_at": updated_at,
            "revisions": revision_items,
            "detail_url": f"/v1/reviews/{review_id}",
        })

    truncated = total > limit or total > len(fetched)
    if truncated:
        warnings.append("reviews_truncated")
        partial = True
    return _section(
        status="partial" if partial else "ok",
        items=items,
        total=total,
        limit=limit,
        truncated=truncated,
        warnings=warnings,
    )


def _build_trace_item(
    trace_id: str,
    *,
    store: ToolTraceStore,
    model_table_available: bool,
    user_id: str,
) -> tuple[dict[str, Any], bool]:
    invocations = store.get_trace_readonly(trace_id, user_id=user_id)
    if invocations:
        chain = build_trace_chain(invocations)
        all_steps = [
            step for step in chain.get("steps", [])
            if isinstance(step, dict)
        ]
        steps: list[dict[str, Any]] = []
        for step in all_steps[:MAX_TRACE_STEPS]:
            steps.append({
                "step_id": int(step.get("step_id") or 0),
                "tool_name": _optional_text(step.get("tool_name"), limit=160),
                "tool_version": _optional_text(step.get("tool_version"), limit=80),
                "status": _optional_text(step.get("status"), limit=80),
                "outcome_class": _optional_text(step.get("outcome_class"), limit=120),
                "attempts": max(0, int(step.get("attempts") or 0)),
                "duration_ms": _nonnegative_number(step.get("duration_ms")) or 0.0,
                "retry_reasons": _string_list(step.get("retry_reasons"), limit=12),
                "fallback_tool": _optional_text(step.get("fallback_tool"), limit=160),
                "review_required": bool(step.get("review_required")),
                "confidence": _finite_number(step.get("confidence")),
                "truncated": False,
            })
        latest_status = (
            _optional_text(all_steps[-1].get("status"), limit=80)
            if all_steps
            else None
        )
        duration_ms = round(sum(
            _nonnegative_number(step.get("duration_ms")) or 0.0
            for step in all_steps
        ), 3)
        item = {
            "trace_id": trace_id,
            "availability": "available",
            "model_only": False,
            "step_count": len(all_steps),
            "invocation_count": int(
                chain.get("invocation_count") or len(invocations)
            ),
            "latest_status": latest_status,
            "review_required": any(
                bool(step.get("review_required")) for step in all_steps
            ),
            "duration_ms": duration_ms,
            "steps": steps,
            "steps_truncated": len(all_steps) > MAX_TRACE_STEPS,
            "detail_url": f"/v1/traces/{trace_id}",
        }
        return item, bool(item["steps_truncated"])

    model_trace = (
        store.get_model_trace_readonly(trace_id, user_id=user_id)
        if model_table_available
        else None
    )
    if model_trace is not None:
        duration = model_trace.get("latency_ms")
        if duration is None:
            duration = model_trace.get("duration_ms")
        item = {
            "trace_id": trace_id,
            "availability": "model_only",
            "model_only": True,
            "step_count": 0,
            "invocation_count": 0,
            "latest_status": _optional_text(model_trace.get("status"), limit=80),
            "review_required": bool(model_trace.get("review_required")),
            "duration_ms": _nonnegative_number(duration),
            "steps": [],
            "steps_truncated": False,
            "detail_url": f"/v1/traces/{trace_id}",
        }
        return item, False

    return {
        "trace_id": trace_id,
        "availability": "not_found",
        "model_only": False,
        "step_count": 0,
        "invocation_count": 0,
        "latest_status": None,
        "review_required": False,
        "duration_ms": None,
        "steps": [],
        "steps_truncated": False,
        "detail_url": f"/v1/traces/{trace_id}",
    }, False


def _build_traces_section(
    *,
    trace_ids: list[str],
    trace_db_path: Path,
    user_id: str,
    limit: int,
) -> dict[str, Any]:
    store = ToolTraceStore(trace_db_path)
    try:
        tables = store.readonly_tables()
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
        return _section(
            status="unavailable",
            items=[],
            total=None,
            limit=limit,
            truncated=False,
            warnings=["trace_store_unavailable"],
        )
    if "tool_invocations" not in tables:
        return _section(
            status="unavailable",
            items=[],
            total=None,
            limit=limit,
            truncated=False,
            warnings=["trace_table_unavailable"],
        )

    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    partial = False
    for trace_id in trace_ids[:limit]:
        try:
            item, steps_truncated = _build_trace_item(
                trace_id,
                store=store,
                model_table_available="model_invocations" in tables,
                user_id=user_id,
            )
        except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
            return _section(
                status="unavailable",
                items=items,
                total=len(trace_ids),
                limit=limit,
                truncated=len(trace_ids) > len(items),
                warnings=[*warnings, "trace_store_unavailable"],
            )
        items.append(item)
        if item["availability"] == "not_found":
            warnings.append("trace_reference_missing")
            partial = True
        if steps_truncated:
            warnings.append("trace_steps_truncated")
            partial = True

    total = len(trace_ids)
    truncated = total > len(items)
    if truncated:
        warnings.append("traces_truncated")
        partial = True
    return _section(
        status="partial" if partial else "ok",
        items=items,
        total=total,
        limit=limit,
        truncated=truncated,
        warnings=warnings,
    )


class JobWorkbenchReader:
    """Aggregate one Job's persisted evidence with strict readonly access."""

    def __init__(
        self,
        *,
        job_db_path: str | Path,
        artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
        trace_db_path: str | Path | None = None,
        review_db_path: str | Path = REVIEW_DB_PATH,
        review_root: str | Path = DEFAULT_REVIEW_ROOT,
    ) -> None:
        self.job_db_path = Path(job_db_path)
        self.artifact_root = Path(artifact_root)
        self.trace_db_path = (
            Path(trace_db_path)
            if trace_db_path is not None
            else ToolTraceStore().db_path
        )
        self.review_db_path = Path(review_db_path)
        self.review_root = Path(review_root)

    def build(
        self,
        job: dict[str, Any],
        *,
        event_limit: int = 50,
        artifact_limit: int = 50,
        trace_limit: int = 20,
        review_limit: int = 50,
    ) -> dict[str, Any]:
        generated_at = datetime.now(timezone.utc).isoformat()
        job_id = str(job.get("job_id") or "")
        user_id = str(job.get("user_id") or "")
        job_section = _build_job_section(job)
        raw_result = job.get("result_json")
        result_dict = raw_result if isinstance(raw_result, dict) else {}
        references = _extract_result_references(result_dict)
        result_section, result_warnings = _build_result_section(
            raw_result,
            references,
        )

        events_section = _build_events_section(
            job_id=job_id,
            limit=event_limit,
            db_path=self.job_db_path,
        )

        loaded_reviews = _load_reviews(
            job_id=job_id,
            user_id=user_id,
            limit=review_limit,
            db_path=self.review_db_path,
            review_root=self.review_root,
        )
        revision_manifests: dict[str, dict[str, Any]] = {}
        for review_revisions in loaded_reviews["revisions"].values():
            for manifest in review_revisions:
                artifact_id = _valid_id(manifest.get("artifact_id"))
                if artifact_id and artifact_id not in revision_manifests:
                    revision_manifests[artifact_id] = manifest

        artifacts_section, artifacts_by_id = _build_artifacts_section(
            artifact_root=self.artifact_root,
            job_id=job_id,
            user_id=user_id,
            job_result_refs=references["artifact_refs"],
            revision_artifact_ids=loaded_reviews["revision_artifact_ids"],
            revision_manifests=revision_manifests,
            limit=artifact_limit,
        )
        traces_section = _build_traces_section(
            trace_ids=references["trace_ids"],
            trace_db_path=self.trace_db_path,
            user_id=user_id,
            limit=trace_limit,
        )
        reviews_section = _build_reviews_section(
            loaded=loaded_reviews,
            artifacts_by_id=artifacts_by_id,
            expected_review_ids=references["review_ids"],
        )

        sections = {
            "events": events_section,
            "artifacts": artifacts_section,
            "traces": traces_section,
            "reviews": reviews_section,
        }
        unavailable_sections = [
            name for name, section in sections.items()
            if section["status"] == "unavailable"
        ]
        aggregation_warnings = _dedupe([
            warning
            for section in sections.values()
            for warning in section.get("warnings", [])
        ])
        aggregation_warnings = _dedupe([
            *result_warnings,
            *aggregation_warnings,
        ])
        complete = (
            not unavailable_sections
            and all(section["status"] == "ok" for section in sections.values())
            and not result_section["truncated"]
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at": generated_at,
            "job": job_section,
            "result": result_section,
            "events": events_section,
            "artifacts": artifacts_section,
            "traces": traces_section,
            "reviews": reviews_section,
            "aggregation": {
                "complete": bool(complete),
                "unavailable_sections": unavailable_sections,
                "warnings": aggregation_warnings,
            },
        }
