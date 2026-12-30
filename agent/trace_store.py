"""Persistent per-tool invocation trace for natural-language Agent runs."""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.secret_safety import redact_text, sanitize_value
from agent.sqlite_readonly import readonly_sqlite_connection

ROOT = Path(__file__).resolve().parents[1]

_TRACE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9:/])(?:/(?:[^/\s\"'<>|]+/)*[^/\s\"'<>|]+|"
    r"~/(?:[^/\s\"'<>|]+/)*[^/\s\"'<>|]+|"
    r"[A-Za-z]:\\(?:[^\\\s\"'<>|]+\\)*[^\\\s\"'<>|]+)"
)
_TRACE_BULK_KEYS = {
    "curves",
    "pixel_points",
    "x_real_y_pixel_points",
    "points",
    "raw_curves",
    "raw_points",
    "full_peak_points",
    "image_base64",
    "image_b64",
}


def _trace_safe_text(value: Any, *, limit: int = 500) -> str:
    def _replace(match: re.Match[str]) -> str:
        parts = [part for part in re.split(r"[\\/]", match.group(0)) if part]
        basename = re.sub(r"[^A-Za-z0-9._-]", "_", parts[-1] if parts else "")[:64]
        return f"<path:{basename}>" if basename else "<path>"

    text = _TRACE_PATH_RE.sub(_replace, redact_text(value))
    return text[:limit] + ("…" if len(text) > limit else "")


def sanitize_trace_payload(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 6,
    max_items: int = 60,
    max_keys: int = 60,
    text_limit: int = 500,
) -> Any:
    """Return a bounded, credential-free trace structure safe for API output."""
    if depth > max_depth:
        return "[TRUNCATED]"
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _trace_safe_text(value, limit=text_limit)
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= max_keys:
                output["__truncated__"] = True
                break
            key_text = _trace_safe_text(key, limit=120)
            if str(key).strip().lower() in _TRACE_BULK_KEYS:
                output["__truncated__"] = True
                continue
            output[key_text] = sanitize_trace_payload(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                max_keys=max_keys,
                text_limit=text_limit,
            )
        return output
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        result = [
            sanitize_trace_payload(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                max_keys=max_keys,
                text_limit=text_limit,
            )
            for item in items[:max_items]
        ]
        if len(items) > max_items:
            result.append("[TRUNCATED]")
        return result
    return _trace_safe_text(value, limit=text_limit)


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _token_count(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _record_usage(record: dict[str, Any]) -> dict[str, Any] | None:
    usage = record.get("usage")
    if not isinstance(usage, dict):
        return None
    input_tokens = _token_count(usage.get("input_tokens"))
    output_tokens = _token_count(usage.get("output_tokens"))
    total_tokens = _token_count(usage.get("total_tokens"))
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated": bool(usage.get("estimated", False)),
        "source": str(usage.get("source") or record.get("usage_source") or "unknown"),
    }


def _model_token_pricing() -> dict[str, Any]:
    def price(name: str) -> float | None:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return None
        try:
            value = float(raw)
        except ValueError:
            return None
        return value if math.isfinite(value) and value >= 0.0 else None

    input_price = price("MATERIAL_AGENT_MODEL_INPUT_PRICE_PER_1M")
    output_price = price("MATERIAL_AGENT_MODEL_OUTPUT_PRICE_PER_1M")
    return {
        "currency": os.environ.get("MATERIAL_AGENT_MODEL_CURRENCY", "USD"),
        "input_price_per_1m": input_price,
        "output_price_per_1m": output_price,
        "configured": input_price is not None and output_price is not None,
    }


def _model_cost_accounting(
    input_tokens: int | None,
    output_tokens: int | None,
    *,
    measured_calls: int,
    total_calls: int | None = None,
    incomplete_calls: int = 0,
    estimated_calls: int = 0,
) -> dict[str, Any]:
    pricing = _model_token_pricing()
    estimated_cost: float | None = None
    reason: str | None = None
    if not pricing["configured"]:
        reason = "pricing_not_configured"
    elif total_calls is not None and measured_calls != total_calls:
        reason = "provider_token_usage_incomplete"
    elif incomplete_calls:
        reason = "provider_token_fields_incomplete"
    elif estimated_calls:
        reason = "token_usage_estimated_not_allowed"
    elif not measured_calls or input_tokens is None or output_tokens is None:
        reason = "provider_token_usage_unavailable"
    else:
        estimated_cost = round(
            (
                float(input_tokens) * float(pricing["input_price_per_1m"])
                + float(output_tokens) * float(pricing["output_price_per_1m"])
            )
            / 1_000_000.0,
            8,
        )
    return {
        "currency": pricing["currency"],
        "pricing_configured": bool(pricing["configured"]),
        "input_price_per_1m": pricing["input_price_per_1m"],
        "output_price_per_1m": pricing["output_price_per_1m"],
        "estimated_cost": estimated_cost,
        "cost_available": estimated_cost is not None,
        "reason": reason,
        "measured_calls": measured_calls,
        "total_calls": total_calls,
        "basis": (
            "provider_reported_tokens_x_configured_price"
            if estimated_cost is not None
            else None
        ),
    }


def _default_db() -> Path:
    for key in ("MATERIAL_AGENT_TRACE_DB", "MATERIAL_AGENT_JOB_DB"):
        configured = os.environ.get(key, "").strip()
        if configured:
            return Path(configured).expanduser()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    return ROOT / config["paths"]["jobs_db"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _bounded_json(value: Any, max_chars: int = 50000) -> str:
    serialized = _json(sanitize_value(value))
    if len(serialized) <= max_chars:
        return serialized
    return _json({
        "truncated": True,
        "original_chars": len(serialized),
        "preview": serialized[: max_chars - 256],
    })


def build_trace_chain(invocations: list[dict[str, Any]]) -> dict[str, Any]:
    """Group persisted attempts into an ordered, step-level execution chain."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for invocation in invocations:
        if not isinstance(invocation, dict):
            continue
        try:
            step_id = int(invocation.get("step_id") or 0)
        except (TypeError, ValueError):
            step_id = 0
        grouped.setdefault(step_id, []).append(invocation)

    steps: list[dict[str, Any]] = []
    for step_id in sorted(grouped):
        attempts = grouped[step_id]
        terminal = attempts[-1]
        durations = [
            number
            for item in attempts
            if (number := _finite_number(item.get("duration_ms"))) is not None
        ]
        fallback_reasons = [
            _trace_safe_text(item.get("fallback_reason"), limit=300)
            for item in attempts
            if item.get("fallback_reason")
        ]
        error_codes = [
            _trace_safe_text(item.get("error_code"), limit=160)
            for item in attempts
            if item.get("error_code")
        ]
        steps.append({
            "step_id": step_id,
            "tool_name": _trace_safe_text(terminal.get("tool_name"), limit=160) or None,
            "tool_version": _trace_safe_text(terminal.get("tool_version"), limit=120) or None,
            "status": _trace_safe_text(terminal.get("status"), limit=80) or None,
            "outcome_class": _trace_safe_text(terminal.get("outcome_class"), limit=80) or None,
            "attempts": len(attempts),
            "retry_count": max(0, len(attempts) - 1),
            "max_attempts": max(
                (int(item.get("max_attempts") or 0) for item in attempts),
                default=0,
            ),
            "duration_ms": round(sum(durations), 3),
            "retry_reasons": [
                _trace_safe_text(item.get("retry_reason"), limit=300)
                for item in attempts
                if item.get("retry_reason")
            ],
            "fallback_tool": _trace_safe_text(terminal.get("fallback_tool"), limit=160) or None,
            "fallback_reasons": fallback_reasons,
            "error_codes": error_codes,
            "review_required": bool(terminal.get("review_required")),
            "confidence": _finite_number(terminal.get("confidence")),
            "invocations": [
                {
                    "invocation_id": _trace_safe_text(item.get("invocation_id"), limit=160) or None,
                    "attempt": item.get("attempt"),
                    "max_attempts": item.get("max_attempts"),
                    "started_at": item.get("started_at"),
                    "duration_ms": item.get("duration_ms"),
                    "status": _trace_safe_text(item.get("status"), limit=80) or None,
                    "outcome_class": _trace_safe_text(item.get("outcome_class"), limit=80) or None,
                    "error_code": _trace_safe_text(item.get("error_code"), limit=160) or None,
                    "error_class": _trace_safe_text(item.get("error_class"), limit=160) or None,
                    "retry_reason": _trace_safe_text(item.get("retry_reason"), limit=300) or None,
                    "fallback_tool": _trace_safe_text(item.get("fallback_tool"), limit=160) or None,
                    "fallback_reason": _trace_safe_text(item.get("fallback_reason"), limit=300) or None,
                    "review_required": bool(item.get("review_required")),
                    "retryable": bool(item.get("retryable")),
                    "input_hash": item.get("input_hash"),
                    "output_hash": item.get("output_hash"),
                }
                for item in attempts
            ],
        })
    return {
        "schema_version": "materials-agent/trace-chain/v1",
        "step_count": len(steps),
        "invocation_count": sum(len(group) for group in grouped.values()),
        "steps": steps,
    }


_READONLY_TRACE_COLUMNS = (
    "invocation_id",
    "trace_id",
    "user_id",
    "session_id",
    "task_id",
    "step_id",
    "tool_name",
    "tool_version",
    "attempt",
    "max_attempts",
    "started_at",
    "duration_ms",
    "status",
    "outcome_class",
    "error_code",
    "error_class",
    "retryable",
    "retry_reason",
    "fallback_tool",
    "fallback_reason",
    "confidence",
    "review_required",
    "input_hash",
    "output_hash",
)


def _trace_row_to_dict(
    row: sqlite3.Row,
    *,
    decode_result: bool,
) -> dict[str, Any]:
    item = dict(row)
    if decode_result and "result_json" in item:
        try:
            item["result_json"] = json.loads(item["result_json"])
        except json.JSONDecodeError:
            item["result_json"] = {
                "truncated": True,
                "parse_error": "legacy_trace_truncated_inside_json",
                "raw_prefix": item["result_json"][:500],
            }
    item["retryable"] = bool(item.get("retryable", 0))
    item["review_required"] = bool(item.get("review_required", 0))
    return item


class ToolTraceStore:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or _default_db())

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS tool_invocations (
                invocation_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT,
                task_id TEXT,
                step_id INTEGER NOT NULL,
                tool_name TEXT NOT NULL,
                tool_version TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                started_at TEXT NOT NULL,
                duration_ms REAL NOT NULL,
                status TEXT NOT NULL,
                outcome_class TEXT NOT NULL,
                error_code TEXT,
                error_class TEXT,
                retryable INTEGER NOT NULL DEFAULT 0,
                retry_reason TEXT,
                fallback_tool TEXT,
                fallback_reason TEXT,
                confidence REAL,
                review_required INTEGER NOT NULL DEFAULT 0,
                input_hash TEXT NOT NULL,
                output_hash TEXT NOT NULL,
                result_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_tool_trace
                ON tool_invocations(trace_id, step_id, invocation_id);
            CREATE INDEX IF NOT EXISTS idx_tool_user
                ON tool_invocations(user_id, started_at);
            CREATE TABLE IF NOT EXISTS model_invocations (
                trace_id TEXT PRIMARY KEY,
                recorded_at TEXT NOT NULL,
                model_id TEXT,
                task TEXT,
                status TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_model_trace_time
                ON model_invocations(recorded_at);
            CREATE TABLE IF NOT EXISTS llm_invocations (
                invocation_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                user_id TEXT,
                model_id TEXT,
                provider TEXT,
                backend TEXT,
                status TEXT NOT NULL,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                usage_source TEXT NOT NULL DEFAULT 'unavailable',
                record_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_llm_trace_time
                ON llm_invocations(recorded_at);
            CREATE INDEX IF NOT EXISTS idx_llm_trace_id
                ON llm_invocations(trace_id);
            """
        )
        return connection

    @staticmethod
    def new_trace_id() -> str:
        return f"trace_{uuid.uuid4().hex}"

    def record(
        self,
        *,
        trace_id: str,
        user_id: str,
        session_id: str,
        task_id: str,
        step_id: int,
        tool_name: str,
        tool_version: str,
        attempt: int,
        max_attempts: int,
        started_at: str,
        duration_ms: float,
        status: str,
        outcome_class: str,
        error_code: str | None,
        error_class: str | None,
        retryable: bool,
        retry_reason: str | None,
        fallback_tool: str | None,
        fallback_reason: str | None,
        confidence: float | None,
        review_required: bool,
        input_hash: str,
        output_hash: str,
        result: dict[str, Any],
    ) -> str:
        invocation_id = f"inv_{uuid.uuid4().hex[:20]}"
        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT INTO tool_invocations(
                    invocation_id, trace_id, user_id, session_id, task_id,
                    step_id, tool_name, tool_version, attempt, max_attempts,
                    started_at, duration_ms, status, outcome_class,
                    error_code, error_class, retryable, retry_reason,
                    fallback_tool, fallback_reason, confidence,
                    review_required, input_hash, output_hash, result_json
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    invocation_id,
                    trace_id,
                    user_id,
                    session_id,
                    task_id,
                    int(step_id),
                    tool_name,
                    tool_version,
                    int(attempt),
                    int(max_attempts),
                    started_at,
                    float(duration_ms),
                    status,
                    outcome_class,
                    error_code,
                    error_class,
                    int(bool(retryable)),
                    retry_reason,
                    fallback_tool,
                    fallback_reason,
                    confidence,
                    int(bool(review_required)),
                    input_hash,
                    output_hash,
                    _bounded_json(result),
                ),
            )
            connection.commit()
            return invocation_id
        finally:
            connection.close()

    def record_model_trace(self, trace: dict[str, Any]) -> str | None:
        """Persist one normalized model inference trace without request payloads."""
        if not isinstance(trace, dict):
            return None
        trace_id = str(trace.get("trace_id") or "").strip()
        if not trace_id:
            return None
        safe = sanitize_value(trace)
        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT OR REPLACE INTO model_invocations(
                    trace_id, recorded_at, model_id, task, status, record_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    _now(),
                    str(safe.get("model_id") or "") or None,
                    str(safe.get("task") or "") or None,
                    str(safe.get("status") or "error"),
                    _bounded_json(safe),
                ),
            )
            connection.commit()
            return trace_id
        finally:
            connection.close()

    def record_llm_invocation(self, trace: dict[str, Any]) -> str | None:
        """Persist one provider-reported LLM call without prompt/response text."""
        if not isinstance(trace, dict):
            return None
        safe = sanitize_value(trace)
        invocation_id = str(safe.get("invocation_id") or "").strip()
        if not invocation_id:
            invocation_id = f"llm_{uuid.uuid4().hex[:20]}"
        trace_id = str(safe.get("trace_id") or "").strip() or invocation_id
        usage = safe.get("usage") if isinstance(safe.get("usage"), dict) else {}
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        total_tokens = usage.get("total_tokens")
        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT OR REPLACE INTO llm_invocations(
                    invocation_id, trace_id, recorded_at, user_id, model_id,
                    provider, backend, status, latency_ms, input_tokens,
                    output_tokens, total_tokens, usage_source, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    invocation_id,
                    trace_id,
                    _now(),
                    str(safe.get("user_id") or "") or None,
                    str(safe.get("model_id") or safe.get("model") or "") or None,
                    str(safe.get("provider") or "") or None,
                    str(safe.get("backend") or "") or None,
                    str(safe.get("status") or "error"),
                    max(0.0, float(safe.get("latency_ms") or 0.0)),
                    _token_count(input_tokens),
                    _token_count(output_tokens),
                    _token_count(total_tokens),
                    str(safe.get("usage_source") or "unavailable"),
                    _bounded_json(safe),
                ),
            )
            connection.commit()
            return invocation_id
        finally:
            connection.close()

    def get_model_trace(self, trace_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM model_invocations WHERE trace_id=?",
                (str(trace_id),),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        try:
            payload = json.loads(row["record_json"])
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        payload["recorded_at"] = row["recorded_at"]
        return payload

    def readonly_tables(self) -> set[str]:
        """Return available trace tables without creating the DB or schema."""
        with readonly_sqlite_connection(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type='table'
                  AND name IN ('tool_invocations', 'model_invocations')
                """
            ).fetchall()
        return {str(row["name"]) for row in rows}

    def get_model_trace_readonly(
        self,
        trace_id: str,
        *,
        user_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Read one model trace without creating or mutating SQLite files."""
        with readonly_sqlite_connection(self.db_path) as connection:
            row = connection.execute(
                "SELECT * FROM model_invocations WHERE trace_id=?",
                (str(trace_id),),
            ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row["record_json"])
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        if user_id is not None and str(payload.get("user_id") or "") != str(user_id):
            # model_invocations has no owner column; fail closed rather than
            # exposing a trace that cannot be tied to the Job owner.
            return None
        payload["recorded_at"] = row["recorded_at"]
        return payload

    def get_trace(
        self,
        trace_id: str,
        *,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            clauses = ["trace_id=?"]
            params: list[Any] = [trace_id]
            if user_id:
                clauses.append("user_id=?")
                params.append(user_id)
            rows = connection.execute(
                f"""
                SELECT * FROM tool_invocations
                WHERE {' AND '.join(clauses)}
                ORDER BY step_id, started_at, invocation_id
                """,
                params,
            ).fetchall()
            return [
                _trace_row_to_dict(row, decode_result=True)
                for row in rows
            ]
        finally:
            connection.close()

    def get_trace_readonly(
        self,
        trace_id: str,
        *,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read a trace chain input without copying result payloads or writing."""
        columns = ", ".join(_READONLY_TRACE_COLUMNS)
        clauses = ["trace_id=?"]
        params: list[Any] = [trace_id]
        if user_id:
            clauses.append("user_id=?")
            params.append(user_id)
        with readonly_sqlite_connection(self.db_path) as connection:
            rows = connection.execute(
                f"""
                SELECT {columns} FROM tool_invocations
                WHERE {' AND '.join(clauses)}
                ORDER BY step_id, started_at, invocation_id
                """,
                params,
            ).fetchall()
        return [
            _trace_row_to_dict(row, decode_result=False)
            for row in rows
        ]

    def get_trace_chain(
        self,
        trace_id: str,
        *,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        invocations = self.get_trace(trace_id, user_id=user_id)
        chain = build_trace_chain(invocations)
        return {"trace_id": trace_id, **chain}

    def model_summary(
        self,
        *,
        since_hours: float = 24.0,
        limit: int = 10000,
    ) -> dict[str, Any]:
        """Aggregate model traces and provider-reported LLM usage.

        Token counts are only reported when the backend returned real usage or
        llama.cpp timings.  Missing values remain unavailable; no estimate is
        synthesized from text length.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(
            hours=max(0.1, float(since_hours))
        )
        row_limit = max(100, min(50000, int(limit)))
        connection = self._connect()
        try:
            model_rows = connection.execute(
                """
                SELECT record_json FROM model_invocations
                WHERE recorded_at >= ?
                ORDER BY recorded_at DESC
                LIMIT ?
                """,
                (cutoff.isoformat(), row_limit),
            ).fetchall()
            llm_rows = connection.execute(
                """
                SELECT record_json FROM llm_invocations
                WHERE recorded_at >= ?
                ORDER BY recorded_at DESC
                LIMIT ?
                """,
                (cutoff.isoformat(), row_limit),
            ).fetchall()
        finally:
            connection.close()

        model_records: list[dict[str, Any]] = []
        for row in model_rows:
            try:
                payload = json.loads(row["record_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                model_records.append(payload)
        llm_records: list[dict[str, Any]] = []
        for row in llm_rows:
            try:
                payload = json.loads(row["record_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                llm_records.append(payload)

        records = [*model_records, *llm_records]

        def percentile(values: list[float], fraction: float) -> float | None:
            if not values:
                return None
            ordered = sorted(values)
            index = min(
                len(ordered) - 1,
                int(round((len(ordered) - 1) * fraction)),
            )
            return round(ordered[index], 3)

        total = len(records)
        statuses: dict[str, int] = {}
        for item in records:
            status = str(item.get("status") or "unknown")
            statuses[status] = statuses.get(status, 0) + 1
        latency = [
            value
            for item in records
            if (
                value := _finite_number(
                    item.get("latency_ms")
                    if item.get("latency_ms") is not None
                    else item.get("duration_ms")
                )
            ) is not None and value >= 0.0
        ]
        load_latency = [
            float(item.get("load_latency_ms") or 0.0)
            for item in model_records
        ]

        measured_usage = 0
        unmeasured_calls = 0
        incomplete_usage_calls = 0
        estimated_usage_calls = 0
        usage_input = 0
        usage_output = 0
        usage_total = 0
        usage_sources: dict[str, int] = {}
        for item in records:
            usage = _record_usage(item)
            if usage is None:
                unmeasured_calls += 1
                continue
            measured_usage += 1
            source = str(usage.get("source") or "unknown")
            usage_sources[source] = usage_sources.get(source, 0) + 1
            if usage.get("estimated"):
                estimated_usage_calls += 1
            if (
                usage.get("input_tokens") is None
                or usage.get("output_tokens") is None
            ):
                incomplete_usage_calls += 1
            usage_input += int(usage.get("input_tokens") or 0)
            usage_output += int(usage.get("output_tokens") or 0)
            usage_total += int(usage.get("total_tokens") or 0)

        cost_accounting = _model_cost_accounting(
            usage_input if measured_usage else None,
            usage_output if measured_usage else None,
            measured_calls=measured_usage,
            total_calls=total,
            incomplete_calls=incomplete_usage_calls,
            estimated_calls=estimated_usage_calls,
        )
        return {
            "schema_version": "materials-agent/model-trace-metrics/v1",
            "window_hours": float(since_hours),
            "inference_calls": total,
            "model_trace_calls": len(model_records),
            "llm_chat_calls": len(llm_records),
            "status_counts": dict(sorted(statuses.items())),
            "latency_ms_p50": percentile(latency, 0.50),
            "latency_ms_p95": percentile(latency, 0.95),
            "load_ms_p50": percentile(load_latency, 0.50),
            "load_ms_p95": percentile(load_latency, 0.95),
            "cache_hit_rate": (
                round(
                    sum(bool(item.get("cache_hit")) for item in model_records)
                    / len(model_records),
                    4,
                )
                if model_records else None
            ),
            "fallback_rate": (
                round(
                    sum(
                        bool((item.get("fallback") or {}).get("used"))
                        for item in model_records
                    ) / len(model_records),
                    4,
                )
                if model_records else None
            ),
            "error_rate": (
                round(statuses.get("error", 0) / total, 4)
                if total else None
            ),
            "review_rate": (
                round(
                    sum(
                        bool(item.get("review_required"))
                        for item in records
                    ) / total,
                    4,
                )
                if total else None
            ),
            "token_usage": {
                "input_tokens": usage_input if measured_usage else None,
                "output_tokens": usage_output if measured_usage else None,
                "total_tokens": usage_total if measured_usage else None,
                "measured_calls": measured_usage,
                "unmeasured_calls": unmeasured_calls,
                "incomplete_calls": incomplete_usage_calls,
                "estimated_calls": estimated_usage_calls,
                "source_counts": dict(sorted(usage_sources.items())),
                "estimated": False,
                "availability": (
                    "provider_reported"
                    if (
                        measured_usage
                        and measured_usage == total
                        and not incomplete_usage_calls
                        and not estimated_usage_calls
                    )
                    else "partial"
                    if measured_usage
                    else "unavailable"
                ),
            },
            "cost_accounting": cost_accounting,
        }

    def summary(
        self,
        *,
        since_hours: float = 24.0,
        user_id: str | None = None,
        limit: int = 10000,
    ) -> dict[str, Any]:
        """Aggregate latency, failure, degradation, review and cache rates."""
        cutoff = datetime.now(timezone.utc) - timedelta(
            hours=max(0.1, float(since_hours))
        )
        connection = self._connect()
        try:
            clauses = ["started_at >= ?"]
            params: list[Any] = [cutoff.isoformat()]
            if user_id:
                clauses.append("user_id=?")
                params.append(user_id)
            rows = connection.execute(
                f"""
                SELECT * FROM tool_invocations
                WHERE {' AND '.join(clauses)}
                ORDER BY started_at DESC
                LIMIT ?
                """,
                [*params, max(100, min(50000, int(limit)))],
            ).fetchall()
        finally:
            connection.close()

        items: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                payload = json.loads(item.get("result_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                payload = {}
            result = (
                payload.get("result")
                if isinstance(payload, dict)
                and isinstance(payload.get("result"), dict)
                else payload if isinstance(payload, dict) else {}
            )
            if not isinstance(result, dict):
                result = {}
            inner = result.get("result") if isinstance(result.get("result"), dict) else result
            item["_execution_meta"] = (
                payload.get("execution_meta")
                if isinstance(payload, dict)
                and isinstance(payload.get("execution_meta"), dict)
                else {}
            )
            item["_cache_hit"] = any(
                isinstance(candidate, dict)
                and bool(
                    candidate.get("trajectory_cache_hit")
                    or candidate.get("cache_hit")
                    or (candidate.get("semantic_context") or {}).get("cache_hit")
                )
                for candidate in (inner, result)
            )
            items.append(item)

        def percentile(values: list[float], fraction: float) -> float | None:
            if not values:
                return None
            ordered = sorted(values)
            index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
            return round(ordered[index], 3)

        def aggregate(group: list[dict[str, Any]]) -> dict[str, Any]:
            total = len(group)
            durations = [float(item.get("duration_ms") or 0.0) for item in group]
            statuses: dict[str, int] = {}
            outcomes: dict[str, int] = {}
            execution_meta = [
                item.get("_execution_meta")
                for item in group
                if isinstance(item.get("_execution_meta"), dict)
            ]
            for item in group:
                status = str(item.get("status") or "unknown")
                outcome = str(item.get("outcome_class") or "unknown")
                statuses[status] = statuses.get(status, 0) + 1
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
            failures = sum(
                item.get("status") == "error"
                or item.get("outcome_class") == "internal_failure"
                for item in group
            )
            degraded = sum(item.get("outcome_class") == "degraded" for item in group)
            review = sum(bool(item.get("review_required")) for item in group)
            cache_hits = sum(bool(item.get("_cache_hit")) for item in group)
            hit_durations = [
                float(item.get("duration_ms") or 0.0)
                for item in group
                if item.get("_cache_hit")
            ]
            replay_hit_durations = [
                float(item.get("duration_ms") or 0.0)
                for item in group
                if str((item.get("_execution_meta") or {}).get("execution_kind") or "")
                == "idempotency_replay"
            ]
            miss_durations = [
                float(item.get("duration_ms") or 0.0)
                for item in group
                if not item.get("_cache_hit")
                and str((item.get("_execution_meta") or {}).get("execution_kind") or "")
                != "idempotency_replay"
                and item.get("status") != "error"
            ]
            reuse_durations = hit_durations + replay_hit_durations
            estimated_saved_ms: float | None = None
            if reuse_durations and miss_durations:
                estimated_saved_ms = round(
                    max(
                        0.0,
                        (
                            (sum(miss_durations) / len(miss_durations))
                            - (sum(reuse_durations) / len(reuse_durations))
                        ),
                    )
                    * len(reuse_durations),
                    3,
                )
            replay_count = sum(
                str(meta.get("execution_kind") or "") == "idempotency_replay"
                for meta in execution_meta
            )
            return {
                "invocations": total,
                "duration_ms_p50": percentile(durations, 0.50),
                "duration_ms_p95": percentile(durations, 0.95),
                "duration_ms_max": round(max(durations), 3) if durations else None,
                "status_counts": statuses,
                "outcome_class_counts": outcomes,
                "failure_rate": round(failures / total, 4) if total else 0.0,
                "degraded_rate": round(degraded / total, 4) if total else 0.0,
                "review_rate": round(review / total, 4) if total else 0.0,
                "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
                "retry_count": sum(
                    0
                    if str((item.get("_execution_meta") or {}).get("execution_kind") or "")
                    == "idempotency_replay"
                    else max(0, int(item.get("attempt") or 1) - 1)
                    for item in group
                ),
                "idempotency_replay_count": replay_count,
                "idempotency_conflict_count": sum(
                    str(meta.get("execution_kind") or "") == "idempotency_conflict"
                    for meta in execution_meta
                ),
                "idempotency_in_progress_count": sum(
                    str(meta.get("execution_kind") or "") == "idempotency_in_progress"
                    for meta in execution_meta
                ),
                "retry_exhausted_count": sum(
                    bool(meta.get("retry_exhausted"))
                    for meta in execution_meta
                ),
                "retry_budget_exhausted_count": sum(
                    bool(meta.get("retry_budget_exhausted"))
                    for meta in execution_meta
                ),
                "cache_benefit": {
                    "cache_hits": len(hit_durations),
                    "idempotency_replay_hits": len(replay_hit_durations),
                    "cache_misses": len(miss_durations),
                    "mean_hit_duration_ms": (
                        round(
                            sum(hit_durations) / len(hit_durations),
                            3,
                        )
                        if hit_durations else None
                    ),
                    "mean_replay_duration_ms": (
                        round(
                            sum(replay_hit_durations) / len(replay_hit_durations),
                            3,
                        )
                        if replay_hit_durations else None
                    ),
                    "mean_miss_duration_ms": (
                        round(
                            sum(miss_durations) / len(miss_durations),
                            3,
                        )
                        if miss_durations else None
                    ),
                    "estimated_saved_latency_ms": estimated_saved_ms,
                    "basis": "observed_trace_latency_difference",
                    "exact": False,
                },
            }

        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            grouped.setdefault(str(item.get("tool_name") or "unknown"), []).append(item)
        badcase_counts: dict[str, int] = {}
        for item in items:
            status = str(item.get("status") or "unknown")
            outcome = str(item.get("outcome_class") or "unknown")
            if not (
                status in {"error", "degraded", "partial", "needs_review"}
                or outcome not in {"success"}
                or bool(item.get("review_required"))
            ):
                continue
            reason = "|".join((
                str(item.get("tool_name") or "unknown"),
                status,
                outcome,
                str(item.get("error_code") or "none"),
            ))
            badcase_counts[reason] = badcase_counts.get(reason, 0) + 1
        return {
            "schema_version": "materials-agent/tool-metrics/v1",
            "window_hours": float(since_hours),
            "overall": aggregate(items),
            "by_tool": {
                name: aggregate(group) for name, group in sorted(grouped.items())
            },
            "badcase_attribution": {
                "total_cases": sum(badcase_counts.values()),
                "by_reason": dict(
                    sorted(
                        badcase_counts.items(),
                        key=lambda pair: (-pair[1], pair[0]),
                    )[:20]
                ),
                "basis": "online_tool_trace_status_outcome_error_code",
            },
        }
