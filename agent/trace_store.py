"""Persistent per-tool invocation trace for natural-language Agent runs."""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.secret_safety import sanitize_value

ROOT = Path(__file__).resolve().parents[1]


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
            output = []
            for row in rows:
                item = dict(row)
                try:
                    item["result_json"] = json.loads(item["result_json"])
                except json.JSONDecodeError:
                    item["result_json"] = {
                        "truncated": True,
                        "parse_error": "legacy_trace_truncated_inside_json",
                        "raw_prefix": item["result_json"][:500],
                    }
                item["retryable"] = bool(item["retryable"])
                item["review_required"] = bool(item["review_required"])
                output.append(item)
            return output
        finally:
            connection.close()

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
                    max(0, int(item.get("attempt") or 1) - 1) for item in group
                ),
            }

        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            grouped.setdefault(str(item.get("tool_name") or "unknown"), []).append(item)
        return {
            "schema_version": "materials-agent/tool-metrics/v1",
            "window_hours": float(since_hours),
            "overall": aggregate(items),
            "by_tool": {
                name: aggregate(group) for name, group in sorted(grouped.items())
            },
        }
