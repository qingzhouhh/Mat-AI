"""Durable SQLite task state machine for the local Agent runtime."""
# ##20261211 qing.zhou [PROJECT-ONLY]
# 官方 MatCurvs 没有 Agent job 调度。这里统一状态迁移、幂等、重试、heartbeat
# 和 stale lease；SQLite 是单机实现，后续可替换 PostgreSQL/Redis。
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.contracts import TaskContext
from agent.sqlite_readonly import readonly_sqlite_connection

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "jobs" / "agent_jobs.db"
STATES = {
    "queued",
    "running",
    "needs_review",
    "succeeded",
    "failed",
    "cancelled",
}
TERMINAL_STATES = {"succeeded", "failed", "cancelled"}
RESOURCE_CLASSES = {"cpu", "gpu", "vision", "model"}
SQLITE_TIMEOUT_SECONDS = float(
    os.environ.get("MATERIAL_AGENT_SQLITE_TIMEOUT_SECONDS", "5")
)


class JobDataCorrupt(RuntimeError):
    """A persisted job record cannot be decoded safely."""

    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"job data is corrupt in field {field}")


@dataclass(frozen=True)
class JobPolicy:
    timeout_seconds: int
    max_attempts: int = 1
    retry_backoff_seconds: int = 2
    retryable_classes: frozenset[str] = frozenset()
    total_deadline_seconds: int | None = None
    stale_after_seconds: int | None = None


OPERATION_RESOURCES = {
    "agent.chat": "model",
    "agent.batch": "model",
    "literature.search": "gpu",
    "model.finetune": "gpu",
    "model.instance.dataset.build": "cpu",
    "model.instance.review_queue.build": "cpu",
    "model.instance.auxiliary.train": "gpu",
    "model.instance.embedding.train": "gpu",
    "model.instance.evaluate": "gpu",
    "model.candidate.router.train": "cpu",
    "model.union.dataset.build": "cpu",
    "matcurvs.extract": "gpu",
    "matcurvs.extract.precision": "gpu",
    "vision.image.analyze": "vision",
    "pdf.chart.workflow": "vision",
    "pdf.document.figures": "vision",
    "paper.process": "vision",
    "paper.batch": "vision",
    "document.extract": "cpu",
    "vision.classify": "vision",
    "document.ingest": "cpu",
    "document.manifest": "cpu",
    "document.batch.manifest": "cpu",
    "document.batch.ingest": "cpu",
    "retrieval.index.build": "cpu",
    "retrieval.semantic.build": "gpu",
    "quality.attribute": "cpu",
    "pseudo.mn.mine": "vision",
    "artifact.register": "cpu",
    "tool.run": "cpu",
    "debug.echo": "cpu",
    "debug.sleep": "cpu",
    "debug.transient": "cpu",
}
JOB_POLICIES = {
    "agent.chat": JobPolicy(
        900,
        max_attempts=1,
        total_deadline_seconds=900,
        stale_after_seconds=300,
    ),
    "agent.batch": JobPolicy(
        7200,
        max_attempts=1,
        total_deadline_seconds=7200,
        stale_after_seconds=600,
    ),
    "matcurvs.extract": JobPolicy(
        900, 2, 5, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=1000,
        stale_after_seconds=180,
    ),
    "matcurvs.extract.precision": JobPolicy(
        900, 2, 5, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=1000,
        stale_after_seconds=180,
    ),
    "vision.image.analyze": JobPolicy(
        900, 2, 5, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=1000,
        stale_after_seconds=180,
    ),
    "pdf.chart.workflow": JobPolicy(
        1800, 2, 5, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=1900,
        stale_after_seconds=300,
    ),
    "pdf.document.figures": JobPolicy(
        3600, 2, 5, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=3700,
        stale_after_seconds=300,
    ),
    "paper.process": JobPolicy(
        3600, 2, 5, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=3700,
        stale_after_seconds=300,
    ),
    "paper.batch": JobPolicy(
        7200,
        max_attempts=1,
        total_deadline_seconds=7200,
        stale_after_seconds=600,
    ),
    "document.extract": JobPolicy(
        180, 2, 2, frozenset({"timeout", "internal"}),
        total_deadline_seconds=400,
        stale_after_seconds=120,
    ),
    "literature.search": JobPolicy(
        180, 2, 3, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=400,
        stale_after_seconds=120,
    ),
    "model.finetune": JobPolicy(
        21600, stale_after_seconds=3600
    ),
    "model.instance.dataset.build": JobPolicy(1800),
    "model.instance.review_queue.build": JobPolicy(900),
    "model.instance.auxiliary.train": JobPolicy(
        21600, stale_after_seconds=3600
    ),
    "model.instance.embedding.train": JobPolicy(
        21600, stale_after_seconds=3600
    ),
    "model.instance.evaluate": JobPolicy(
        1800, stale_after_seconds=600
    ),
    "model.candidate.router.train": JobPolicy(
        1800, stale_after_seconds=600
    ),
    "model.union.dataset.build": JobPolicy(1800),
    "retrieval.index.build": JobPolicy(1800),
    "retrieval.semantic.build": JobPolicy(
        3600, 2, 10, frozenset({"timeout", "model_unavailable"}),
        total_deadline_seconds=7300,
        stale_after_seconds=900,
    ),
    "quality.attribute": JobPolicy(900, stale_after_seconds=300),
    "pseudo.mn.mine": JobPolicy(21600, stale_after_seconds=3600),
    "document.batch.manifest": JobPolicy(900),
    "document.batch.ingest": JobPolicy(1800, stale_after_seconds=600),
    "artifact.register": JobPolicy(120, stale_after_seconds=60),
    "tool.run": JobPolicy(
        1800,
        max_attempts=1,
        total_deadline_seconds=1900,
        stale_after_seconds=300,
    ),
    "debug.echo": JobPolicy(30, stale_after_seconds=30),
    "debug.sleep": JobPolicy(2),
    "debug.transient": JobPolicy(
        30, 3, 0, frozenset({"model_unavailable"}),
        total_deadline_seconds=90,
        stale_after_seconds=30,
    ),
}
KNOWN_OPERATIONS = frozenset({
    "agent.batch",
    "agent.chat",
    "artifact.register",
    "tool.run",
    "debug.echo",
    "debug.sleep",
    "debug.transient",
    "document.batch.ingest",
    "document.batch.manifest",
    "document.extract",
    "literature.search",
    "model.finetune",
    "model.instance.dataset.build",
    "model.instance.review_queue.build",
    "model.instance.auxiliary.train",
    "model.instance.embedding.train",
    "model.instance.evaluate",
    "model.candidate.router.train",
    "model.union.dataset.build",
    "matcurvs.extract",
    "matcurvs.extract.precision",
    "vision.image.analyze",
    "pdf.chart.workflow",
    "pdf.document.figures",
    "paper.process",
    "paper.batch",
    "pseudo.mn.mine",
    "quality.attribute",
    "retrieval.index.build",
    "retrieval.semantic.build",
})
TRANSITIONS = {
    "queued": {"running", "cancelled"},
    "running": {
        "queued", "needs_review", "succeeded", "failed", "cancelled"
    },
    "needs_review": {"running", "succeeded", "failed", "cancelled"},
    "succeeded": set(),
    "failed": set(),
    "cancelled": set(),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _db_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(os.environ.get("MATERIAL_AGENT_JOB_DB", DEFAULT_DB))


def connect(
    path: str | Path | None = None,
    *,
    initialize: bool = True,
) -> sqlite3.Connection:
    # ##20261212 qing.zhou [HARD-PATH]
    # initialize=True 才允许 migration write；只读查询必须走 read_connect。
    # 这修复了磁盘满时 GET job 因隐式写事务返回 raw 500 的问题。
    database = _db_path(path)
    if initialize:
        database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database, timeout=SQLITE_TIMEOUT_SECONDS)
    connection.row_factory = sqlite3.Row
    connection.execute(
        f"PRAGMA busy_timeout={int(SQLITE_TIMEOUT_SECONDS * 1000)}"
    )
    if not initialize:
        connection.execute("PRAGMA query_only=ON")
        return connection
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            request_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            workflow_id TEXT,
            operation TEXT NOT NULL,
            status TEXT NOT NULL,
            progress REAL NOT NULL DEFAULT 0,
            input_json TEXT NOT NULL,
            input_hash TEXT NOT NULL,
            checkpoint_json TEXT NOT NULL DEFAULT '{}',
            result_json TEXT NOT NULL DEFAULT '{}',
            error_code TEXT,
            error_detail TEXT,
            error_class TEXT,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 1,
            timeout_seconds INTEGER NOT NULL DEFAULT 300,
            retry_at TEXT,
            heartbeat_at TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            UNIQUE(user_id, request_id)
        );
        CREATE TABLE IF NOT EXISTS job_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL REFERENCES jobs(job_id),
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, event_id);
        """
    )
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
    }
    if "resource_class" not in columns:
        connection.execute(
            "ALTER TABLE jobs ADD COLUMN resource_class TEXT NOT NULL DEFAULT 'cpu'"
        )
    if "priority" not in columns:
        connection.execute(
            "ALTER TABLE jobs ADD COLUMN priority INTEGER NOT NULL DEFAULT 100"
        )
    migrations = {
        "error_class": "TEXT",
        "attempt_count": "INTEGER NOT NULL DEFAULT 0",
        "max_attempts": "INTEGER NOT NULL DEFAULT 1",
        "timeout_seconds": "INTEGER NOT NULL DEFAULT 300",
        "retry_at": "TEXT",
        "heartbeat_at": "TEXT",
        "cancel_requested": "INTEGER NOT NULL DEFAULT 0",
    }
    for column, definition in migrations.items():
        if column not in columns:
            connection.execute(
                f"ALTER TABLE jobs ADD COLUMN {column} {definition}"
            )
    connection.execute(
        """
        UPDATE jobs SET attempt_count=1
        WHERE status='running' AND attempt_count=0
        """
    )
    connection.execute(
        """
        UPDATE jobs SET heartbeat_at=updated_at
        WHERE status='running' AND heartbeat_at IS NULL
        """
    )
    connection.commit()
    return connection


def read_connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open an existing job database without schema writes or migrations."""
    database = _db_path(path)
    if not database.is_file():
        return connect(database)
    return connect(database, initialize=False)


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    payload = dict(row)
    for key in ("input_json", "checkpoint_json", "result_json"):
        if key not in payload:
            continue
        try:
            payload[key] = json.loads(payload[key])
        except (TypeError, ValueError) as exc:
            raise JobDataCorrupt(key) from exc
    if "result_available" in payload:
        payload["result_available"] = bool(payload["result_available"])
    payload["status"] = str(payload["status"])
    payload["cancel_requested"] = bool(payload.get("cancel_requested", 0))
    return payload


def _event(
    connection: sqlite3.Connection,
    job_id: str,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    connection.execute(
        """
        INSERT INTO job_events(job_id, event_type, payload_json, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (job_id, event_type, _json(payload), _now()),
    )


def create_job(
    context: TaskContext,
    operation: str,
    input_payload: dict[str, Any],
    *,
    resource_class: str | None = None,
    priority: int = 100,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    request_id = context.request_id or f"req_{uuid.uuid4().hex[:20]}"
    connection = connect(db_path)
    try:
        existing = connection.execute(
            "SELECT * FROM jobs WHERE user_id=? AND request_id=?",
            (context.user_id, request_id),
        ).fetchone()
        if existing is not None:
            incoming_hash = _hash(input_payload)
            if str(existing["input_hash"]) != incoming_hash:
                raise ValueError("request_id_conflict")
            return {
                "created": False,
                "job": _row_to_job(existing),
            }
        now = _now()
        job_id = f"job_{uuid.uuid4().hex[:20]}"
        resolved_resource = resource_class or OPERATION_RESOURCES.get(
            operation, "cpu"
        )
        if operation not in KNOWN_OPERATIONS:
            raise ValueError(f"unsupported operation: {operation}")
        if resolved_resource not in RESOURCE_CLASSES:
            raise ValueError(f"unsupported resource_class: {resolved_resource}")
        policy = JOB_POLICIES.get(operation, JobPolicy(300))
        try:
            connection.execute(
                """
                INSERT INTO jobs(
                    job_id, request_id, user_id, session_id, workflow_id,
                    operation, status, progress, input_json, input_hash,
                    checkpoint_json, result_json, created_at, updated_at,
                    resource_class, priority, max_attempts, timeout_seconds
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?, '{}', '{}',
                    ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    job_id,
                    request_id,
                    context.user_id,
                    context.session_id,
                    context.workflow_id or context.task_id,
                    operation,
                    _json(input_payload),
                    _hash(input_payload),
                    now,
                    now,
                    resolved_resource,
                    int(priority),
                    int(policy.max_attempts),
                    int(policy.timeout_seconds),
                ),
            )
            _event(connection, job_id, "queued", {"operation": operation})
            connection.commit()
        except sqlite3.IntegrityError:
            connection.rollback()
            existing = connection.execute(
                "SELECT * FROM jobs WHERE user_id=? AND request_id=?",
                (context.user_id, request_id),
            ).fetchone()
            if existing is None:
                raise
            if str(existing["input_hash"]) != _hash(input_payload):
                raise ValueError("request_id_conflict") from None
            return {
                "created": False,
                "job": _row_to_job(existing),
            }
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        return {"created": True, "job": _row_to_job(row)}
    finally:
        connection.close()


def _read_job_row(
    connection: sqlite3.Connection,
    job_id: str,
    *,
    include_result: bool,
) -> sqlite3.Row | None:
    if include_result:
        return connection.execute(
            "SELECT * FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
    columns = [
        str(item["name"])
        for item in connection.execute("PRAGMA table_info(jobs)").fetchall()
        if str(item["name"]) != "result_json"
    ]
    selected = ", ".join(f'"{column}"' for column in columns)
    return connection.execute(
        f"""
        SELECT {selected},
            CASE
                WHEN result_json IS NULL
                    OR result_json IN ('', '{{}}')
                THEN 0
                ELSE 1
            END AS result_available
        FROM jobs WHERE job_id=?
        """,
        (job_id,),
    ).fetchone()


def get_job(
    job_id: str,
    *,
    db_path: str | Path | None = None,
    include_result: bool = True,
) -> dict[str, Any] | None:
    connection = read_connect(db_path)
    try:
        row = _read_job_row(
            connection,
            job_id,
            include_result=include_result,
        )
        return _row_to_job(row) if row is not None else None
    finally:
        connection.close()


def get_job_readonly(
    job_id: str,
    *,
    db_path: str | Path | None = None,
    include_result: bool = True,
) -> dict[str, Any] | None:
    """Read one Job without creating or mutating the configured database."""
    with readonly_sqlite_connection(_db_path(db_path)) as connection:
        row = _read_job_row(
            connection,
            job_id,
            include_result=include_result,
        )
        return _row_to_job(row) if row is not None else None


def update_job(
    job_id: str,
    *,
    status: str | None = None,
    progress: float | None = None,
    checkpoint: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    error_code: str | None = None,
    error_class: str | None = None,
    error_detail: str | None = None,
    retry_at: str | None = None,
    event_type: str | None = None,
    include_result: bool = True,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    connection = connect(db_path)
    try:
        current = connection.execute(
            "SELECT * FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if current is None:
            raise KeyError(job_id)
        if status is not None and status not in STATES:
            raise ValueError(f"unsupported job status: {status}")
        current_status = str(current["status"])
        if status is None:
            status = current_status
        elif status != current_status and status not in TRANSITIONS[current_status]:
            raise ValueError(
                f"invalid job transition: {current_status} -> {status}"
            )
        now = _now()
        started_at = current["started_at"]
        finished_at = current["finished_at"]
        if status == "running" and not started_at:
            started_at = now
        if status in TERMINAL_STATES:
            finished_at = now
        connection.execute(
            """
            UPDATE jobs SET
                status=?, progress=?, checkpoint_json=?, result_json=?,
                error_code=?, error_class=?, error_detail=?, updated_at=?,
                started_at=?, finished_at=?,
                retry_at=CASE
                    WHEN ? IN ('running','succeeded','failed','cancelled')
                    THEN NULL
                    ELSE COALESCE(?, retry_at)
                END
            WHERE job_id=?
            """,
            (
                status,
                float(
                    current["progress"] if progress is None else progress
                ),
                (
                    current["checkpoint_json"]
                    if checkpoint is None
                    else _json(checkpoint)
                ),
                current["result_json"] if result is None else _json(result),
                error_code,
                error_class,
                error_detail,
                now,
                started_at,
                finished_at,
                status,
                retry_at,
                job_id,
            ),
        )
        _event(connection, job_id, event_type or status, {
            "status": status,
            "progress": progress,
            "error_code": error_code,
            "error_class": error_class,
        })
        connection.commit()
        row = _read_job_row(
            connection,
            job_id,
            include_result=include_result,
        )
        if row is None:
            raise KeyError(job_id)
        return _row_to_job(row)
    finally:
        connection.close()


def list_jobs(
    *,
    user_id: str | None = None,
    status: str | None = None,
    limit: int = 50,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    clauses = []
    params: list[Any] = []
    if user_id:
        clauses.append("user_id=?")
        params.append(user_id)
    if status:
        clauses.append("status=?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(int(limit), 500)))
    connection = read_connect(db_path)
    try:
        rows = connection.execute(
            f"SELECT * FROM jobs {where} ORDER BY updated_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [_row_to_job(row) for row in rows]
    finally:
        connection.close()


def job_counts(
    *,
    db_path: str | Path | None = None,
) -> dict[str, int]:
    connection = read_connect(db_path)
    try:
        rows = connection.execute(
            "SELECT status, COUNT(*) AS count FROM jobs GROUP BY status"
        ).fetchall()
        counts = {state: 0 for state in sorted(STATES)}
        counts.update({str(row["status"]): int(row["count"]) for row in rows})
        counts["total"] = sum(
            value for key, value in counts.items() if key != "total"
        )
        return counts
    finally:
        connection.close()


def error_counts(
    *,
    db_path: str | Path | None = None,
) -> dict[str, int]:
    connection = read_connect(db_path)
    try:
        rows = connection.execute(
            """
            SELECT COALESCE(error_class, 'none') AS error_class, COUNT(*) AS count
            FROM jobs GROUP BY COALESCE(error_class, 'none')
            """
        ).fetchall()
        return {
            str(row["error_class"]): int(row["count"]) for row in rows
        }
    finally:
        connection.close()


def stale_running_count(
    *,
    stale_after_seconds: int | None = None,
    db_path: str | Path | None = None,
) -> int:
    connection = read_connect(db_path)
    try:
        rows = connection.execute(
            """
            SELECT operation, heartbeat_at, updated_at FROM jobs
            WHERE status='running'
            """
        ).fetchall()
        now = datetime.now(timezone.utc)
        count = 0
        for row in rows:
            lease_seconds = (
                max(1, int(stale_after_seconds))
                if stale_after_seconds is not None
                else get_stale_after_seconds(str(row["operation"]))
            )
            value = row["heartbeat_at"] or row["updated_at"]
            try:
                heartbeat = datetime.fromisoformat(str(value))
                if heartbeat.tzinfo is None:
                    heartbeat = heartbeat.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                count += 1
                continue
            if (now - heartbeat).total_seconds() > lease_seconds:
                count += 1
        return count
    finally:
        connection.close()


def claim_next_job(
    *,
    resource_classes: set[str] | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    # ##20261211 qing.zhou [HARD-PATH]
    # BEGIN IMMEDIATE 保证多 worker 不会领取同一任务；retry_at 没到期的任务
    # 不会被取出。
    connection = connect(db_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        now = _now()
        clauses = [
            "status='queued'",
            "(retry_at IS NULL OR retry_at <= ?)",
        ]
        params: list[Any] = [now]
        if resource_classes:
            invalid = set(resource_classes) - RESOURCE_CLASSES
            if invalid:
                raise ValueError(f"unsupported resource classes: {sorted(invalid)}")
            placeholders = ",".join("?" for _ in resource_classes)
            clauses.append(f"resource_class IN ({placeholders})")
            params.extend(sorted(resource_classes))
        row = connection.execute(
            f"""
            SELECT * FROM jobs
            WHERE {' AND '.join(clauses)}
            ORDER BY priority DESC, created_at
            LIMIT 1
            """,
            params,
        ).fetchone()
        if row is None:
            connection.rollback()
            return None
        connection.execute(
            """
            UPDATE jobs SET
                status='running',
                started_at=COALESCE(started_at, ?),
                updated_at=?,
                heartbeat_at=?,
                attempt_count=attempt_count+1,
                cancel_requested=0,
                retry_at=NULL
            WHERE job_id=? AND status='queued'
            """,
            (now, now, now, row["job_id"]),
        )
        _event(connection, row["job_id"], "claimed", {"worker": True})
        connection.commit()
        claimed = connection.execute(
            "SELECT * FROM jobs WHERE job_id=?", (row["job_id"],)
        ).fetchone()
        return _row_to_job(claimed)
    finally:
        connection.close()


def requeue_stale_jobs(
    *,
    stale_after_seconds: int | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Return stale running jobs to the queue after a worker lease timeout."""
    connection = connect(db_path)
    try:
        rows = connection.execute(
            """
            SELECT job_id, operation, updated_at, started_at, created_at,
                   cancel_requested, attempt_count, max_attempts
            FROM jobs WHERE status='running'
            """
        ).fetchall()
        requeued = 0
        now_datetime = datetime.now(timezone.utc)
        now = now_datetime.isoformat()
        for row in rows:
            policy = get_job_policy(str(row["operation"]))
            lease_seconds = (
                max(1, int(stale_after_seconds))
                if stale_after_seconds is not None
                else get_stale_after_seconds(str(row["operation"]))
            )
            cutoff = now_datetime - timedelta(seconds=lease_seconds)
            try:
                updated = datetime.fromisoformat(str(row["updated_at"]))
            except ValueError:
                updated = cutoff - timedelta(seconds=1)
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            if updated >= cutoff:
                continue
            if bool(row["cancel_requested"]):
                connection.execute(
                    """
                    UPDATE jobs SET status='cancelled', updated_at=?,
                        finished_at=?
                    WHERE job_id=? AND status='running'
                    """,
                    (now, now, row["job_id"]),
                )
                _event(connection, row["job_id"], "cancelled", {
                    "reason": "stale_cancellation",
                })
                continue
            started = row["started_at"] or row["created_at"]
            try:
                started_at = datetime.fromisoformat(str(started))
            except (TypeError, ValueError):
                started_at = None
            if started_at is not None:
                if started_at.tzinfo is None:
                    started_at = started_at.replace(tzinfo=timezone.utc)
                elapsed = (now_datetime - started_at).total_seconds()
                if elapsed > get_total_deadline_seconds(policy):
                    connection.execute(
                        """
                        UPDATE jobs SET status='failed', updated_at=?,
                            finished_at=?, error_code=?,
                            error_class='timeout', error_detail=?
                        WHERE job_id=? AND status='running'
                        """,
                        (
                            now,
                            now,
                            "total_deadline_exceeded",
                            (
                                "stale worker exceeded total deadline of "
                                f"{get_total_deadline_seconds(policy)} seconds"
                            ),
                            row["job_id"],
                        ),
                    )
                    _event(connection, row["job_id"], "failed", {
                        "reason": "total_deadline_exceeded",
                        "elapsed_seconds": round(elapsed, 3),
                    })
                    continue
            if int(row["attempt_count"]) >= int(row["max_attempts"]):
                connection.execute(
                    """
                    UPDATE jobs SET status='failed', updated_at=?,
                        finished_at=?, error_code=?,
                        error_class='internal', error_detail=?
                    WHERE job_id=? AND status='running'
                    """,
                    (
                        now,
                        now,
                        "stale_attempts_exhausted",
                        (
                            "worker lease expired after final attempt "
                            f"{int(row['attempt_count'])}/"
                            f"{int(row['max_attempts'])}"
                        ),
                        row["job_id"],
                    ),
                )
                _event(connection, row["job_id"], "failed", {
                    "reason": "stale_attempts_exhausted",
                    "attempt_count": int(row["attempt_count"]),
                    "max_attempts": int(row["max_attempts"]),
                })
                continue
            connection.execute(
                """
                UPDATE jobs SET status='queued', updated_at=?, retry_at=NULL
                WHERE job_id=? AND status='running'
                """,
                (now, row["job_id"]),
            )
            _event(connection, row["job_id"], "lease_expired", {
                "stale_after_seconds": lease_seconds,
                "operation": str(row["operation"]),
                "attempt_count": int(row["attempt_count"]),
                "max_attempts": int(row["max_attempts"]),
            })
            requeued += 1
        connection.commit()
        return requeued
    finally:
        connection.close()


def get_job_policy(operation: str) -> JobPolicy:
    return JOB_POLICIES.get(operation, JobPolicy(300))


def get_stale_after_seconds(
    operation: str,
    override: int | None = None,
) -> int:
    if override is not None:
        return max(1, int(override))
    policy = get_job_policy(operation)
    return max(1, int(policy.stale_after_seconds or 3600))


def get_total_deadline_seconds(policy: JobPolicy) -> int:
    if policy.total_deadline_seconds is not None:
        return max(1, int(policy.total_deadline_seconds))
    return max(
        1,
        int(policy.timeout_seconds) * max(1, int(policy.max_attempts))
        + max(0, int(policy.max_attempts) - 1)
        * max(0, int(policy.retry_backoff_seconds)),
    )


def request_cancel(
    job_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Cancel queued work or request cooperative cancellation of a running job."""
    connection = connect(db_path)
    try:
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if row is None:
            raise KeyError(job_id)
        current = _row_to_job(row)
        if current["status"] in TERMINAL_STATES:
            raise ValueError(
                f"job already terminal: {current['status']}"
            )
        now = _now()
        if current["status"] in {"queued", "needs_review"}:
            connection.execute(
                """
                UPDATE jobs SET status='cancelled', cancel_requested=1,
                    updated_at=?, finished_at=?
                WHERE job_id=? AND status=?
                """,
                (now, now, job_id, current["status"]),
            )
            event = "cancelled"
        else:
            connection.execute(
                """
                UPDATE jobs SET cancel_requested=1, updated_at=?
                WHERE job_id=?
                """,
                (now, job_id),
            )
            event = "cancel_requested"
        _event(connection, job_id, event, {"status": current["status"]})
        connection.commit()
        updated = connection.execute(
            "SELECT * FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        return _row_to_job(updated)
    finally:
        connection.close()


def heartbeat_job(
    job_id: str,
    *,
    db_path: str | Path | None = None,
) -> None:
    connection = connect(db_path)
    try:
        connection.execute(
            """
            UPDATE jobs SET heartbeat_at=?, updated_at=?
            WHERE job_id=? AND status='running'
            """,
            (_now(), _now(), job_id),
        )
        connection.commit()
    finally:
        connection.close()


def set_job_progress(
    job_id: str,
    *,
    progress: float,
    checkpoint: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
    emit_event: bool = False,
) -> None:
    connection = connect(db_path)
    try:
        normalized_progress = max(0.0, min(1.0, float(progress)))
        if checkpoint is None:
            connection.execute(
                """
                UPDATE jobs SET progress=?, updated_at=?, heartbeat_at=?
                WHERE job_id=? AND status='running'
                """,
                (
                    normalized_progress,
                    _now(),
                    _now(),
                    job_id,
                ),
            )
        else:
            connection.execute(
                """
                UPDATE jobs SET progress=?, checkpoint_json=?, updated_at=?,
                    heartbeat_at=?
                WHERE job_id=? AND status='running'
                """,
                (
                    normalized_progress,
                    _json(checkpoint),
                    _now(),
                    _now(),
                    job_id,
                ),
            )
        if emit_event:
            row = connection.execute(
                """
                SELECT status, attempt_count, max_attempts, error_code,
                    error_detail
                FROM jobs WHERE job_id=?
                """,
                (job_id,),
            ).fetchone()
            if row is not None and str(row["status"]) == "running":
                _event(connection, job_id, "progress", {
                    "job_id": job_id,
                    "status": "running",
                    "progress": normalized_progress,
                    "attempt_count": int(row["attempt_count"] or 0),
                    "max_attempts": int(row["max_attempts"] or 1),
                    "checkpoint": checkpoint or {},
                    "error_code": row["error_code"],
                    "error_detail": row["error_detail"],
                })
        connection.commit()
    finally:
        connection.close()


def append_job_answer_delta(
    job_id: str,
    *,
    delta: str,
    sequence: int,
    attempt: int | None = None,
    db_path: str | Path | None = None,
) -> bool:
    """Persist one bounded batch of user-visible answer text.

    Deltas are only accepted while the job is running.  The worker batches
    them before calling this function, so SSE remains low-latency without
    turning every token into a separate SQLite transaction.
    """
    text = str(delta or "")
    if not text:
        return False
    connection = connect(db_path)
    try:
        row = connection.execute(
            "SELECT status, attempt_count FROM jobs WHERE job_id=?",
            (job_id,),
        ).fetchone()
        if row is None or str(row["status"]) != "running":
            return False
        attempt_number = (
            int(attempt)
            if attempt is not None
            else int(row["attempt_count"] or 1)
        )
        _event(
            connection,
            job_id,
            "answer_delta",
            {
                "delta": text,
                "sequence": int(sequence),
                "attempt": attempt_number,
            },
        )
        connection.execute(
            "UPDATE jobs SET heartbeat_at=?, updated_at=? WHERE job_id=?",
            (_now(), _now(), job_id),
        )
        connection.commit()
        return True
    finally:
        connection.close()


def cancel_requested(
    job_id: str,
    *,
    db_path: str | Path | None = None,
) -> bool:
    connection = connect(db_path)
    try:
        row = connection.execute(
            "SELECT cancel_requested FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        return bool(row and row["cancel_requested"])
    finally:
        connection.close()


def active_job_count(
    *,
    user_id: str,
    db_path: str | Path | None = None,
) -> int:
    connection = read_connect(db_path)
    try:
        row = connection.execute(
            """
            SELECT COUNT(*) AS count FROM jobs
            WHERE user_id=? AND status IN ('queued','running','needs_review')
            """,
            (user_id,),
        ).fetchone()
        return int(row["count"])
    finally:
        connection.close()


def job_events(
    job_id: str,
    *,
    after_event_id: int = 0,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    connection = read_connect(db_path)
    try:
        rows = connection.execute(
            """
            SELECT * FROM job_events
            WHERE job_id=? AND event_id>?
            ORDER BY event_id
            """,
            (job_id, max(0, int(after_event_id))),
        ).fetchall()
        output = []
        for row in rows:
            output.append(_event_row_to_dict(row))
        return output
    finally:
        connection.close()


def _event_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    try:
        item["payload_json"] = json.loads(item["payload_json"])
    except (TypeError, ValueError):
        item["payload_json"] = {
            "data_corrupt": True,
            "field": "payload_json",
        }
        item["payload_error"] = "invalid_json"
    return item


def job_events_page_readonly(
    job_id: str,
    *,
    limit: int = 50,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return the total and the newest bounded Event tail without writes."""
    safe_limit = max(1, min(int(limit), 200))
    with readonly_sqlite_connection(_db_path(db_path)) as connection:
        total = int(
            connection.execute(
                "SELECT COUNT(*) FROM job_events WHERE job_id=?",
                (job_id,),
            ).fetchone()[0]
        )
        rows = connection.execute(
            """
            SELECT * FROM job_events
            WHERE job_id=?
            ORDER BY event_id DESC
            LIMIT ?
            """,
            (job_id, safe_limit),
        ).fetchall()
    return {
        "items": [_event_row_to_dict(row) for row in reversed(rows)],
        "total": total,
    }
