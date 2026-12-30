#!/usr/bin/env python3
"""Minimal structured Electronic Lab Notebook exposed through MCP."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import uuid
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.sqlite_readonly import (
    ReadOnlyDatabaseUnavailable,
    readonly_sqlite_connection,
)
from mcp_servers._compat import make_server, register_tools, run_stdio

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(
    os.environ.get("MATERIAL_AGENT_ELN_DB", ROOT / "data" / "eln" / "materials_agent.db")
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS projects (
            project_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS samples (
            sample_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(project_id),
            formula TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(project_id),
            sample_id TEXT NOT NULL REFERENCES samples(sample_id),
            title TEXT NOT NULL,
            status TEXT NOT NULL,
            recipe_json TEXT NOT NULL DEFAULT '{}',
            process_json TEXT NOT NULL DEFAULT '{}',
            result_json TEXT NOT NULL DEFAULT '{}',
            evidence_json TEXT NOT NULL DEFAULT '[]',
            operator TEXT,
            parent_experiment_id TEXT,
            idempotency_key TEXT,
            request_hash TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS measurements (
            measurement_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
            kind TEXT NOT NULL,
            data_json TEXT NOT NULL DEFAULT '{}',
            artifact_path TEXT,
            artifact_sha256 TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS approvals (
            approval_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
            action TEXT NOT NULL,
            decision TEXT NOT NULL,
            approver TEXT,
            note TEXT,
            idempotency_key TEXT,
            request_hash TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_samples_project ON samples(project_id);
        CREATE INDEX IF NOT EXISTS idx_experiments_sample ON experiments(sample_id);
        CREATE INDEX IF NOT EXISTS idx_experiments_created ON experiments(created_at);
        CREATE INDEX IF NOT EXISTS idx_measurements_experiment
            ON measurements(experiment_id);
        """
    )
    migrations = {
        "experiments": {
            "idempotency_key": "TEXT",
            "request_hash": "TEXT",
        },
        "approvals": {
            "idempotency_key": "TEXT",
            "request_hash": "TEXT",
        },
    }
    for table, columns in migrations.items():
        existing = {
            row[1]
            for row in connection.execute(
                f"PRAGMA table_info({table})"
            ).fetchall()
        }
        for column, definition in columns.items():
            if column not in existing:
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
                )
    connection.executescript(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_experiments_idempotency
            ON experiments(idempotency_key)
            WHERE idempotency_key IS NOT NULL;
        CREATE UNIQUE INDEX IF NOT EXISTS idx_approvals_idempotency
            ON approvals(idempotency_key)
            WHERE idempotency_key IS NOT NULL;
        """
    )
    return connection


def _connect_readonly() -> AbstractContextManager[sqlite3.Connection]:
    """Open an existing ELN database without creating files or mutating it."""
    return readonly_sqlite_connection(DB_PATH)


def _readonly_failure(
    exc: BaseException,
    *,
    result: dict[str, Any],
) -> dict[str, Any]:
    reason = (
        exc.reason
        if isinstance(exc, ReadOnlyDatabaseUnavailable)
        else f"{type(exc).__name__}: {exc}"
    )
    status = (
        "not_found"
        if isinstance(exc, ReadOnlyDatabaseUnavailable)
        and exc.reason == "database_not_found"
        else "error"
    )
    return {
        "status": status,
        "result": result,
        "error": reason,
        "source": f"local_engine:sqlite:{DB_PATH}",
    }


def record_experiment(record: dict) -> dict:
    """Persist a normalized experiment, sample, measurements and evidence."""
    project_id = str(record.get("project_id") or "").strip()
    sample_id = str(record.get("sample_id") or "").strip()
    title = str(record.get("title") or "").strip()
    if not project_id or not sample_id or not title:
        return {
            "status": "error",
            "error": "project_id, sample_id and title are required",
            "source": f"local_engine:sqlite:{DB_PATH}",
        }
    experiment_id = str(record.get("experiment_id") or f"exp_{uuid.uuid4().hex[:16]}")
    idempotency_key = str(record.get("idempotency_key") or "").strip() or None
    request_hash = hashlib.sha256(_json(record).encode("utf-8")).hexdigest()
    now = _now()
    connection = _connect()
    try:
        if idempotency_key:
            existing = connection.execute(
                """
                SELECT experiment_id, request_hash FROM experiments
                WHERE idempotency_key=?
                """,
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["request_hash"]) != request_hash:
                    return {
                        "status": "error",
                        "error": "idempotency_conflict",
                        "source": f"local_engine:sqlite:{DB_PATH}",
                    }
                return {
                    "status": "ok",
                    "result": {
                        "experiment_id": str(existing["experiment_id"]),
                        "project_id": project_id,
                        "sample_id": sample_id,
                        "idempotent_replay": True,
                    },
                    "source": f"local_engine:sqlite:{DB_PATH}",
                    "caveat": "相同 idempotency_key 的重放，未重复写入",
                }
        connection.execute(
            """
            INSERT INTO projects(project_id, title, metadata_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                title=excluded.title,
                metadata_json=excluded.metadata_json
            """,
            (
                project_id,
                str(record.get("project_title") or project_id),
                _json(record.get("project_metadata") or {}),
                now,
            ),
        )
        connection.execute(
            """
            INSERT INTO samples(sample_id, project_id, formula, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(sample_id) DO UPDATE SET
                formula=excluded.formula,
                metadata_json=excluded.metadata_json
            """,
            (
                sample_id,
                project_id,
                record.get("formula"),
                _json(record.get("sample_metadata") or {}),
                now,
            ),
        )
        connection.execute(
            """
            INSERT INTO experiments(
                experiment_id, project_id, sample_id, title, status,
                recipe_json, process_json, result_json, evidence_json,
                operator, parent_experiment_id, idempotency_key,
                request_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                project_id,
                sample_id,
                title,
                str(record.get("status") or "planned"),
                _json(record.get("recipe") or {}),
                _json(record.get("process") or {}),
                _json(record.get("result") or {}),
                _json(record.get("evidence") or []),
                record.get("operator"),
                record.get("parent_experiment_id"),
                idempotency_key,
                request_hash,
                now,
            ),
        )
        artifact_errors = []
        for measurement in record.get("measurements") or []:
            artifact_path = measurement.get("artifact_path")
            artifact_hash = None
            if artifact_path:
                path = Path(str(artifact_path)).expanduser().resolve()
                if path.is_file():
                    artifact_hash = _hash_file(path)
                    artifact_path = str(path)
                else:
                    artifact_errors.append(f"artifact_not_found:{artifact_path}")
            connection.execute(
                """
                INSERT INTO measurements(
                    measurement_id, experiment_id, kind, data_json,
                    artifact_path, artifact_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(measurement.get("measurement_id") or f"meas_{uuid.uuid4().hex[:16]}"),
                    experiment_id,
                    str(measurement.get("kind") or "unknown"),
                    _json(measurement.get("data") or {}),
                    artifact_path,
                    artifact_hash,
                    now,
                ),
            )
        connection.commit()
        return {
            "status": "ok" if not artifact_errors else "partial",
            "result": {
                "experiment_id": experiment_id,
                "project_id": project_id,
                "sample_id": sample_id,
                "artifact_errors": artifact_errors,
            },
            "source": f"local_engine:sqlite:{DB_PATH}",
            "caveat": "结构化 ELN 记录，不替代原始文件、人工审核或审批流程",
        }
    except Exception as exc:
        connection.rollback()
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "source": f"local_engine:sqlite:{DB_PATH}",
        }
    finally:
        connection.close()


def get_experiment(experiment_id: str) -> dict:
    """Read one experiment with its measurements and approvals."""
    try:
        with _connect_readonly() as connection:
            row = connection.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                return {
                    "status": "not_found",
                    "result": {"experiment_id": experiment_id},
                    "source": f"local_engine:sqlite:{DB_PATH}",
                }
            measurements = [
                dict(item)
                for item in connection.execute(
                    "SELECT * FROM measurements WHERE experiment_id = ? ORDER BY created_at",
                    (experiment_id,),
                )
            ]
            approvals = [
                dict(item)
                for item in connection.execute(
                    "SELECT * FROM approvals WHERE experiment_id = ? ORDER BY created_at",
                    (experiment_id,),
                )
            ]
            result = dict(row)
            for key in (
                "recipe_json",
                "process_json",
                "result_json",
                "evidence_json",
            ):
                result[key] = json.loads(result[key])
            for item in measurements:
                item["data_json"] = json.loads(item["data_json"])
            result["measurements"] = measurements
            result["approvals"] = approvals
            return {
                "status": "ok",
                "result": result,
                "source": f"local_engine:sqlite:{DB_PATH}",
            }
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error) as exc:
        return _readonly_failure(
            exc,
            result={"experiment_id": experiment_id},
        )


def search_experiments(query: str = "", limit: int = 10) -> dict:
    """Search structured experiment JSON and return compact citable records."""
    safe_limit = max(1, min(int(limit), 100))
    try:
        with _connect_readonly() as connection:
            if query.strip():
                pattern = f"%{query.strip()}%"
                rows = connection.execute(
                    """
                    SELECT * FROM experiments
                    WHERE title LIKE ? OR sample_id LIKE ? OR recipe_json LIKE ?
                       OR process_json LIKE ? OR result_json LIKE ? OR evidence_json LIKE ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (
                        pattern,
                        pattern,
                        pattern,
                        pattern,
                        pattern,
                        pattern,
                        safe_limit,
                    ),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            results = []
            for row in rows:
                item = dict(row)
                for key in (
                    "recipe_json",
                    "process_json",
                    "result_json",
                    "evidence_json",
                ):
                    item[key] = json.loads(item[key])
                results.append(item)
            return {
                "status": "ok",
                "result": {
                    "query": query,
                    "count": len(results),
                    "records": results,
                },
                "source": f"local_engine:sqlite:{DB_PATH}",
            }
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error) as exc:
        return _readonly_failure(
            exc,
            result={"query": query, "count": 0, "records": []},
        )


def record_approval(
    experiment_id: str,
    action: str,
    decision: str,
    approver: str = "",
    note: str = "",
    idempotency_key: str = "",
) -> dict:
    """Record a human approval or rejection for a proposed experiment/action."""
    if decision not in {"approved", "rejected", "changes_requested"}:
        return {
            "status": "error",
            "error": "decision must be approved, rejected, or changes_requested",
            "source": f"local_engine:sqlite:{DB_PATH}",
        }
    approval_id = f"approval_{uuid.uuid4().hex[:16]}"
    normalized_key = str(idempotency_key or "").strip() or None
    request_hash = hashlib.sha256(
        _json({
            "experiment_id": experiment_id,
            "action": action,
            "decision": decision,
            "approver": approver,
            "note": note,
        }).encode("utf-8")
    ).hexdigest()
    connection = _connect()
    try:
        if normalized_key:
            existing = connection.execute(
                """
                SELECT approval_id, request_hash FROM approvals
                WHERE idempotency_key=?
                """,
                (normalized_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["request_hash"]) != request_hash:
                    return {
                        "status": "error",
                        "error": "idempotency_conflict",
                        "source": f"local_engine:sqlite:{DB_PATH}",
                    }
                return {
                    "status": "ok",
                    "result": {
                        "approval_id": str(existing["approval_id"]),
                        "experiment_id": experiment_id,
                        "decision": decision,
                        "idempotent_replay": True,
                    },
                    "source": f"local_engine:sqlite:{DB_PATH}",
                }
        connection.execute(
            """
            INSERT INTO approvals(
                approval_id, experiment_id, action, decision, approver, note,
                idempotency_key, request_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id,
                experiment_id,
                action,
                decision,
                approver,
                note,
                normalized_key,
                request_hash,
                _now(),
            ),
        )
        connection.commit()
        return {
            "status": "ok",
            "result": {
                "approval_id": approval_id,
                "experiment_id": experiment_id,
                "decision": decision,
            },
            "source": f"local_engine:sqlite:{DB_PATH}",
        }
    except Exception as exc:
        connection.rollback()
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "source": f"local_engine:sqlite:{DB_PATH}",
        }
    finally:
        connection.close()


mcp = make_server("materials-eln")
register_tools(mcp, {
    "record_experiment": record_experiment,
    "get_experiment": get_experiment,
    "search_experiments": search_experiments,
    "record_approval": record_approval,
})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo_id = f"exp_demo_{uuid.uuid4().hex[:8]}"
        created = record_experiment(
            {
                "project_id": "demo_project",
                "sample_id": f"sample_{demo_id}",
                "title": "Demo calcination batch",
                "formula": "LiCoO2",
                "status": "completed",
                "recipe": {
                    "components": [
                        {"name": "Li2CO3", "fraction": 0.5},
                        {"name": "Co3O4", "fraction": 0.5},
                    ]
                },
                "process": {"temperature_c": 800, "duration_min": 600},
                "result": {"target_phase": "layered oxide"},
                "evidence": [{"document": "demo.pdf", "page": 2}],
                "measurements": [{"kind": "XRD", "data": {"peaks": [18.9, 36.8]}}],
            }
        )
        print(json.dumps(created, ensure_ascii=False, indent=2))
        created_id = created.get("result", {}).get("experiment_id", demo_id)
        print(json.dumps(get_experiment(created_id), ensure_ascii=False, indent=2))
    else:
        run_stdio(mcp)
