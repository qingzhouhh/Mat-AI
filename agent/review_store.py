"""Durable human-review queue for degraded or low-confidence tool outputs.

The queue intentionally stores references and bounded summaries instead of
copying complete curve point arrays. Review decisions are append-safe audit
metadata; they never mutate the underlying extraction artifacts.
"""
# ##20261215 qing.zhou [PROJECT-ONLY]
# Official MatCurvs has no job/review persistence. This SQLite queue lets the
# REST API and batch worker share one auditable review lifecycle.
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from agent.sqlite_readonly import readonly_sqlite_connection


ROOT = Path(__file__).resolve().parents[1]
try:
    _CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    _CONFIGURED_DB = str(
        (_CONFIG.get("paths") or {}).get("review_db")
        or "data/reviews/materials_review.db"
    )
except Exception:
    _CONFIGURED_DB = "data/reviews/materials_review.db"
DEFAULT_DB_PATH = (
    Path(_CONFIGURED_DB)
    if Path(_CONFIGURED_DB).is_absolute()
    else ROOT / _CONFIGURED_DB
)
REVIEW_DB_PATH = Path(
    os.environ.get("MATERIAL_AGENT_REVIEW_DB", str(DEFAULT_DB_PATH))
)

_DECISION_TO_STATUS = {
    "accept": "accepted",
    "reject": "rejected",
    "request_changes": "changes_requested",
}
_PENDING_STATUSES = {"pending", "changes_requested"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _db_path(db_path: str | Path | None = None) -> Path:
    return Path(db_path) if db_path is not None else REVIEW_DB_PATH


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS reviews (
            review_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            job_id TEXT,
            operation TEXT,
            item_key TEXT NOT NULL,
            scope TEXT NOT NULL DEFAULT 'tool_result',
            display_name TEXT,
            panel_id TEXT,
            result_file TEXT,
            source TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            reasons_json TEXT NOT NULL DEFAULT '[]',
            caveat TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            decision TEXT,
            reviewer TEXT,
            notes TEXT,
            corrections_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_reviews_job_item
            ON reviews(job_id, item_key);
        CREATE INDEX IF NOT EXISTS idx_reviews_user_status
            ON reviews(user_id, status, updated_at);
        CREATE INDEX IF NOT EXISTS idx_reviews_job
            ON reviews(job_id);
        """
    )
    return connection


def _bounded_value(value: Any, *, depth: int = 0, text_limit: int = 1200) -> Any:
    if depth > 4:
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:text_limit]
    if isinstance(value, dict):
        compact: dict[str, Any] = {}
        for key, item in list(value.items())[:24]:
            key_text = str(key)
            if any(
                token in key_text.lower()
                for token in ("points", "curve_data", "raw_result")
            ):
                continue
            compact[key_text] = _bounded_value(
                item,
                depth=depth + 1,
                text_limit=text_limit,
            )
        return compact
    if isinstance(value, (list, tuple)):
        return [
            _bounded_value(item, depth=depth + 1, text_limit=text_limit)
            for item in list(value)[:20]
        ]
    return str(value)[:text_limit]


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    payload = dict(row)
    for source_key, target_key in (
        ("reasons_json", "reasons"),
        ("payload_json", "payload"),
        ("corrections_json", "corrections"),
    ):
        raw = payload.pop(source_key, "[]" if source_key == "reasons_json" else "{}")
        try:
            payload[target_key] = json.loads(raw or "null")
        except json.JSONDecodeError:
            payload[target_key] = [] if source_key == "reasons_json" else {}
    return payload


def _review_id(user_id: str, job_id: str, item_key: str) -> str:
    digest = hashlib.sha256(
        f"{user_id}|{job_id}|{item_key}".encode("utf-8")
    ).hexdigest()
    return f"rev_{digest[:20]}"


def register_review(
    *,
    user_id: str,
    job_id: str,
    operation: str,
    item_key: str,
    scope: str = "tool_result",
    display_name: str | None = None,
    panel_id: str | None = None,
    result_file: str | None = None,
    source: str | None = None,
    reasons: Iterable[str] | None = None,
    caveat: str | None = None,
    payload: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Insert a pending review once; repeated worker scans are idempotent."""
    now = _now()
    review_id = _review_id(user_id, job_id, item_key)
    normalized_reasons = [
        str(reason)[:180]
        for reason in (reasons or [])
        if str(reason).strip()
    ]
    connection = _connect(db_path)
    try:
        existing = connection.execute(
            "SELECT * FROM reviews WHERE job_id=? AND item_key=?",
            (job_id, item_key),
        ).fetchone()
        if existing is not None:
            return _row_to_dict(existing) or {}
        connection.execute(
            """
            INSERT INTO reviews(
                review_id, user_id, job_id, operation, item_key, scope,
                display_name, panel_id, result_file, source, status,
                reasons_json, caveat, payload_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)
            """,
            (
                review_id,
                user_id,
                job_id,
                operation,
                item_key,
                scope,
                display_name,
                panel_id,
                result_file,
                source,
                _json(normalized_reasons),
                (caveat or "")[:2000] or None,
                _json(_bounded_value(payload or {})),
                now,
                now,
            ),
        )
        row = connection.execute(
            "SELECT * FROM reviews WHERE review_id=?",
            (review_id,),
        ).fetchone()
        connection.commit()
        return _row_to_dict(row) or {}
    finally:
        connection.close()


def get_review(
    review_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    connection = _connect(db_path)
    try:
        return _row_to_dict(
            connection.execute(
                "SELECT * FROM reviews WHERE review_id=?",
                (review_id,),
            ).fetchone()
        )
    finally:
        connection.close()


def get_review_readonly(
    review_id: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Read one review without creating or mutating the review database."""
    with readonly_sqlite_connection(_db_path(db_path)) as connection:
        return _row_to_dict(
            connection.execute(
                "SELECT * FROM reviews WHERE review_id=?",
                (review_id,),
            ).fetchone()
        )


def list_reviews(
    *,
    user_id: str | None = None,
    job_id: str | None = None,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    clauses = []
    params: list[Any] = []
    if user_id:
        clauses.append("user_id=?")
        params.append(user_id)
    if job_id:
        clauses.append("job_id=?")
        params.append(job_id)
    if status:
        clauses.append("status=?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(500, int(limit)))
    safe_offset = max(0, int(offset))
    connection = _connect(db_path)
    try:
        total = int(
            connection.execute(
                f"SELECT COUNT(*) FROM reviews {where}",
                params,
            ).fetchone()[0]
        )
        rows = connection.execute(
            f"""
            SELECT * FROM reviews {where}
            ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END,
                     updated_at DESC
            LIMIT ? OFFSET ?
            """,
            [*params, safe_limit, safe_offset],
        ).fetchall()
        return {
            "schema_version": "materials-agent/reviews/v1",
            "count": total,
            "limit": safe_limit,
            "offset": safe_offset,
            "items": [_row_to_dict(row) for row in rows],
        }
    finally:
        connection.close()


def list_reviews_readonly(
    *,
    user_id: str | None = None,
    job_id: str | None = None,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """List reviews through a strict readonly connection without schema writes."""
    clauses = []
    params: list[Any] = []
    if user_id:
        clauses.append("user_id=?")
        params.append(user_id)
    if job_id:
        clauses.append("job_id=?")
        params.append(job_id)
    if status:
        clauses.append("status=?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(500, int(limit)))
    safe_offset = max(0, int(offset))
    with readonly_sqlite_connection(_db_path(db_path)) as connection:
        total = int(
            connection.execute(
                f"SELECT COUNT(*) FROM reviews {where}",
                params,
            ).fetchone()[0]
        )
        rows = connection.execute(
            f"""
            SELECT * FROM reviews {where}
            ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END,
                     updated_at DESC
            LIMIT ? OFFSET ?
            """,
            [*params, safe_limit, safe_offset],
        ).fetchall()
    return {
        "schema_version": "materials-agent/reviews/v1",
        "count": total,
        "limit": safe_limit,
        "offset": safe_offset,
        "items": [_row_to_dict(row) for row in rows],
    }


def decide_review(
    review_id: str,
    *,
    decision: str,
    reviewer: str,
    notes: str = "",
    corrections: dict[str, Any] | None = None,
    user_id: str | None = None,
    is_admin: bool = False,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    normalized = str(decision or "").strip().lower()
    if normalized not in _DECISION_TO_STATUS:
        raise ValueError("decision must be accept, reject or request_changes")
    connection = _connect(db_path)
    try:
        row = connection.execute(
            "SELECT * FROM reviews WHERE review_id=?",
            (review_id,),
        ).fetchone()
        if row is None:
            return None
        if (
            not is_admin
            and user_id is not None
            and str(row["user_id"]) != str(user_id)
        ):
            return None
        now = _now()
        connection.execute(
            """
            UPDATE reviews
            SET status=?, decision=?, reviewer=?, notes=?,
                corrections_json=?, updated_at=?
            WHERE review_id=?
            """,
            (
                _DECISION_TO_STATUS[normalized],
                normalized,
                str(reviewer or user_id or "local-user")[:200],
                str(notes or "")[:4000],
                _json(_bounded_value(corrections or {})),
                now,
                review_id,
            ),
        )
        connection.commit()
        return get_review(review_id, db_path=db_path)
    finally:
        connection.close()


def _iter_nodes(value: Any, *, depth: int = 0):
    if depth > 12:
        return
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _iter_nodes(item, depth=depth + 1)
    elif isinstance(value, list):
        for item in value[:100]:
            yield from _iter_nodes(item, depth=depth + 1)


def _explicit_review_items(result: dict[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for node in _iter_nodes(result):
        candidates = node.get("review_items")
        if isinstance(candidates, list):
            found.extend(item for item in candidates if isinstance(item, dict))
        queue_file = node.get("review_queue_file")
        if isinstance(queue_file, str):
            path = Path(queue_file)
            if path.is_file() and path.stat().st_size <= 8 * 1024 * 1024:
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                items = payload.get("items") if isinstance(payload, dict) else payload
                if isinstance(items, list):
                    found.extend(item for item in items if isinstance(item, dict))
    # Deduplicate identical explicit panel records from nested evidence copies.
    unique: dict[str, dict[str, Any]] = {}
    for item in found:
        key = "|".join([
            str(item.get("panel_id") or ""),
            str(item.get("result_file") or ""),
            str(item.get("source") or ""),
        ])
        if not key.strip("|"):
            key = hashlib.sha256(
                json.dumps(item, ensure_ascii=False, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
        unique[key] = item
    return list(unique.values())


def _research_readiness_levels(result: dict[str, Any]) -> set[str]:
    """Collect compact or full readiness levels without walking point arrays."""
    levels: set[str] = set()
    for node in _iter_nodes(result):
        readiness = node.get("research_readiness")
        if not isinstance(readiness, dict):
            continue
        level = str(readiness.get("level") or "").strip().lower()
        if level in {
            "usable_with_limits",
            "needs_review",
            "trend_only",
            "insufficient_input",
        }:
            levels.add(level)
    return levels


def register_from_worker_result(
    result: dict[str, Any],
    job: dict[str, Any],
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Scan worker output and register explicit/derived pending reviews."""
    user_id = str(job.get("user_id") or "local-user")
    job_id = str(job.get("job_id") or "")
    operation = str(job.get("operation") or "")
    if not job_id:
        return []
    registered: list[dict[str, Any]] = []
    explicit = _explicit_review_items(result)
    for index, item in enumerate(explicit, 1):
        panel_id = item.get("panel_id") or item.get("label") or item.get("figure_label")
        reasons = item.get("reason") or item.get("reasons") or ["explicit_review_item"]
        if isinstance(reasons, str):
            reasons = [reasons]
        result_file = item.get("result_file") or item.get("path")
        item_key = "|".join([
            str(panel_id or f"item_{index}"),
            str(result_file or ""),
        ])
        registered.append(register_review(
            user_id=user_id,
            job_id=job_id,
            operation=operation,
            item_key=item_key,
            scope="panel" if panel_id else "tool_result",
            display_name=str(panel_id or f"review_item_{index}"),
            panel_id=str(panel_id) if panel_id else None,
            result_file=str(result_file) if result_file else None,
            source=str(item.get("source") or item.get("backend") or "tool")[:120],
            reasons=reasons,
            caveat=str(item.get("caveat") or result.get("caveat") or ""),
            payload=item,
            db_path=db_path,
        ))
    if explicit:
        return registered

    # Batch results have one degraded entry per attachment; keep that granularity.
    items = result.get("items")
    if operation == "agent.batch" and isinstance(items, list):
        for index, item in enumerate(items, 1):
            if not isinstance(item, dict):
                continue
            item_result = item.get("result") if isinstance(item.get("result"), dict) else {}
            readiness_levels = _research_readiness_levels(item_result)
            needs_review = bool(
                item.get("status") in {"degraded", "needs_review"}
                or item_result.get("review_required")
                or "needs_review" in readiness_levels
            )
            if not needs_review:
                continue
            reasons = ["batch_item_degraded"]
            if "needs_review" in readiness_levels:
                reasons.append("research_readiness_needs_review")
            registered.append(register_review(
                user_id=user_id,
                job_id=job_id,
                operation=operation,
                item_key=f"batch_item_{index:02d}_{item.get('display_name') or 'item'}",
                scope="batch_item",
                display_name=str(item.get("display_name") or f"item_{index}"),
                result_file=item.get("result_file"),
                source="agent.batch",
                reasons=reasons,
                caveat=str(item_result.get("caveat") or item.get("error") or ""),
                payload={
                    "index": index,
                    "display_name": item.get("display_name"),
                    "attachment_path": item.get("attachment_path"),
                    "status": item.get("status"),
                    "error_code": item.get("error_code"),
                    "research_readiness_levels": sorted(readiness_levels),
                },
                db_path=db_path,
            ))
        return registered

    readiness_levels = _research_readiness_levels(result)
    if (
        result.get("review_required")
        or result.get("status") == "degraded"
        or "needs_review" in readiness_levels
    ):
        reasons = ["job_requires_review"]
        if result.get("status") == "degraded":
            reasons.append("tool_degraded")
        if "needs_review" in readiness_levels:
            reasons.append("research_readiness_needs_review")
        registered.append(register_review(
            user_id=user_id,
            job_id=job_id,
            operation=operation,
            item_key="job_summary",
            scope="job",
            display_name=f"{operation or 'job'}:{job_id}",
            source=operation or "worker",
            reasons=reasons,
            caveat=str(result.get("caveat") or ""),
            payload={
                "status": result.get("status"),
                "outcome_class": result.get("outcome_class"),
                "evidence_summary": result.get("evidence_summary"),
                "trace_id": result.get("trace_id"),
                "research_readiness_levels": sorted(readiness_levels),
            },
            db_path=db_path,
        ))
    return registered

