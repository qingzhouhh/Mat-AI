"""SQLite persistence layer for the isolated Agent Memory prototype."""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from agent.memory.contracts import (
    ITEM_SCHEMA_VERSION,
    STORE_SCHEMA_VERSION,
    MemoryServiceError,
    MemorySource,
    MemoryValidationError,
    load_json,
    normalize_sources,
    normalize_text,
    utc_now,
)


_CJK_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])")
_MEMORY_TABLES = frozenset(
    {
        "memory_meta",
        "memory_items",
        "memory_revisions",
        "memory_sources",
        "memory_relations",
        "memory_events",
        "memory_fts",
        "sqlite_sequence",
    }
)
_REQUIRED_MEMORY_TABLES = frozenset({
    "memory_meta",
    "memory_items",
    "memory_revisions",
    "memory_sources",
    "memory_relations",
    "memory_events",
    "memory_fts",
})


def _is_memory_table(name: str) -> bool:
    return (
        name in _MEMORY_TABLES
        or name.startswith("memory_fts_")
        or name.startswith("sqlite_")
    )


def searchable_text(value: Any) -> str:
    """Create a small deterministic tokenization aid for FTS5.

    SQLite's unicode61 tokenizer does not segment Chinese prose. Inserting
    spaces around CJK characters makes first-version exact recall predictable
    without adding a model or a third-party tokenizer.
    """

    text = str(value or "")
    spaced = _CJK_RE.sub(r" \1 ", text)
    return " ".join(spaced.split()).casefold()


class MemoryStore:
    """File-backed SQLite store; each operation uses its own connection."""

    def __init__(self, db_path: str | Path, *, initialize: bool = True) -> None:
        raw = str(db_path).strip()
        if not raw or raw == ":memory:":
            raise MemoryValidationError(
                "invalid_db_path",
                "MemoryStore requires an explicit file path; use a temporary file",
            )
        self.db_path = Path(raw).expanduser().resolve()
        if not initialize:
            if not self.db_path.is_file():
                raise MemoryValidationError(
                    "database_not_initialized",
                    "Memory database file does not exist",
                )
            self._validate_existing()
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.db_path), timeout=5.0, isolation_level=None
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def _validate_schema(
        self,
        connection: sqlite3.Connection,
        *,
        require_complete: bool,
    ) -> None:
        existing_tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        foreign_tables = sorted(
            name for name in existing_tables if not _is_memory_table(name)
        )
        if foreign_tables:
            raise MemoryServiceError(
                "foreign_database",
                "refusing to initialize an existing non-memory SQLite database; "
                f"foreign tables: {foreign_tables[:5]}",
            )
        if require_complete:
            missing = sorted(_REQUIRED_MEMORY_TABLES - existing_tables)
            if missing:
                raise MemoryServiceError(
                    "database_not_initialized",
                    "Memory database is missing required tables: "
                    f"{missing}",
                )
        meta_table = "memory_meta" in existing_tables
        if meta_table or require_complete:
            if not meta_table:
                raise MemoryServiceError(
                    "database_not_initialized",
                    "Memory database is missing memory_meta",
                )
            existing_version = connection.execute(
                "SELECT value FROM memory_meta WHERE key='schema_version'"
            ).fetchone()
            if existing_version is None:
                if require_complete:
                    raise MemoryServiceError(
                        "database_not_initialized",
                        "Memory database schema version is missing",
                    )
            elif existing_version["value"] != STORE_SCHEMA_VERSION:
                raise MemoryServiceError(
                    "unsupported_schema_version",
                    "memory database schema version mismatch: "
                    f"{existing_version['value']} != {STORE_SCHEMA_VERSION}",
                )

    def _validate_existing(self) -> None:
        connection = self._connect()
        try:
            self._validate_schema(connection, require_complete=True)
        finally:
            connection.close()

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            self._validate_schema(connection, require_complete=False)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memory_items (
                    memory_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    project_id TEXT,
                    memory_type TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    subject_key TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    predicate_key TEXT NOT NULL,
                    object_json TEXT NOT NULL,
                    object_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    admission_basis TEXT,
                    confidence REAL,
                    scientific_validity_status TEXT NOT NULL,
                    valid_from TEXT,
                    valid_to TEXT,
                    sensitivity TEXT NOT NULL,
                    current_version INTEGER NOT NULL,
                    fingerprint TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    revoked_at TEXT,
                    revoked_reason TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_memory_scope_status
                    ON memory_items(
                        owner_user_id, scope, project_id, status, updated_at
                    );
                CREATE INDEX IF NOT EXISTS idx_memory_identity
                    ON memory_items(
                        owner_user_id, scope, scope_id, memory_type,
                        subject_key, predicate_key, status
                    );
                CREATE INDEX IF NOT EXISTS idx_memory_fingerprint
                    ON memory_items(fingerprint, status);

                CREATE TABLE IF NOT EXISTS memory_revisions (
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL REFERENCES memory_items(memory_id)
                        ON DELETE CASCADE,
                    version INTEGER NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object_json TEXT NOT NULL,
                    content TEXT NOT NULL,
                    admission_basis TEXT,
                    confidence REAL,
                    scientific_validity_status TEXT NOT NULL,
                    valid_from TEXT,
                    valid_to TEXT,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(memory_id, version)
                );

                CREATE TABLE IF NOT EXISTS memory_sources (
                    source_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL REFERENCES memory_items(memory_id)
                        ON DELETE CASCADE,
                    version INTEGER NOT NULL,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    locator TEXT,
                    source_key TEXT NOT NULL,
                    sha256 TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(
                        memory_id, version, source_type, source_id, source_key
                    )
                );

                CREATE INDEX IF NOT EXISTS idx_memory_sources_version
                    ON memory_sources(memory_id, version);

                CREATE TABLE IF NOT EXISTS memory_relations (
                    from_memory_id TEXT NOT NULL REFERENCES memory_items(memory_id)
                        ON DELETE CASCADE,
                    to_memory_id TEXT NOT NULL REFERENCES memory_items(memory_id)
                        ON DELETE CASCADE,
                    relation_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(from_memory_id, to_memory_id, relation_type)
                );

                CREATE TABLE IF NOT EXISTS memory_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL REFERENCES memory_items(memory_id)
                        ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memory_events_memory
                    ON memory_events(memory_id, event_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    memory_id UNINDEXED,
                    content,
                    subject,
                    predicate,
                    object_text
                );
                """
            )
            connection.execute(
                "INSERT OR IGNORE INTO memory_meta(key, value) VALUES('schema_version', ?)",
                (STORE_SCHEMA_VERSION,),
            )
        except sqlite3.OperationalError as exc:
            if "fts5" in str(exc).lower():
                raise MemoryServiceError(
                    "sqlite_fts5_unavailable",
                    "SQLite FTS5 is required for the initial Memory prototype",
                ) from exc
            raise
        finally:
            connection.close()

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield connection
        except Exception:
            connection.rollback()
            raise
        else:
            connection.commit()
        finally:
            connection.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    def insert_item(self, connection: sqlite3.Connection, item: dict[str, Any]) -> None:
        columns = (
            "memory_id", "owner_user_id", "scope", "scope_id", "project_id",
            "memory_type", "subject", "subject_key", "predicate",
            "predicate_key", "object_json", "object_key", "content", "status",
            "admission_basis", "confidence", "scientific_validity_status",
            "valid_from", "valid_to", "sensitivity", "current_version",
            "fingerprint", "created_at", "updated_at",
        )
        values = tuple(item.get(column) for column in columns)
        connection.execute(
            f"INSERT INTO memory_items({', '.join(columns)}) "
            f"VALUES({', '.join('?' for _ in columns)})",
            values,
        )

    def update_item(
        self,
        connection: sqlite3.Connection,
        memory_id: str,
        updates: dict[str, Any],
    ) -> None:
        allowed = {
            "scope", "scope_id", "project_id", "memory_type", "subject",
            "subject_key", "predicate", "predicate_key", "object_json",
            "object_key", "content", "status", "admission_basis", "confidence",
            "scientific_validity_status", "valid_from", "valid_to",
            "sensitivity", "current_version", "fingerprint", "updated_at",
            "revoked_at", "revoked_reason",
        }
        unknown = set(updates) - allowed
        if unknown:
            raise MemoryValidationError(
                "invalid_update_fields", f"unsupported fields: {sorted(unknown)}"
            )
        if not updates:
            return
        assignments = ", ".join(f"{field}=?" for field in updates)
        connection.execute(
            f"UPDATE memory_items SET {assignments} WHERE memory_id=?",
            (*updates.values(), memory_id),
        )

    def get_row(
        self, connection: sqlite3.Connection, memory_id: str
    ) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT * FROM memory_items WHERE memory_id=?", (memory_id,)
        ).fetchone()

    def insert_revision(
        self, connection: sqlite3.Connection, revision: dict[str, Any]
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_revisions(
                memory_id, version, subject, predicate, object_json, content,
                admission_basis, confidence, scientific_validity_status,
                valid_from, valid_to, actor, reason, created_at
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                revision["memory_id"], revision["version"], revision["subject"],
                revision["predicate"], revision["object_json"],
                revision["content"], revision.get("admission_basis"),
                revision.get("confidence"),
                revision["scientific_validity_status"],
                revision.get("valid_from"), revision.get("valid_to"),
                revision["actor"], revision["reason"], revision["created_at"],
            ),
        )

    def insert_sources(
        self,
        connection: sqlite3.Connection,
        memory_id: str,
        version: int,
        sources: tuple[MemorySource, ...] | list[MemorySource],
        created_at: str,
    ) -> int:
        inserted = 0
        for source in sources:
            source_key = json.dumps(
                [source.locator, source.sha256],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO memory_sources(
                    memory_id, version, source_type, source_id, locator,
                    source_key, sha256, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id, version, source.source_type, source.source_id,
                    source.locator, source_key, source.sha256, created_at,
                ),
            )
            inserted += int(cursor.rowcount > 0)
        return inserted

    def list_sources(
        self,
        connection: sqlite3.Connection,
        memory_id: str,
        version: int | None = None,
    ) -> list[dict[str, Any]]:
        if version is None:
            row = self.get_row(connection, memory_id)
            version = int(row["current_version"]) if row is not None else 1
        rows = connection.execute(
            """
            SELECT source_type, source_id, locator, sha256, created_at
            FROM memory_sources
            WHERE memory_id=? AND version=?
            ORDER BY source_row_id
            """,
            (memory_id, version),
        ).fetchall()
        return [
            {
                "source_type": row["source_type"],
                "source_id": row["source_id"],
                "locator": row["locator"],
                "sha256": row["sha256"],
            }
            for row in rows
        ]

    def add_event(
        self,
        connection: sqlite3.Connection,
        memory_id: str,
        *,
        event_type: str,
        version: int,
        actor: str,
        reason: str = "",
        details: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_events(
                memory_id, event_type, version, actor, reason,
                details_json, created_at
            ) VALUES(?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_id, event_type, version, actor, reason,
                json.dumps(details or {}, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")),
                created_at or utc_now(),
            ),
        )

    def add_relation(
        self,
        connection: sqlite3.Connection,
        *,
        from_memory_id: str,
        to_memory_id: str,
        relation_type: str,
        actor: str,
        reason: str,
        created_at: str,
    ) -> None:
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_relations(
                from_memory_id, to_memory_id, relation_type,
                actor, reason, created_at
            ) VALUES(?, ?, ?, ?, ?, ?)
            """,
            (
                from_memory_id, to_memory_id, relation_type,
                actor, reason, created_at,
            ),
        )

    def sync_fts(self, connection: sqlite3.Connection, memory_id: str) -> None:
        connection.execute(
            "DELETE FROM memory_fts WHERE memory_id=?", (memory_id,)
        )
        row = self.get_row(connection, memory_id)
        if row is None or row["status"] not in {"accepted", "contested"}:
            return
        object_value = load_json(row["object_json"])
        object_text = (
            object_value
            if isinstance(object_value, str)
            else json.dumps(object_value, ensure_ascii=False, sort_keys=True)
        )
        connection.execute(
            """
            INSERT INTO memory_fts(memory_id, content, subject, predicate, object_text)
            VALUES(?, ?, ?, ?, ?)
            """,
            (
                memory_id,
                searchable_text(row["content"]),
                searchable_text(row["subject"]),
                searchable_text(row["predicate"]),
                searchable_text(object_text),
            ),
        )

    def row_to_item(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row | None,
        *,
        include_history: bool = False,
        include_events: bool = False,
    ) -> dict[str, Any] | None:
        if row is None:
            return None
        item: dict[str, Any] = {
            "schema_version": ITEM_SCHEMA_VERSION,
            "memory_id": row["memory_id"],
            "version": int(row["current_version"]),
            "user_id": row["owner_user_id"],
            "memory_type": row["memory_type"],
            "scope": row["scope"],
            "scope_id": row["scope_id"],
            "project_id": row["project_id"],
            "subject": row["subject"],
            "predicate": row["predicate"],
            "object": load_json(row["object_json"]),
            "content": row["content"],
            "status": row["status"],
            "admission_basis": row["admission_basis"],
            "confidence": row["confidence"],
            "scientific_validity_status": row["scientific_validity_status"],
            "valid_from": row["valid_from"],
            "valid_to": row["valid_to"],
            "sensitivity": row["sensitivity"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "revoked_at": row["revoked_at"],
            "revoked_reason": row["revoked_reason"],
            "source_refs": self.list_sources(
                connection, row["memory_id"], int(row["current_version"])
            ),
        }
        if include_history:
            revisions = connection.execute(
                """
                SELECT version, subject, predicate, object_json, content,
                       admission_basis, confidence, scientific_validity_status,
                       valid_from, valid_to, actor, reason, created_at
                FROM memory_revisions
                WHERE memory_id=?
                ORDER BY version
                """,
                (row["memory_id"],),
            ).fetchall()
            item["revisions"] = [
                {
                    **dict(revision),
                    "object": load_json(revision["object_json"]),
                }
                for revision in revisions
            ]
            for revision in item["revisions"]:
                revision.pop("object_json", None)
            relations = connection.execute(
                """
                SELECT from_memory_id, to_memory_id, relation_type,
                       actor, reason, created_at
                FROM memory_relations
                WHERE from_memory_id=? OR to_memory_id=?
                ORDER BY created_at, relation_type
                """,
                (row["memory_id"], row["memory_id"]),
            ).fetchall()
            item["relations"] = [dict(relation) for relation in relations]
        if include_events:
            events = connection.execute(
                """
                SELECT event_id, event_type, version, actor, reason,
                       details_json, created_at
                FROM memory_events
                WHERE memory_id=?
                ORDER BY event_id
                """,
                (row["memory_id"],),
            ).fetchall()
            item["events"] = []
            for event in events:
                payload = dict(event)
                payload["details"] = json.loads(payload.pop("details_json") or "{}")
                item["events"].append(payload)
        return item
