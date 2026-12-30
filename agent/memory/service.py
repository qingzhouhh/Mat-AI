"""Initial project-scoped Agent Memory service."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Iterable

from agent.memory.contracts import (
    ACTIVE_STATUSES,
    CONTEXT_PACK_SCHEMA_VERSION,
    LIST_SCHEMA_VERSION,
    MEMORY_SCOPES,
    MEMORY_STATUSES,
    MEMORY_TYPES,
    SCIENTIFIC_VALIDITY_STATUSES,
    SENSITIVITY_LEVELS,
    MemoryNotFoundError,
    MemoryServiceError,
    MemorySource,
    MemoryValidationError,
    canonical_json,
    json_text,
    memory_fingerprint,
    normalize_key,
    normalize_sources,
    normalize_text,
    normalize_timestamp,
    utc_now,
    validate_confidence,
    validate_identifier,
)
from agent.memory.store import MemoryStore


_UNSET = object()
_FTS_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)


def _actor(value: str, field_name: str = "actor") -> str:
    text = normalize_text(value, field_name=field_name, max_length=128)
    if not text:
        raise MemoryValidationError(
            f"missing_{field_name}", f"{field_name} is required"
        )
    return text


def _reason(value: str, *, required: bool = False) -> str:
    text = normalize_text(value, field_name="reason", max_length=1000)
    if required and not text:
        raise MemoryValidationError("missing_reason", "reason is required")
    return text


def _memory_id() -> str:
    return f"mem_{uuid.uuid4().hex[:20]}"


def _fts_query(query: str) -> str | None:
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return None
    unique: list[str] = []
    seen: set[str] = set()
    for token in tokens[:32]:
        normalized = token.casefold()
        if normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return " AND ".join(f'"{token}"' for token in unique)


def _has_object_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return True


def _closed_valid_to(current: str | None, now: str) -> str:
    if not current:
        return now
    return current if current < now else now


def _bounded_int(
    value: Any,
    *,
    field_name: str,
    minimum: int,
    maximum: int,
) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise MemoryValidationError(
            f"invalid_{field_name}",
            f"{field_name} must be an integer between {minimum} and {maximum}",
        ) from exc
    if isinstance(value, bool) or (
        isinstance(value, float) and not value.is_integer()
    ):
        raise MemoryValidationError(
            f"invalid_{field_name}",
            f"{field_name} must be an integer between {minimum} and {maximum}",
        )
    if not minimum <= parsed <= maximum:
        raise MemoryValidationError(
            f"invalid_{field_name}",
            f"{field_name} must be between {minimum} and {maximum}",
        )
    return parsed


class MemoryService:
    """Source-aware memory operations with strict user/project isolation.

    The service is deliberately standalone: callers must provide an explicit
    SQLite file path. It does not open any default production database.
    """

    def __init__(self, db_path: str | Path, *, initialize: bool = True) -> None:
        self.store = MemoryStore(db_path, initialize=initialize)

    def _scope_id(
        self,
        *,
        user_id: str,
        scope: str,
        project_id: str | None,
        session_id: str | None,
    ) -> tuple[str, str | None]:
        if scope not in MEMORY_SCOPES:
            raise MemoryValidationError(
                "invalid_scope", f"unsupported scope: {scope}"
            )
        project = (
            validate_identifier(project_id, "project_id")
            if project_id is not None
            else None
        )
        session = (
            validate_identifier(session_id, "session_id")
            if session_id is not None
            else None
        )
        if scope == "project":
            if project is None:
                raise MemoryValidationError(
                    "project_id_required", "project scope requires project_id"
                )
            return project, project
        if scope == "user":
            if project is not None:
                raise MemoryValidationError(
                    "user_scope_project_forbidden",
                    "user scope must not be bound to a project",
                )
            return user_id, None
        if session is None:
            raise MemoryValidationError(
                "session_id_required", "session scope requires session_id"
            )
        return session, project

    def _identity_fields(
        self,
        *,
        owner_user_id: str,
        scope: str,
        scope_id: str,
        project_id: str | None,
        memory_type: str,
        subject: str,
        predicate: str,
        object_value: Any,
        content: str,
    ) -> dict[str, Any]:
        object_json = canonical_json(object_value)
        subject_key = normalize_key(subject)
        predicate_key = normalize_key(predicate)
        # Canonical JSON already normalizes key order; preserve string case in
        # object values because chemical formulas and symbols are case-sensitive.
        object_key = object_json
        fingerprint_basis: dict[str, Any] = {
            "owner_user_id": owner_user_id,
            "scope": scope,
            "scope_id": scope_id,
            "project_id": project_id,
            "memory_type": memory_type,
            "subject_key": subject_key,
            "predicate_key": predicate_key,
            "object_key": object_key,
        }
        if not (
            subject_key
            and predicate_key
            and _has_object_value(object_value)
        ):
            fingerprint_basis["content_key"] = normalize_key(content)
        return {
            "object_json": object_json,
            "subject_key": subject_key,
            "predicate_key": predicate_key,
            "object_key": object_key,
            "fingerprint": memory_fingerprint(fingerprint_basis),
        }

    def get(
        self,
        memory_id: str,
        *,
        user_id: str,
        include_history: bool = False,
        include_events: bool = False,
    ) -> dict[str, Any]:
        user = validate_identifier(user_id, "user_id")
        with self.store.read() as connection:
            row = self.store.get_row(connection, memory_id)
            if row is None or row["owner_user_id"] != user:
                raise MemoryNotFoundError(memory_id)
            item = self.store.row_to_item(
                connection,
                row,
                include_history=include_history,
                include_events=include_events,
            )
            assert item is not None
            return item

    def list_items(
        self,
        *,
        user_id: str,
        status: str | None = None,
        memory_type: str | None = None,
        scope: str | None = None,
        project_id: str | None = None,
        session_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List memories in an explicit, bounded review/inspection view."""

        user = validate_identifier(user_id, "user_id")
        if status is not None and status not in MEMORY_STATUSES:
            raise MemoryValidationError(
                "invalid_status", f"unsupported status: {status}"
            )
        if memory_type is not None and memory_type not in MEMORY_TYPES:
            raise MemoryValidationError(
                "invalid_memory_type", f"unsupported memory_type: {memory_type}"
            )
        if scope is not None and scope not in MEMORY_SCOPES:
            raise MemoryValidationError(
                "invalid_scope", f"unsupported scope: {scope}"
            )
        project = (
            validate_identifier(project_id, "project_id")
            if project_id is not None
            else None
        )
        session = (
            validate_identifier(session_id, "session_id")
            if session_id is not None
            else None
        )
        limit_value = _bounded_int(
            limit, field_name="limit", minimum=1, maximum=200
        )
        try:
            offset_value = int(offset)
        except (TypeError, ValueError) as exc:
            raise MemoryValidationError(
                "invalid_offset", "offset must be zero or greater"
            ) from exc
        if isinstance(offset, bool) or (
            isinstance(offset, float) and not offset.is_integer()
        ) or offset_value < 0:
            raise MemoryValidationError(
                "invalid_offset", "offset must be zero or greater"
            )
        effective_scope = scope
        if effective_scope is None:
            if session is not None:
                effective_scope = "session"
            elif project is not None:
                effective_scope = "project"
        where = ["owner_user_id=?"]
        params: list[Any] = [user]
        if status is not None:
            where.append("status=?")
            params.append(status)
        if memory_type is not None:
            where.append("memory_type=?")
            params.append(memory_type)
        if effective_scope == "user":
            if project is not None or session is not None:
                raise MemoryValidationError(
                    "invalid_user_scope_filter",
                    "user scope cannot be filtered by project_id or session_id",
                )
            where.append("scope='user' AND project_id IS NULL")
        elif effective_scope == "project":
            if project is None:
                raise MemoryValidationError(
                    "project_id_required", "project scope requires project_id"
                )
            if session is not None:
                raise MemoryValidationError(
                    "invalid_project_scope_filter",
                    "project scope cannot be filtered by session_id",
                )
            where.append("scope='project' AND project_id=?")
            params.append(project)
        elif effective_scope == "session":
            if session is None:
                raise MemoryValidationError(
                    "session_id_required", "session scope requires session_id"
                )
            where.append("scope='session' AND scope_id=?")
            params.append(session)
            if project is None:
                where.append("project_id IS NULL")
            else:
                where.append("project_id=?")
                params.append(project)
        where_sql = " AND ".join(where)
        with self.store.read() as connection:
            total_row = connection.execute(
                f"SELECT COUNT(*) AS total FROM memory_items WHERE {where_sql}",
                tuple(params),
            ).fetchone()
            total = int(total_row["total"] if total_row is not None else 0)
            rows = connection.execute(
                f"""
                SELECT * FROM memory_items
                WHERE {where_sql}
                ORDER BY updated_at DESC, memory_id
                LIMIT ? OFFSET ?
                """,
                (*params, limit_value, offset_value),
            ).fetchall()
            items = [self.store.row_to_item(connection, row) for row in rows]
        concrete_items = [item for item in items if item is not None]
        return {
            "schema_version": LIST_SCHEMA_VERSION,
            "user_id": user,
            "filters": {
                "status": status,
                "memory_type": memory_type,
                "scope": effective_scope,
                "project_id": project,
                "session_id": session,
                "limit": limit_value,
                "offset": offset_value,
            },
            "items": concrete_items,
            "item_count": len(concrete_items),
            "total_matches": total,
            "omitted_count": max(0, total - offset_value - len(concrete_items)),
        }

    def submit_candidate(
        self,
        *,
        user_id: str,
        memory_type: str,
        content: str,
        subject: str = "",
        predicate: str = "",
        object: Any = "",
        sources: Iterable[MemorySource | dict[str, Any]] | None = None,
        scope: str = "project",
        project_id: str | None = None,
        session_id: str | None = None,
        admission_basis: str | None = None,
        confidence: float | None = None,
        scientific_validity_status: str = "not_verified",
        valid_from: str | None = None,
        valid_to: str | None = None,
        sensitivity: str = "project_private",
    ) -> dict[str, Any]:
        user = validate_identifier(user_id, "user_id")
        if memory_type not in MEMORY_TYPES:
            raise MemoryValidationError(
                "invalid_memory_type", f"unsupported memory_type: {memory_type}"
            )
        scope_id, project = self._scope_id(
            user_id=user, scope=scope, project_id=project_id,
            session_id=session_id,
        )
        content_text = normalize_text(content, field_name="content", max_length=12000)
        if not content_text:
            raise MemoryValidationError(
                "content_required", "memory content is required"
            )
        subject_text = normalize_text(subject, field_name="subject", max_length=512)
        predicate_text = normalize_text(
            predicate, field_name="predicate", max_length=256
        )
        source_values = normalize_sources(sources)
        confidence_value = validate_confidence(confidence)
        if scientific_validity_status not in SCIENTIFIC_VALIDITY_STATUSES:
            raise MemoryValidationError(
                "invalid_scientific_validity_status",
                f"unsupported scientific validity status: {scientific_validity_status}",
            )
        if sensitivity not in SENSITIVITY_LEVELS:
            raise MemoryValidationError(
                "invalid_sensitivity", f"unsupported sensitivity: {sensitivity}"
            )
        from_value = normalize_timestamp(valid_from, field_name="valid_from")
        to_value = normalize_timestamp(valid_to, field_name="valid_to")
        if from_value and to_value and from_value > to_value:
            raise MemoryValidationError(
                "invalid_validity_window", "valid_from must not exceed valid_to"
            )
        basis = normalize_text(
            admission_basis or "", field_name="admission_basis", max_length=128
        ) or None
        if basis is None and source_values and all(
            source.source_type == "user_confirmed" for source in source_values
        ):
            basis = "user_confirmed"

        identity = self._identity_fields(
            owner_user_id=user,
            scope=scope,
            scope_id=scope_id,
            project_id=project,
            memory_type=memory_type,
            subject=subject_text,
            predicate=predicate_text,
            object_value=object,
            content=content_text,
        )
        now = utc_now()
        with self.store.transaction() as connection:
            existing = connection.execute(
                """
                SELECT * FROM memory_items
                WHERE owner_user_id=? AND fingerprint=?
                  AND status IN ('candidate', 'accepted', 'contested')
                ORDER BY created_at
                LIMIT 1
                """,
                (user, identity["fingerprint"]),
            ).fetchone()
            if existing is not None:
                merged = self.store.insert_sources(
                    connection,
                    existing["memory_id"],
                    int(existing["current_version"]),
                    source_values,
                    now,
                )
                if merged:
                    self.store.add_event(
                        connection,
                        existing["memory_id"],
                        event_type="source_merged",
                        version=int(existing["current_version"]),
                        actor=user,
                        reason="duplicate candidate matched existing memory",
                        details={"merged_source_count": merged},
                        created_at=now,
                    )
                item = self.store.row_to_item(connection, existing)
                assert item is not None
                return {
                    "created": False,
                    "merged_source_count": merged,
                    "memory": item,
                }

            memory_id = _memory_id()
            row = {
                "memory_id": memory_id,
                "owner_user_id": user,
                "scope": scope,
                "scope_id": scope_id,
                "project_id": project,
                "memory_type": memory_type,
                "subject": subject_text,
                "subject_key": identity["subject_key"],
                "predicate": predicate_text,
                "predicate_key": identity["predicate_key"],
                "object_json": identity["object_json"],
                "object_key": identity["object_key"],
                "content": content_text,
                "status": "candidate",
                "admission_basis": basis,
                "confidence": confidence_value,
                "scientific_validity_status": scientific_validity_status,
                "valid_from": from_value,
                "valid_to": to_value,
                "sensitivity": sensitivity,
                "current_version": 1,
                "fingerprint": identity["fingerprint"],
                "created_at": now,
                "updated_at": now,
            }
            self.store.insert_item(connection, row)
            self.store.insert_revision(
                connection,
                {
                    **row,
                    "version": 1,
                    "actor": user,
                    "reason": "candidate_submitted",
                    "created_at": now,
                },
            )
            self.store.insert_sources(
                connection, memory_id, 1, source_values, now
            )
            self.store.add_event(
                connection,
                memory_id,
                event_type="candidate_submitted",
                version=1,
                actor=user,
                reason="explicit candidate submission",
                details={"source_count": len(source_values)},
                created_at=now,
            )
            created = self.store.row_to_item(connection, self.store.get_row(
                connection, memory_id
            ))
            assert created is not None
            return {
                "created": True,
                "merged_source_count": 0,
                "memory": created,
            }

    def _find_conflicts(
        self, connection: Any, row: Any
    ) -> list[Any]:
        if not row["subject_key"] or not row["predicate_key"]:
            return []
        return connection.execute(
            """
            SELECT * FROM memory_items
            WHERE owner_user_id=?
              AND scope=? AND scope_id=?
              AND project_id IS ?
              AND memory_type=?
              AND subject_key=? AND predicate_key=?
              AND object_key<>?
              AND memory_id<>?
              AND status IN ('accepted', 'contested')
            ORDER BY created_at
            """,
            (
                row["owner_user_id"], row["scope"], row["scope_id"],
                row["project_id"], row["memory_type"], row["subject_key"],
                row["predicate_key"], row["object_key"], row["memory_id"],
            ),
        ).fetchall()

    def _mark_conflicts(
        self,
        connection: Any,
        *,
        current_id: str,
        actor: str,
        reason: str,
        now: str,
    ) -> list[str]:
        current = self.store.get_row(connection, current_id)
        if current is None:
            return []
        conflicts = self._find_conflicts(connection, current)
        if not conflicts:
            return []
        self.store.update_item(
            connection, current_id, {"status": "contested", "updated_at": now}
        )
        self.store.add_event(
            connection,
            current_id,
            event_type="marked_contested",
            version=int(current["current_version"]),
            actor=actor,
            reason=reason,
            details={"conflicts_with": [row["memory_id"] for row in conflicts]},
            created_at=now,
        )
        for row in conflicts:
            other_id = row["memory_id"]
            if row["status"] != "contested":
                self.store.update_item(
                    connection, other_id, {"status": "contested", "updated_at": now}
                )
                self.store.add_event(
                    connection,
                    other_id,
                    event_type="marked_contested",
                    version=int(row["current_version"]),
                    actor=actor,
                    reason=f"conflict with {current_id}",
                    details={"conflicts_with": [current_id]},
                    created_at=now,
                )
            self.store.add_relation(
                connection,
                from_memory_id=current_id,
                to_memory_id=other_id,
                relation_type="conflicts_with",
                actor=actor,
                reason=reason,
                created_at=now,
            )
            self.store.add_relation(
                connection,
                from_memory_id=other_id,
                to_memory_id=current_id,
                relation_type="conflicts_with",
                actor=actor,
                reason=reason,
                created_at=now,
            )
            self.store.sync_fts(connection, other_id)
        self.store.sync_fts(connection, current_id)
        return [row["memory_id"] for row in conflicts]

    def _clear_conflicts_after_removal(
        self,
        connection: Any,
        *,
        removed_id: str,
        actor: str,
        reason: str,
        now: str,
    ) -> list[str]:
        related = connection.execute(
            """
            SELECT DISTINCT
                CASE WHEN from_memory_id=? THEN to_memory_id ELSE from_memory_id END
                AS memory_id
            FROM memory_relations
            WHERE relation_type='conflicts_with'
              AND (from_memory_id=? OR to_memory_id=?)
            """,
            (removed_id, removed_id, removed_id),
        ).fetchall()
        cleared: list[str] = []
        for relation in related:
            memory_id = relation["memory_id"]
            row = self.store.get_row(connection, memory_id)
            if row is None or row["status"] != "contested":
                continue
            if self._find_conflicts(connection, row):
                continue
            self.store.update_item(
                connection,
                memory_id,
                {"status": "accepted", "updated_at": now},
            )
            self.store.add_event(
                connection,
                memory_id,
                event_type="conflict_cleared",
                version=int(row["current_version"]),
                actor=actor,
                reason=reason,
                details={"removed_conflict_id": removed_id},
                created_at=now,
            )
            self.store.sync_fts(connection, memory_id)
            cleared.append(memory_id)
        return cleared

    def admit(
        self,
        memory_id: str,
        *,
        user_id: str,
        actor: str,
        decision: str = "accepted",
        reason: str = "",
        admission_basis: str | None = None,
    ) -> dict[str, Any]:
        if decision not in {"accepted", "rejected", "contested"}:
            raise MemoryValidationError(
                "invalid_decision", f"unsupported decision: {decision}"
            )
        user = validate_identifier(user_id, "user_id")
        actor_text = _actor(actor)
        reason_text = _reason(reason)
        now = utc_now()
        with self.store.transaction() as connection:
            row = self.store.get_row(connection, memory_id)
            if row is None or row["owner_user_id"] != user:
                raise MemoryNotFoundError(memory_id)
            status = row["status"]
            if status in {"superseded", "revoked"}:
                raise MemoryValidationError(
                    "invalid_status_transition",
                    f"cannot admit memory in status {status}",
                )
            if status == decision:
                item = self.store.row_to_item(connection, row)
                assert item is not None
                return item
            if status == "contested" and decision == "accepted":
                raise MemoryValidationError(
                    "conflict_resolution_required",
                    "use supersede() to resolve a contested memory explicitly",
                )
            if status != "candidate":
                raise MemoryValidationError(
                    "invalid_status_transition",
                    f"cannot change {status} to {decision}",
                )

            sources = self.store.list_sources(
                connection, memory_id, int(row["current_version"])
            )
            if decision in {"accepted", "contested"} and not sources:
                raise MemoryValidationError(
                    "source_required",
                    "accepted or contested memory requires at least one source_ref",
                )
            basis = normalize_text(
                admission_basis or row["admission_basis"] or "",
                field_name="admission_basis",
                max_length=128,
            )
            if decision in {"accepted", "contested"} and not basis:
                basis = (
                    "user_confirmed"
                    if any(
                        source["source_type"] == "user_confirmed"
                        for source in sources
                    )
                    else "evidence_backed"
                )
            self.store.update_item(
                connection,
                memory_id,
                {
                    "status": decision,
                    "admission_basis": basis or None,
                    "updated_at": now,
                },
            )
            self.store.add_event(
                connection,
                memory_id,
                event_type="admitted" if decision == "accepted" else f"marked_{decision}",
                version=int(row["current_version"]),
                actor=actor_text,
                reason=reason_text or "explicit admission decision",
                details={
                    "decision": decision,
                    "source_count": len(sources),
                },
                created_at=now,
            )
            if decision == "accepted":
                conflicts = self._mark_conflicts(
                    connection,
                    current_id=memory_id,
                    actor=actor_text,
                    reason=reason_text or "same subject/predicate with different object",
                    now=now,
                )
                if conflicts:
                    self.store.add_event(
                        connection,
                        memory_id,
                        event_type="conflict_detected",
                        version=int(row["current_version"]),
                        actor=actor_text,
                        reason="memory retained as contested; no automatic merge",
                        details={"conflicts_with": conflicts},
                        created_at=now,
                    )
            self.store.sync_fts(connection, memory_id)
            item = self.store.row_to_item(
                connection, self.store.get_row(connection, memory_id)
            )
            assert item is not None
            return item

    def supersede(
        self,
        old_memory_id: str,
        new_memory_id: str,
        *,
        user_id: str,
        actor: str,
        reason: str,
    ) -> dict[str, Any]:
        if old_memory_id == new_memory_id:
            raise MemoryValidationError(
                "invalid_supersede", "a memory cannot supersede itself"
            )
        user = validate_identifier(user_id, "user_id")
        actor_text = _actor(actor)
        reason_text = _reason(reason, required=True)
        now = utc_now()
        with self.store.transaction() as connection:
            old = self.store.get_row(connection, old_memory_id)
            new = self.store.get_row(connection, new_memory_id)
            if old is None or old["owner_user_id"] != user:
                raise MemoryNotFoundError(old_memory_id)
            if new is None or new["owner_user_id"] != user:
                raise MemoryNotFoundError(new_memory_id)
            old_scope = (old["scope"], old["scope_id"], old["project_id"])
            new_scope = (new["scope"], new["scope_id"], new["project_id"])
            if old_scope != new_scope:
                raise MemoryValidationError(
                    "cross_scope_supersede_forbidden",
                    "old and new memory must share the same scope and project",
                )
            if old["status"] not in {"accepted", "contested"}:
                raise MemoryValidationError(
                    "invalid_status_transition",
                    f"cannot supersede memory in status {old['status']}",
                )
            if new["status"] not in {"candidate", "accepted", "contested"}:
                raise MemoryValidationError(
                    "invalid_status_transition",
                    f"cannot promote memory in status {new['status']}",
                )
            new_sources = self.store.list_sources(
                connection, new_memory_id, int(new["current_version"])
            )
            if not new_sources:
                raise MemoryValidationError(
                    "source_required",
                    "replacement memory requires at least one source_ref",
                )
            new_basis = new["admission_basis"] or (
                "user_confirmed"
                if any(
                    source["source_type"] == "user_confirmed"
                    for source in new_sources
                )
                else "evidence_backed"
            )
            old_valid_to = _closed_valid_to(old["valid_to"], now)
            self.store.update_item(
                connection,
                old_memory_id,
                {
                    "status": "superseded",
                    "valid_to": old_valid_to,
                    "updated_at": now,
                },
            )
            self.store.update_item(
                connection,
                new_memory_id,
                {
                    "status": "accepted",
                    "admission_basis": new_basis,
                    "updated_at": now,
                },
            )
            self.store.add_relation(
                connection,
                from_memory_id=old_memory_id,
                to_memory_id=new_memory_id,
                relation_type="superseded_by",
                actor=actor_text,
                reason=reason_text,
                created_at=now,
            )
            self.store.add_relation(
                connection,
                from_memory_id=new_memory_id,
                to_memory_id=old_memory_id,
                relation_type="supersedes",
                actor=actor_text,
                reason=reason_text,
                created_at=now,
            )
            for memory_id, event_type in (
                (old_memory_id, "superseded"),
                (new_memory_id, "supersedes"),
            ):
                row = self.store.get_row(connection, memory_id)
                self.store.add_event(
                    connection,
                    memory_id,
                    event_type=event_type,
                    version=int(row["current_version"]),
                    actor=actor_text,
                    reason=reason_text,
                    details={
                        "superseded_id": old_memory_id,
                        "replacement_id": new_memory_id,
                    },
                    created_at=now,
                )
                self.store.sync_fts(connection, memory_id)
            remaining_conflicts = self._mark_conflicts(
                connection,
                current_id=new_memory_id,
                actor=actor_text,
                reason="other conflicting memories still require resolution",
                now=now,
            )
            old_item = self.store.row_to_item(
                connection, self.store.get_row(connection, old_memory_id)
            )
            new_item = self.store.row_to_item(
                connection, self.store.get_row(connection, new_memory_id)
            )
            assert old_item is not None and new_item is not None
            return {
                "superseded": old_item,
                "selected": new_item,
                "remaining_conflicts": remaining_conflicts,
                "conflict_resolved": not remaining_conflicts,
            }

    def revoke(
        self,
        memory_id: str,
        *,
        user_id: str,
        actor: str,
        reason: str,
    ) -> dict[str, Any]:
        user = validate_identifier(user_id, "user_id")
        actor_text = _actor(actor)
        reason_text = _reason(reason, required=True)
        now = utc_now()
        with self.store.transaction() as connection:
            row = self.store.get_row(connection, memory_id)
            if row is None or row["owner_user_id"] != user:
                raise MemoryNotFoundError(memory_id)
            if row["status"] == "revoked":
                item = self.store.row_to_item(connection, row)
                assert item is not None
                item["cleared_conflicts"] = []
                return item
            self.store.update_item(
                connection,
                memory_id,
                {
                    "status": "revoked",
                    "valid_to": _closed_valid_to(row["valid_to"], now),
                    "revoked_at": now,
                    "revoked_reason": reason_text,
                    "updated_at": now,
                },
            )
            self.store.add_event(
                connection,
                memory_id,
                event_type="revoked",
                version=int(row["current_version"]),
                actor=actor_text,
                reason=reason_text,
                details={"previous_status": row["status"]},
                created_at=now,
            )
            cleared_conflicts: list[str] = []
            if row["status"] == "contested":
                cleared_conflicts = self._clear_conflicts_after_removal(
                    connection,
                    removed_id=memory_id,
                    actor=actor_text,
                    reason=f"conflicting memory {memory_id} was revoked",
                    now=now,
                )
            self.store.sync_fts(connection, memory_id)
            item = self.store.row_to_item(
                connection, self.store.get_row(connection, memory_id)
            )
            assert item is not None
            item["cleared_conflicts"] = cleared_conflicts
            return item

    def revise(
        self,
        memory_id: str,
        *,
        user_id: str,
        actor: str,
        reason: str,
        content: Any = _UNSET,
        subject: Any = _UNSET,
        predicate: Any = _UNSET,
        object: Any = _UNSET,
        sources: Any = _UNSET,
        admission_basis: Any = _UNSET,
        confidence: Any = _UNSET,
        scientific_validity_status: Any = _UNSET,
        valid_from: Any = _UNSET,
        valid_to: Any = _UNSET,
        sensitivity: Any = _UNSET,
    ) -> dict[str, Any]:
        user = validate_identifier(user_id, "user_id")
        actor_text = _actor(actor)
        reason_text = _reason(reason, required=True)
        now = utc_now()
        with self.store.transaction() as connection:
            row = self.store.get_row(connection, memory_id)
            if row is None or row["owner_user_id"] != user:
                raise MemoryNotFoundError(memory_id)
            if row["status"] in {"superseded", "revoked"}:
                raise MemoryValidationError(
                    "invalid_status_transition",
                    f"cannot revise memory in status {row['status']}",
                )
            content_text = (
                row["content"]
                if content is _UNSET
                else normalize_text(content, field_name="content", max_length=12000)
            )
            subject_text = (
                row["subject"]
                if subject is _UNSET
                else normalize_text(subject, field_name="subject", max_length=512)
            )
            predicate_text = (
                row["predicate"]
                if predicate is _UNSET
                else normalize_text(predicate, field_name="predicate", max_length=256)
            )
            object_value = (
                json.loads(row["object_json"]) if object is _UNSET else object
            )
            if not content_text:
                raise MemoryValidationError(
                    "content_required", "memory content is required"
                )
            if sources is _UNSET:
                source_rows = self.store.list_sources(
                    connection, memory_id, int(row["current_version"])
                )
                source_values = tuple(
                    MemorySource.from_value(source) for source in source_rows
                )
            else:
                source_values = normalize_sources(sources)
            if row["status"] in ACTIVE_STATUSES and not source_values:
                raise MemoryValidationError(
                    "source_required",
                    "active memory revisions require at least one source_ref",
                )
            basis = (
                row["admission_basis"]
                if admission_basis is _UNSET
                else normalize_text(
                    admission_basis or "", field_name="admission_basis",
                    max_length=128,
                ) or None
            )
            confidence_value = (
                row["confidence"]
                if confidence is _UNSET
                else validate_confidence(confidence)
            )
            validity = (
                row["scientific_validity_status"]
                if scientific_validity_status is _UNSET
                else str(scientific_validity_status)
            )
            if validity not in SCIENTIFIC_VALIDITY_STATUSES:
                raise MemoryValidationError(
                    "invalid_scientific_validity_status",
                    f"unsupported scientific validity status: {validity}",
                )
            from_value = (
                row["valid_from"]
                if valid_from is _UNSET
                else normalize_timestamp(valid_from, field_name="valid_from")
            )
            to_value = (
                row["valid_to"]
                if valid_to is _UNSET
                else normalize_timestamp(valid_to, field_name="valid_to")
            )
            if from_value and to_value and from_value > to_value:
                raise MemoryValidationError(
                    "invalid_validity_window", "valid_from must not exceed valid_to"
                )
            sensitivity_value = (
                row["sensitivity"] if sensitivity is _UNSET else str(sensitivity)
            )
            if sensitivity_value not in SENSITIVITY_LEVELS:
                raise MemoryValidationError(
                    "invalid_sensitivity", f"unsupported sensitivity: {sensitivity_value}"
                )
            identity = self._identity_fields(
                owner_user_id=user,
                scope=row["scope"],
                scope_id=row["scope_id"],
                project_id=row["project_id"],
                memory_type=row["memory_type"],
                subject=subject_text,
                predicate=predicate_text,
                object_value=object_value,
                content=content_text,
            )
            version = int(row["current_version"]) + 1
            self.store.update_item(
                connection,
                memory_id,
                {
                    "subject": subject_text,
                    "subject_key": identity["subject_key"],
                    "predicate": predicate_text,
                    "predicate_key": identity["predicate_key"],
                    "object_json": identity["object_json"],
                    "object_key": identity["object_key"],
                    "content": content_text,
                    "admission_basis": basis,
                    "confidence": confidence_value,
                    "scientific_validity_status": validity,
                    "valid_from": from_value,
                    "valid_to": to_value,
                    "sensitivity": sensitivity_value,
                    "current_version": version,
                    "fingerprint": identity["fingerprint"],
                    "updated_at": now,
                },
            )
            revision = {
                "memory_id": memory_id,
                "version": version,
                "subject": subject_text,
                "predicate": predicate_text,
                "object_json": identity["object_json"],
                "content": content_text,
                "admission_basis": basis,
                "confidence": confidence_value,
                "scientific_validity_status": validity,
                "valid_from": from_value,
                "valid_to": to_value,
                "created_at": now,
            }
            self.store.insert_revision(
                connection,
                {**revision, "actor": actor_text, "reason": reason_text},
            )
            self.store.insert_sources(
                connection, memory_id, version, source_values, now
            )
            self.store.add_event(
                connection,
                memory_id,
                event_type="revised",
                version=version,
                actor=actor_text,
                reason=reason_text,
                details={"source_count": len(source_values)},
                created_at=now,
            )
            if row["status"] == "accepted":
                self._mark_conflicts(
                    connection,
                    current_id=memory_id,
                    actor=actor_text,
                    reason="revision introduced a conflicting object for the same subject/predicate",
                    now=now,
                )
            self.store.sync_fts(connection, memory_id)
            item = self.store.row_to_item(
                connection, self.store.get_row(connection, memory_id)
            )
            assert item is not None
            return item

    def _context_item(
        self,
        item: dict[str, Any],
        *,
        search_rank: float | None,
        max_content_chars: int = 1200,
        max_sources: int = 10,
    ) -> dict[str, Any]:
        content = item["content"]
        content_truncated = len(content) > max_content_chars
        warnings: list[str] = []
        if item["status"] == "contested":
            warnings.append("contested_memory")
        if item["scientific_validity_status"] not in {
            "verified", "not_applicable"
        }:
            warnings.append("scientific_validity_not_verified")
        sources = item["source_refs"]
        source_truncated = len(sources) > max_sources
        return {
            "memory_id": item["memory_id"],
            "version": item["version"],
            "memory_type": item["memory_type"],
            "scope": item["scope"],
            "scope_id": item["scope_id"],
            "project_id": item["project_id"],
            "subject": item["subject"],
            "predicate": item["predicate"],
            "object": item["object"],
            "content": content[:max_content_chars],
            "content_truncated": content_truncated,
            "status": item["status"],
            "admission_basis": item["admission_basis"],
            "confidence": item["confidence"],
            "scientific_validity_status": item["scientific_validity_status"],
            "valid_from": item["valid_from"],
            "valid_to": item["valid_to"],
            "sensitivity": item["sensitivity"],
            "source_refs": sources[:max_sources],
            "source_refs_truncated": source_truncated,
            "warnings": warnings,
            "used_as": "context_only",
            "requires_evidence_recheck": True,
            "search_rank": search_rank,
        }

    def recall(
        self,
        query: str,
        *,
        user_id: str,
        project_id: str | None = None,
        session_id: str | None = None,
        include_user_scope: bool = True,
        include_contested: bool = True,
        limit: int = 8,
        max_total_chars: int = 6000,
    ) -> dict[str, Any]:
        user = validate_identifier(user_id, "user_id")
        project = (
            validate_identifier(project_id, "project_id")
            if project_id is not None
            else None
        )
        session = (
            validate_identifier(session_id, "session_id")
            if session_id is not None
            else None
        )
        limit_value = _bounded_int(
            limit, field_name="limit", minimum=1, maximum=50
        )
        max_chars_value = _bounded_int(
            max_total_chars,
            field_name="max_total_chars",
            minimum=256,
            maximum=50000,
        )
        query_text = normalize_text(
            query, field_name="query", max_length=2000
        )
        now = utc_now()
        statuses = ["accepted", "contested"] if include_contested else ["accepted"]
        scope_clauses: list[str] = []
        scope_params: list[Any] = []
        if include_user_scope:
            scope_clauses.append("(m.scope='user' AND m.scope_id=?)")
            scope_params.append(user)
        if project is not None:
            scope_clauses.append("(m.scope='project' AND m.project_id=?)")
            scope_params.append(project)
        if session is not None:
            if project is not None:
                scope_clauses.append(
                    "(m.scope='session' AND m.scope_id=? "
                    "AND (m.project_id IS NULL OR m.project_id=?))"
                )
                scope_params.extend([session, project])
            else:
                scope_clauses.append(
                    "(m.scope='session' AND m.scope_id=? "
                    "AND m.project_id IS NULL)"
                )
                scope_params.append(session)
        base = {
            "schema_version": CONTEXT_PACK_SCHEMA_VERSION,
            "generated_at": now,
            "query": query_text,
            "request": {
                "user_id": user,
                "project_id": project,
                "session_id": session,
                "include_user_scope": bool(include_user_scope),
                "include_contested": bool(include_contested),
                "limit": limit_value,
                "max_total_chars": max_chars_value,
            },
            "policy": {
                "statuses": statuses,
                "memory_is_evidence": False,
                "requires_evidence_recheck": True,
            },
        }
        if not scope_clauses:
            return {
                **base,
                "items": [],
                "item_count": 0,
                "total_matches": 0,
                "omitted_count": 0,
                "truncated": False,
                "used_chars": 0,
                "warnings": ["no_recall_scope"],
            }

        where = [
            "m.owner_user_id=?",
            f"m.status IN ({', '.join('?' for _ in statuses)})",
            "(m.valid_from IS NULL OR m.valid_from='' OR m.valid_from<=?)",
            "(m.valid_to IS NULL OR m.valid_to='' OR m.valid_to>?)",
            f"({' OR '.join(scope_clauses)})",
        ]
        params: list[Any] = [user, *statuses, now, now, *scope_params]
        fts_expression = _fts_query(query_text)
        if fts_expression is not None:
            where.insert(0, "memory_fts MATCH ?")
            params.insert(0, fts_expression)
            from_sql = (
                "FROM memory_fts JOIN memory_items m "
                "ON m.memory_id=memory_fts.memory_id"
            )
            rank_sql = "bm25(memory_fts) AS search_rank"
            order_sql = "search_rank ASC, m.updated_at DESC"
        else:
            from_sql = "FROM memory_items m"
            rank_sql = "NULL AS search_rank"
            order_sql = "m.updated_at DESC"
        where_sql = " AND ".join(where)

        with self.store.read() as connection:
            total_row = connection.execute(
                f"SELECT COUNT(*) AS total {from_sql} WHERE {where_sql}",
                tuple(params),
            ).fetchone()
            total = int(total_row["total"] if total_row is not None else 0)
            rows = connection.execute(
                f"""
                SELECT m.*, {rank_sql}
                {from_sql}
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ?
                """,
                (*params, min(max(limit_value * 4, 32), 200)),
            ).fetchall()
            items: list[dict[str, Any]] = []
            used_chars = 0
            for row in rows:
                if len(items) >= limit_value:
                    break
                full_item = self.store.row_to_item(connection, row)
                assert full_item is not None
                rank = row["search_rank"]
                pack_item = self._context_item(
                    full_item,
                    search_rank=round(float(rank), 6) if rank is not None else None,
                )
                encoded_size = len(
                    json.dumps(
                        pack_item, ensure_ascii=False, separators=(",", ":")
                    )
                )
                if used_chars + encoded_size > max_chars_value:
                    break
                items.append(pack_item)
                used_chars += encoded_size
        omitted = max(0, total - len(items))
        warnings: list[str] = []
        if any(item["status"] == "contested" for item in items):
            warnings.append("contains_contested_memory")
        if omitted:
            warnings.append("context_pack_truncated")
        return {
            **base,
            "items": items,
            "item_count": len(items),
            "total_matches": total,
            "omitted_count": omitted,
            "truncated": omitted > 0,
            "used_chars": used_chars,
            "warnings": warnings,
        }

    def stats(self, *, user_id: str) -> dict[str, Any]:
        user = validate_identifier(user_id, "user_id")
        with self.store.read() as connection:
            rows = connection.execute(
                """
                SELECT status, memory_type, scope, COUNT(*) AS count
                FROM memory_items
                WHERE owner_user_id=?
                GROUP BY status, memory_type, scope
                ORDER BY status, memory_type, scope
                """,
                (user,),
            ).fetchall()
        return {
            "user_id": user,
            "groups": [dict(row) for row in rows],
            "total": sum(int(row["count"]) for row in rows),
        }
