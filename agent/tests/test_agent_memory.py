from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agent.memory import (
    CONTEXT_PACK_SCHEMA_VERSION,
    LIST_SCHEMA_VERSION,
    STORE_SCHEMA_VERSION,
    MemoryNotFoundError,
    MemoryService,
    MemoryServiceError,
    MemorySource,
    MemoryValidationError,
)


ROOT = Path(__file__).resolve().parents[2]


def _service(tmp_path: Path) -> MemoryService:
    return MemoryService(tmp_path / "memory.sqlite3")


def _submit(
    service: MemoryService,
    *,
    user_id: str = "user-a",
    content: str,
    sources: list[MemorySource] | None = None,
    memory_type: str = "semantic",
    scope: str = "project",
    project_id: str | None = "project-a",
    session_id: str | None = None,
    subject: str = "LLZO",
    predicate: str = "note",
    object: Any = "value",
    **kwargs: Any,
) -> dict[str, Any]:
    return service.submit_candidate(
        user_id=user_id,
        memory_type=memory_type,
        scope=scope,
        project_id=project_id,
        session_id=session_id,
        content=content,
        subject=subject,
        predicate=predicate,
        object=object,
        sources=(
            [MemorySource("user_confirmed", f"confirm-{user_id}")]
            if sources is None
            else sources
        ),
        **kwargs,
    )


def _accept(
    service: MemoryService,
    *,
    user_id: str = "user-a",
    **kwargs: Any,
) -> dict[str, Any]:
    submitted = _submit(service, user_id=user_id, **kwargs)
    return service.admit(
        submitted["memory"]["memory_id"],
        user_id=user_id,
        actor=user_id,
        decision="accepted",
        reason="test admission",
    )


def test_source_is_required_for_admission_and_candidate_is_reviewable(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    candidate = _submit(
        service,
        content="缺少来源的模型总结。",
        sources=[],
    )["memory"]

    queue = service.list_items(
        user_id="user-a", status="candidate", project_id="project-a"
    )
    assert queue["item_count"] == 1
    assert queue["items"][0]["status"] == "candidate"

    with pytest.raises(MemoryValidationError) as exc_info:
        service.admit(
            candidate["memory_id"],
            user_id="user-a",
            actor="reviewer",
            decision="accepted",
        )
    assert exc_info.value.code == "source_required"
    assert (
        service.get(candidate["memory_id"], user_id="user-a")["status"]
        == "candidate"
    )
    assert (
        service.recall("模型总结", user_id="user-a", project_id="project-a")[
            "item_count"
        ]
        == 0
    )

    rejected = service.admit(
        candidate["memory_id"],
        user_id="user-a",
        actor="reviewer",
        decision="rejected",
        reason="no provenance",
    )
    assert rejected["status"] == "rejected"
    assert rejected["scientific_validity_status"] == "not_verified"


def test_user_confirmed_rule_recalls_across_sessions_without_claiming_truth(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    admitted = _accept(
        service,
        memory_type="procedural",
        content="本项目统一采用实验测定的晶格参数，不使用未经验证的模型预测值。",
        subject="LLZO",
        predicate="lattice_parameter_policy",
        object="experimental_values_only",
        sources=[MemorySource("user_confirmed", "project-decision-001")],
    )

    assert admitted["status"] == "accepted"
    assert admitted["admission_basis"] == "user_confirmed"
    assert admitted["scientific_validity_status"] == "not_verified"

    pack = service.recall(
        "实验 晶格参数",
        user_id="user-a",
        project_id="project-a",
        session_id="new-session-002",
    )
    assert pack["schema_version"] == CONTEXT_PACK_SCHEMA_VERSION
    assert pack["item_count"] == 1
    assert pack["policy"]["memory_is_evidence"] is False
    item = pack["items"][0]
    assert item["memory_id"] == admitted["memory_id"]
    assert item["used_as"] == "context_only"
    assert item["requires_evidence_recheck"] is True
    assert "scientific_validity_not_verified" in item["warnings"]
    assert len(item["source_refs"]) == 1
    json.dumps(pack, ensure_ascii=False)

    other_project = service.recall(
        "实验 晶格参数", user_id="user-a", project_id="project-b"
    )
    assert other_project["item_count"] == 0


def test_duplicate_candidates_merge_sources_including_hash_variants(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    first_source = MemorySource(
        "trace", "trace-001", locator="step-2", sha256="a" * 64
    )
    second_hash = MemorySource(
        "trace", "trace-001", locator="step-2", sha256="b" * 64
    )

    first = _submit(
        service,
        content="记录一次 LLZO XRD 分析。",
        scope="project",
        project_id="project-a",
        subject="LLZO",
        predicate="xrd_analysis",
        object="completed",
        sources=[first_source],
    )
    duplicate = _submit(
        service,
        content="记录一次 LLZO XRD 分析。",
        scope="project",
        project_id="project-a",
        subject="LLZO",
        predicate="xrd_analysis",
        object="completed",
        sources=[first_source],
    )
    hash_variant = _submit(
        service,
        content="记录一次 LLZO XRD 分析。",
        scope="project",
        project_id="project-a",
        subject="LLZO",
        predicate="xrd_analysis",
        object="completed",
        sources=[second_hash],
    )

    assert first["created"] is True
    assert duplicate["created"] is False
    assert duplicate["merged_source_count"] == 0
    assert hash_variant["created"] is False
    assert hash_variant["merged_source_count"] == 1
    assert len(hash_variant["memory"]["source_refs"]) == 2
    queue = service.list_items(
        user_id="user-a", scope="project", project_id="project-a"
    )
    assert queue["total_matches"] == 1


def test_incomplete_structured_identity_uses_content_for_dedup(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    first = _submit(
        service,
        memory_type="episodic",
        content="执行了 LLZO 的 XRD 分析。",
        subject="LLZO",
        predicate="",
        object="",
    )
    second = _submit(
        service,
        memory_type="episodic",
        content="记录了 LLZO 的失败计算。",
        subject="LLZO",
        predicate="",
        object="",
    )

    assert first["created"] is True
    assert second["created"] is True
    assert first["memory"]["memory_id"] != second["memory"]["memory_id"]
    assert (
        service.list_items(user_id="user-a", scope="project", project_id="project-a")[
            "total_matches"
        ]
        == 2
    )


def test_structured_object_values_remain_case_sensitive(tmp_path: Path) -> None:
    service = _service(tmp_path)
    cobalt = _submit(
        service,
        content="element formula record",
        subject="element",
        predicate="formula",
        object={"formula": "Co"},
    )
    carbon_monoxide = _submit(
        service,
        content="molecule formula record",
        subject="element",
        predicate="formula",
        object={"formula": "CO"},
    )

    assert cobalt["created"] is True
    assert carbon_monoxide["created"] is True
    assert cobalt["memory"]["memory_id"] != carbon_monoxide["memory"]["memory_id"]


def test_scope_and_validity_windows_are_enforced(tmp_path: Path) -> None:
    service = _service(tmp_path)
    _accept(
        service,
        memory_type="procedural",
        scope="user",
        project_id=None,
        content="user global policy zeta",
        subject="global-policy",
        predicate="rule",
        object="zeta",
    )
    _accept(
        service,
        scope="project",
        project_id="project-a",
        content="project alpha scope token",
        subject="alpha",
        predicate="note",
        object="a",
    )
    _accept(
        service,
        scope="project",
        project_id="project-b",
        content="project beta scope token",
        subject="beta",
        predicate="note",
        object="b",
    )
    _accept(
        service,
        scope="session",
        project_id="project-a",
        session_id="session-1",
        content="session alpha scope token",
        subject="session-alpha",
        predicate="note",
        object="s1",
    )
    _accept(
        service,
        scope="project",
        project_id="project-a",
        content="future token scheduled memory",
        subject="future",
        predicate="note",
        object="future",
        valid_from="2999-01-01T00:00:00Z",
    )
    _accept(
        service,
        scope="project",
        project_id="project-a",
        content="expired token historical memory",
        subject="expired",
        predicate="note",
        object="expired",
        valid_to="2000-01-01T00:00:00Z",
    )

    assert service.recall("project alpha", user_id="user-a", project_id="project-a")[
        "item_count"
    ] == 1
    assert service.recall("project alpha", user_id="user-a", project_id="project-b")[
        "item_count"
    ] == 0
    assert service.recall("user global policy", user_id="user-a", project_id="project-b")[
        "item_count"
    ] == 1
    assert service.recall(
        "user global policy",
        user_id="user-a",
        project_id="project-b",
        include_user_scope=False,
    )["item_count"] == 0
    assert service.recall(
        "session alpha",
        user_id="user-a",
        project_id="project-a",
        session_id="session-1",
    )["item_count"] == 1
    assert service.recall(
        "session alpha",
        user_id="user-a",
        project_id="project-b",
        session_id="session-1",
    )["item_count"] == 0
    assert service.recall(
        "session alpha", user_id="user-a", session_id="session-1"
    )["item_count"] == 0
    assert service.recall("future token", user_id="user-a", project_id="project-a")[
        "item_count"
    ] == 0
    assert service.recall("expired token", user_id="user-a", project_id="project-a")[
        "item_count"
    ] == 0


def test_conflicts_are_retained_and_resolved_sequentially(tmp_path: Path) -> None:
    service = _service(tmp_path)
    first = _accept(
        service,
        content="论文 A：LLZO band gap 为 2.1 eV。",
        subject="LLZO",
        predicate="band_gap",
        object={"value": 2.1, "unit": "eV"},
        sources=[MemorySource("literature", "paper-a")],
    )
    second = _accept(
        service,
        content="论文 B：LLZO band gap 为 2.5 eV。",
        subject="LLZO",
        predicate="band_gap",
        object={"value": 2.5, "unit": "eV"},
        sources=[MemorySource("literature", "paper-b")],
    )
    third = _accept(
        service,
        content="论文 C：LLZO band gap 为 3.0 eV。",
        subject="LLZO",
        predicate="band_gap",
        object={"value": 3.0, "unit": "eV"},
        sources=[MemorySource("literature", "paper-c")],
    )

    for item in (first, second, third):
        assert (
            service.get(item["memory_id"], user_id="user-a")["status"]
            == "contested"
        )
    pack = service.recall(
        "LLZO band gap", user_id="user-a", project_id="project-a"
    )
    assert pack["item_count"] == 3
    assert {item["status"] for item in pack["items"]} == {"contested"}
    assert "contains_contested_memory" in pack["warnings"]

    with pytest.raises(MemoryValidationError) as exc_info:
        service.admit(
            first["memory_id"],
            user_id="user-a",
            actor="reviewer",
            decision="accepted",
        )
    assert exc_info.value.code == "conflict_resolution_required"

    partial = service.supersede(
        second["memory_id"],
        first["memory_id"],
        user_id="user-a",
        actor="reviewer",
        reason="prefer paper A over paper B",
    )
    assert partial["superseded"]["status"] == "superseded"
    assert partial["selected"]["status"] == "contested"
    assert partial["conflict_resolved"] is False
    assert partial["remaining_conflicts"] == [third["memory_id"]]

    resolved = service.supersede(
        third["memory_id"],
        first["memory_id"],
        user_id="user-a",
        actor="reviewer",
        reason="prefer paper A over paper C",
    )
    assert resolved["conflict_resolved"] is True
    assert resolved["remaining_conflicts"] == []
    assert resolved["selected"]["status"] == "accepted"
    final_pack = service.recall(
        "LLZO band gap", user_id="user-a", project_id="project-a"
    )
    assert [item["memory_id"] for item in final_pack["items"]] == [
        first["memory_id"]
    ]
    history = service.get(
        first["memory_id"], user_id="user-a", include_history=True, include_events=True
    )
    relation_types = {item["relation_type"] for item in history["relations"]}
    assert {"conflicts_with", "supersedes"}.issubset(relation_types)
    event_types = {item["event_type"] for item in history["events"]}
    assert {"marked_contested", "supersedes"}.issubset(event_types)


def test_revoking_one_conflict_clears_remaining_memory_with_audit(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    first = _accept(
        service,
        content="first value",
        subject="LLZO",
        predicate="band_gap",
        object=2.1,
        sources=[MemorySource("literature", "first")],
    )
    second = _accept(
        service,
        content="second value",
        subject="LLZO",
        predicate="band_gap",
        object=2.5,
        sources=[MemorySource("literature", "second")],
    )

    revoked = service.revoke(
        second["memory_id"],
        user_id="user-a",
        actor="reviewer",
        reason="paper retracted",
    )
    assert revoked["status"] == "revoked"
    assert revoked["cleared_conflicts"] == [first["memory_id"]]
    assert (
        service.get(first["memory_id"], user_id="user-a")["status"]
        == "accepted"
    )
    cleared_history = service.get(
        first["memory_id"], user_id="user-a", include_events=True
    )
    assert any(
        event["event_type"] == "conflict_cleared"
        for event in cleared_history["events"]
    )
    revoked_history = service.get(
        second["memory_id"], user_id="user-a", include_events=True
    )
    assert any(event["event_type"] == "revoked" for event in revoked_history["events"])
    assert [item["memory_id"] for item in service.recall(
        "value", user_id="user-a", project_id="project-a"
    )["items"]] == [first["memory_id"]]
    assert service.revoke(
        second["memory_id"],
        user_id="user-a",
        actor="reviewer",
        reason="idempotent repeat",
    )["cleared_conflicts"] == []


def test_revision_appends_history_updates_fts_and_preserves_sources(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    admitted = _accept(
        service,
        content="旧检索词 alpha",
        subject="LLZO",
        predicate="note",
        object={"revision": 1},
        sources=[MemorySource("literature", "paper-1", locator="table-1")],
    )
    revised = service.revise(
        admitted["memory_id"],
        user_id="user-a",
        actor="user-a",
        reason="correct the note",
        content="新检索词 beta",
    )

    assert revised["version"] == 2
    assert revised["content"] == "新检索词 beta"
    assert len(revised["source_refs"]) == 1
    assert service.recall(
        "旧检索词", user_id="user-a", project_id="project-a"
    )["item_count"] == 0
    assert service.recall(
        "新检索词", user_id="user-a", project_id="project-a"
    )["item_count"] == 1

    history = service.get(
        admitted["memory_id"], user_id="user-a", include_history=True, include_events=True
    )
    assert len(history["revisions"]) == 2
    assert history["revisions"][0]["content"] == "旧检索词 alpha"
    assert history["revisions"][1]["content"] == "新检索词 beta"
    assert any(event["event_type"] == "revised" for event in history["events"])

    with pytest.raises(MemoryValidationError) as exc_info:
        service.revise(
            admitted["memory_id"],
            user_id="user-a",
            actor="user-a",
            reason="remove provenance",
            sources=[],
        )
    assert exc_info.value.code == "source_required"
    assert service.get(admitted["memory_id"], user_id="user-a")["version"] == 2


def test_context_pack_respects_limit_and_character_budget(tmp_path: Path) -> None:
    service = _service(tmp_path)
    for index in range(3):
        _accept(
            service,
            content=f"budget token memory {index}",
            subject=f"budget-{index}",
            predicate="note",
            object={"index": index},
        )

    limited = service.recall(
        "budget token", user_id="user-a", project_id="project-a", limit=2
    )
    assert limited["item_count"] == 2
    assert limited["total_matches"] == 3
    assert limited["omitted_count"] == 1
    assert limited["truncated"] is True
    assert "context_pack_truncated" in limited["warnings"]

    tiny = service.recall(
        "budget token",
        user_id="user-a",
        project_id="project-a",
        max_total_chars=256,
    )
    assert tiny["item_count"] == 0
    assert tiny["omitted_count"] == 3
    assert tiny["used_chars"] == 0

    full = service.recall(
        "budget token",
        user_id="user-a",
        project_id="project-a",
        max_total_chars=50000,
    )
    assert full["item_count"] == 3
    assert full["omitted_count"] == 0
    assert full["truncated"] is False

    with pytest.raises(MemoryValidationError) as exc_info:
        service.recall(
            "budget token",
            user_id="user-a",
            project_id="project-a",
            max_total_chars=100,
        )
    assert exc_info.value.code == "invalid_max_total_chars"


def test_list_items_filters_review_queue_and_validates_scope(tmp_path: Path) -> None:
    service = _service(tmp_path)
    first_candidate = _submit(
        service,
        content="candidate one",
        subject="one",
        predicate="note",
        object=1,
    )["memory"]
    second_candidate = _submit(
        service,
        content="candidate two",
        subject="two",
        predicate="note",
        object=2,
    )["memory"]
    _accept(
        service,
        memory_type="procedural",
        scope="user",
        project_id=None,
        content="user rule",
        subject="user-rule",
        predicate="rule",
        object="yes",
    )

    page = service.list_items(
        user_id="user-a",
        status="candidate",
        scope="project",
        project_id="project-a",
        limit=1,
        offset=1,
    )
    assert page["schema_version"] == LIST_SCHEMA_VERSION
    assert page["total_matches"] == 2
    assert page["item_count"] == 1
    assert page["omitted_count"] == 0
    assert page["filters"]["scope"] == "project"
    assert page["items"][0]["memory_id"] in {
        first_candidate["memory_id"], second_candidate["memory_id"]
    }

    user_scope = service.list_items(user_id="user-a", scope="user")
    assert user_scope["item_count"] == 1
    assert user_scope["items"][0]["scope"] == "user"
    assert service.list_items(user_id="user-b")["total_matches"] == 0

    for kwargs, expected_code in (
        ({"scope": "project"}, "project_id_required"),
        ({"scope": "session"}, "session_id_required"),
        (
            {"scope": "user", "project_id": "project-a"},
            "invalid_user_scope_filter",
        ),
        ({"status": "unknown"}, "invalid_status"),
    ):
        with pytest.raises(MemoryValidationError) as exc_info:
            service.list_items(user_id="user-a", **kwargs)
        assert exc_info.value.code == expected_code


def test_cross_user_operations_fail_closed_without_side_effects(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    admitted = _accept(service, content="private memory", subject="private", object=1)

    with pytest.raises(MemoryNotFoundError):
        service.get(admitted["memory_id"], user_id="user-b")
    with pytest.raises(MemoryNotFoundError):
        service.admit(
            admitted["memory_id"],
            user_id="user-b",
            actor="user-b",
            decision="rejected",
        )
    with pytest.raises(MemoryNotFoundError):
        service.revise(
            admitted["memory_id"],
            user_id="user-b",
            actor="user-b",
            reason="unauthorized",
            content="changed",
        )
    with pytest.raises(MemoryNotFoundError):
        service.revoke(
            admitted["memory_id"],
            user_id="user-b",
            actor="user-b",
            reason="unauthorized",
        )
    assert service.get(admitted["memory_id"], user_id="user-a")["content"] == "private memory"
    assert service.recall("private", user_id="user-b", project_id="project-a")[
        "item_count"
    ] == 0
    assert service.list_items(user_id="user-b")["total_matches"] == 0

    with pytest.raises(MemoryNotFoundError):
        service.get("mem_missing", user_id="user-a")
    with pytest.raises(MemoryValidationError) as exc_info:
        service.list_items(user_id="invalid user")
    assert exc_info.value.code == "invalid_user_id"


def test_store_refuses_unsafe_in_memory_foreign_and_mismatched_databases(
    tmp_path: Path,
) -> None:
    for invalid_path in ("", ":memory:"):
        with pytest.raises(MemoryValidationError) as exc_info:
            MemoryService(invalid_path)
        assert exc_info.value.code == "invalid_db_path"

    foreign = tmp_path / "foreign.sqlite3"
    connection = sqlite3.connect(foreign)
    connection.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY)")
    connection.commit()
    connection.close()
    with pytest.raises(MemoryServiceError) as exc_info:
        MemoryService(foreign)
    assert exc_info.value.code == "foreign_database"
    connection = sqlite3.connect(foreign)
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    connection.close()
    assert tables == {"jobs"}

    mismatched = tmp_path / "mismatched.sqlite3"
    connection = sqlite3.connect(mismatched)
    connection.execute(
        "CREATE TABLE memory_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "INSERT INTO memory_meta(key, value) VALUES('schema_version', ?)",
        ("mat-ai/agent-memory-store/v999",),
    )
    connection.commit()
    connection.close()
    with pytest.raises(MemoryServiceError) as exc_info:
        MemoryService(mismatched)
    assert exc_info.value.code == "unsupported_schema_version"

    fresh = tmp_path / "nested" / "memory.sqlite3"
    service = MemoryService(fresh)
    assert fresh.is_file()
    connection = sqlite3.connect(fresh)
    stored_version = connection.execute(
        "SELECT value FROM memory_meta WHERE key='schema_version'"
    ).fetchone()[0]
    connection.close()
    assert stored_version == STORE_SCHEMA_VERSION
    assert service.stats(user_id="user-a")["total"] == 0


def test_input_and_source_contract_validation(tmp_path: Path) -> None:
    service = _service(tmp_path)

    for factory, expected_code in (
        (lambda: MemorySource("unknown", "id"), "invalid_source_type"),
        (lambda: MemorySource("trace", ""), "invalid_source_id"),
        (lambda: MemorySource("trace", "id", sha256="bad"), "invalid_source_sha256"),
    ):
        with pytest.raises(MemoryValidationError) as exc_info:
            factory()
        assert exc_info.value.code == expected_code

    source = MemorySource("trace", "id", sha256="A" * 64)
    assert source.sha256 == "a" * 64

    invalid_calls = (
        lambda: _submit(service, content="x", scope="project", project_id=None),
        lambda: _submit(
            service, content="x", scope="user", project_id="project-a"
        ),
        lambda: _submit(service, content="x", scope="session", session_id=None),
        lambda: _submit(service, content="", scope="project"),
        lambda: _submit(service, content="x", memory_type="working"),
        lambda: _submit(service, content="x", confidence=1.2),
        lambda: _submit(service, content="x", sensitivity="secret"),
        lambda: _submit(service, content="x", object={"bad": {1, 2}}),
        lambda: _submit(service, content="x", sources=5),
        lambda: _submit(
            service,
            content="x",
            valid_from="2026-02-01T00:00:00Z",
            valid_to="2026-01-01T00:00:00Z",
        ),
    )
    expected_codes = (
        "project_id_required",
        "user_scope_project_forbidden",
        "session_id_required",
        "content_required",
        "invalid_memory_type",
        "invalid_confidence",
        "invalid_sensitivity",
        "invalid_object",
        "invalid_sources",
        "invalid_validity_window",
    )
    for call, expected_code in zip(invalid_calls, expected_codes, strict=True):
        with pytest.raises(MemoryValidationError) as exc_info:
            call()
        assert exc_info.value.code == expected_code

    with pytest.raises(MemoryValidationError) as exc_info:
        service.recall(
            "x", user_id="user-a", project_id="project-a", limit="not-an-int"
        )
    assert exc_info.value.code == "invalid_limit"


def test_memory_demo_script_runs_in_temporary_isolated_database() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/demo_memory.py", "--json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)
    assert report["schema_version"] == "mat-ai/memory-demo/v1"
    assert report["status"] == "passed"
    assert report["database_mode"] == "temporary_isolated"
    assert len(report["scenarios"]) == 6
    assert all(item["status"] == "passed" for item in report["scenarios"])
    assert any(
        item["name"] == "opt_in_worker_context_and_review_queue"
        for item in report["scenarios"]
    )
