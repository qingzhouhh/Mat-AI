#!/usr/bin/env python3
"""Run an isolated, deterministic Agent Memory prototype demonstration."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.memory import (  # noqa: E402
    MemoryService,
    MemorySource,
    MemoryValidationError,
)
from agent.memory.runtime import (  # noqa: E402
    MEMORY_DB_PATH_ENV,
    MEMORY_ENABLED_ENV,
    decide_runtime_memory_candidate,
    list_runtime_memory_review_queue,
    load_memory_context,
    merge_memory_context_prompt,
    submit_runtime_memory_candidate,
)


@contextmanager
def _runtime_memory_env(
    db_path: Path,
    *,
    enabled: bool = True,
) -> Iterator[None]:
    names = (MEMORY_ENABLED_ENV, MEMORY_DB_PATH_ENV)
    previous = {name: os.environ.get(name) for name in names}
    try:
        if enabled:
            os.environ[MEMORY_ENABLED_ENV] = "1"
            os.environ[MEMORY_DB_PATH_ENV] = str(db_path)
        else:
            os.environ.pop(MEMORY_ENABLED_ENV, None)
            os.environ.pop(MEMORY_DB_PATH_ENV, None)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _submit_and_admit(
    service: MemoryService,
    *,
    user_id: str,
    actor: str,
    admission_basis: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    submitted = service.submit_candidate(user_id=user_id, **kwargs)
    return service.admit(
        submitted["memory"]["memory_id"],
        user_id=user_id,
        actor=actor,
        decision="accepted",
        reason="demo admission",
        admission_basis=admission_basis,
    )


def run_demo(db_path: Path) -> dict[str, Any]:
    service = MemoryService(db_path)
    scenarios: list[dict[str, Any]] = []

    # 1. Explicit project rule survives a new session and stays project-scoped.
    user_a = "demo-alice"
    project_a = "project-llzo"
    rule = _submit_and_admit(
        service,
        user_id=user_a,
        actor=user_a,
        memory_type="procedural",
        scope="project",
        project_id=project_a,
        content="本项目统一采用实验测定的晶格参数，不使用未经验证的模型预测值。",
        subject="LLZO",
        predicate="lattice_parameter_policy",
        object="experimental_values_only",
        sources=[
            MemorySource("user_confirmed", "project-decision-001")
        ],
    )
    recalled = service.recall(
        "实验 晶格参数",
        user_id=user_a,
        project_id=project_a,
        session_id="new-session-002",
    )
    projects = {item["project_id"] for item in recalled["items"]}
    isolated = service.recall(
        "实验 晶格参数",
        user_id=user_a,
        project_id="project-other",
    )
    assert rule["status"] == "accepted"
    assert recalled["item_count"] == 1
    assert projects == {project_a}
    assert isolated["item_count"] == 0
    scenarios.append(
        {
            "name": "project_rule_recall_and_isolation",
            "status": "passed",
            "memory_id": rule["memory_id"],
            "recalled_status": recalled["items"][0]["status"],
            "source_refs": len(recalled["items"][0]["source_refs"]),
            "other_project_matches": isolated["item_count"],
        }
    )

    # 2. Conflicting literature values are retained and resolved explicitly.
    user_b = "demo-bob"
    project_b = "project-llzo-gap"
    first = _submit_and_admit(
        service,
        user_id=user_b,
        actor=user_b,
        memory_type="semantic",
        scope="project",
        project_id=project_b,
        content="论文 A 报道 LLZO 的计算带隙为 2.1 eV。",
        subject="LLZO",
        predicate="band_gap",
        object={"value": 2.1, "unit": "eV"},
        sources=[MemorySource("literature", "paper-a", locator="table-2")],
        confidence=0.8,
    )
    second = _submit_and_admit(
        service,
        user_id=user_b,
        actor=user_b,
        memory_type="semantic",
        scope="project",
        project_id=project_b,
        content="论文 B 报道 LLZO 的计算带隙为 2.5 eV。",
        subject="LLZO",
        predicate="band_gap",
        object={"value": 2.5, "unit": "eV"},
        sources=[MemorySource("literature", "paper-b", locator="section-3")],
        confidence=0.7,
    )
    conflict_pack = service.recall(
        "LLZO band_gap",
        user_id=user_b,
        project_id=project_b,
    )
    first_after_conflict = service.get(first["memory_id"], user_id=user_b)
    second_after_conflict = service.get(second["memory_id"], user_id=user_b)
    assert first_after_conflict["status"] == "contested"
    assert second_after_conflict["status"] == "contested"
    assert conflict_pack["item_count"] == 2
    assert {item["status"] for item in conflict_pack["items"]} == {"contested"}
    resolved = service.supersede(
        second["memory_id"],
        first["memory_id"],
        user_id=user_b,
        actor="reviewer-demo",
        reason="paper A is the selected value for this demonstration",
    )
    after_resolution = service.recall(
        "LLZO band_gap",
        user_id=user_b,
        project_id=project_b,
    )
    assert resolved["superseded"]["status"] == "superseded"
    assert resolved["selected"]["status"] == "accepted"
    assert resolved["conflict_resolved"] is True
    assert resolved["remaining_conflicts"] == []
    assert [item["memory_id"] for item in after_resolution["items"]] == [
        first["memory_id"]
    ]
    scenarios.append(
        {
            "name": "conflict_retained_then_superseded",
            "status": "passed",
            "before_resolution_statuses": ["contested", "contested"],
            "after_resolution_ids": [item["memory_id"] for item in after_resolution["items"]],
        }
    )

    # 3. A source-less model summary cannot be admitted.
    summary_candidate = service.submit_candidate(
        user_id=user_b,
        memory_type="semantic",
        scope="project",
        project_id=project_b,
        content="模型总结称 LLZO 带隙一定是 2.3 eV。",
        subject="LLZO",
        predicate="band_gap",
        object={"value": 2.3, "unit": "eV"},
        sources=[],
    )["memory"]
    blocked_code = ""
    try:
        service.admit(
            summary_candidate["memory_id"],
            user_id=user_b,
            actor="reviewer-demo",
            decision="accepted",
        )
    except MemoryValidationError as exc:
        blocked_code = exc.code
    assert blocked_code == "source_required"
    assert service.get(
        summary_candidate["memory_id"], user_id=user_b
    )["status"] == "candidate"
    scenarios.append(
        {
            "name": "source_less_summary_blocked",
            "status": "passed",
            "candidate_status": "candidate",
            "rejection_code": blocked_code,
        }
    )

    # 4. Revocation removes recall while preserving the audit record.
    revoked = service.revoke(
        rule["memory_id"],
        user_id=user_a,
        actor=user_a,
        reason="project rule no longer applies",
    )
    after_revoke = service.recall(
        "实验 晶格参数",
        user_id=user_a,
        project_id=project_a,
    )
    history = service.get(
        rule["memory_id"], user_id=user_a, include_events=True
    )
    assert revoked["status"] == "revoked"
    assert after_revoke["item_count"] == 0
    assert any(event["event_type"] == "revoked" for event in history["events"])
    scenarios.append(
        {
            "name": "revoke_and_audit",
            "status": "passed",
            "status_after_revoke": revoked["status"],
            "recall_matches": after_revoke["item_count"],
        }
    )

    # 5. Duplicate candidates merge sources instead of creating duplicates.
    duplicate_content = "记录一次 LLZO XRD 分析任务。"
    duplicate_results = [
        service.submit_candidate(
            user_id=user_a,
            memory_type="episodic",
            scope="project",
            project_id=project_a,
            content=duplicate_content,
            subject="LLZO",
            predicate="xrd_analysis",
            object="completed",
            sources=[MemorySource("trace", source_id)],
        )
        for source_id in ("trace-001", "artifact-001")
    ]
    assert duplicate_results[0]["created"] is True
    assert duplicate_results[1]["created"] is False
    assert duplicate_results[1]["merged_source_count"] == 1
    assert len(duplicate_results[1]["memory"]["source_refs"]) == 2
    duplicate_pack = service.recall(
        "LLZO XRD", user_id=user_a, project_id=project_a
    )
    matching = [
        item for item in duplicate_pack["items"]
        if item["content"] == duplicate_content
    ]
    # Candidate memories are not recallable; inspect through list-like duplicate lookup.
    assert matching == []
    review_queue = service.list_items(
        user_id=user_a,
        status="candidate",
        scope="project",
        project_id=project_a,
    )
    assert review_queue["item_count"] == 1
    duplicate_count = service.stats(user_id=user_a)["total"]
    assert duplicate_count == 2  # revoked rule + single deduplicated candidate
    scenarios.append(
        {
            "name": "duplicate_source_merge",
            "status": "passed",
            "candidate_not_recalled": True,
            "review_queue_items": review_queue["item_count"],
            "user_total_items": duplicate_count,
        }
    )

    # 6. Opt-in runtime integration keeps candidates out of context and only
    # injects an accepted, source-backed item as non-evidence context.
    with tempfile.TemporaryDirectory(prefix="mat-ai-memory-disabled-") as tmp:
        disabled_db = Path(tmp) / "disabled-memory.sqlite3"
        with _runtime_memory_env(disabled_db, enabled=False):
            disabled_context = load_memory_context(
                "LLZO bandgap", user_id="demo-carol"
            )
        assert disabled_context.status == "disabled"
        assert disabled_context.prompt == ""
        assert disabled_db.exists() is False

    user_c = "demo-carol"
    project_c = "project-opt-in"
    with _runtime_memory_env(db_path):
        submitted_candidate = submit_runtime_memory_candidate(
            user_id=user_c,
            memory_type="procedural",
            scope="project",
            project_id=project_c,
            content="Project rule: LLZO bandgap conclusions must cite an evidence source.",
            subject="LLZO",
            predicate="bandgap_citation_policy",
            object="cite_source",
            sources=[MemorySource("user_confirmed", "project-rule-006")],
        )
        memory_id = submitted_candidate["memory"]["memory_id"]
        before_review = load_memory_context(
            "LLZO bandgap",
            user_id=user_c,
            project_id=project_c,
        )
        queue_before = list_runtime_memory_review_queue(
            user_id=user_c,
            project_id=project_c,
        )
        accepted = decide_runtime_memory_candidate(
            memory_id,
            user_id=user_c,
            actor="human-reviewer-demo",
            decision="accepted",
            reason="explicit project rule review",
        )
        after_review = load_memory_context(
            "LLZO bandgap",
            user_id=user_c,
            project_id=project_c,
        )
        queue_after = list_runtime_memory_review_queue(
            user_id=user_c,
            project_id=project_c,
        )
        runtime_prompt = merge_memory_context_prompt(
            "LLZO bandgap",
            after_review.prompt,
        )
    assert before_review.audit["item_count"] == 0
    assert queue_before["item_count"] == 1
    assert accepted["status"] == "accepted"
    assert after_review.status == "ok"
    assert after_review.audit["item_count"] == 1
    assert after_review.audit["items"][0]["used_as"] == "context_only"
    assert after_review.audit["items"][0]["requires_evidence_recheck"] is True
    assert "content" not in after_review.audit["items"][0]
    assert queue_after["item_count"] == 0
    assert "memory_is_evidence=false" in runtime_prompt
    assert "used_as=context_only" in runtime_prompt
    assert runtime_prompt.rsplit("当前问题：", 1)[1].strip() == "LLZO bandgap"
    scenarios.append(
        {
            "name": "opt_in_worker_context_and_review_queue",
            "status": "passed",
            "candidate_recalled_before_review": before_review.audit["item_count"],
            "review_queue_before": queue_before["item_count"],
            "accepted_status": accepted["status"],
            "recalled_after_review": after_review.audit["item_count"],
            "used_as": after_review.audit["items"][0]["used_as"],
            "review_queue_after": queue_after["item_count"],
        }
    )

    return {
        "schema_version": "mat-ai/memory-demo/v1",
        "status": "passed",
        "database_mode": "explicit_path",
        "scenarios": scenarios,
        "boundaries": [
            "isolated SQLite Memory Service with opt-in Worker context integration",
            "disabled by default; no production database or default config is opened",
            "REST chat can pass an optional project_id; no dedicated Memory REST/MCP UI yet",
            "memory recall is context only and never substitutes for evidence",
            "candidate review is a Memory-side queue view, not a shared Review Store record",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.db is not None:
        report = run_demo(args.db.expanduser().resolve())
        report["database_mode"] = "explicit_path"
    else:
        with tempfile.TemporaryDirectory(prefix="mat-ai-memory-demo-") as tmp:
            report = run_demo(Path(tmp) / "memory.sqlite3")
            report["database_mode"] = "temporary_isolated"

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("Mat-AI Agent Memory 初版演示：通过")
        for scenario in report["scenarios"]:
            print(f"- {scenario['name']}: {scenario['status']}")
        print("边界：" + "；".join(report["boundaries"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
