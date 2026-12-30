from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import jsonschema
import pytest
from fastapi.testclient import TestClient

import agent.api as api_module
from agent.api import app
from agent.artifacts import LocalArtifactStore
from agent.contracts import TaskContext
from agent.job_store import create_job, update_job
from agent.review_revision import materialize_review_corrections
from agent.review_store import register_review
from agent.security import Identity
from agent.trace_store import ToolTraceStore


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "audit"
    / "wp8_1_1_workbench_20261229T083539Z"
    / "WP8_1_1_WORKBENCH_SCHEMA.json"
)


def _parent_document() -> dict:
    return {
        "status": "degraded",
        "coordinate_space": "pixel",
        "curves": [
            {
                "label": "curve_1",
                "coordinate_space": "pixel",
                "pixel_points": [[0.0, 100.0], [50.0, 80.0]],
            }
        ],
        "calibration": {"coordinate_space": "pixel"},
        "semantic_context": {"technique": "Generic"},
        "peak_analysis": [],
    }


@pytest.fixture()
def workbench_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    project = tmp_path / "project"
    uploads = project / "data" / "uploads"
    uploads.mkdir(parents=True)
    artifact_root = project / "data" / "artifacts"
    job_db = tmp_path / "jobs.db"
    trace_db = tmp_path / "trace.db"
    review_db = tmp_path / "reviews.db"

    context = TaskContext(
        user_id="alice",
        session_id="session-alice",
        task_id="task-alice",
        workflow_id="workflow_shared",
        request_id="request-alice",
    )
    created = create_job(
        context,
        "debug.echo",
        {
            "value": 1,
            "api_key": "api-key-1234567890abcdef",
            "file_path": "/root/private/input.png",
            "note": "Authorization: Bearer abcdefghijklmnop",
        },
        db_path=job_db,
    )
    job_id = created["job"]["job_id"]

    source = uploads / "result.json"
    source.write_text('{"value": 1}', encoding="utf-8")
    store = LocalArtifactStore(artifact_root)
    original = store.register(
        source,
        artifact_type="job_output.json",
        producer="debug.echo",
        context=context,
        user_root=project,
        metadata={"job_id": job_id, "filename": source.name},
    )

    # A task_id that equals workflow_id must never be treated as job_id.
    wrong_source = uploads / "workflow_lookalike.json"
    wrong_source.write_text('{"lookalike": true}', encoding="utf-8")
    wrong = store.register(
        wrong_source,
        artifact_type="job_output.json",
        producer="debug.echo",
        context=TaskContext(
            user_id="alice",
            session_id="session-wrong",
            task_id="workflow_shared",
            request_id="request-wrong",
        ),
        user_root=project,
    )

    # metadata.job_id matching a Job is still scoped to that Job's owner.
    bob_source = uploads / "bob.json"
    bob_source.write_text('{"bob": true}', encoding="utf-8")
    bob = store.register(
        bob_source,
        artifact_type="job_output.json",
        producer="debug.echo",
        context=TaskContext(
            user_id="bob",
            session_id="session-bob",
            task_id="task-bob",
            request_id="request-bob",
        ),
        user_root=project,
        metadata={"job_id": job_id, "filename": bob_source.name},
    )

    parent = uploads / "parent_extraction.json"
    parent.write_text(
        json.dumps(_parent_document(), ensure_ascii=False),
        encoding="utf-8",
    )
    review = register_review(
        user_id="alice",
        job_id=job_id,
        operation="debug.echo",
        item_key="item-1",
        display_name="smoke review",
        result_file=str(parent),
        reasons=["coordinate_space_needs_review"],
        caveat="坐标轴未标定 /root/private/review-note.txt",
        db_path=review_db,
    )
    revision = materialize_review_corrections(
        review,
        {"family": "XRD"},
        reviewer="alice",
        root=project,
    )

    trace_store = ToolTraceStore(trace_db)
    trace_id = "trace_workbench_contract"
    common = {
        "trace_id": trace_id,
        "user_id": "alice",
        "session_id": "session-alice",
        "task_id": "workflow_shared",
        "tool_name": "extract_curves",
        "tool_version": "1.0",
        "max_attempts": 2,
        "confidence": 0.8,
        "input_hash": "a" * 64,
        "output_hash": "b" * 64,
        "result": {"ignored": "raw point arrays are not returned"},
    }
    trace_store.record(
        **common,
        step_id=1,
        attempt=1,
        started_at="2026-12-29T08:00:00+00:00",
        duration_ms=10.0,
        status="timeout",
        outcome_class="timeout",
        error_code="timeout",
        error_class=None,
        retryable=True,
        retry_reason="timeout",
        fallback_tool=None,
        fallback_reason=None,
        review_required=True,
    )
    trace_store.record(
        **common,
        step_id=1,
        attempt=2,
        started_at="2026-12-29T08:00:01+00:00",
        duration_ms=20.0,
        status="degraded",
        outcome_class="degraded",
        error_code=None,
        error_class=None,
        retryable=False,
        retry_reason=None,
        fallback_tool="opencv",
        fallback_reason="primary_timeout",
        review_required=True,
    )
    trace_store.record(
        **common,
        step_id=2,
        attempt=1,
        started_at="2026-12-29T08:00:02+00:00",
        duration_ms=5.5,
        status="ok",
        outcome_class="success",
        error_code=None,
        error_class=None,
        retryable=False,
        retry_reason=None,
        fallback_tool=None,
        fallback_reason=None,
        review_required=False,
    )

    result = {
        "status": "degraded",
        "outcome_class": "degraded",
        "review_required": True,
        "summary": "检测到 1 条曲线；坐标轴未标定。",
        "trace_id": trace_id,
        "artifact_ids": [original["artifact_id"], "missing_artifact_1"],
        "artifacts": [{
            key: original[key]
            for key in (
                "artifact_id",
                "artifact_type",
                "producer",
                "status",
                "sha256",
                "coordinate_space",
                "units",
                "confidence",
                "caveats",
            )
        }],
        "review_ids": [review["review_id"]],
        "curves": [[0.0, 1.0], [1.0, 2.0]],
        "raw_path": "/root/private/raw-result.json",
        "api_key": "result-secret-value-123456",
        "research_readiness": {
            "level": "needs_review",
            "label": "需人工复核",
            "can_use_for": ["曲线数量"],
            "next_actions": ["复核横轴刻度"],
        },
    }
    update_job(job_id, status="running", progress=0.5, db_path=job_db)
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result=result,
        db_path=job_db,
    )

    monkeypatch.setattr(api_module, "JOBS_DB", job_db)
    monkeypatch.setattr(api_module, "WORKBENCH_ARTIFACT_ROOT", artifact_root)
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_DB", review_db)
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_ROOT", project)
    monkeypatch.setattr(api_module, "TRACE_STORE", trace_store)

    return {
        "client": TestClient(app, raise_server_exceptions=False),
        "job_id": job_id,
        "artifact_id": original["artifact_id"],
        "wrong_artifact_id": wrong["artifact_id"],
        "bob_artifact_id": bob["artifact_id"],
        "review_id": review["review_id"],
        "revision": revision,
        "trace_id": trace_id,
        "project": project,
        "tmp_path": tmp_path,
    }


def _validate_schema(payload: dict) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(
        schema,
        format_checker=jsonschema.FormatChecker(),
    )
    errors = sorted(validator.iter_errors(payload), key=lambda item: list(item.path))
    assert not errors, "\n".join(error.message for error in errors)


def test_workbench_aggregates_evidence_and_satisfies_v1_schema(
    workbench_fixture: dict,
) -> None:
    client = workbench_fixture["client"]
    job_id = workbench_fixture["job_id"]
    response = client.get(
        f"/v1/jobs/{job_id}/workbench?event_limit=2",
        headers={"X-User-Id": "alice"},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    _validate_schema(payload)
    assert payload["schema_version"] == "materials-agent/job-workbench/v1"
    assert payload["job"]["job_id"] == job_id
    assert payload["job"]["status"] == "succeeded"
    assert payload["job"]["error"] is None
    assert payload["job"]["input"]["summary"]["api_key"] == "[REDACTED]"
    assert payload["job"]["input"]["summary"]["file_path"] == "<path:input.png>"
    assert "Authorization: Bearer [REDACTED]" in payload["job"]["input"]["summary"]["note"]

    result = payload["result"]
    assert result["available"] is True
    assert result["status"] == "degraded"
    assert result["outcome_class"] == "degraded"
    assert result["review_required"] is True
    assert result["readiness"]["level"] == "needs_review"
    assert result["counts"] == {
        "artifact_ids": 2,
        "trace_ids": 1,
        "review_ids": 1,
    }
    assert "curves" in result["omitted_fields"]
    assert result["truncated"] is True
    assert "curves" not in result
    assert "raw_path" not in result

    events = payload["events"]
    assert events["status"] == "partial"
    assert events["returned"] == 2
    assert events["total"] >= 3
    assert events["truncated"] is True
    assert [item["event_id"] for item in events["items"]] == sorted(
        item["event_id"] for item in events["items"]
    )

    artifacts = payload["artifacts"]
    assert artifacts["status"] == "partial"
    artifacts_by_id = {
        item["artifact_id"]: item for item in artifacts["items"]
    }
    original = artifacts_by_id[workbench_fixture["artifact_id"]]
    assert original["availability"] == "available"
    assert original["association_source"] == "job_result"
    assert original["download_url"].startswith("/v1/artifacts/")
    assert "missing_artifact_1" in artifacts["missing_reference_ids"]
    revision_artifact = artifacts_by_id[workbench_fixture["revision"]["artifact_id"]]
    assert revision_artifact["association_source"] == "review_revision"
    assert revision_artifact["availability"] == "available"
    assert "artifact_owner_mismatch" in artifacts["warnings"]

    traces = payload["traces"]
    assert traces["status"] == "ok"
    trace = traces["items"][0]
    assert trace["trace_id"] == workbench_fixture["trace_id"]
    assert trace["availability"] == "available"
    assert trace["step_count"] == 2
    assert trace["invocation_count"] == 3
    assert trace["review_required"] is True
    assert trace["steps"][0]["attempts"] == 2
    assert trace["steps"][0]["fallback_tool"] == "opencv"
    assert trace["steps"][0]["retry_reasons"] == ["timeout"]

    reviews = payload["reviews"]
    assert reviews["status"] == "ok"
    review = reviews["items"][0]
    assert review["review_id"] == workbench_fixture["review_id"]
    assert review["revisions"][0]["revision_id"] == workbench_fixture["revision"]["revision_id"]
    assert review["revisions"][0]["availability"] == "available"

    assert payload["aggregation"]["complete"] is False
    assert payload["aggregation"]["unavailable_sections"] == []

    response_text = response.text
    assert str(workbench_fixture["tmp_path"]) not in response_text
    assert "/root/private/" not in response_text
    assert "api-key-1234567890abcdef" not in response_text
    assert "abcdefghijklmnop" not in response_text
    assert "result-secret-value-123456" not in response_text
    assert workbench_fixture["wrong_artifact_id"] not in response_text
    assert workbench_fixture["bob_artifact_id"] not in response_text
    assert '"user_id"' not in response_text


def test_workbench_uses_agent_answer_as_bounded_result_summary(
    tmp_path: Path,
) -> None:
    from agent.job_store import get_job
    from agent.workbench import JobWorkbenchReader

    job_db = tmp_path / "jobs.db"
    created = create_job(
        TaskContext(
            user_id="alice",
            session_id="session-answer",
            task_id="task-answer",
            request_id="request-answer",
        ),
        "agent.chat",
        {"message": "中科院硅酸盐所赵琳琳是做什么方向的"},
        db_path=job_db,
    )
    job_id = created["job"]["job_id"]
    answer = "这是用于验证工作台摘要长度的通用结果文本。" * 25
    update_job(job_id, status="running", progress=0.5, db_path=job_db)
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result={
            "status": "degraded",
            "outcome_class": "degraded",
            "answer": answer,
            "trace_id": "trace_answer_1",
            "large_raw_field": "x" * 600,
        },
        db_path=job_db,
    )
    job = get_job(job_id, db_path=job_db)
    assert job is not None

    payload = JobWorkbenchReader(
        job_db_path=job_db,
        artifact_root=tmp_path / "artifacts",
        trace_db_path=tmp_path / "trace.db",
        review_db_path=tmp_path / "reviews.db",
        review_root=tmp_path,
    ).build(job)

    _validate_schema(payload)
    result = payload["result"]
    assert result["summary"] == answer[:499] + "…"
    assert "answer" not in result["omitted_fields"]
    assert "large_raw_field" in result["omitted_fields"]
    assert result["trace_ids"] == ["trace_answer_1"]


def test_workbench_permissions_admin_scope_and_uniform_not_found(
    workbench_fixture: dict,
) -> None:
    client = workbench_fixture["client"]
    job_id = workbench_fixture["job_id"]

    forbidden = client.get(
        f"/v1/jobs/{job_id}/workbench",
        headers={"X-User-Id": "bob"},
    )
    missing = client.get(
        "/v1/jobs/job_missing/workbench",
        headers={"X-User-Id": "bob"},
    )
    assert forbidden.status_code == 404
    assert missing.status_code == 404
    assert forbidden.json()["detail"] == missing.json()["detail"] == "job_not_found"
    assert forbidden.json()["error_code"] == missing.json()["error_code"] == "job_not_found"
    assert forbidden.json()["retryable"] is False
    assert missing.json()["retryable"] is False

    with mock.patch.object(
        api_module,
        "_identity",
        return_value=Identity(user_id="admin-user", role="admin"),
    ):
        admin_response = client.get(
            f"/v1/jobs/{job_id}/workbench",
            headers={"X-User-Id": "admin-user"},
        )
    assert admin_response.status_code == 200
    payload = admin_response.json()
    assert payload["job"]["job_id"] == job_id
    artifact_ids = {item["artifact_id"] for item in payload["artifacts"]["items"]}
    assert workbench_fixture["artifact_id"] in artifact_ids
    assert workbench_fixture["bob_artifact_id"] not in artifact_ids
    assert workbench_fixture["wrong_artifact_id"] not in artifact_ids
    assert '"user_id"' not in admin_response.text


@pytest.mark.parametrize(
    "query",
    [
        "event_limit=0",
        "artifact_limit=101",
        "trace_limit=51",
        "review_limit=101",
        "event_limit=not-a-number",
    ],
)
def test_workbench_rejects_out_of_range_limits(
    workbench_fixture: dict,
    query: str,
) -> None:
    response = workbench_fixture["client"].get(
        f"/v1/jobs/{workbench_fixture['job_id']}/workbench?{query}",
        headers={"X-User-Id": "alice"},
    )

    assert response.status_code == 422
    payload = response.json()
    assert payload["error_code"] == "request_validation_failed"
    assert payload["retryable"] is False
    assert payload["errors"]


def test_workbench_isolates_corrupt_event_payload(tmp_path: Path) -> None:
    from agent.workbench import JobWorkbenchReader
    from agent.job_store import connect, get_job

    job_db = tmp_path / "jobs.db"
    created = create_job(
        TaskContext(
            user_id="alice",
            session_id="session",
            task_id="task",
            request_id="request",
        ),
        "debug.echo",
        {"value": 1},
        db_path=job_db,
    )
    job_id = created["job"]["job_id"]
    with connect(job_db) as connection:
        connection.execute(
            "UPDATE job_events SET payload_json=? WHERE job_id=?",
            ("{broken", job_id),
        )
        connection.commit()
    job = get_job(job_id, db_path=job_db)
    assert job is not None

    payload = JobWorkbenchReader(
        job_db_path=job_db,
        artifact_root=tmp_path / "missing-artifacts",
        trace_db_path=tmp_path / "missing-trace.db",
        review_db_path=tmp_path / "missing-reviews.db",
        review_root=tmp_path / "missing-review-root",
    ).build(job)

    _validate_schema(payload)
    assert payload["events"]["status"] == "partial"
    assert payload["events"]["items"][0]["payload"] == {"data_corrupt": True}
    assert "event_payload_corrupt" in payload["events"]["warnings"]
    assert payload["artifacts"]["status"] == "unavailable"
    assert payload["traces"]["status"] == "unavailable"
    assert payload["reviews"]["status"] == "unavailable"
    assert payload["aggregation"]["unavailable_sections"] == [
        "artifacts",
        "traces",
        "reviews",
    ]
    assert not (tmp_path / "missing-artifacts").exists()
    assert not (tmp_path / "missing-trace.db").exists()
    assert not (tmp_path / "missing-reviews.db").exists()


def test_workbench_model_only_trace_is_scoped_to_job_owner(tmp_path: Path) -> None:
    from agent.workbench import JobWorkbenchReader
    from agent.job_store import get_job

    job_db = tmp_path / "jobs.db"
    trace_db = tmp_path / "trace.db"
    created = create_job(
        TaskContext(
            user_id="alice",
            session_id="session",
            task_id="task",
            request_id="request",
        ),
        "debug.echo",
        {"value": 1},
        db_path=job_db,
    )
    job_id = created["job"]["job_id"]
    trace_store = ToolTraceStore(trace_db)
    for owner, trace_id in (
        ("alice", "trace_model_alice"),
        ("bob", "trace_model_bob"),
    ):
        trace_store.record_model_trace({
            "trace_id": trace_id,
            "user_id": owner,
            "model_id": "test-model",
            "task": "debug.echo",
            "status": "ok",
            "latency_ms": 12.5,
        })
    update_job(
        job_id,
        status="running",
        progress=0.5,
        db_path=job_db,
    )
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result={
            "status": "ok",
            "trace_ids": ["trace_model_alice", "trace_model_bob"],
        },
        db_path=job_db,
    )
    job = get_job(job_id, db_path=job_db)
    assert job is not None

    payload = JobWorkbenchReader(
        job_db_path=job_db,
        artifact_root=tmp_path / "missing-artifacts",
        trace_db_path=trace_db,
        review_db_path=tmp_path / "missing-reviews.db",
        review_root=tmp_path / "missing-review-root",
    ).build(job)

    traces = payload["traces"]
    assert traces["status"] == "partial"
    assert traces["items"][0]["trace_id"] == "trace_model_alice"
    assert traces["items"][0]["availability"] == "model_only"
    assert traces["items"][0]["duration_ms"] == 12.5
    assert traces["items"][1]["trace_id"] == "trace_model_bob"
    assert traces["items"][1]["availability"] == "not_found"
    assert "trace_reference_missing" in traces["warnings"]
