from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from agent.api import app
from agent.contracts import TaskContext
from agent.job_store import create_job, set_job_progress, update_job


def test_job_events_stream_emits_status_result_and_done() -> None:
    user_id = f"sse-{uuid.uuid4().hex[:12]}"
    created = create_job(
        TaskContext(
            user_id=user_id,
            session_id="sse",
            task_id="sse",
            request_id=f"req-{uuid.uuid4().hex}",
        ),
        "debug.echo",
        {"value": "stream"},
    )
    job_id = created["job"]["job_id"]
    update_job(
        job_id,
        status="running",
        progress=0.1,
        event_type="claimed",
    )
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result={"status": "ok", "answer": "stream complete"},
        event_type="completed",
    )
    with TestClient(app).stream(
        "GET",
        f"/v1/jobs/{job_id}/events",
        headers={"X-User-Id": user_id},
    ) as response:
        body = "".join(response.iter_text())
    assert response.status_code == 200
    assert "event: job_event" in body
    assert "event: status" in body
    assert "event: result" in body
    assert '"answer": "stream complete"' in body
    assert "event: done" in body


def test_job_events_stream_replays_durable_progress_stages() -> None:
    user_id = f"sse-progress-{uuid.uuid4().hex[:12]}"
    created = create_job(
        TaskContext(
            user_id=user_id,
            session_id="sse-progress",
            task_id="sse-progress",
            request_id=f"req-{uuid.uuid4().hex}",
        ),
        "debug.echo",
        {"value": "progress"},
    )
    job_id = created["job"]["job_id"]
    update_job(job_id, status="running", progress=0.05, event_type="claimed")
    set_job_progress(
        job_id,
        progress=0.25,
        checkpoint={"stage": "document_catalog", "detail": "catalog"},
        emit_event=True,
    )
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result={"status": "ok"},
        event_type="completed",
    )

    with TestClient(app).stream(
        "GET",
        f"/v1/jobs/{job_id}/events",
        headers={"X-User-Id": user_id},
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert "event: status" in body
    assert '"stage": "document_catalog"' in body
    assert body.count("event: status") >= 2
