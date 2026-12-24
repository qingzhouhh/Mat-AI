from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from agent.api import app
from agent.contracts import TaskContext
from agent.job_store import (
    append_job_answer_delta,
    create_job,
    job_events,
    set_job_progress,
    update_job,
)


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


def test_job_events_stream_replays_answer_delta_before_result() -> None:
    user_id = f"sse-delta-{uuid.uuid4().hex[:12]}"
    created = create_job(
        TaskContext(
            user_id=user_id,
            session_id="sse-delta",
            task_id="sse-delta",
            request_id=f"req-{uuid.uuid4().hex}",
        ),
        "agent.chat",
        {"message": "stream answer"},
    )
    job_id = created["job"]["job_id"]
    update_job(job_id, status="running", progress=0.2, event_type="claimed")
    append_job_answer_delta(
        job_id,
        delta="先输出这一段",
        sequence=1,
    )
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result={"status": "ok", "answer": "先输出这一段，再给出结论"},
        event_type="completed",
    )

    with TestClient(app).stream(
        "GET",
        f"/v1/jobs/{job_id}/events",
        headers={"X-User-Id": user_id},
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert "event: answer_delta" in body
    assert '"delta": "先输出这一段"' in body
    assert body.index("event: answer_delta") < body.index("event: result")
    assert "event: done" in body


def test_job_events_can_read_only_new_events() -> None:
    user_id = f"sse-cursor-{uuid.uuid4().hex[:12]}"
    created = create_job(
        TaskContext(
            user_id=user_id,
            session_id="sse-cursor",
            task_id="sse-cursor",
            request_id=f"req-{uuid.uuid4().hex}",
        ),
        "agent.chat",
        {"message": "cursor"},
    )
    job_id = created["job"]["job_id"]
    update_job(job_id, status="running", progress=0.1, event_type="claimed")
    append_job_answer_delta(
        job_id,
        delta="第一段",
        sequence=1,
    )
    all_events = job_events(job_id)
    cursor = all_events[-1]["event_id"]
    append_job_answer_delta(
        job_id,
        delta="第二段",
        sequence=2,
    )

    newer = job_events(job_id, after_event_id=cursor)

    assert newer
    assert all(event["event_id"] > cursor for event in newer)
    assert [event["event_type"] for event in newer] == ["answer_delta"]
    assert newer[0]["payload_json"]["delta"] == "第二段"


def test_sse_after_event_id_skips_replayed_delta() -> None:
    user_id = f"sse-skip-{uuid.uuid4().hex[:12]}"
    created = create_job(
        TaskContext(
            user_id=user_id,
            session_id="sse-skip",
            task_id="sse-skip",
            request_id=f"req-{uuid.uuid4().hex}",
        ),
        "agent.chat",
        {"message": "cursor"},
    )
    job_id = created["job"]["job_id"]
    update_job(job_id, status="running", progress=0.1, event_type="claimed")
    append_job_answer_delta(
        job_id,
        delta="不应再次发送",
        sequence=1,
    )
    cursor = job_events(job_id)[-1]["event_id"]
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result={"status": "ok", "answer": "最终答案"},
        event_type="completed",
    )

    with TestClient(app).stream(
        "GET",
        f"/v1/jobs/{job_id}/events?after_event_id={cursor}",
        headers={"X-User-Id": user_id},
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert "event: answer_delta" not in body
    assert "不应再次发送" not in body
    assert "event: result" in body
