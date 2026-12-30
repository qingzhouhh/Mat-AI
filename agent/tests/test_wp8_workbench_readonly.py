from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

import agent.api as api_module
from agent.api import app
from agent.artifacts import LocalArtifactStore
from agent.contracts import TaskContext
from agent.job_store import create_job, update_job
from agent.review_store import register_review
from agent.trace_store import ToolTraceStore


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_sqlite(directory: Path, stem: str) -> dict[str, tuple[int, str]]:
    return {
        path.name: (path.stat().st_size, _sha256(path))
        for path in sorted(directory.glob(f"{stem}*"))
        if path.is_file()
    }


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): (path.stat().st_size, _sha256(path))
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_missing_job_database_returns_503_without_creating_it(
    tmp_path: Path,
    monkeypatch,
) -> None:
    missing_db = tmp_path / "missing-jobs.db"
    monkeypatch.setattr(api_module, "JOBS_DB", missing_db)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get(
        "/v1/jobs/job_missing/workbench",
        headers={"X-User-Id": "alice"},
    )

    assert response.status_code == 503, response.text
    payload = response.json()
    assert payload["error_code"] == "job_store_unavailable"
    assert payload["detail"] == "job_store_unavailable"
    assert payload["retryable"] is True
    assert not missing_db.exists()
    assert not Path(str(missing_db) + "-wal").exists()
    assert not Path(str(missing_db) + "-shm").exists()


def test_corrupt_job_database_returns_503_without_creating_sidecars(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corrupt_db = tmp_path / "corrupt-jobs.db"
    corrupt_db.write_bytes(b"not a sqlite database")
    before = _snapshot_sqlite(tmp_path, "corrupt-jobs.db")
    monkeypatch.setattr(api_module, "JOBS_DB", corrupt_db)

    response = TestClient(app, raise_server_exceptions=False).get(
        "/v1/jobs/job_missing/workbench",
        headers={"X-User-Id": "alice"},
    )

    assert response.status_code == 503, response.text
    payload = response.json()
    assert payload["error_code"] == "job_store_unavailable"
    assert payload["retryable"] is True
    assert _snapshot_sqlite(tmp_path, "corrupt-jobs.db") == before
    assert not (tmp_path / "corrupt-jobs.db-shm").exists()
    assert not (tmp_path / "corrupt-jobs.db-wal").exists()


def test_corrupt_persisted_job_json_returns_500_without_touching_source(
    tmp_path: Path,
    monkeypatch,
) -> None:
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
    connection = sqlite3.connect(job_db)
    try:
        connection.execute(
            "UPDATE jobs SET result_json=? WHERE job_id=?",
            ("{broken", job_id),
        )
        connection.commit()
    finally:
        connection.close()
    before = _snapshot_sqlite(tmp_path, "jobs.db")
    monkeypatch.setattr(api_module, "JOBS_DB", job_db)

    response = TestClient(app, raise_server_exceptions=False).get(
        f"/v1/jobs/{job_id}/workbench",
        headers={"X-User-Id": "alice"},
    )

    assert response.status_code == 500, response.text
    payload = response.json()
    assert payload["error_code"] == "job_data_corrupt"
    assert payload["retryable"] is False
    assert "{broken" not in response.text
    assert _snapshot_sqlite(tmp_path, "jobs.db") == before
    assert not (tmp_path / "jobs.db-shm").exists()
    assert not (tmp_path / "jobs.db-wal").exists()


def test_workbench_reads_active_wal_without_touching_source_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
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

    writer = sqlite3.connect(job_db, isolation_level=None)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        result = {
            "status": "ok",
            "outcome_class": "success",
            "review_required": False,
            "summary": "visible from uncheckpointed WAL",
        }
        writer.execute(
            "UPDATE jobs SET status=?, progress=?, result_json=? WHERE job_id=?",
            ("succeeded", 1.0, json.dumps(result), job_id),
        )
        before = _snapshot_sqlite(tmp_path, "jobs.db")
        assert any(name.endswith("-wal") for name in before)

        monkeypatch.setattr(api_module, "JOBS_DB", job_db)
        monkeypatch.setattr(api_module, "WORKBENCH_ARTIFACT_ROOT", tmp_path / "no-artifacts")
        monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_DB", tmp_path / "no-reviews.db")
        monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_ROOT", tmp_path / "no-review-root")
        monkeypatch.setattr(
            api_module,
            "TRACE_STORE",
            ToolTraceStore(tmp_path / "no-trace.db"),
        )
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get(
            f"/v1/jobs/{job_id}/workbench",
            headers={"X-User-Id": "alice"},
        )
        after = _snapshot_sqlite(tmp_path, "jobs.db")
    finally:
        writer.close()

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["job"]["status"] == "succeeded"
    assert payload["result"]["summary"] == "visible from uncheckpointed WAL"
    assert before == after
    assert not (tmp_path / "no-artifacts").exists()
    assert not (tmp_path / "no-reviews.db").exists()
    assert not (tmp_path / "no-trace.db").exists()
    assert not (tmp_path / "no-review-root").exists()


def test_closed_readonly_get_creates_no_database_sidecars_or_tree_changes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = tmp_path / "project"
    artifact_root = project / "data" / "artifacts"
    job_db = tmp_path / "jobs.db"
    trace_db = tmp_path / "trace.db"
    review_db = tmp_path / "reviews.db"
    review_root = project / "data" / "reviews"

    context = TaskContext(
        user_id="alice",
        session_id="session",
        task_id="task",
        request_id="request",
    )
    created = create_job(
        context,
        "debug.echo",
        {"value": 1},
        db_path=job_db,
    )
    job_id = created["job"]["job_id"]

    source = tmp_path / "output.json"
    source.write_text('{"value": 1}', encoding="utf-8")
    artifact = LocalArtifactStore(artifact_root).register(
        source,
        artifact_type="job_output.json",
        producer="debug.echo",
        context=context,
        user_root=tmp_path,
        metadata={"job_id": job_id},
    )
    trace_id = "trace_readonly"
    ToolTraceStore(trace_db).record(
        trace_id=trace_id,
        user_id="alice",
        session_id="session",
        task_id="task",
        step_id=1,
        tool_name="echo",
        tool_version="1.0",
        attempt=1,
        max_attempts=1,
        started_at="2026-12-29T08:00:00+00:00",
        duration_ms=1.0,
        status="ok",
        outcome_class="success",
        error_code=None,
        error_class=None,
        retryable=False,
        retry_reason=None,
        fallback_tool=None,
        fallback_reason=None,
        confidence=None,
        review_required=False,
        input_hash="a" * 64,
        output_hash="b" * 64,
        result={"value": 1},
    )
    review = register_review(
        user_id="alice",
        job_id=job_id,
        operation="debug.echo",
        item_key="item",
        db_path=review_db,
    )
    update_job(job_id, status="running", progress=0.5, db_path=job_db)
    update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result={
            "status": "ok",
            "outcome_class": "success",
            "review_required": False,
            "artifact_ids": [artifact["artifact_id"]],
            "trace_id": trace_id,
            "review_ids": [review["review_id"]],
        },
        db_path=job_db,
    )

    before = {
        "job": _snapshot_sqlite(tmp_path, "jobs.db"),
        "trace": _snapshot_sqlite(tmp_path, "trace.db"),
        "reviews": _snapshot_sqlite(tmp_path, "reviews.db"),
        "artifacts": _snapshot_tree(artifact_root),
        "review_root": _snapshot_tree(review_root),
    }

    monkeypatch.setattr(api_module, "JOBS_DB", job_db)
    monkeypatch.setattr(api_module, "WORKBENCH_ARTIFACT_ROOT", artifact_root)
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_DB", review_db)
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_ROOT", project)
    monkeypatch.setattr(api_module, "TRACE_STORE", ToolTraceStore(trace_db))
    response = TestClient(app, raise_server_exceptions=False).get(
        f"/v1/jobs/{job_id}/workbench",
        headers={"X-User-Id": "alice"},
    )

    after = {
        "job": _snapshot_sqlite(tmp_path, "jobs.db"),
        "trace": _snapshot_sqlite(tmp_path, "trace.db"),
        "reviews": _snapshot_sqlite(tmp_path, "reviews.db"),
        "artifacts": _snapshot_tree(artifact_root),
        "review_root": _snapshot_tree(review_root),
    }
    assert response.status_code == 200, response.text
    assert before == after
    assert not (tmp_path / "jobs.db-shm").exists()
    assert not (tmp_path / "jobs.db-wal").exists()
    assert not (tmp_path / "trace.db-shm").exists()
    assert not (tmp_path / "trace.db-wal").exists()
    assert not (tmp_path / "reviews.db-shm").exists()
    assert not (tmp_path / "reviews.db-wal").exists()
