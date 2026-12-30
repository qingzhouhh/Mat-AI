from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import agent.api as api_module
from agent.api import app
from agent.trace_store import ToolTraceStore


def _record_tool(store: ToolTraceStore, *, trace_id: str, user_id: str) -> None:
    common = {
        "trace_id": trace_id,
        "user_id": user_id,
        "session_id": "session",
        "task_id": "task-not-job-id",
        "tool_name": "extract_curves",
        "tool_version": "1.2.3",
        "max_attempts": 2,
        "confidence": 0.75,
        "input_hash": "a" * 64,
        "output_hash": "b" * 64,
        "result": {
            "api_key": "result-secret-value-123456",
            "raw_path": "/root/private/raw.json",
            "curves": [[0, 1], [1, 2]],
        },
    }
    store.record(
        **common,
        step_id=1,
        attempt=1,
        started_at="2026-12-29T08:00:00+00:00",
        duration_ms=8.0,
        status="timeout",
        outcome_class="timeout",
        error_code="timeout",
        error_class="transport",
        retryable=True,
        retry_reason="timeout -> /root/private/cache.bin",
        fallback_tool=None,
        fallback_reason=None,
        review_required=True,
    )
    store.record(
        **common,
        step_id=1,
        attempt=2,
        started_at="2026-12-29T08:00:01+00:00",
        duration_ms=12.0,
        status="degraded",
        outcome_class="degraded",
        error_code=None,
        error_class=None,
        retryable=False,
        retry_reason=None,
        fallback_tool="opencv",
        fallback_reason="primary failed at /root/private/input.png",
        review_required=True,
    )


def _public_auth(monkeypatch) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "public")
    monkeypatch.setenv(
        "MATERIAL_AGENT_API_KEYS_JSON",
        json.dumps({
            "alice-token": {"user_id": "alice", "role": "user"},
            "bob-token": {"user_id": "bob", "role": "user"},
            "admin-token": {"user_id": "root-admin", "role": "admin"},
        }),
    )


def test_trace_api_is_readonly_bounded_and_sanitized(
    tmp_path: Path,
    monkeypatch,
) -> None:
    trace_db = tmp_path / "trace.db"
    store = ToolTraceStore(trace_db)
    _record_tool(store, trace_id="trace_alice", user_id="alice")
    store.record_model_trace({
        "trace_id": "trace_alice",
        "user_id": "alice",
        "model_id": "band-gap-model",
        "model_version": "2026.12",
        "data_version": "mp-snapshot",
        "latency_ms": 12.5,
        "status": "ok",
        "api_key": "model-secret-value-123456",
        "model_path": "/root/private/models/model.pt",
        "parameters": {"threshold": 0.1},
        "linked_tool_call": {"tool_name": "predict_property", "step_id": 1},
    })
    before = {
        path.name: path.read_bytes()
        for path in sorted(tmp_path.glob("trace.db*"))
        if path.is_file()
    }

    monkeypatch.setattr(api_module, "TRACE_STORE", store)
    _public_auth(monkeypatch)
    response = TestClient(app).get(
        "/v1/traces/trace_alice",
        headers={"Authorization": "Bearer alice-token"},
    )
    after = {
        path.name: path.read_bytes()
        for path in sorted(tmp_path.glob("trace.db*"))
        if path.is_file()
    }

    assert response.status_code == 200, response.text
    assert before == after
    payload = response.json()
    assert payload["trace_id"] == "trace_alice"
    assert payload["invocations_truncated"] is False
    assert payload["chain"]["step_count"] == 1
    assert payload["chain"]["invocation_count"] == 2
    step = payload["chain"]["steps"][0]
    assert step["attempts"] == 2
    assert step["retry_count"] == 1
    assert step["duration_ms"] == 20.0
    assert step["fallback_tool"] == "opencv"
    assert step["fallback_reasons"] == ["primary failed at <path:input.png>"]
    assert step["error_codes"] == ["timeout"]
    assert step["invocations"][0]["retry_reason"] == "timeout -> <path:cache.bin>"
    assert step["invocations"][0]["input_hash"] == "a" * 64
    assert step["invocations"][1]["output_hash"] == "b" * 64

    assert "result_json" not in payload["invocations"][0]
    model_trace = payload["model_trace"]
    assert model_trace["model_version"] == "2026.12"
    assert model_trace["data_version"] == "mp-snapshot"
    assert model_trace["parameters"] == {"threshold": 0.1}
    assert model_trace["linked_tool_call"]["tool_name"] == "predict_property"
    assert model_trace["api_key"] == "[REDACTED]"
    assert model_trace["model_path"] == "<path:model.pt>"

    text = response.text
    assert "result-secret-value-123456" not in text
    assert "model-secret-value-123456" not in text
    assert "/root/private" not in text


def test_trace_api_enforces_owner_and_admin_boundaries(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = ToolTraceStore(tmp_path / "trace.db")
    _record_tool(store, trace_id="trace_alice", user_id="alice")
    _record_tool(store, trace_id="trace_bob", user_id="bob")
    monkeypatch.setattr(api_module, "TRACE_STORE", store)
    _public_auth(monkeypatch)
    client = TestClient(app, raise_server_exceptions=False)

    own = client.get(
        "/v1/traces/trace_alice",
        headers={"Authorization": "Bearer alice-token"},
    )
    assert own.status_code == 200

    cross = client.get(
        "/v1/traces/trace_alice",
        headers={"Authorization": "Bearer bob-token"},
    )
    assert cross.status_code == 404
    assert cross.json()["detail"] == "trace_not_found"

    admin = client.get(
        "/v1/traces/trace_alice",
        headers={"Authorization": "Bearer admin-token"},
    )
    assert admin.status_code == 200
    assert admin.json()["chain"]["step_count"] == 1


def test_model_only_trace_is_visible_only_to_owner_or_admin(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = ToolTraceStore(tmp_path / "trace.db")
    store.record_model_trace({
        "trace_id": "trace_model_only",
        "user_id": "alice",
        "model_id": "band-gap-model",
        "status": "ok",
    })
    monkeypatch.setattr(api_module, "TRACE_STORE", store)
    _public_auth(monkeypatch)
    client = TestClient(app, raise_server_exceptions=False)

    owner = client.get(
        "/v1/traces/trace_model_only",
        headers={"Authorization": "Bearer alice-token"},
    )
    assert owner.status_code == 200
    assert owner.json()["invocations"] == []
    assert owner.json()["model_trace"]["model_id"] == "band-gap-model"

    other = client.get(
        "/v1/traces/trace_model_only",
        headers={"Authorization": "Bearer bob-token"},
    )
    assert other.status_code == 404

    admin = client.get(
        "/v1/traces/trace_model_only",
        headers={"Authorization": "Bearer admin-token"},
    )
    assert admin.status_code == 200


def test_missing_trace_database_is_not_created(tmp_path: Path, monkeypatch) -> None:
    missing = tmp_path / "missing-trace.db"
    monkeypatch.setattr(api_module, "TRACE_STORE", ToolTraceStore(missing))
    _public_auth(monkeypatch)
    response = TestClient(app, raise_server_exceptions=False).get(
        "/v1/traces/trace_missing",
        headers={"Authorization": "Bearer alice-token"},
    )
    assert response.status_code == 503
    assert response.json()["error_code"] == "trace_store_unavailable"
    assert not missing.exists()
    assert not list(tmp_path.glob("missing-trace.db*"))
