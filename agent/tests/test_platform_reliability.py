from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent import api, retention
from agent.secret_safety import (
    REDACTED,
    iter_secret_findings,
    redact_text,
    sanitize_value,
    scan_text_for_secrets,
)
from agent.service_queue import (
    ServiceQueueTimeout,
    queue_summary,
    service_slot,
)
from agent.trace_store import ToolTraceStore


FAKE_PROJECT_SECRET = "mp-unit-test-secret-7Hq2Zx9K"
FAKE_BEARER = "unit-bearer-token-4Nw8Pr2S"
FAKE_PASSWORD = "unit-url-password-9Tf3Lm6Q"


def test_secret_redaction_covers_env_bearer_url_and_structured_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", FAKE_PROJECT_SECRET)

    raw = (
        f"connected {FAKE_PROJECT_SECRET}; "
        f"Authorization: Bearer {FAKE_BEARER}; "
        f"postgres://researcher:{FAKE_PASSWORD}@db.example.test/material"
    )
    redacted = redact_text(raw)
    assert FAKE_PROJECT_SECRET not in redacted
    assert FAKE_BEARER not in redacted
    assert FAKE_PASSWORD not in redacted
    assert f"Bearer {REDACTED}" in redacted
    assert f"researcher:{REDACTED}@" in redacted

    structured = sanitize_value({
        "api_key": FAKE_PROJECT_SECRET,
        "nested": {"Authorization": f"Bearer {FAKE_BEARER}"},
        "message": raw,
    })
    serialized = json.dumps(structured, ensure_ascii=False)
    for secret in (FAKE_PROJECT_SECRET, FAKE_BEARER, FAKE_PASSWORD):
        assert secret not in serialized
    assert structured["api_key"] == REDACTED


def test_secret_scanner_reports_locations_without_echoing_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", FAKE_PROJECT_SECRET)
    source = tmp_path / "token.txt"
    source.write_text(f"MATERIALS_PROJECT_API_KEY={FAKE_PROJECT_SECRET}\n", encoding="utf-8")

    findings = list(iter_secret_findings([tmp_path]))
    direct = scan_text_for_secrets(source.read_text(encoding="utf-8"), known_values=[FAKE_PROJECT_SECRET])

    assert any(item["kind"] == "configured_secret_value" for item in findings)
    assert any(item["kind"] == "configured_secret_value" for item in direct)
    assert FAKE_PROJECT_SECRET not in json.dumps(findings, ensure_ascii=False)
    assert FAKE_PROJECT_SECRET not in json.dumps(direct, ensure_ascii=False)


def test_trace_persistence_and_summary_are_redacted_and_quantified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", FAKE_PROJECT_SECRET)
    store = ToolTraceStore(tmp_path / "trace.db")
    now = datetime.now(timezone.utc).isoformat()

    def record(
        *,
        step_id: int,
        duration_ms: float,
        status: str,
        outcome_class: str,
        review_required: bool,
        result: dict,
    ) -> None:
        store.record(
            trace_id="trace_reliability",
            user_id="researcher",
            session_id="session",
            task_id="task",
            step_id=step_id,
            tool_name="extract_curves",
            tool_version="1.0",
            attempt=1,
            max_attempts=2,
            started_at=now,
            duration_ms=duration_ms,
            status=status,
            outcome_class=outcome_class,
            error_code="internal_failure" if status == "error" else None,
            error_class="internal_failure" if status == "error" else None,
            retryable=status == "error",
            retry_reason=None,
            fallback_tool=None,
            fallback_reason=None,
            confidence=0.8,
            review_required=review_required,
            input_hash="input",
            output_hash="output",
            result=result,
        )

    record(
        step_id=1,
        duration_ms=10.0,
        status="ok",
        outcome_class="success",
        review_required=False,
        result={"message": f"token {FAKE_PROJECT_SECRET}", "cache_hit": False},
    )
    record(
        step_id=2,
        duration_ms=20.0,
        status="ok",
        outcome_class="degraded",
        review_required=True,
        result={"semantic_context": {"cache_hit": True}},
    )
    record(
        step_id=3,
        duration_ms=100.0,
        status="error",
        outcome_class="internal_failure",
        review_required=False,
        result={"error": "failed"},
    )

    trace = store.get_trace("trace_reliability")
    assert FAKE_PROJECT_SECRET not in json.dumps(trace, ensure_ascii=False)
    summary = store.summary(since_hours=24.0, user_id="researcher")["overall"]
    assert summary["invocations"] == 3
    assert summary["duration_ms_p50"] == 20.0
    assert summary["duration_ms_p95"] == 100.0
    assert summary["degraded_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["review_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["cache_hit_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["retry_count"] == 0


def test_shared_service_queue_enforces_slots_timeout_and_timings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_SERVICE_QUEUE_ROOT", str(tmp_path / "queues"))
    monkeypatch.setenv("MATERIAL_AGENT_SERVICE_QUEUE_DB", str(tmp_path / "queue.db"))
    monkeypatch.setenv("MATERIAL_AGENT_OCR_SLOTS", "1")

    with service_slot("ocr", request_id="first"):
        with pytest.raises(ServiceQueueTimeout) as raised:
            with service_slot("ocr", timeout_seconds=0.05, request_id="blocked"):
                pass
    assert raised.value.service == "ocr"
    assert raised.value.capacity == 1

    for index in range(3):
        with service_slot("ocr", request_id=f"ok-{index}"):
            time.sleep(0.002)

    summary = queue_summary(since_hours=24.0)
    service = summary["services"]["ocr"]
    assert service["events"] == 5
    assert service["slots"] == 1
    assert service["queue_timeout_count"] == 1
    assert service["queue_timeout_rate"] == pytest.approx(0.2)
    assert service["wait_ms_p50"] is not None
    assert service["wait_ms_p95"] is not None
    assert service["run_ms_p50"] is not None
    assert service["run_ms_p95"] is not None

    with pytest.raises(ValueError, match="unknown service queue"):
        with service_slot("not-a-service"):
            pass


def test_retention_planner_is_whitelisted_age_gated_and_byte_capped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(retention, "ROOT", tmp_path)
    protected = tmp_path / "data" / "jobs"
    protected.mkdir(parents=True)
    monkeypatch.setattr(retention, "PROTECTED_ROOTS", {protected.resolve()})

    cache = tmp_path / "data" / "matcurvs_outputs"
    cache.mkdir(parents=True)
    now = datetime.now(timezone.utc) + timedelta(days=1)
    old_paths = []
    for index, age_days in enumerate((30, 20, 10)):
        path = cache / f"old_{index}.bin"
        path.write_bytes(b"x" * 4)
        timestamp = (now - timedelta(days=age_days)).timestamp()
        os.utime(path, (timestamp, timestamp))
        old_paths.append(path)
    recent = cache / "recent.bin"
    recent.write_bytes(b"x" * 4)
    timestamp = (now - timedelta(days=2)).timestamp()
    os.utime(recent, (timestamp, timestamp))
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    (cache / "outside-link.bin").symlink_to(outside)

    with pytest.raises(ValueError, match=">= 7"):
        retention.plan_file_cleanup(cache, older_than_days=6, now=now)
    with pytest.raises(ValueError, match="protected root"):
        retention.plan_file_cleanup(protected, older_than_days=7, now=now)

    plan = retention.plan_file_cleanup(
        cache,
        older_than_days=7,
        now=now,
        max_delete_bytes=8,
    )
    assert plan["candidate_count"] == 3
    assert plan["selected_count"] == 2
    assert plan["selected_bytes"] == 8
    assert plan["skipped_by_cap"] == 1
    assert [Path(item["path"]).name for item in plan["files"]] == [
        "old_0.bin",
        "old_1.bin",
    ]
    assert recent.exists() and outside.exists() and (cache / "outside-link.bin").is_symlink()


def test_metrics_require_auth_when_enabled_and_expose_prometheus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Store:
        def count(self) -> int:
            return 0

    monkeypatch.setattr(api, "JOBS_DB", tmp_path / "jobs.db")
    monkeypatch.setattr(api, "TRACE_STORE", ToolTraceStore(tmp_path / "trace.db"))
    monkeypatch.setattr(api, "LocalArtifactStore", lambda: _Store())
    monkeypatch.setattr(api, "list_reviews", lambda **kwargs: {"count": 0})
    monkeypatch.delenv("MATERIAL_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("MATERIAL_AGENT_API_KEYS_JSON", raising=False)
    monkeypatch.setenv("MATERIAL_AGENT_REQUIRE_AUTH", "true")

    client = TestClient(api.app)
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics/prometheus").status_code == 401

    monkeypatch.setenv("MATERIAL_AGENT_API_KEY", "metrics-unit-key")
    assert client.get("/metrics", headers={"X-API-Key": "wrong"}).status_code == 401
    metrics = client.get("/metrics", headers={"X-API-Key": "metrics-unit-key"})
    assert metrics.status_code == 200
    assert metrics.json()["artifacts"] == 0
    assert metrics.json()["retention"]["dry_run_default"] is True

    prometheus = client.get(
        "/metrics/prometheus",
        headers={"X-API-Key": "metrics-unit-key"},
    )
    assert prometheus.status_code == 200
    assert prometheus.headers["content-type"].startswith("text/plain")
    assert "mat_ai_jobs_total" in prometheus.text
    assert "mat_ai_tool_duration_ms" in prometheus.text
