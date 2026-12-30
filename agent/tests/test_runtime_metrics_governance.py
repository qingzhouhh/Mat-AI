from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from agent.core import MaterialsAgent
from agent.errors import AgentError
from agent.ollama import OllamaClient
from agent.response_cache import ResponseCache
from agent.runtime_metrics import (
    build_runtime_metrics_snapshot,
    render_prometheus,
    scientific_evidence_boundary,
)
from agent.trace_store import ToolTraceStore


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.status_code = 200
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeHTTP:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def post(self, *_args: Any, **_kwargs: Any) -> _FakeResponse:
        return _FakeResponse(self.payload)

    def close(self) -> None:
        return None


def _client_with_payload(payload: dict[str, Any]) -> OllamaClient:
    client = OllamaClient(
        base_url="http://127.0.0.1:8099",
        model="test-model",
        backend="llama-server",
        timeout=5,
    )
    client._client = _FakeHTTP(payload)  # type: ignore[assignment]
    return client


def _tool_trace(
    store: ToolTraceStore,
    *,
    trace_id: str,
    result: dict[str, Any],
    status: str = "ok",
    outcome_class: str = "success",
    attempt: int = 1,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    store.record(
        trace_id=trace_id,
        user_id="user-a",
        session_id="session-a",
        task_id="task-a",
        step_id=1,
        tool_name="fixture_tool",
        tool_version="1.0",
        attempt=attempt,
        max_attempts=2,
        started_at=now,
        duration_ms=float(result.get("duration_ms") or 10.0),
        status=status,
        outcome_class=outcome_class,
        error_code=(result.get("error") or {}).get("code"),
        error_class=(result.get("error") or {}).get("error_class"),
        retryable=bool((result.get("error") or {}).get("retryable")),
        retry_reason=None,
        fallback_tool=None,
        fallback_reason=None,
        confidence=1.0,
        review_required=False,
        input_hash="input",
        output_hash="output",
        result=result,
    )


def test_ollama_captures_provider_usage_without_estimation() -> None:
    client = _client_with_payload({
        "choices": [{"message": {"content": "answer"}}],
        "usage": {
            "prompt_tokens": 123,
            "completion_tokens": 45,
            "total_tokens": 168,
        },
    })
    assert client.chat([{"role": "user", "content": "hello"}]) == "answer"
    metadata = client.consume_last_call_metadata()

    assert metadata is not None
    assert metadata["latency_ms"] >= 0.0
    assert metadata["usage_source"] == "provider_usage"
    assert metadata["usage"]["input_tokens"] == 123
    assert metadata["usage"]["output_tokens"] == 45
    assert metadata["usage"]["total_tokens"] == 168
    assert metadata["usage"]["estimated"] is False
    assert client.consume_last_call_metadata() is None


def test_ollama_missing_usage_stays_unavailable() -> None:
    client = _client_with_payload({
        "choices": [{"message": {"content": "answer"}}],
    })
    assert client.chat([{"role": "user", "content": "hello"}]) == "answer"
    metadata = client.consume_last_call_metadata()

    assert metadata is not None
    assert metadata["usage"] is None
    assert metadata["usage_source"] == "unavailable"
    assert metadata["usage_estimated"] is False


def test_ollama_captures_llama_cpp_timings_as_measured_usage() -> None:
    client = _client_with_payload({
        "choices": [{"message": {"content": "answer"}}],
        "timings": {"prompt_n": 80, "predicted_n": 20},
    })
    assert client.chat([{"role": "user", "content": "hello"}]) == "answer"
    metadata = client.consume_last_call_metadata()

    assert metadata is not None
    assert metadata["usage_source"] == "llama_cpp_timings"
    assert metadata["usage"]["total_tokens"] == 100
    assert metadata["usage"]["estimated"] is False


def test_response_cache_reports_only_measured_benefit() -> None:
    cache = ResponseCache(max_entries=4, ttl_seconds=60)
    cache.set(
        "query",
        {"answer": "cached"},
        compute_duration_ms=25.0,
        model_calls=2,
        usage={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "estimated": False,
        },
    )
    value, metadata = cache.get_with_metadata("query")

    assert value == {"answer": "cached"}
    assert metadata["saved_latency_ms"] == 25.0
    assert metadata["skipped_model_calls"] == 2
    assert metadata["token_usage_source"] == "measured"
    assert metadata["saved_token_usage"]["total_tokens"] == 120
    stats = cache.stats()
    assert stats["saved_latency_ms"] == 25.0
    assert stats["skipped_model_calls"] == 2
    assert stats["saved_token_usage"]["input_tokens"] == 100


def test_response_cache_does_not_treat_missing_or_estimated_usage_as_measured() -> None:
    cache = ResponseCache(max_entries=4, ttl_seconds=60)
    cache.set(
        "query",
        {"answer": "cached"},
        model_calls=1,
        usage={"input_tokens": 10, "output_tokens": 5, "estimated": True},
    )
    _, metadata = cache.get_with_metadata("query")
    stats = cache.stats()

    assert metadata["saved_token_usage"] is None
    assert metadata["token_usage_source"] == "unavailable"
    assert stats["usage_unavailable_hits"] == 1
    assert stats["saved_token_usage"] is None


def test_model_summary_aggregates_provider_tokens_and_cost(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_MODEL_INPUT_PRICE_PER_1M", "2.0")
    monkeypatch.setenv("MATERIAL_AGENT_MODEL_OUTPUT_PRICE_PER_1M", "4.0")
    monkeypatch.setenv("MATERIAL_AGENT_MODEL_CURRENCY", "USD")
    store = ToolTraceStore(tmp_path / "trace.db")
    store.record_llm_invocation({
        "invocation_id": "llm-1",
        "trace_id": "trace-1",
        "model_id": "qwen",
        "provider": "qwen",
        "backend": "llama-server",
        "status": "ok",
        "latency_ms": 12.0,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "estimated": False,
        },
        "usage_source": "provider_usage",
    })

    summary = store.model_summary(since_hours=24.0)
    assert summary["inference_calls"] == 1
    assert summary["llm_chat_calls"] == 1
    assert summary["token_usage"]["availability"] == "provider_reported"
    assert summary["token_usage"]["total_tokens"] == 150
    assert summary["cost_accounting"]["cost_available"] is True
    assert summary["cost_accounting"]["estimated_cost"] == 0.0004
    assert summary["cost_accounting"]["basis"] == (
        "provider_reported_tokens_x_configured_price"
    )


def test_model_summary_fails_closed_for_partial_or_estimated_usage(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_MODEL_INPUT_PRICE_PER_1M", "2.0")
    monkeypatch.setenv("MATERIAL_AGENT_MODEL_OUTPUT_PRICE_PER_1M", "4.0")
    store = ToolTraceStore(tmp_path / "trace.db")
    store.record_llm_invocation({
        "invocation_id": "llm-1",
        "trace_id": "trace-1",
        "model_id": "qwen",
        "provider": "qwen",
        "backend": "llama-server",
        "status": "ok",
        "latency_ms": 12.0,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "estimated": False,
        },
        "usage_source": "provider_usage",
    })
    store.record_llm_invocation({
        "invocation_id": "llm-2",
        "trace_id": "trace-2",
        "model_id": "qwen",
        "provider": "qwen",
        "backend": "llama-server",
        "status": "ok",
        "latency_ms": None,
        "usage": None,
        "usage_source": "unavailable",
    })
    store.record_llm_invocation({
        "invocation_id": "llm-3",
        "trace_id": "trace-3",
        "model_id": "qwen",
        "provider": "qwen",
        "backend": "llama-server",
        "status": "ok",
        "latency_ms": 8.0,
        "usage": {
            "input_tokens": None,
            "output_tokens": 10,
            "total_tokens": None,
            "estimated": True,
        },
        "usage_source": "provider_usage",
    })

    summary = store.model_summary(since_hours=24.0)
    assert summary["token_usage"]["availability"] == "partial"
    assert summary["token_usage"]["unmeasured_calls"] == 1
    assert summary["token_usage"]["incomplete_calls"] == 1
    assert summary["token_usage"]["estimated_calls"] == 1
    assert summary["cost_accounting"]["estimated_cost"] is None
    assert summary["cost_accounting"]["cost_available"] is False
    assert summary["cost_accounting"]["reason"] == "provider_token_usage_incomplete"
    assert summary["latency_ms_p50"] == 8.0


def test_tool_trace_summary_exposes_idempotency_retry_and_badcase_metrics(
    tmp_path: Path,
) -> None:
    store = ToolTraceStore(tmp_path / "trace.db")
    _tool_trace(
        store,
        trace_id="trace-1",
        result={
            "status": "ok",
            "duration_ms": 50.0,
            "execution_meta": {
                "execution_kind": "executed",
                "retry_exhausted": True,
            },
        },
        attempt=2,
    )
    _tool_trace(
        store,
        trace_id="trace-2",
        result={
            "status": "ok",
            "duration_ms": 1.0,
            "execution_meta": {
                "execution_kind": "idempotency_replay",
            },
        },
        attempt=2,
    )
    _tool_trace(
        store,
        trace_id="trace-3",
        result={
            "status": "error",
            "duration_ms": 2.0,
            "error": {"code": "idempotency_conflict", "error_class": "input_invalid"},
            "execution_meta": {
                "execution_kind": "idempotency_conflict",
            },
        },
        status="error",
        outcome_class="validation_failure",
        attempt=0,
    )

    summary = store.summary(since_hours=24.0)
    overall = summary["overall"]
    assert overall["idempotency_replay_count"] == 1
    assert overall["idempotency_conflict_count"] == 1
    assert overall["retry_exhausted_count"] == 1
    assert overall["cache_benefit"]["estimated_saved_latency_ms"] is not None
    assert summary["badcase_attribution"]["total_cases"] == 1


def test_runtime_snapshot_keeps_scientific_boundary_closed(
    tmp_path: Path,
) -> None:
    store = ToolTraceStore(tmp_path / "trace.db")
    cache = ResponseCache(max_entries=2, ttl_seconds=10)
    cache.set(
        "key",
        {"answer": "x"},
        compute_duration_ms=3.0,
        model_calls=1,
        usage={
            "input_tokens": 2,
            "output_tokens": 3,
            "total_tokens": 5,
            "estimated": False,
        },
    )
    cache.get("key")
    snapshot = build_runtime_metrics_snapshot(
        store,
        jobs_db=tmp_path / "missing-jobs.db",
        response_cache=cache,
        tool_governance={"metrics": {"retry_exhausted": 2}},
        since_hours=24.0,
    )

    boundary = snapshot["scientific_boundary"]
    assert boundary == scientific_evidence_boundary()
    assert boundary["engineering_runtime_observed"] is True
    assert boundary["scientific_accuracy_verified"] is False
    assert boundary["production_promotion_allowed"] is False
    assert snapshot["jobs"]["available"] is False
    assert snapshot["response_cache"]["stats"]["saved_token_usage"]["total_tokens"] == 5
    rendered = render_prometheus(snapshot)
    assert "mat_ai_scientific_accuracy_verified 0" in rendered
    assert "mat_ai_response_cache_saved_total_tokens_total 5" in rendered
    assert "mat_ai_tool_retry_exhausted_total 2" in rendered


def test_agent_records_missing_model_metadata_without_inventing_latency() -> None:
    class ClientWithoutMetadata:
        model = "fake-model"
        backend = "fake-backend"

    agent = object.__new__(MaterialsAgent)
    agent.client = ClientWithoutMetadata()
    agent.trace_store = None
    agent.trace = []
    agent.current_trace_id = "trace-llm"
    agent.current_context = None
    agent._llm_call_sequence = 0
    agent._record_llm_call(None, attempt=1, status="ok")

    record = agent._last_llm_metadata
    assert record["latency_ms"] is None
    assert record["metadata_available"] is False
    assert record["provider"] == "unknown"
    assert record["usage"] is None
    assert record["usage_source"] == "unavailable"
    assert agent.trace[0]["latency_ms"] is None


def test_model_retry_uses_shared_decision_and_records_each_attempt() -> None:
    class FlakyClient:
        model = "fake-model"
        backend = "fake-backend"
        timeout = 5

        def __init__(self) -> None:
            self.calls = 0

        def chat(self, *_args: Any, **_kwargs: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("connection reset")
            return "recovered"

    agent = object.__new__(MaterialsAgent)
    agent.client = FlakyClient()
    agent.trace_store = None
    agent.trace = []
    agent.current_trace_id = "trace-retry"
    agent.current_context = None
    agent._llm_call_sequence = 0
    agent._answer_delta_callback = None
    agent.max_tries = 2
    agent.retry_backoff_sec = 0.0
    agent._retry_sleep = lambda *_args, **_kwargs: None

    assert agent._chat_with_retry([{"role": "user", "content": "x"}]) == "recovered"
    assert agent.client.calls == 2
    model_events = [item for item in agent.trace if item["kind"] == "model_call"]
    assert [item["status"] for item in model_events] == ["error", "ok"]
    assert model_events[0]["retry_decision"] is not None
    assert model_events[0]["retry_decision"]["should_retry"] is True


def test_model_retry_honors_total_budget_and_stops_before_second_attempt() -> None:
    class AlwaysFailingClient:
        model = "fake-model"
        backend = "fake-backend"
        timeout = 5

        def __init__(self) -> None:
            self.calls = 0

        def chat(self, *_args: Any, **_kwargs: Any) -> str:
            self.calls += 1
            raise ConnectionError("connection reset")

    agent = object.__new__(MaterialsAgent)
    agent.client = AlwaysFailingClient()
    agent.trace_store = None
    agent.trace = []
    agent.current_trace_id = "trace-budget"
    agent.current_context = None
    agent._llm_call_sequence = 0
    agent._answer_delta_callback = None
    agent.max_tries = 3
    agent.retry_backoff_sec = 1.0
    agent.retry_total_budget_sec = 0.0
    agent._retry_sleep = lambda *_args, **_kwargs: None

    with pytest.raises(AgentError):
        agent._chat_with_retry([{"role": "user", "content": "x"}])

    assert agent.client.calls == 1
    model_events = [item for item in agent.trace if item["kind"] == "model_call"]
    assert len(model_events) == 1
    decision = model_events[0]["retry_decision"]
    assert decision["should_retry"] is False
    assert decision["budget_exhausted"] is True
    assert decision["terminal_reason"] == "retry_budget_exhausted"


def test_static_cache_does_not_count_partial_token_usage(
    monkeypatch,
) -> None:
    agent = object.__new__(MaterialsAgent)
    agent._response_cache_enabled = True
    agent._response_cache = ResponseCache(max_entries=4, ttl_seconds=600)
    agent.trace_store = type(
        "Store",
        (),
        {"new_trace_id": lambda self: "trace-cache"},
    )()
    agent.trace = []
    agent.current_trace_id = None
    agent.current_context = None
    agent._reset_plan_state = lambda: None
    calls = 0

    def fake_run(question: str, **_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "status": "ok",
            "answer": "以下内容来自本地静态材料领域概览：电池体系与常见方向。",
            "trace_id": "trace-compute",
            "trace": [{
                "kind": "model_call",
                "usage": {"input_tokens": 10, "output_tokens": None},
            }],
            "evidence": [{
                "tool": "search_literature",
                "result": {"status": "ok"},
            }],
        }

    agent._run_uncached = fake_run
    question = "概述电池领域的主要体系、组成部件和常见研究方向。"
    agent.run(question)
    cached = agent.run(question)

    assert calls == 1
    assert cached["cache"]["hit"] is True
    assert cached["cache"]["skipped_model_calls"] == 1
    assert cached["cache"]["saved_token_usage"] is None
    assert cached["cache"]["token_usage_source"] == "unavailable"
