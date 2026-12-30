from __future__ import annotations

from typing import Any

from agent.contracts import TaskContext
from agent.core import MaterialsAgent
from agent.execution.governance import (
    IdempotencyStore,
    ToolExecutionGovernor,
    idempotency_fingerprint,
)
from agent.execution.retry_policy import decide_retry
from agent.execution.tool_executor import ToolExecutor
from agent.tool_contracts import ToolCallPolicy
from agent.trace_store import ToolTraceStore


def _policy(
    *,
    max_attempts: int = 2,
    read_only: bool = True,
    idempotent: bool = True,
    retryable: tuple[str, ...] = ("model_failure",),
    backoff: float = 0.0,
) -> ToolCallPolicy:
    return ToolCallPolicy(
        timeout_seconds=1,
        max_attempts=max_attempts,
        retry_backoff_seconds=backoff,
        retryable_outcomes=frozenset(retryable),
        read_only=read_only,
        idempotent=idempotent,
    )


def _retryable_failure() -> dict[str, Any]:
    return {
        "status": "error",
        "error": "temporary backend failure",
        "error_code": "service_unavailable",
        "error_class": "model_unavailable",
        "retryable": True,
    }


def test_idempotency_replays_same_key_and_arguments_without_reexecution() -> None:
    calls: list[dict[str, Any]] = []
    events = []

    def fixture(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"status": "ok", "result": {"execution": len(calls)}}

    governor = ToolExecutionGovernor()
    executor = ToolExecutor(
        tools={"fixture": fixture},
        policies={"fixture": _policy()},
        governor=governor,
        observer=events.append,
        retry_sleep=lambda _attempt, _backoff: None,
    )
    first = executor.execute_with_metadata(
        "fixture",
        {"idempotency_key": "request-1", "value": 7},
    )
    replay = executor.execute_with_metadata(
        "fixture",
        {"idempotency_key": "request-1", "value": 7},
        trace_id="trace-replay",
    )

    assert len(calls) == 1
    assert first.metadata["execution_kind"] == "executed"
    assert replay.metadata["execution_kind"] == "idempotency_replay"
    assert replay.metadata["idempotency_replayed"] is True
    assert replay.envelope["result"]["execution"] == 1
    assert replay.envelope["trace_id"] == "trace-replay"
    assert [event.execution_kind for event in events] == [
        "executed",
        "idempotency_replay",
    ]
    snapshot = governor.snapshot()
    assert snapshot["metrics"]["tool_calls"] == 2
    assert snapshot["metrics"]["attempts"] == 1
    assert snapshot["metrics"]["idempotency_replays"] == 1
    assert snapshot["idempotency"]["completed"] == 1


def test_idempotency_conflict_fails_closed_and_never_calls_tool() -> None:
    calls: list[dict[str, Any]] = []

    def fixture(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"status": "ok", "result": {"ok": True}}

    governor = ToolExecutionGovernor()
    executor = ToolExecutor(
        tools={"fixture": fixture},
        policies={"fixture": _policy()},
        governor=governor,
    )
    executor.execute("fixture", {"idempotency_key": "same-key", "value": 1})
    conflict = executor.execute_with_metadata(
        "fixture",
        {"idempotency_key": "same-key", "value": 2},
    )

    assert len(calls) == 1
    assert conflict.envelope["status"] == "error"
    assert conflict.envelope["error"]["code"] == "idempotency_conflict"
    assert conflict.metadata["execution_kind"] == "idempotency_conflict"
    assert governor.metrics.snapshot()["idempotency_conflicts"] == 1


def test_non_idempotent_write_is_not_retried_or_cached() -> None:
    calls: list[dict[str, Any]] = []

    def write_fixture(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _retryable_failure()

    governor = ToolExecutionGovernor()
    executor = ToolExecutor(
        tools={"write_fixture": write_fixture},
        policies={
            "write_fixture": _policy(
                max_attempts=4,
                read_only=False,
                idempotent=False,
            )
        },
        governor=governor,
    )
    first = executor.execute_with_metadata(
        "write_fixture",
        {"idempotency_key": "write-1", "value": 1},
    )
    second = executor.execute_with_metadata(
        "write_fixture",
        {"idempotency_key": "write-1", "value": 1},
    )

    assert len(calls) == 2
    assert first.metadata["idempotency_supported"] is False
    assert first.envelope["attempts"] == 1
    assert second.metadata["execution_kind"] == "executed"
    assert governor.metrics.snapshot()["idempotency_stores"] == 0


def test_retry_eventual_success_records_attempt_and_retry_decision() -> None:
    calls = 0

    def flaky() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _retryable_failure()
        return {"status": "ok", "result": {"value": 42}}

    governor = ToolExecutionGovernor()
    executor = ToolExecutor(
        tools={"flaky": flaky},
        policies={"flaky": _policy(max_attempts=2)},
        governor=governor,
        retry_sleep=lambda _attempt, _backoff: None,
    )
    result = executor.execute_with_metadata("flaky", {})

    assert calls == 2
    assert result.envelope["status"] == "ok"
    assert result.envelope["attempts"] == 2
    assert result.metadata["retry_exhausted"] is False
    assert result.metadata["retry_decision"]["should_retry"] is False
    assert governor.metrics.snapshot()["retries"] == 1


def test_retry_exhaustion_is_classified_and_counted_once() -> None:
    calls = 0

    def always_fail() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _retryable_failure()

    governor = ToolExecutionGovernor()
    executor = ToolExecutor(
        tools={"always_fail": always_fail},
        policies={"always_fail": _policy(max_attempts=2)},
        governor=governor,
        retry_sleep=lambda _attempt, _backoff: None,
    )
    events = []
    executor.observer = events.append
    result = executor.execute_with_metadata("always_fail", {})

    assert calls == 2
    assert result.envelope["status"] == "error"
    assert result.envelope["attempts"] == 2
    assert result.metadata["retry_exhausted"] is True
    assert result.metadata["terminal_reason"] == "retry_exhausted"
    snapshot = governor.metrics.snapshot()
    assert snapshot["retries"] == 1
    assert snapshot["retry_exhausted"] == 1
    assert events[0].execution_meta["retry_decision"]["should_retry"] is True
    assert events[-1].execution_meta["retry_exhausted"] is True


def test_retry_budget_stops_before_sleeping_or_reinvoking() -> None:
    calls = 0

    def always_fail() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _retryable_failure()

    sleep_calls: list[tuple[int, float]] = []
    governor = ToolExecutionGovernor()
    executor = ToolExecutor(
        tools={"always_fail": always_fail},
        policies={"always_fail": _policy(max_attempts=3, backoff=1.0)},
        governor=governor,
        retry_sleep=lambda attempt, base: sleep_calls.append((attempt, base)),
        max_total_retry_seconds=0.0,
    )
    result = executor.execute_with_metadata("always_fail", {})

    assert calls == 1
    assert sleep_calls == []
    assert result.metadata["retry_budget_exhausted"] is True
    assert result.metadata["terminal_reason"] == "retry_budget_exhausted"
    assert governor.metrics.snapshot()["retry_budget_exhausted"] == 1


def test_in_progress_key_rejects_concurrent_duplicate() -> None:
    governor = ToolExecutionGovernor()
    kwargs = {"idempotency_key": "inflight", "value": 1}
    decision = governor.idempotency.reserve(
        "inflight",
        tool_name="fixture",
        fingerprint=idempotency_fingerprint(kwargs),
    )
    assert decision.state == "reserved"

    calls: list[dict[str, Any]] = []
    executor = ToolExecutor(
        tools={"fixture": lambda **payload: calls.append(payload) or {"status": "ok"}},
        policies={"fixture": _policy()},
        governor=governor,
    )
    duplicate = executor.execute_with_metadata("fixture", kwargs)

    assert calls == []
    assert duplicate.envelope["error"]["code"] == "idempotency_in_progress"
    assert duplicate.metadata["execution_kind"] == "idempotency_in_progress"
    assert governor.metrics.snapshot()["idempotency_in_progress"] == 1


def test_idempotency_store_is_bounded_and_expires_by_ttl() -> None:
    now = [100.0]
    store = IdempotencyStore(
        max_entries=2,
        ttl_seconds=10.0,
        clock=lambda: now[0],
    )
    for key in ("one", "two", "three"):
        decision = store.reserve(key, tool_name="fixture", fingerprint=key)
        assert decision.state == "reserved"
        assert store.complete(
            decision.token,
            result={"status": "ok", "result": {"key": key}},
        )

    stats = store.stats()
    assert stats["entries"] == 2
    assert stats["metrics"]["idempotency_evictions"] == 1
    assert store.reserve("one", tool_name="fixture", fingerprint="one").state == "reserved"
    now[0] += 11.0
    assert store.stats()["entries"] == 0


def test_shared_governor_is_used_by_core_tool_call_and_persisted(
    tmp_path,
) -> None:
    trace_db = tmp_path / "trace.db"
    agent = MaterialsAgent()
    agent.trace_store = ToolTraceStore(trace_db)
    agent.current_context = TaskContext(
        user_id="user-a",
        session_id="session-a",
        task_id="task-a",
        request_id="request-a",
    )
    agent.current_trace_id = "trace-governance"
    calls = 0

    def fixture(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"status": "ok", "result": {"calls": calls}}

    agent.tools["fixture"] = fixture
    agent.tool_versions["fixture"] = "1.0"
    agent.tool_policies["fixture"] = _policy()
    first = agent._call_tool("fixture", idempotency_key="core-key", value=1)
    second = agent._call_tool("fixture", idempotency_key="core-key", value=1)

    assert calls == 1
    assert first["status"] == "ok"
    assert second["result"]["calls"] == 1
    assert agent._last_tool_execution_meta["execution_kind"] == "idempotency_replay"
    snapshot = agent.tool_execution_governance()
    assert snapshot["metrics"]["idempotency_replays"] == 1
    trace_summary = agent.trace_store.summary(since_hours=24.0)
    assert trace_summary["overall"]["idempotency_replay_count"] == 1
    assert trace_summary["overall"]["idempotency_conflict_count"] == 0


def test_decide_retry_is_deterministic_and_reports_budget() -> None:
    policy = _policy(max_attempts=3, backoff=2.0)
    retry = decide_retry(
        policy,
        {"outcome_class": "model_failure", "error": {"code": "timeout"}},
        attempt=1,
        max_attempts=3,
        elapsed_seconds=0.0,
        max_total_retry_seconds=10.0,
        max_backoff_seconds=5.0,
    )
    exhausted = decide_retry(
        policy,
        {"outcome_class": "model_failure", "error": {"code": "timeout"}},
        attempt=3,
        max_attempts=3,
    )
    budget = decide_retry(
        policy,
        {"outcome_class": "model_failure", "error": {"code": "timeout"}},
        attempt=1,
        max_attempts=3,
        elapsed_seconds=9.0,
        max_total_retry_seconds=10.0,
    )

    assert retry.should_retry is True
    assert retry.backoff_seconds == 2.0
    assert retry.reason == "model_failure:timeout"
    assert exhausted.terminal_reason == "retry_exhausted"
    assert budget.budget_exhausted is True
    assert budget.terminal_reason == "retry_budget_exhausted"
