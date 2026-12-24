from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx

from agent.contracts import TaskContext
from agent.core import MaterialsAgent
from agent.job_store import (
    append_job_answer_delta,
    create_job,
    job_events,
    update_job,
)
from agent.ollama import OllamaClient, _VisibleAnswerFilter
from agent.response_cache import ResponseCache
from agent.trace_store import _default_db as default_trace_db


ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_visible_answer_filter_removes_split_think_blocks() -> None:
    opening = "<" + "think" + ">"
    closing = "</" + "think" + ">"
    visible_filter = _VisibleAnswerFilter()
    chunks = [
        "前" + opening[:3],
        opening[3:] + "隐藏内容" + closing[:4],
        closing[4:] + "可见答案",
    ]
    visible = "".join(visible_filter.feed(chunk) for chunk in chunks)
    visible += visible_filter.finish()
    assert visible == "前可见答案"
    assert "隐藏" not in visible


def test_openai_stream_emits_visible_deltas_and_returns_full_answer() -> None:
    opening = "<" + "think" + ">"
    closing = "</" + "think" + ">"
    pieces = [
        "结" + opening[:4],
        opening[4:] + "内部推理" + closing[:5],
        closing[5:] + "论",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        lines = []
        for piece in pieces:
            frame = {"choices": [{"delta": {"content": piece}}]}
            lines.append(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n")
        lines.append("data: [DONE]\n\n")
        return httpx.Response(
            200,
            text="".join(lines),
            headers={"content-type": "text/event-stream"},
        )

    client = OllamaClient(
        "http://model.test",
        "Qwen3-14B-Q4_K_M.gguf",
        backend="llama-server",
    )
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    deltas: list[str] = []
    answer = client.chat_stream(
        [{"role": "user", "content": "测试"}],
        on_delta=deltas.append,
        max_tokens=16,
    )
    assert answer == "结论"
    assert "".join(deltas).strip() == "结论"
    assert "内部推理" not in "".join(deltas)


def test_core_uses_streaming_client_when_callback_is_configured() -> None:
    class StreamingClient:
        def chat_stream(self, messages, *, on_delta, **kwargs):
            on_delta("回答")
            return "回答"

        def chat(self, messages, **kwargs):
            raise AssertionError("non-stream path should not be used")

    agent = object.__new__(MaterialsAgent)
    agent.client = StreamingClient()
    agent.max_tries = 2
    agent.retry_backoff_sec = 0
    agent._answer_delta_callback = [].append
    assert agent._chat_with_retry([{"role": "user", "content": "x"}]) == "回答"


def test_answer_delta_is_durable_only_while_job_is_running(tmp_path: Path) -> None:
    database = tmp_path / "jobs.db"
    context = TaskContext(
        user_id="delta-user",
        session_id="delta-session",
        task_id="delta-task",
        request_id="delta-request",
    )
    job_id = create_job(
        context,
        "agent.chat",
        {"message": "hello"},
        db_path=database,
    )["job"]["job_id"]
    assert append_job_answer_delta(
        job_id,
        delta="ignored",
        sequence=1,
        db_path=database,
    ) is False
    update_job(job_id, status="running", db_path=database)
    assert append_job_answer_delta(
        job_id,
        delta="第一段",
        sequence=1,
        db_path=database,
    ) is True
    events = job_events(job_id, db_path=database)
    delta_events = [event for event in events if event["event_type"] == "answer_delta"]
    assert delta_events[-1]["payload_json"] == {
        "delta": "第一段",
        "sequence": 1,
        "attempt": 1,
    }
    update_job(job_id, status="succeeded", result={"answer": "第一段"}, db_path=database)
    assert append_job_answer_delta(
        job_id,
        delta="too late",
        sequence=2,
        db_path=database,
    ) is False


def test_response_cache_is_bounded_copies_values_and_expires() -> None:
    now = [100.0]
    cache = ResponseCache(max_entries=2, ttl_seconds=10, clock=lambda: now[0])
    first = {"answer": "a", "evidence": [{"tool": "search_literature"}]}
    cache.set("one", first)
    first["answer"] = "mutated"
    cached = cache.get("one")
    assert cached == {
        "answer": "a",
        "evidence": [{"tool": "search_literature"}],
    }
    cached["answer"] = "changed again"
    assert cache.get("one")["answer"] == "a"
    cache.set("two", {"answer": "b"})
    cache.set("three", {"answer": "c"})
    assert cache.get("one") is None
    now[0] += 11
    assert cache.get("two") is None
    assert cache.stats()["entries"] == 0


def _static_cache_test_agent(answer: str, tool: str):
    class TraceStore:
        def __init__(self) -> None:
            self.sequence = 0

        def new_trace_id(self) -> str:
            self.sequence += 1
            return f"trace-{self.sequence}"

    agent = object.__new__(MaterialsAgent)
    agent._response_cache_enabled = True
    agent._response_cache = ResponseCache(max_entries=4, ttl_seconds=600)
    agent.trace_store = TraceStore()
    agent.trace = []
    agent.current_trace_id = None
    agent.current_context = None
    calls: list[dict] = []

    def fake_run(question: str, **kwargs):
        calls.append({"question": question, **kwargs})
        return {
            "status": "ok",
            "answer": answer,
            "trace_id": agent.current_trace_id,
            "evidence": [
                {
                    "tool": tool,
                    "result": {"status": "ok"},
                }
            ],
        }

    agent._run_uncached = fake_run
    return agent, calls


def test_agent_reuses_context_free_static_overview_cache() -> None:
    agent, calls = _static_cache_test_agent(
        "以下内容来自本地静态材料领域概览：电池体系与常见方向。",
        "search_literature",
    )
    question = "概述电池领域的主要体系、组成部件和常见研究方向。"

    first = agent.run(question, answer_mode="auto")
    second = agent.run(question, answer_mode="auto")

    assert len(calls) == 1
    assert first.get("cache") is None
    assert second["cache"]["hit"] is True
    assert second["trace_id"] != first["trace_id"]


def test_agent_does_not_cache_tool_that_can_fetch_live_structure() -> None:
    agent, calls = _static_cache_test_agent(
        "以下内容来自本地静态材料领域概览：XRD。",
        "predict_xrd_peaks",
    )
    question = "概述材料 XRD 的主要体系和研究方向。"

    agent.run(question, answer_mode="auto")
    second = agent.run(question, answer_mode="auto")

    assert len(calls) == 2
    assert second.get("cache") is None


def test_tool_trace_default_db_follows_shared_job_db(
    tmp_path: Path,
    monkeypatch,
) -> None:
    shared = tmp_path / "shared.db"
    monkeypatch.delenv("MATERIAL_AGENT_TRACE_DB", raising=False)
    monkeypatch.setenv("MATERIAL_AGENT_JOB_DB", str(shared))
    assert default_trace_db() == shared


def test_llama_server_manager_resolves_model_binary_and_port(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manager = _load_script(
        "llama_server_manager_test",
        "scripts/llama_server_manager.py",
    )
    binary = tmp_path / "bin" / "llama-server"
    model = tmp_path / "models" / "Qwen3-14B-Q4_K_M.gguf"
    binary.parent.mkdir(parents=True)
    model.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    model.write_bytes(b"test")
    config = {
        "ollama": {
            "base_url": "http://127.0.0.1:8181",
            "model": "Qwen3-14B-Q4_K_M.gguf",
            "backend": "llama-server",
        },
        "llama_server": {
            "bin": str(binary),
            "model": str(model),
            "gpu_layers": 26,
            "threads": 12,
            "extra_args": ["--top-k", "20"],
        },
    }
    for key in (
        "MATERIAL_AGENT_LLAMA_BIN",
        "MATERIAL_AGENT_LLAMA_MODEL",
        "MAT_AI_BASE_URL",
        "LLAMA_BIN",
        "MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    resolved = manager.resolve_server_config(config, root=tmp_path)
    assert resolved["port"] == 8181
    assert resolved["binary"] == str(binary.resolve())
    assert resolved["model"] == str(model.resolve())
    command = resolved["command"]
    assert "-ngl" in command and command[command.index("-ngl") + 1] == "26"
    assert "--top-k" in command


def test_runtime_diagnostic_tunnel_summary_never_exposes_click_token(tmp_path: Path) -> None:
    diagnostics = _load_script(
        "runtime_diagnostic_report_test",
        "scripts/runtime_diagnostic_report.py",
    )
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps({
            "status": "running",
            "health_status": "healthy",
            "url": "https://example.test",
            "one_click_studio_url": "https://example.test/studio#access_token=secret",
            "access_token": "secret",
        }),
        encoding="utf-8",
    )
    summary = diagnostics._tunnel_summary(state)
    serialized = json.dumps(summary)
    assert summary["health_status"] == "healthy"
    assert summary["url"] == "https://example.test"
    assert "secret" not in serialized
    assert "one_click" not in serialized
