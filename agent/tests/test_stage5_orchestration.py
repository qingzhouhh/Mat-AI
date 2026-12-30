from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent import api
from agent.core import MaterialsAgent
from agent.execution import (
    ToolCallTimeout,
    ToolExecutor,
    invoke_with_timeout,
)
from agent.planning import (
    ExecutionPlan,
    PlanStep,
    PlanValidator,
    StructuredPlanner,
    iter_step_references,
    resolve_step_references,
)
from agent.routing import PlannerRouter
from agent.tool_contracts import ToolCallPolicy, contract_for_tool
from agent.tool_registry import iter_tool_specs, load_tool_contracts
from agent.trace_store import ToolTraceStore, build_trace_chain
from agent.verification import EvidenceVerifier


def _contract(
    name: str,
    *,
    category: str = "retrieval",
    read_only: bool = True,
    idempotent: bool = False,
    risk_level: str = "low",
    requires_confirmation: bool = False,
    input_schema: dict | None = None,
    required_predecessors: list[str] | None = None,
) -> dict:
    return contract_for_tool({
        "name": name,
        "category": category,
        "read_only": read_only,
        "idempotent": idempotent,
        "risk_level": risk_level,
        "requires_confirmation": requires_confirmation,
        "input_schema": input_schema,
        "required_predecessors": required_predecessors or [],
    })


def test_structured_planner_wraps_legacy_decision_without_executing_tools() -> None:
    calls: list[list[dict]] = []

    def chat(messages, **kwargs):
        calls.append(messages)
        assert kwargs["json_mode"] is True
        return json.dumps({
            "thought": "需要检索本地文献",
            "tool": "search_literature",
            "args": {"query": "XRD 峰位偏移"},
        })

    planner = StructuredPlanner(
        chat,
        system_prompt="system",
        tool_descriptions="1. search_literature",
        temperature=0.1,
    )
    outcome = planner.plan("解释 XRD 峰位偏移", [])

    assert len(calls) == 1
    assert outcome.plan.planner_format == "legacy_single_step"
    assert outcome.plan.steps[0].tool == "search_literature"
    assert outcome.plan.steps[0].args["query"] == "XRD 峰位偏移"
    assert outcome.decision == {
        "thought": "需要检索本地文献",
        "tool": "search_literature",
        "args": {"query": "XRD 峰位偏移"},
    }


def test_structured_planner_accepts_multistep_input_and_forces_unconfirmed() -> None:
    def chat(messages, **kwargs):
        return json.dumps({
            "task_id": "paper-1",
            "goal": "分析论文中的 XRD 曲线",
            "thought": "先读文档再提取曲线",
            "steps": [
                {
                    "id": "read",
                    "tool": "extract_pdf_document",
                    "input": {"pdf_path": "paper.pdf"},
                },
                {
                    "step_id": "curves",
                    "tool": "extract_pdf_figure_curves",
                    "args": {"pdf_path": "paper.pdf", "panel_id": "p1"},
                    "dependencies": ["read"],
                    "confirmed": True,
                },
            ],
        })

    outcome = StructuredPlanner(chat, system_prompt="system").plan(
        "分析论文中的 XRD 曲线",
        [],
    )

    assert outcome.plan.task_id == "paper-1"
    assert [step.step_id for step in outcome.plan.steps] == ["read", "curves"]
    assert outcome.plan.steps[0].args == {"pdf_path": "paper.pdf"}
    assert outcome.plan.steps[1].depends_on == ["read"]
    assert all(step.confirmed is False for step in outcome.plan.steps)


def test_plan_validator_checks_schema_dependency_confirmation_and_risk() -> None:
    contracts = {
        "search_literature": _contract(
            "search_literature",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": True,
            },
        ),
        "record_experiment": _contract(
            "record_experiment",
            category="eln",
            read_only=False,
            idempotent=True,
            requires_confirmation=True,
        ),
        "dangerous_tool": _contract(
            "dangerous_tool",
            read_only=False,
            risk_level="high",
        ),
    }
    validator = PlanValidator(contracts)

    valid = validator.validate({
        "goal": "检索",
        "steps": [{
            "step_id": "s1",
            "tool": "search_literature",
            "args": {"query": "XRD"},
        }],
    })
    assert valid.valid and valid.executable

    missing_arg = validator.validate({
        "steps": [{"step_id": "s1", "tool": "search_literature", "args": {}}],
    })
    assert not missing_arg.valid
    assert "missing_required_argument" in missing_arg.error_codes

    wrong_type = validator.validate({
        "steps": [{
            "step_id": "s1",
            "tool": "search_literature",
            "args": {"query": 123},
        }],
    })
    assert not wrong_type.valid
    assert "invalid_tool_input" in wrong_type.error_codes

    unknown_tool = validator.validate({
        "steps": [{"step_id": "s1", "tool": "not_registered", "args": {}}],
    })
    assert "tool_not_found" in unknown_tool.error_codes

    dependency = validator.validate({
        "steps": [{
            "step_id": "s1",
            "tool": "search_literature",
            "args": {"query": "XRD"},
            "depends_on": ["missing"],
        }],
    })
    assert "missing_dependency" in dependency.error_codes

    confirmation = validator.validate({
        "steps": [{
            "step_id": "write",
            "tool": "record_experiment",
            "args": {"record": {"title": "x"}},
        }],
    })
    assert not confirmation.valid
    assert confirmation.requires_confirmation is True
    assert "confirmation_required" in confirmation.error_codes

    approved = validator.validate(
        {
            "steps": [{
                "step_id": "write",
                "tool": "record_experiment",
                "args": {"record": {"title": "x"}},
            }],
        },
        confirmed_steps={"write"},
    )
    assert approved.valid and approved.executable

    dangerous = validator.validate({
        "steps": [{
            "step_id": "danger",
            "tool": "dangerous_tool",
            "args": {},
        }],
    })
    assert "dangerous_operation" in dangerous.error_codes


def test_plan_validator_rejects_forward_and_cyclic_dependencies() -> None:
    validator = PlanValidator({
        "search_literature": _contract("search_literature"),
    })

    forward = validator.validate({
        "steps": [
            {
                "step_id": "s1",
                "tool": "search_literature",
                "args": {},
                "depends_on": ["s2"],
            },
            {"step_id": "s2", "tool": "finish", "args": {}},
        ],
    })
    assert "dependency_not_before_step" in forward.error_codes

    cyclic = validator.validate({
        "steps": [
            {
                "step_id": "a",
                "tool": "search_literature",
                "args": {},
                "depends_on": ["b"],
            },
            {
                "step_id": "b",
                "tool": "search_literature",
                "args": {},
                "depends_on": ["a"],
            },
        ],
    })
    assert "dependency_cycle" in cyclic.error_codes


def test_plan_validator_detects_non_step_prefixed_result_references() -> None:
    assert list(iter_step_references({
        "path": "$a.result.path",
        "nested": ["$step_2.result.rows.0"],
    })) == ["a", "step_2"]

    validator = PlanValidator({
        "search_literature": _contract("search_literature"),
    })
    result = validator.validate({
        "steps": [
            {
                "step_id": "read",
                "tool": "search_literature",
                "args": {},
            },
            {
                "step_id": "use",
                "tool": "search_literature",
                "args": {"query": "$read.result.query"},
            },
        ],
    })
    assert result.valid is True


def test_planner_router_blocks_invalid_plan_and_queues_valid_steps() -> None:
    def invalid_chat(messages, **kwargs):
        return json.dumps({
            "thought": "调用不存在的工具",
            "tool": "missing_tool",
            "args": {},
        })

    contracts = {"search_literature": _contract("search_literature")}
    invalid_router = PlannerRouter(
        StructuredPlanner(invalid_chat, system_prompt="system"),
        PlanValidator(contracts),
    )
    invalid = invalid_router.route("问题", [])
    assert invalid.validation.valid is False
    assert invalid.decision["tool"] == "finish"
    assert invalid.remaining_steps == ()

    def multistep_chat(messages, **kwargs):
        return json.dumps({
            "goal": "两步计划",
            "steps": [
                {
                    "step_id": "s1",
                    "tool": "search_literature",
                    "args": {},
                },
                {
                    "step_id": "s2",
                    "tool": "search_literature",
                    "args": {},
                    "depends_on": ["s1"],
                },
            ],
        })

    valid_router = PlannerRouter(
        StructuredPlanner(multistep_chat, system_prompt="system"),
        PlanValidator(contracts),
    )
    valid = valid_router.route("问题", [])
    assert valid.validation.valid is True
    assert valid.decision["tool"] == "search_literature"
    assert len(valid.remaining_steps) == 1


def test_step_references_resolve_nested_previous_results() -> None:
    resolved = resolve_step_references(
        {
            "path": "$step_1.result.path",
            "rows": ["$step_1.result.rows.0"],
            "missing": "$step_9.result.value",
        },
        {
            "step_1": {
                "status": "ok",
                "result": {
                    "path": "/tmp/a.pdf",
                    "rows": [{"id": "row-1"}],
                },
            },
        },
    )
    assert resolved == {
        "path": "/tmp/a.pdf",
        "rows": [{"id": "row-1"}],
        "missing": "$step_9.result.value",
    }


def test_materials_agent_queues_multistep_plan_and_binds_previous_result() -> None:
    calls = []

    def chat(messages, **kwargs):
        calls.append(messages)
        return json.dumps({
            "goal": "两步串联",
            "steps": [
                {
                    "step_id": "step_1",
                    "tool": "read_tool",
                    "args": {"seed": 7},
                },
                {
                    "step_id": "step_2",
                    "tool": "use_tool",
                    "args": {"value": "$step_1.result.value"},
                    "depends_on": ["step_1"],
                },
            ],
        })

    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.tools = {
        "read_tool": lambda seed: {
            "status": "ok",
            "source": "test",
            "result": {"value": seed + 1},
        },
        "use_tool": lambda value: {
            "status": "ok",
            "source": "test",
            "result": {"seen": value},
        },
    }
    agent.tool_policies = {}
    agent.tool_versions = {}
    agent.tool_descriptions = ""
    agent.think = False
    agent.temperature = 0.1
    agent.temperature_profiles = {}
    agent.retry_backoff_sec = 0.0
    agent.max_tries = 1
    agent._chat_with_retry = chat
    agent._orchestration = agent._orchestration_runtime()

    first = agent._plan("执行两步计划", [])
    assert first["tool"] == "read_tool"
    assert len(calls) == 1

    first_result = agent._call_tool("read_tool", **first["args"])
    assert first_result["result"]["value"] == 8

    second = agent._plan("执行两步计划", [{
        "tool": "read_tool",
        "result": first_result,
    }])
    assert second["tool"] == "use_tool"
    assert second["args"] == {"value": 8}
    assert len(calls) == 1


def test_materials_agent_blocks_dependent_step_after_failed_predecessor() -> None:
    def chat(messages, **kwargs):
        return json.dumps({
            "goal": "依赖失败时停止",
            "steps": [
                {
                    "step_id": "step_1",
                    "tool": "read_tool",
                    "args": {},
                },
                {
                    "step_id": "step_2",
                    "tool": "use_tool",
                    "args": {"value": "$step_1.result.value"},
                    "depends_on": ["step_1"],
                },
            ],
        })

    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.tools = {
        "read_tool": lambda: {
            "status": "error",
            "error": "temporary failure",
            "error_class": "internal",
        },
        "use_tool": lambda value: {
            "status": "ok",
            "source": "test",
            "result": {"seen": value},
        },
    }
    agent.tool_policies = {}
    agent.tool_versions = {}
    agent.tool_descriptions = ""
    agent.think = False
    agent.temperature = 0.1
    agent.temperature_profiles = {}
    agent.retry_backoff_sec = 0.0
    agent.max_tries = 1
    agent._chat_with_retry = chat
    agent._orchestration = agent._orchestration_runtime()

    first = agent._plan("先读后写", [])
    assert first["tool"] == "read_tool"
    first_result = agent._call_tool("read_tool", **first["args"])
    assert first_result["status"] == "error"

    second = agent._plan("先读后写", [])
    assert second["tool"] == "finish"
    assert "step_1" in second["thought"]
    assert agent._pending_plan_steps == []


def test_materials_agent_run_resets_previous_plan_state(tmp_path: Path) -> None:
    agent = MaterialsAgent()
    agent._pending_plan_steps = [PlanStep(step_id="stale", tool="finish")]
    agent._plan_step_results = {"stale": {"status": "ok"}}
    agent._active_plan_step_id = "stale"
    observed: dict[str, object] = {}

    def fake_uncached(question, **kwargs):
        observed["pending"] = list(agent._pending_plan_steps)
        observed["results"] = dict(agent._plan_step_results)
        observed["active"] = agent._active_plan_step_id
        observed["plan"] = agent.last_plan
        return {
            "trace_id": "trace_plan_reset",
            "question": question,
            "answer_mode": "deterministic",
            "answer": "ok",
            "evidence": [],
            "trace": [],
            "freshness": None,
            "verification": {"passed": True},
        }

    agent._run_uncached = fake_uncached
    agent.run("验证状态清理", answer_mode="deterministic")
    assert observed == {
        "pending": [],
        "results": {},
        "active": None,
        "plan": None,
    }


def test_tool_executor_retries_policy_failure_and_emits_every_attempt() -> None:
    calls: list[dict] = []
    events = []

    def flaky(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {
                "status": "error",
                "error": "temporarily_unavailable",
                "error_class": "model_unavailable",
                "retryable": True,
            }
        return {"status": "ok", "result": {"value": 42}}

    policy = ToolCallPolicy(
        timeout_seconds=10,
        max_attempts=2,
        retry_backoff_seconds=0,
        retryable_outcomes=frozenset({"model_failure"}),
        read_only=True,
        idempotent=True,
    )
    executor = ToolExecutor(
        tools={"flaky": flaky},
        policies={"flaky": policy},
        observer=events.append,
    )
    result = executor.execute("flaky", {"x": 1})

    assert result["status"] == "ok"
    assert result["attempts"] == 2
    assert len(calls) == 2
    assert len(events) == 2
    assert events[0].retry_reason is not None
    assert events[1].retry_reason is None


def test_timeout_policy_and_executor_report_timeout_as_retryable() -> None:
    with pytest.raises(ToolCallTimeout):
        invoke_with_timeout(
            lambda: time.sleep(0.1),
            {},
            tool_name="slow",
            timeout_seconds=0.01,
        )

    events = []
    policy = ToolCallPolicy(
        timeout_seconds=0.01,
        max_attempts=2,
        retry_backoff_seconds=0,
        retryable_outcomes=frozenset({"model_failure"}),
        read_only=True,
        idempotent=True,
    )
    executor = ToolExecutor(
        tools={"slow": lambda: time.sleep(0.1)},
        policies={"slow": policy},
        observer=events.append,
    )
    result = executor.execute("slow", {})

    assert result["status"] == "error"
    assert result["outcome_class"] == "model_failure"
    assert result["error"]["code"] == "tool_timeout"
    assert result["attempts"] == 2
    assert len(events) == 2


def test_non_idempotent_side_effect_never_retries_without_explicit_idempotency() -> None:
    calls = []

    def write_tool(**kwargs):
        calls.append(kwargs)
        return {
            "status": "error",
            "error": "service_unavailable",
            "error_class": "model_unavailable",
            "retryable": True,
        }

    policy = ToolCallPolicy(
        timeout_seconds=10,
        max_attempts=3,
        retry_backoff_seconds=0,
        retryable_outcomes=frozenset({"model_failure"}),
        read_only=False,
        idempotent=False,
    )
    executor = ToolExecutor(
        tools={"write_tool": write_tool},
        policies={"write_tool": policy},
    )
    result = executor.execute(
        "write_tool",
        {"idempotency_key": "still-not-idempotent"},
    )
    assert len(calls) == 1
    assert result["attempts"] == 1


def test_materials_agent_facades_use_stage5_components(tmp_path: Path) -> None:
    agent = MaterialsAgent()
    agent.trace_store = ToolTraceStore(tmp_path / "trace.db")
    agent.current_trace_id = "trace_stage5"
    agent.current_context = agent.current_context or __import__(
        "agent.contracts",
        fromlist=["TaskContext"],
    ).TaskContext("user", "session", "task")
    agent.register(
        "echo",
        lambda value: {"status": "ok", "source": "test", "result": {"value": value}},
        policy=ToolCallPolicy(
            timeout_seconds=10,
            max_attempts=1,
            retry_backoff_seconds=0,
            retryable_outcomes=frozenset(),
            read_only=True,
            idempotent=True,
        ),
    )

    result = agent._call_tool("echo", value=7)
    assert result["status"] == "ok"
    assert result["result"]["value"] == 7
    trace = agent.trace_store.get_trace("trace_stage5")
    assert trace[0]["tool_name"] == "echo"

    verification = agent._verify("结果 7", [{
        "tool": "echo",
        "result": result,
    }])
    assert verification["passed"] is True
    assert verification["evidence_items"][0]["tool"] == "echo"


def test_evidence_verifier_classifies_all_provenance_categories() -> None:
    evidence = [
        {
            "tool": "search_literature",
            "result": {
                "status": "ok",
                "source": "local_literature",
                "result": {"results": [{"text": "XRD 峰位偏移。"}]},
            },
        },
        {
            "tool": "extract_curves",
            "result": {
                "status": "ok",
                "source": "plottracer:cv",
                "result": {"curves": [{"points": []}]},
            },
        },
        {
            "tool": "predict_property",
            "result": {
                "status": "ok",
                "source": "local_model:band_gap_rf.pkl",
                "result": {"value": 1.2},
            },
        },
        {
            "tool": "resolve_material",
            "result": {
                "status": "ok",
                "source": "local_phase_catalog",
                "result": {"formula": "LiFePO4"},
            },
        },
        {
            "tool": "agent",
            "result": {
                "status": "ok",
                "source": "Qwen3-14B 通用知识",
                "result": {"text": "通用解释"},
            },
        },
        {
            "tool": "extract_curves",
            "result": {
                "status": "needs_review",
                "source": "plottracer:cv",
                "review_required": True,
                "result": {"curves": []},
            },
        },
    ]

    result = EvidenceVerifier().verify("检测到 1 条曲线", evidence)

    categories = [item["category"] for item in result["evidence_items"]]
    assert categories == [
        "literature_fact",
        "image_extraction",
        "model_prediction",
        "deterministic_tool_result",
        "agent_inference",
        "unknown_or_pending_review",
    ]
    assert result["category_counts"]["literature_fact"] == 1
    assert result["category_counts"]["unknown_or_pending_review"] == 1
    assert result["review_required_count"] == 1


def test_evidence_verifier_reports_missing_source_and_unit_shape() -> None:
    result = EvidenceVerifier().verify(
        "数值 2.5 eV",
        [{
            "tool": "analyze_curve_file",
            "result": {
                "status": "ok",
                "result": {
                    "value": 2.5,
                    "unit": "",
                },
            },
        }],
    )
    assert result["passed"] is True
    assert result["evidence_items"][0]["category"] == "unknown_or_pending_review"
    assert result["provenance_issues"][0]["code"] == "missing_source"
    assert result["unit_issues"][0]["code"] == "empty_or_invalid_unit"


def test_registry_contract_fields_are_complete_for_all_registered_tools() -> None:
    contracts = load_tool_contracts()
    specs = list(iter_tool_specs())

    assert len(contracts) == len(specs) == 44
    assert all(contract.version for contract in contracts.values())
    assert all(contract.timeout_seconds >= 1 for contract in contracts.values())
    assert all(contract.retry_policy for contract in contracts.values())
    assert all(contract.permissions for contract in contracts.values())
    assert contracts["record_experiment"].requires_confirmation is True
    assert contracts["record_experiment"].risk_level in {"medium", "high"}
    assert contracts["extract_curves"].requires_confirmation is False


def test_trace_chain_groups_retries_by_step() -> None:
    invocations = [
        {
            "step_id": 1,
            "tool_name": "search_literature",
            "tool_version": "1.0",
            "attempt": 1,
            "max_attempts": 2,
            "duration_ms": 10.0,
            "status": "error",
            "outcome_class": "model_failure",
            "error_code": "timeout",
            "retry_reason": "model_failure:timeout",
            "review_required": False,
        },
        {
            "step_id": 1,
            "tool_name": "search_literature",
            "tool_version": "1.0",
            "attempt": 2,
            "max_attempts": 2,
            "duration_ms": 20.0,
            "status": "ok",
            "outcome_class": "success",
            "review_required": False,
        },
        {
            "step_id": 2,
            "tool_name": "finish",
            "tool_version": "1.0",
            "attempt": 1,
            "max_attempts": 1,
            "duration_ms": 0.0,
            "status": "ok",
            "outcome_class": "success",
            "review_required": False,
        },
    ]
    chain = build_trace_chain(invocations)
    assert chain["step_count"] == 2
    assert chain["invocation_count"] == 3
    assert chain["steps"][0]["attempts"] == 2
    assert chain["steps"][0]["duration_ms"] == 30.0
    assert chain["steps"][0]["retry_reasons"] == ["model_failure:timeout"]


def test_trace_api_returns_grouped_step_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invocations = [
        {
            "step_id": 1,
            "tool_name": "search_literature",
            "tool_version": "1.0",
            "attempt": 1,
            "max_attempts": 2,
            "duration_ms": 12.0,
            "status": "error",
            "outcome_class": "model_failure",
            "error_code": "timeout",
            "retry_reason": "model_failure:timeout",
            "review_required": False,
        },
        {
            "step_id": 1,
            "tool_name": "search_literature",
            "tool_version": "1.0",
            "attempt": 2,
            "max_attempts": 2,
            "duration_ms": 8.0,
            "status": "ok",
            "outcome_class": "success",
            "review_required": False,
        },
    ]

    class FakeStore:
        def get_trace(self, trace_id: str, *, user_id: str | None = None):
            assert trace_id == "trace_api_chain"
            assert user_id is None
            return invocations

    monkeypatch.setattr(api, "TRACE_STORE", FakeStore())
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")
    response = TestClient(api.app).get("/v1/traces/trace_api_chain")

    assert response.status_code == 200
    payload = response.json()
    assert payload["trace_id"] == "trace_api_chain"
    assert payload["chain"]["step_count"] == 1
    assert payload["chain"]["invocation_count"] == 2
    assert payload["chain"]["steps"][0]["attempts"] == 2
    assert payload["chain"]["steps"][0]["duration_ms"] == 20.0
