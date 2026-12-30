from __future__ import annotations

import json
from pathlib import Path

from agent.planning import PlanValidator
from agent.tool_registry import load_tool_contracts
from agent.trace_store import ToolTraceStore
from agent.workflows import (
    TASK_TYPES,
    WORKFLOW_IDS,
    AgentTaskVerifier,
    TaskRoute,
    TaskRouter,
    TraceBundleBuilder,
    WorkflowExecutor,
    build_workflow_plan,
)
from agent.workflows.acceptance import audit_evaluation_set


ROOT = Path(__file__).resolve().parents[2]


def test_stage11_task_router_is_deterministic_and_delegates_ambiguity() -> None:
    router = TaskRouter()

    for task_type in TASK_TYPES:
        route = router.route(
            "unstructured request",
            explicit_task_type=task_type,
        )
        assert route.task_type == task_type
        assert route.status == "contract_verified"
        payload = route.as_dict()
        assert {
            "task_type", "required_tools", "required_inputs",
            "execution_plan", "verification_requirements",
            "expected_artifacts",
        } <= set(payload)

    pdf_route = router.route(
        "parse this",
        attachment_type="pdf",
    )
    assert pdf_route.task_type == "pdf_parse"

    ambiguous = router.route("请帮我处理这个材料任务")
    assert ambiguous.task_type == "unclassified"
    assert ambiguous.status == "needs_review"
    assert ambiguous.metadata["requires_semantic_routing"] is True

    semantic = router.route(
        "请帮我处理这个材料任务",
        semantic_router=lambda _question, _tasks: {
            "task_type": "literature_search",
            "confidence": 0.9,
        },
    )
    assert semantic.task_type == "literature_search"
    assert semantic.route_source == "semantic_router"

    unknown = router.route(
        "request",
        explicit_task_type="made_up_task",
    )
    assert unknown.task_type == "unclassified"
    assert unknown.status == "needs_review"


def test_stage11_four_workflow_plans_pass_existing_plan_validator() -> None:
    contracts = load_tool_contracts()
    validator = PlanValidator(contracts)
    inputs = {
        "paper_to_knowledge": {
            "pdf_path": "paper.pdf",
            "output_dir": "out",
            "query": "XRD",
        },
        "paper_figures_to_curves": {
            "pdf_path": "paper.pdf",
            "figure_label": "1",
        },
        "material_structure_xrd": {
            "formula": "Si",
            "observed_peaks": [28.4, 47.3],
        },
        "multi_source_evidence_qa": {
            "query": "XRD Rietveld",
            "formula": "NaCl",
            "include_composition": True,
        },
    }
    planned = set()
    for workflow_id in WORKFLOW_IDS:
        plan = build_workflow_plan(workflow_id, inputs[workflow_id])
        validation = validator.validate(plan)
        assert validation.valid, validation.to_dict()
        assert validation.executable, validation.to_dict()
        assert plan.metadata["workflow_id"] == workflow_id
        planned.add(workflow_id)
    assert planned == set(WORKFLOW_IDS)


def test_stage11_workflow_executor_verifies_and_preserves_degradation() -> None:
    def parse_composition(formula: str) -> dict:
        return {
            "status": "ok",
            "formula": formula,
            "elements": ["Si"],
            "molar_mass_g_mol": 28.085,
            "source": "test_parser",
        }

    def predict_xrd_peaks(formula: str, **_: object) -> dict:
        return {
            "status": "ok",
            "source": "test_cif",
            "result": {"formula": formula, "peaks": [28.4, 47.3]},
            "param": {"wavelength": "Cu Kalpha"},
        }

    executor = WorkflowExecutor({
        "parse_composition": parse_composition,
        "predict_xrd_peaks": predict_xrd_peaks,
    })
    result = executor.execute(
        "material_structure_xrd",
        {"formula": "Si"},
    )
    assert result["status"] == "verified"
    assert result["verification"]["passed"] is True
    assert [call["tool"] for call in result["tool_calls"]] == [
        "parse_composition", "predict_xrd_peaks",
    ]
    bundle = result["trace_bundle"]
    assert bundle["trace_id"] == result["trace_id"]
    assert bundle["final_status"] == "verified"
    assert len(bundle["tool_calls"]) == 2

    def degraded_xrd(formula: str, **_: object) -> dict:
        return {
            "status": "degraded",
            "source": "fallback_engine",
            "fallback_used": True,
            "fallback_tool": "fallback_xrd",
            "reason": "test degradation",
            "result": {"formula": formula},
        }

    degraded_executor = WorkflowExecutor({
        "parse_composition": parse_composition,
        "predict_xrd_peaks": degraded_xrd,
    })
    degraded = degraded_executor.execute(
        "material_structure_xrd",
        {"formula": "Si"},
    )
    assert degraded["status"] == "degraded"
    assert degraded["verification"]["review_required"] is True
    assert degraded["trace_bundle"]["fallback_attempts"]


def test_stage11_agent_verifier_detects_conflict_and_missing_source() -> None:
    verifier = AgentTaskVerifier()
    route = TaskRoute(
        task_type="material_property",
        required_tools=("property_tool",),
        required_inputs=("formula",),
        execution_plan=(),
        verification_requirements=("source_provenance",),
        expected_artifacts=(),
        workflow_id="multi_source_evidence_qa",
    )
    calls = [
        {
            "tool": "property_tool",
            "args": {"formula": "TiO2"},
            "envelope": {
                "tool": "property_tool",
                "status": "ok",
                "source": "source_a",
                "result": {
                    "formula": "TiO2",
                    "property": "band_gap",
                    "value": 3.0,
                    "unit": "eV",
                },
            },
        },
        {
            "tool": "property_tool",
            "args": {"formula": "TiO2"},
            "envelope": {
                "tool": "property_tool",
                "status": "ok",
                "source": "source_b",
                "result": {
                    "formula": "TiO2",
                    "property": "band_gap",
                    "value": 3.2,
                    "unit": "eV",
                },
            },
        },
    ]
    result = verifier.verify(route, calls)
    assert result["status"] == "needs_review"
    assert result["conflicts"]
    assert result["review_required"] is True

    missing_source = verifier.verify(
        route,
        [{
            "tool": "property_tool",
            "args": {},
            "envelope": {
                "tool": "property_tool",
                "status": "ok",
                "result": {"value": 1.0, "unit": "eV"},
            },
        }],
    )
    assert missing_source["status"] == "needs_review"
    assert missing_source["provenance_issues"]


def test_stage11_trace_bundle_reuses_tool_trace_store(tmp_path: Path) -> None:
    store = ToolTraceStore(tmp_path / "trace.db")
    trace_id = store.new_trace_id()
    for step_id, tool in ((1, "parse_composition"), (2, "predict_xrd_peaks")):
        store.record(
            trace_id=trace_id,
            user_id="local-user",
            session_id="stage11",
            task_id="stage11-task",
            step_id=step_id,
            tool_name=tool,
            tool_version="1.0",
            attempt=1,
            max_attempts=1,
            started_at="2026-12-25T00:00:00+00:00",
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
            result={"status": "ok", "source": "test"},
        )
    store.record_model_trace({
        "trace_id": trace_id,
        "model_id": "test-model",
        "task": "stage11",
        "status": "ok",
    })

    bundle = TraceBundleBuilder().from_trace_store(
        store,
        trace_id,
        task_id="stage11-task",
        user_intent="verify trace bundle",
        final_status="verified",
    )
    assert bundle["schema_version"] == "mat-ai/trace-bundle/v1"
    assert bundle["trace_id"] == trace_id
    assert [item["tool"] for item in bundle["tool_calls"]] == [
        "parse_composition", "predict_xrd_peaks",
    ]
    assert bundle["model_calls"][0]["model_id"] == "test-model"
    assert bundle["final_status"] == "verified"


def test_stage11_research_task_evaluation_set_is_contract_complete() -> None:
    path = ROOT / "configs/evaluation/research_tasks.v1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    audit = audit_evaluation_set(path)
    assert audit["ok"] is True
    assert 30 <= audit["case_count"] <= 50
    assert audit["executed_case_count"] == 0
    assert audit["not_run_case_count"] == len(payload["cases"])
    assert set(audit["task_type_counts"]) == set(TASK_TYPES)
    assert set(audit["workflow_counts"]) == set(WORKFLOW_IDS)
