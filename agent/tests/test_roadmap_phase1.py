from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from agent.execution import ToolExecutor
from agent.orchestration import OrchestrationRuntime
from agent.tool_contracts import ToolCallPolicy, normalize_tool_result
from agent.workflows import TraceBundleBuilder, WorkflowExecutor
from matcurvs_patch.data_governance.unified_registry import (
    build_permission_view,
    merge_logical_view,
    permission_decision,
    validate_entity_ref,
)
from matcurvs_patch.runtime.model_admission import (
    build_model_admission_table,
    evaluate_model_record,
)
from matcurvs_patch.runtime.model_contracts import ModelSpec
from matcurvs_patch.runtime.model_registry import ModelRegistry


ROOT = Path(__file__).resolve().parents[2]
APPROVAL = {
    "approver": "test-reviewer",
    "timestamp": "2026-12-30T00:00:00Z",
    "scope": "test-only approval",
    "evidence_id": "evidence://test",
}


def _spec(model_id: str = "test-model") -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        task="test",
        model_type="test",
        paths=("models/test.bin",),
        sha256="a" * 64,
        expected_bytes=4,
        device="cpu",
        status="published",
        adapter="test",
        source_group="test",
        config={},
        metadata={"profiles": ["test"]},
    )


def test_model_admission_requires_separate_non_runtime_evidence() -> None:
    spec = _spec()
    asset = {
        "id": spec.model_id,
        "role": "test model",
        "license": {
            "spdx": "Apache-2.0",
            "verification": "test fixture",
        },
    }
    base = dict(
        manifest_asset=asset,
        runtime_binding_verified=True,
        runtime_binding_source="test_registry",
        weight_integrity_verified=True,
        manifest_path="deploy/model_assets.manifest.json",
    )

    runtime_only = evaluate_model_record(spec, **base)
    assert runtime_only["admission_state"] == "runtime_binding_verified"
    assert runtime_only["gates"]["scientifically_evaluated"] is False
    assert runtime_only["gates"]["candidate_accepted"] is False
    assert runtime_only["gates"]["production_approved"] is False

    smoke_as_science = evaluate_model_record(
        spec,
        **base,
        admission_evidence={
            "scientific_evaluation": {
                "status": "verified",
                "verification_kind": "runtime_only",
                "scope": "smoke test",
                "evidence_refs": ["docs/test.md"],
            }
        },
    )
    assert smoke_as_science["gates"]["scientifically_evaluated"] is False

    approved = evaluate_model_record(
        spec,
        **base,
        admission_evidence={
            "scientific_evaluation": {
                "status": "verified",
                "verification_kind": "independent_reference",
                "scope": "declared test scope",
                "evidence_refs": ["docs/scientific.md"],
            },
            "candidate_acceptance": {
                "status": "accepted",
                "approval": APPROVAL,
                "evidence_refs": ["docs/candidate.md"],
            },
            "production_approval": {
                "status": "approved",
                "approval": APPROVAL,
                "evidence_refs": ["docs/production.md"],
            },
            "release_license_approval": APPROVAL,
        },
    )
    assert approved["gates"]["scientifically_evaluated"] is True
    assert approved["gates"]["candidate_accepted"] is True
    assert approved["gates"]["production_approved"] is True
    assert approved["admission_state"] == "production_approved"


def test_model_admission_actual_registry_never_infers_science_or_promotion() -> None:
    registry = ModelRegistry.from_manifest(
        ROOT / "deploy/model_assets.manifest.json",
        root=ROOT,
    )
    table = build_model_admission_table(
        registry,
        manifest_path=ROOT / "deploy/model_assets.manifest.json",
    )
    assert table["summary"]["registered_model_count"] == 13
    assert table["summary"]["scientifically_evaluated_count"] == 0
    assert table["summary"]["candidate_accepted_count"] == 0
    assert table["summary"]["production_approved_count"] == 0
    assert table["promotion_allowed"] is False
    assert all(model["gates"]["production_approved"] is False for model in table["models"])


def _entity_chain() -> list[dict]:
    common = {
        "source_id": "fixture",
        "source_permission_ref": "permission:fixture:local",
        "provenance_refs": ["fixture://provenance"],
    }
    return [
        {
            **common,
            "kind": "material",
            "entity_id": "material:1",
            "source_record_id": "fixture:m1",
            "formula": "SiO2",
            "chemical_system": "O-Si",
        },
        {
            **common,
            "kind": "structure",
            "entity_id": "structure:1",
            "material_id": "material:1",
            "structure_id": "fixture:s1",
            "structure_sha256": "b" * 64,
            "match_status": "candidate",
        },
        {
            **common,
            "kind": "paper",
            "entity_id": "paper:1",
            "paper_id": "fixture:p1",
        },
        {
            **common,
            "kind": "figure",
            "entity_id": "figure:1",
            "paper_id": "paper:1",
            "figure_id": "fixture:f1",
        },
        {
            **common,
            "kind": "panel",
            "entity_id": "panel:1",
            "figure_id": "figure:1",
            "panel_id": "fixture:panel1",
        },
        {
            **common,
            "kind": "curve",
            "entity_id": "curve:1",
            "panel_id": "panel:1",
            "curve_id": "fixture:c1",
            "coordinate_space": "pixel",
            "x_unit": "pixel",
            "y_unit": "pixel",
            "label_origin": "starrydata2_csv",
            "truth_tier": "human_gold",
        },
    ]


def test_unified_registry_contract_rejects_proxy_gold_and_broken_links() -> None:
    chain = _entity_chain()
    curve_errors = validate_entity_ref(chain[-1])
    assert "derived_or_proxy_label_cannot_claim_human_truth" in curve_errors

    safe_chain = [dict(item) for item in chain]
    safe_chain[-1]["truth_tier"] = "agreement_only"
    view = merge_logical_view(
        material_refs=[safe_chain[0]],
        structure_refs=[safe_chain[1]],
        paper_refs=[safe_chain[2]],
        figure_refs=[safe_chain[3]],
        panel_refs=[safe_chain[4]],
        curve_refs=[safe_chain[5]],
    )
    assert view["validation"]["ok"] is True
    assert len(view["records"]) == 6

    broken_curve = dict(safe_chain[-1], panel_id="panel:missing")
    broken_view = merge_logical_view(
        paper_refs=[safe_chain[2]],
        figure_refs=[safe_chain[3]],
        panel_refs=[safe_chain[4]],
        curve_refs=[broken_curve],
    )
    assert broken_view["validation"]["ok"] is False
    assert any(
        error.startswith("unresolved_parent:curve:1")
        for error in broken_view["validation"]["errors"]
    )


def test_permission_decision_requires_complete_service_exposure_approval() -> None:
    record = {
        "license_verified": True,
        "production_allowed": True,
        "external_exposure_allowed": True,
        "local_audit_allowed": True,
        "research_use_allowed": True,
        "internal_research_approval": APPROVAL,
        "evidence_refs": ["docs/permission.json"],
    }
    assert permission_decision(record, "internal_production")["allowed"] is False
    assert permission_decision(record, "external_exposure")["allowed"] is False

    partial = dict(record, service_exposure_approval={"approver": "reviewer"})
    assert permission_decision(partial, "internal_production")["allowed"] is False

    approved = dict(record, service_exposure_approval=APPROVAL)
    assert permission_decision(approved, "internal_production")["allowed"] is True
    assert permission_decision(approved, "external_exposure")["allowed"] is True

    view = build_permission_view({
        "records": [{
            "dataset_id": "fixture",
            "license_verified": True,
            "training_allowed": "allowed",
            "internal_production_allowed": True,
            "external_exposure_allowed": True,
        }]
    })
    assert view["summary"]["internal_production_allowed_count"] == 0
    assert view["summary"]["external_exposure_allowed_count"] == 0


def test_tool_executor_propagates_trace_without_breaking_strict_tools() -> None:
    policy = ToolCallPolicy(
        timeout_seconds=10,
        max_attempts=1,
        retry_backoff_seconds=0,
        retryable_outcomes=frozenset(),
        read_only=True,
        idempotent=True,
    )
    received: list[dict] = []
    events = []

    def with_trace(value: int, trace_id: str | None = None) -> dict:
        received.append({"value": value, "trace_id": trace_id})
        return {"status": "ok", "result": {"value": value}}

    def without_trace(**kwargs) -> dict:
        received.append(dict(kwargs))
        return {"status": "ok", "result": {"received": dict(kwargs)}}

    executor = ToolExecutor(
        tools={"with_trace": with_trace, "without_trace": without_trace},
        policies={"with_trace": policy, "without_trace": policy},
        observer=events.append,
    )
    first = executor.execute("with_trace", {"value": 7}, trace_id="trace_phase1")
    assert received[0] == {"value": 7, "trace_id": "trace_phase1"}
    assert first["trace_id"] == "trace_phase1"
    assert events[0].trace_id == "trace_phase1"

    second = executor.execute("without_trace", {"value": 8}, trace_id="trace_phase1")
    assert "trace_id" not in received[1]
    assert second["trace_id"] == "trace_phase1"


def test_normalized_tool_result_exposes_trace_id_only_in_envelope() -> None:
    envelope = normalize_tool_result(
        "trace_tool",
        {
            "status": "ok",
            "trace_id": "trace_envelope_only",
            "result": {"value": 7},
        },
    )
    assert envelope.trace_id == "trace_envelope_only"
    assert "trace_id" not in envelope.result


def test_workflow_executor_reuses_factory_and_propagates_trace() -> None:
    called_factories: list[ToolExecutor] = []

    def factory(**options) -> ToolExecutor:
        executor = ToolExecutor(**options)
        called_factories.append(executor)
        return executor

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
        }

    executor = WorkflowExecutor(
        {"parse_composition": parse_composition, "predict_xrd_peaks": predict_xrd_peaks},
        tool_executor_factory=factory,
    )
    result = executor.execute(
        "material_structure_xrd",
        {"formula": "Si"},
        trace_id="trace_workflow_phase1",
    )
    assert called_factories
    assert result["trace_id"] == "trace_workflow_phase1"
    assert all(call["trace_id"] == "trace_workflow_phase1" for call in result["tool_calls"])
    assert all(
        call["envelope"]["trace_id"] == "trace_workflow_phase1"
        for call in result["tool_calls"]
    )


def test_orchestration_runtime_assembly_is_used_by_workflow_executor() -> None:
    runtime = OrchestrationRuntime()
    calls: list[str] = []
    original_tool_executor = runtime.tool_executor

    def observed_tool_executor(**options):
        calls.append("tool_executor")
        return original_tool_executor(**options)

    runtime.tool_executor = observed_tool_executor  # type: ignore[method-assign]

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
        }

    workflow = runtime.workflow_executor(
        tools={
            "parse_composition": parse_composition,
            "predict_xrd_peaks": predict_xrd_peaks,
        }
    )
    result = workflow.execute(
        "material_structure_xrd",
        {"formula": "Si"},
        trace_id="trace_runtime_assembly",
    )
    assert calls == ["tool_executor"]
    assert result["trace_id"] == "trace_runtime_assembly"


def test_orchestration_contract_and_trace_mismatch_are_fail_closed() -> None:
    contract = OrchestrationRuntime.component_contract()
    assert contract["single_orchestrator"] is True
    assert contract["second_execution_state_store"] is False

    bundle = TraceBundleBuilder().build(
        task_id="task",
        trace_id="trace-expected",
        user_intent="test",
        tool_calls=[
            {"tool": "a", "envelope": {"status": "ok"}},
            {"tool": "b", "trace_id": "trace-other", "envelope": {"status": "ok"}},
        ],
        final_status="verified",
    )
    assert bundle["tool_calls"][0]["trace_id"] == "trace-expected"
    assert bundle["tool_calls"][1]["trace_id"] == "trace-other"
    assert bundle["review_required"] is True
    assert any(
        item.get("code") == "trace_id_mismatch"
        for item in bundle["errors"]
    )


def test_phase1_generator_check_mode_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/build_roadmap_phase1.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ROADMAP_PHASE1_CHECK=passed" in result.stdout
