from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from agent.workflows import (
    PRODUCT_SCHEMA,
    ResearchTaskRunner,
    WorkflowExecutor,
    WorkflowProductizer,
    validate_product_envelope,
    validate_workflow_contract_catalog,
    workflow_product_contracts,
)


ROOT = Path(__file__).resolve().parents[2]


def _entity_refs() -> list[dict]:
    common = {
        "source_id": "fixture",
        "source_permission_ref": "permission:fixture:local-audit",
        "provenance_refs": ["fixture://provenance/material-and-structure"],
    }
    return [
        {
            **common,
            "kind": "material",
            "entity_id": "material:Si",
            "source_record_id": "fixture:si",
            "formula": "Si",
            "chemical_system": "Si",
        },
        {
            **common,
            "kind": "structure",
            "entity_id": "structure:Si",
            "material_id": "material:Si",
            "structure_id": "fixture:si-diamond",
            "structure_sha256": "a" * 64,
            "match_status": "verified",
        },
    ]


def _material_tools(calls: list[str]) -> dict:
    def parse_composition(formula: str) -> dict:
        calls.append("parse_composition")
        return {
            "status": "ok",
            "source": "test_parser",
            "formula": formula,
            "elements": ["Si"],
            "molar_mass_g_mol": 28.085,
        }

    def predict_xrd_peaks(formula: str, **_: object) -> dict:
        calls.append("predict_xrd_peaks")
        return {
            "status": "ok",
            "source": "test_local_cif",
            "result": {
                "formula": formula,
                "peaks": [28.4, 47.3],
                "wavelength": "Cu Kalpha",
                "artifacts": [
                    "artifacts/xrd_peaks.json",
                    "artifacts/phase_matches.json",
                ],
            },
        }

    return {
        "parse_composition": parse_composition,
        "predict_xrd_peaks": predict_xrd_peaks,
    }


def test_phase2_contract_catalog_covers_workflows_and_demo_routes() -> None:
    catalog = workflow_product_contracts()
    assert validate_workflow_contract_catalog() == []
    assert {
        item["workflow_id"] for item in catalog["workflow_contracts"]
    } == {
        "paper_to_knowledge",
        "paper_figures_to_curves",
        "material_structure_xrd",
        "multi_source_evidence_qa",
    }
    assert set(catalog["demo_routes"]) == {"D01", "D02", "D03", "D04"}
    assert catalog["demo_routes"]["D04"]["adapter"] == (
        "WorkflowProductizer.adopt_research_task_result"
    )
    assert catalog["product_envelope"]["storage_policy"] == {
        "stateless_projection": True,
        "creates_job_state": False,
        "creates_trace_database": False,
        "creates_review_database": False,
        "copies_artifacts": False,
    }
    assert all(
        item["epistemic_boundaries"]["scientific_verified"] is False
        for item in catalog["workflow_contracts"]
    )


def test_productizer_connects_registry_quality_artifacts_trace_and_review() -> None:
    calls: list[str] = []
    productizer = WorkflowProductizer(
        WorkflowExecutor(_material_tools(calls))
    )
    result = productizer.execute(
        "material_structure_xrd",
        {"formula": "Si", "max_two_theta": 80.0},
        entity_refs=_entity_refs(),
        execution_mode="live",
        trace_id="trace_phase2_material",
    )

    assert validate_product_envelope(result) == []
    assert result["schema_version"] == PRODUCT_SCHEMA
    assert result["workflow_id"] == "material_structure_xrd"
    assert result["demo_route"] == "D03"
    assert result["status"] == "verified"
    assert calls == ["parse_composition", "predict_xrd_peaks"]
    assert result["trace_id"] == "trace_phase2_material"
    assert result["registry_binding"]["status"] == "validated"
    assert result["registry_binding"]["entity_count"] == 2
    assert result["registry_binding"]["permission_state"] == "not_evaluated"
    assert result["quality"]["status"] == "verified"
    assert result["quality"]["trace_id"] == "trace_phase2_material"
    assert result["artifact_manifest"]["completeness"] == "complete"
    assert result["artifact_manifest"]["item_count"] == 2
    assert {
        item["artifact_ref"] for item in result["artifact_manifest"]["items"]
    } == {"artifacts/xrd_peaks.json", "artifacts/phase_matches.json"}
    assert result["review_handoff"]["required"] is False
    assert result["review_handoff"]["persisted"] is False
    assert result["epistemic_state"]["contract_verified"] is True
    assert result["epistemic_state"]["live_service_verified"] is False
    assert result["epistemic_state"]["scientifically_verified"] is False
    assert result["epistemic_state"]["production_approved"] is False
    assert result["boundaries"]["job_state_created"] is False
    assert result["boundaries"]["review_database_created"] is False


def test_invalid_registry_refs_fail_before_any_tool_call() -> None:
    calls: list[str] = []
    productizer = WorkflowProductizer(
        WorkflowExecutor(_material_tools(calls))
    )
    invalid_curve = {
        "kind": "curve",
        "entity_id": "curve:proxy",
        "panel_id": "panel:missing",
        "curve_id": "fixture:curve:proxy",
        "coordinate_space": "pixel",
        "x_unit": "pixel",
        "y_unit": "pixel",
        "source_permission_ref": "permission:fixture:local-audit",
        "provenance_refs": ["fixture://provenance"],
        "label_origin": "starrydata2_csv",
        "truth_tier": "human_gold",
    }
    result = productizer.execute(
        "material_structure_xrd",
        {"formula": "Si"},
        entity_refs=[invalid_curve],
        trace_id="trace_phase2_preflight",
    )

    assert calls == []
    assert result["execution_origin"] == "preflight_rejected"
    assert result["registry_binding"]["status"] == "rejected"
    assert "derived_or_proxy_label_cannot_claim_human_truth" in (
        result["registry_binding"]["validation"]["errors"][0]
    )
    assert result["execution_state"]["tool_call_count"] == 0
    assert result["status"] == "needs_review"
    assert result["review_handoff"]["required"] is True
    assert result["review_handoff"]["persisted"] is False
    assert result["trace"]["trace_id"] == "trace_phase2_preflight"
    assert validate_product_envelope(result) == []


def test_degraded_execution_is_preserved_as_review_handoff() -> None:
    def parse_composition(formula: str) -> dict:
        return {
            "status": "ok",
            "source": "test_parser",
            "result": {"formula": formula},
        }

    def predict_xrd_peaks(formula: str, **_: object) -> dict:
        return {
            "status": "degraded",
            "source": "fallback_xrd",
            "fallback_used": True,
            "fallback_tool": "fallback_xrd",
            "fallback_reason": "local_cif_unavailable",
            "result": {"formula": formula, "peaks": [28.4]},
        }

    productizer = WorkflowProductizer(WorkflowExecutor({
        "parse_composition": parse_composition,
        "predict_xrd_peaks": predict_xrd_peaks,
    }))
    result = productizer.execute(
        "material_structure_xrd",
        {"formula": "Si"},
        trace_id="trace_phase2_degraded",
    )

    assert result["status"] == "degraded"
    assert result["quality"]["status"] == "degraded"
    assert result["quality"]["answer_allowed"] is True
    assert result["quality"]["presentation_mode"] == "caveated"
    assert result["artifact_manifest"]["completeness"] == "missing"
    assert result["review_handoff"]["required"] is True
    assert "local_cif_unavailable" in result["review_handoff"]["reasons"]
    assert "expected_artifact_missing" in result["review_handoff"]["reasons"]
    assert result["epistemic_state"]["scientifically_verified"] is False


def test_failed_tool_cannot_claim_contract_or_scientific_verification() -> None:
    def parse_composition(formula: str) -> dict:
        return {
            "status": "ok",
            "source": "test_parser",
            "result": {"formula": formula},
        }

    def predict_xrd_peaks(formula: str, **_: object) -> dict:
        return {
            "status": "error",
            "error": "model_unavailable",
            "error_class": "model_unavailable",
            "retryable": False,
            "source": "test_local_cif",
        }

    result = WorkflowProductizer(WorkflowExecutor({
        "parse_composition": parse_composition,
        "predict_xrd_peaks": predict_xrd_peaks,
    })).execute(
        "material_structure_xrd",
        {"formula": "Si"},
        trace_id="trace_phase2_failed",
    )

    assert result["status"] == "failed"
    assert result["quality"]["status"] == "failed"
    assert result["quality"]["answer_allowed"] is False
    assert result["epistemic_state"]["contract_verified"] is False
    assert result["epistemic_state"]["scientifically_verified"] is False
    assert result["review_handoff"]["required"] is True
    assert result["review_handoff"]["persisted"] is False


def test_d04_adopts_existing_research_task_result_without_second_store(
    tmp_path: Path,
) -> None:
    def validate_recipe_record(**_: object) -> dict:
        return {"status": "ok", "source": "test", "result": {"valid": True}}

    def record_experiment(**_: object) -> dict:
        return {
            "status": "ok",
            "source": "test_eln_copy",
            "result": {"experiment_id": "exp-test"},
        }

    runner = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path / "runner",
        tools={
            "validate_recipe_record": validate_recipe_record,
            "record_experiment": record_experiment,
        },
        allow_confirmed_writes=True,
    )
    legacy_result = runner.run_case(
        {
            "case_id": "d04_eln_productization",
            "task_type": "eln",
            "expected_tools": ["validate_recipe_record", "record_experiment"],
            "input": {
                "question": "隔离 ELN 写入",
                "requested_operation": "record_experiment",
                "record": {"formula": "NaCl", "process": [{"step": "mix"}]},
                "confirmed": True,
            },
        }
    )
    assert legacy_result["execution_status"] == "executed_verified"

    productizer = WorkflowProductizer(WorkflowExecutor({}))
    result = productizer.adopt_research_task_result(legacy_result)

    assert validate_product_envelope(result) == []
    assert result["schema_version"] == PRODUCT_SCHEMA
    assert result["demo_route"] == "D04"
    assert result["workflow_id"] == "research_task:eln"
    assert result["execution_origin"] == "adopted_research_task_result"
    assert result["execution_state"]["raw_schema_version"] == (
        "mat-ai/research-task-execution/v1"
    )
    assert result["artifact_manifest"]["completeness"] == "not_applicable"
    assert result["review_handoff"]["persisted"] is False
    assert result["epistemic_state"]["scientifically_verified"] is False
    assert result["epistemic_state"]["production_approved"] is False
    assert result["boundaries"]["job_state_created"] is False
    assert result["boundaries"]["trace_database_created"] is False
    assert result["boundaries"]["review_database_created"] is False


def test_d04_adapter_rejects_out_of_scope_task_type() -> None:
    productizer = WorkflowProductizer(WorkflowExecutor({}))
    with pytest.raises(ValueError, match="outside D04 productization scope"):
        productizer.adopt_research_task_result({
            "schema_version": "mat-ai/research-task-execution/v1",
            "task_type": "pdf_parse",
        })


def test_product_envelope_cannot_promote_science_or_persist_review() -> None:
    productizer = WorkflowProductizer(
        WorkflowExecutor(_material_tools([]))
    )
    result = productizer.execute(
        "material_structure_xrd",
        {"formula": "Si"},
        execution_mode="live",
    )
    broken = deepcopy(result)
    broken["epistemic_state"]["scientifically_verified"] = True
    broken["epistemic_state"]["production_approved"] = True
    broken["review_handoff"]["persisted"] = True

    errors = validate_product_envelope(broken)
    assert "scientifically_verified_must_remain_false" in errors
    assert "production_approved_must_remain_false" in errors
    assert "review_handoff_must_not_persist" in errors


def test_phase2_generator_check_mode_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/build_roadmap_phase2.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ROADMAP_PHASE2_CHECK=passed" in result.stdout
