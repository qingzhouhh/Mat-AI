from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from matcurvs_patch.runtime import stage20_wp7_release_evaluation as wp7


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _probe_fixture() -> dict[str, object]:
    return {
        "orchestration": {
            "ok": True,
            "planner_mode": "deterministic_test_double",
            "registry_tool_count": 44,
            "contract_count": 44,
            "plan_valid": True,
            "plan_executable": True,
            "selected_tool": "analyze_curve_file",
            "execution_status": "ok",
            "trace_id": "trace_fixture",
            "trace_step_count": 1,
            "trace_persisted": True,
        },
        "mcp": {
            "ok": True,
            "server_count": 7,
            "declared_tool_count": 44,
            "exposed_tool_count": 44,
            "contract_count": 44,
            "contracts_match_registry": True,
            "servers": [],
        },
        "pdf": {
            "ok": True,
            "status": "ok",
            "backend": "fixture",
            "page_count": 13,
            "image_count": 3,
            "paper_path": "paper.pdf",
            "paper_sha256": "a" * 64,
        },
        "matcurvs": {
            "ok": True,
            "primary_class": "xrd_or_spectrum",
            "recommended_route": "analyze_xrd_image",
            "curve_count": 1,
            "curve_count_confidence": 0.1,
            "curve_count_status": "degraded",
            "degradation_reasons": ["low_confidence_curve_count"],
        },
        "curves_xrd": {
            "ok": True,
            "curve_peaks": {
                "status": "ok",
                "coordinate_space": "real",
                "peak_count": 2,
                "peaks": [],
            },
            "raman": {"status": "ok", "id_ig_ratio": 0.7},
            "xrd_prediction": {
                "status": "ok",
                "formula": "NaCl",
                "method": "ideal_kinematic_powder",
                "peak_count": 5,
                "first_peaks": [],
            },
            "xrd_phase_match": {
                "status": "ok",
                "candidate_count": 1,
                "review_required": True,
            },
        },
        "electrochem": {
            "ok": True,
            "eis": {
                "status": "ok",
                "nyquist_geometry_only": True,
                "real_axis_crossings": [7.5, 65.0],
                "metrics": [],
                "warnings": ["not an equivalent-circuit fit"],
                "assumptions": [],
            },
            "gcd": {
                "status": "ok",
                "specific_capacity_mAh_g": 1000.0,
                "energy_density_Wh_kg": 3500.0,
                "duration_s": 3600.0,
                "warnings": [],
                "assumptions": [],
            },
            "missing_inputs": {
                "status": "needs_review",
                "contract_status": "insufficient_input",
                "review_required": True,
                "missing_parameters": [
                    "current_a",
                    "sample_mass_g",
                    "time_unit",
                    "voltage_unit",
                ],
            },
        },
        "materials": {
            "ok": True,
            "access_mode": "local_audit",
            "production_access_mode": "production",
            "production_fail_closed": True,
            "resolution": {"status": "ok", "canonical_formula": "Si"},
            "materials_project": {"status": "ok", "record_count": 1, "records": []},
            "jarvis": {"status": "ok", "record_count": 1, "records": []},
            "starrydata2": {"status": "ok", "record_count": 1, "records": []},
        },
        "literature": {
            "ok": True,
            "query": "LiFePO4",
            "result_count": 2,
            "top_results": [],
            "retrieval_mode": "lexical",
            "corpus_scope": "local_static_snapshot",
        },
        "eln": {
            "ok": True,
            "isolated_database": True,
            "production_database_modified": False,
            "created": "ok",
            "approval": "ok",
            "loaded": "ok",
            "search": "ok",
        },
        "stage18": {
            "ok": True,
            "status": "verified_with_explicit_boundaries",
            "chain_count": 7,
            "summary": {
                "behaviorally_verified_chains": 7,
                "tool_calls": 28,
                "persisted_attempts": 28,
                "model_traces": 2,
            },
            "job_ok": True,
            "job_summary": {"jobs_created": 4},
            "review_ok": True,
            "review_summary": {"training_manifest_lines": 1},
            "trace_ok": True,
            "e2e_1": {
                "chain_id": "e2e_1",
                "behavioral_verified": True,
                "status": "degraded_behavior",
                "trace_id": "trace_e2e_1",
                "evidence_summary": {
                    "pages": 13,
                    "figures": 7,
                    "panels": 12,
                    "line_panels": 12,
                    "captions": 7,
                    "selected_figure_id": "p4_f3",
                    "selected_chart_family": "GCD",
                },
                "artifacts": {"total": 30, "items": []},
            },
            "e2e_5": {
                "chain_id": "e2e_5",
                "behavioral_verified": True,
                "status": "degraded_behavior",
                "trace_id": "trace_e2e_5",
                "evidence_summary": {
                    "figures": 7,
                    "panels": 12,
                    "extracted_curve_count": 2,
                    "coordinate_space": "real",
                    "extraction_status": "degraded",
                    "degradation_reasons": ["legend_binding_unconfirmed"],
                },
                "artifacts": {"total": 6, "items": []},
            },
        },
        "wp6": {
            "ok": True,
            "release_ready": False,
            "summary": {
                "blocker_count": 18,
                "unresolved_blocker_count": 15,
                "formal_release_blocking_count_current": 13,
                "core_agent_blocking_count_current": 1,
            },
            "inference_summary": {
                "registered_model_count": 13,
                "weight_present_count": 11,
                "verified_inference_count": 10,
                "optional_missing_count": 2,
                "scientific_accuracy_independently_verified_count": 0,
            },
            "profiles": [
                {"profile": "chat", "admitted": False, "blocked": True, "excluded": False},
                {"profile": "full_demo", "admitted": False, "blocked": True, "excluded": False},
                {"profile": "project_models", "admitted": False, "blocked": True, "excluded": False},
                {"profile": "rag", "admitted": False, "blocked": False, "excluded": True},
                {
                    "profile": "official_matcurvs_reproduction",
                    "admitted": False,
                    "blocked": False,
                    "excluded": True,
                },
            ],
            "unresolved_blockers": [
                {
                    "blocker_id": f"WP6_5-BLK-{index:03d}",
                    "title": f"fixture blocker {index}",
                    "current_status": "open",
                }
                for index in range(1, 16)
            ],
        },
    }


def _acceptance_fixture(tmp_path: Path) -> dict[str, object]:
    probes = _probe_fixture()
    capability = wp7.build_core_capability_acceptance(tmp_path, probes)
    demo = wp7.build_demo_acceptance(tmp_path, probes)
    regression = {
        "ok": True,
        "summary": {
            "required_command_count": 6,
            "passed_command_count": 6,
        },
    }
    return wp7.build_wp7_acceptance(
        tmp_path,
        candidate_inventory={
            "candidate_kind": "release_candidate",
            "candidate_id": "rc-fixture",
            "candidate_digest": "b" * 64,
            "official": False,
            "release_manifest": False,
            "summary": {"asset_count": 100},
            "git": {"working_tree_clean": False},
        },
        candidate_validation={"ok": True},
        gate_report={
            "release_ready": False,
            "summary": {
                "gate_count": 3,
                "verified_gate_count": 0,
                "open_gate_ids": [
                    "current_release_audit",
                    "evidence_fusion_live_holdout",
                    "rollback_validation",
                ],
            },
            "gates": {},
        },
        gate_validation={"ok": True},
        capability_report=capability,
        demo_report=demo,
        regression_report=regression,
        probes=probes,
    )


def test_capability_matrix_covers_twelve_items_and_marks_matcurvs_partial(
    tmp_path: Path,
) -> None:
    result = wp7.build_core_capability_acceptance(tmp_path, _probe_fixture())
    assert result["ok"] is True
    assert result["status"] == "verified_with_explicit_boundaries"
    assert result["summary"]["capability_count"] == 12
    assert result["summary"]["implemented_real_count"] == 11
    assert result["summary"]["partially_implemented_count"] == 1
    statuses = {
        item["capability_id"]: item["status"] for item in result["capabilities"]
    }
    assert statuses["matcurvs"] == "partially_implemented"
    assert statuses["materials_db"] == "implemented_real"
    assert all(item["runtime_probe_ok"] for item in result["capabilities"])


def test_demo_acceptance_has_four_bounded_demos(tmp_path: Path) -> None:
    result = wp7.build_demo_acceptance(tmp_path, _probe_fixture())
    assert result["ok"] is True
    assert result["status"] == "demo_ready_with_restrictions"
    assert result["summary"] == {
        "demo_count": 4,
        "ready_count": 4,
        "restricted_demo_count": 4,
    }
    assert {item["demo_id"] for item in result["demos"]} == set(wp7.DEMO_IDS)
    demo_a = result["demos"][0]
    assert demo_a["actual_results"]["curve_count"] == 2
    assert any("legend_binding_unconfirmed" in item for item in demo_a["boundaries"])


def test_final_acceptance_stays_demo_ready_but_not_release_ready(
    tmp_path: Path,
) -> None:
    result = _acceptance_fixture(tmp_path)
    validation = wp7.validate_wp7_acceptance(result)
    assert validation == {"ok": True, "errors": []}
    assert result["status"] == "demo_ready_with_restrictions"
    assert result["wp7_7_decision"] == "demo_ready_with_restrictions"
    assert result["demo_ready"] is True
    assert result["release_ready"] is False
    assert result["formal_release_manifest_created"] is False
    assert result["summary"]["mcp_server_count"] == 7
    assert result["summary"]["mcp_tool_count"] == 44
    assert result["summary"]["wp6_unresolved_blocker_count"] == 15
    assert result["decision_levels"]["formal_production_release"]["status"] == "blocked"


def test_acceptance_validator_rejects_formal_release_claim(tmp_path: Path) -> None:
    result = _acceptance_fixture(tmp_path)
    result["release_ready"] = True
    validation = wp7.validate_wp7_acceptance(result)
    assert validation["ok"] is False
    assert "release_ready_must_remain_false_without_formal_manifest" in validation["errors"]


def test_regression_command_records_output_and_timeout(tmp_path: Path) -> None:
    success = wp7._run_regression_command(
        tmp_path,
        "fixture",
        {
            "argv": [sys.executable, "-c", "print('fixture-ok')"],
            "display": "fixture command",
        },
        timeout_seconds=10,
    )
    assert success["passed"] is True
    assert "fixture-ok" in success["stdout_tail"]
    timeout = wp7._run_regression_command(
        tmp_path,
        "timeout",
        {
            "argv": [sys.executable, "-c", "import time; time.sleep(2)"],
            "display": "timeout command",
        },
        timeout_seconds=0.05,
    )
    assert timeout["passed"] is False
    assert timeout["timed_out"] is True


def test_artifact_manifest_hashes_existing_files_and_rejects_drift(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "report.json"
    _write_json(artifact, {"ok": True})
    manifest = wp7.build_wp7_artifact_manifest(tmp_path, artifact_paths=[artifact])
    assert manifest["all_artifacts_present"] is True
    assert manifest["official"] is False
    assert manifest["release_manifest"] is False
    assert wp7.validate_wp7_artifact_manifest(manifest, root=tmp_path)["ok"] is True
    _write_json(artifact, {"ok": False})
    validation = wp7.validate_wp7_artifact_manifest(manifest, root=tmp_path)
    assert validation["ok"] is False
    assert "artifact_sha256_mismatch:report.json" in validation["errors"]


def test_runner_writes_nonofficial_artifacts_and_does_not_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for relative in wp7.WP7_DELIVERY_DOCUMENTS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# fixture\n", encoding="utf-8")

    inventory = {
        "schema_version": "fixture",
        "candidate_kind": "release_candidate",
        "candidate_id": "rc-fixture",
        "candidate_digest": "c" * 64,
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "summary": {"asset_count": 100},
        "git": {"working_tree_clean": False},
    }
    gate_report = {
        "schema_version": "fixture",
        "ok": True,
        "release_ready": False,
        "summary": {
            "gate_count": 3,
            "verified_gate_count": 0,
            "open_gate_ids": ["current_release_audit"],
        },
        "gates": {
            "current_release_audit": {
                "status": "blocked",
                "can_close_gate": False,
            }
        },
    }
    output_dir = tmp_path / wp7.DEFAULT_OUTPUT_DIR_REL

    def fake_freeze(*args: object, **kwargs: object) -> dict[str, object]:
        _write_json(output_dir / wp7.WP7_CANDIDATE_NAME, inventory)
        markdown = output_dir / wp7.WP7_FREEZE_MARKDOWN_NAME
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text("# fixture\n", encoding="utf-8")
        return {
            "inventory": inventory,
            "validation": {"ok": True, "verified_file_count": 1, "errors": []},
        }

    def fake_gate(*args: object, **kwargs: object) -> dict[str, object]:
        _write_json(output_dir / wp7.WP7_GATE_JSON_NAME, gate_report)
        markdown = output_dir / wp7.WP7_GATE_MARKDOWN_NAME
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text("# fixture\n", encoding="utf-8")
        return {
            "report": gate_report,
            "validation": {"ok": True, "errors": []},
        }

    monkeypatch.setattr(wp7, "freeze_release_candidate", fake_freeze)
    monkeypatch.setattr(wp7, "reaccept_stage8_gates", fake_gate)
    monkeypatch.setattr(
        wp7,
        "run_live_probes",
        lambda *args, **kwargs: _probe_fixture(),
    )
    monkeypatch.setattr(
        wp7,
        "run_final_regression",
        lambda *args, **kwargs: {
            "ok": True,
            "summary": {
                "required_command_count": 6,
                "passed_command_count": 6,
            },
        },
    )

    result = wp7.run_stage20_wp7_release_evaluation(
        tmp_path,
        require_delivery_documents=True,
    )
    assert result["acceptance"]["status"] == "demo_ready_with_restrictions"
    assert result["acceptance"]["release_ready"] is False
    assert (output_dir / wp7.WP7_ACCEPTANCE_JSON_NAME).is_file()
    assert (output_dir / wp7.WP7_FINAL_REPORT_NAME).is_file()
    assert (output_dir / wp7.WP7_ARTIFACT_MANIFEST_NAME).is_file()
    assert not (tmp_path / wp7.FORMAL_RELEASE_MANIFEST_REL).exists()

    with pytest.raises(wp7.Stage20WP7ReleaseEvaluationError, match="wp7_outputs_exist"):
        wp7.run_stage20_wp7_release_evaluation(
            tmp_path,
            require_delivery_documents=True,
        )
