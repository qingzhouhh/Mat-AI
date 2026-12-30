from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from matcurvs_patch.runtime.phase5_release_preflight import (
    GATE_STATUSES,
    PHASE5_INPUT_FILES,
    PHASE5_VIEW_SCHEMA,
    REQUIRED_GATE_IDS,
    build_phase5_release_preflight_view,
    input_fingerprints,
)


ROOT = Path(__file__).resolve().parents[2]
PHASE5_DIR = ROOT / "docs/roadmap/phase5"
MATRIX = PHASE5_DIR / "MAT_AI_RELEASE_PREFLIGHT_MATRIX.json"
ACCEPTANCE = PHASE5_DIR / "MAT_AI_PHASE5_ACCEPTANCE.json"
REPORT = PHASE5_DIR / "MAT_AI_PHASE5_REPORT.md"


@pytest.fixture(scope="module")
def phase5_view() -> dict:
    return build_phase5_release_preflight_view(
        ROOT,
        generated_at="2026-12-30T12:00:00Z",
    )


def test_phase5_is_offline_preflight_and_never_claims_live_or_release_ready(
    phase5_view: dict,
) -> None:
    assert phase5_view["schema_version"] == PHASE5_VIEW_SCHEMA
    assert phase5_view["input_load_errors"] == []
    policy = phase5_view["policy"]
    assert policy["second_release_gate_system_created"] is False
    assert policy["offline_contract_is_not_live_verification"] is True
    assert policy["historical_rebuild_is_not_current_deployment"] is True
    assert policy["historical_gpu_probe_is_not_phase5_live_verification"] is True
    assert policy["rollback_plan_is_not_real_rollback"] is True
    assert policy["live_service_start_stop_or_restart_authorized"] is False
    assert policy["production_state_change_authorized"] is False

    decision = phase5_view["decision"]
    assert decision["phase5_preflight_complete"] is True
    assert decision["phase5_full_complete"] is False
    assert decision["live_presence_probe_executed"] is True
    assert decision["running_service_detected"] is False
    assert decision["live_network_requests_executed"] is False
    assert decision["live_verified"] is False
    assert decision["isolated_deployment_verified"] is False
    assert decision["rollback_verified"] is False
    assert decision["release_manifest_creation_allowed"] is False
    assert decision["release_manifest_created"] is False
    assert decision["release_ready"] is False
    assert decision["production_promotion_allowed"] is False
    assert decision["wp11_allowed"] is False
    assert decision["roadmap_complete"] is False
    assert decision["next_step_authorized"] is False


def test_phase5_gates_preserve_release_blocker_counts_and_status_layers(
    phase5_view: dict,
) -> None:
    gates = phase5_view["gates"]
    gate_ids = [gate["gate_id"] for gate in gates]
    assert gate_ids == list(REQUIRED_GATE_IDS)
    assert len(gate_ids) == len(set(gate_ids)) == 13
    assert all(gate["status"] in GATE_STATUSES for gate in gates)

    summary = phase5_view["summary"]
    assert summary["passed_offline_gate_count"] == 4
    assert summary["unresolved_gate_count"] == 9
    assert summary["gate_status_counts"] == {
        "contract_verified": 1,
        "offline_tested": 3,
        "requires_live_service": 1,
        "requires_isolated_deployment_authorization": 1,
        "requires_real_rollback_authorization": 1,
        "external_dependency": 2,
        "blocked": 4,
    }
    assert summary["wp6_blocker_count"] == 18
    assert summary["wp6_unresolved_blocker_count"] == 15
    assert summary["wp6_formal_release_blocking_count"] == 13
    assert summary["wp6_core_agent_blocking_count"] == 1
    assert summary["mandatory_gate_count"] == 7
    assert summary["mandatory_gate_unresolved_count"] == 5
    assert summary["wp8_unresolved_action_count"] == 15
    assert summary["profile_count"] == 5
    assert summary["profile_admitted_count"] == 0
    assert summary["profile_blocked_count"] == 3
    assert summary["profile_excluded_count"] == 2
    assert summary["model_family_count"] == 4
    assert summary["model_production_approved_family_count"] == 0
    assert summary["live_presence_probe_executed"] is True
    assert summary["running_service_detected"] is False
    assert summary["live_network_requests_executed"] is False


def test_phase5_historical_evidence_is_not_promoted_to_live_acceptance(
    phase5_view: dict,
) -> None:
    gates = phase5_view["gate_by_id"]
    assert gates["historical_clean_rebuild"]["status"] == "offline_tested"
    assert gates["historical_clean_rebuild"]["passed"] is True
    assert gates["historical_clean_rebuild"]["details"][
        "live_or_deployment_verified_in_phase5"
    ] is False

    assert gates["historical_gpu_bounded_inference"]["status"] == "offline_tested"
    assert gates["historical_gpu_bounded_inference"]["passed"] is True
    assert gates["historical_gpu_bounded_inference"]["details"][
        "scientifically_verified"
    ] is False

    assert gates["live_service_acceptance"]["status"] == "requires_live_service"
    assert gates["live_service_acceptance"]["passed"] is False
    assert gates["live_service_acceptance"]["details"][
        "presence_probe_executed"
    ] is True
    assert gates["live_service_acceptance"]["details"][
        "running_service_detected"
    ] is False
    assert gates["live_service_acceptance"]["details"][
        "network_requests_executed"
    ] is False
    assert gates["live_service_acceptance"]["details"][
        "protocol_level_live_acceptance_executed"
    ] is False
    assert gates["isolated_deployment_rehearsal"]["status"] == (
        "requires_isolated_deployment_authorization"
    )
    assert gates["isolated_deployment_rehearsal"]["passed"] is False
    assert gates["real_rollback_verification"]["status"] == (
        "requires_real_rollback_authorization"
    )
    assert gates["real_rollback_verification"]["passed"] is False


def test_phase5_external_scientific_data_and_candidate_gates_fail_closed(
    phase5_view: dict,
) -> None:
    gates = phase5_view["gate_by_id"]
    assert gates["g7_scientific_validation"]["status"] == "external_dependency"
    assert gates["g7_scientific_validation"]["passed"] is False
    assert gates["g7_scientific_validation"]["details"]["g7_ready"] is False

    assert gates["g9_candidate_acceptance"]["status"] == "blocked"
    assert gates["g9_candidate_acceptance"]["passed"] is False
    assert gates["g9_candidate_acceptance"]["details"][
        "g9_candidate_acceptance_passed"
    ] is False
    assert gates["g9_candidate_acceptance"]["details"][
        "wp11_release_candidate_allowed"
    ] is False

    assert gates["data_production_authorization"]["status"] == "external_dependency"
    assert gates["data_production_authorization"]["passed"] is False
    assert gates["data_production_authorization"]["details"][
        "approved_production_source_count"
    ] == 0

    assert gates["model_family_release_admission"]["passed"] is False
    assert gates["release_candidate_binding"]["passed"] is False
    assert gates["formal_release_manifest"]["passed"] is False
    assert gates["formal_release_manifest"]["details"][
        "formal_release_manifest_created"
    ] is False


def test_phase5_mcp_and_workbench_contract_is_static_only(
    phase5_view: dict,
) -> None:
    gate = phase5_view["gate_by_id"]["mcp_and_workbench_contract"]
    assert gate["status"] == "contract_verified"
    assert gate["passed"] is True
    assert gate["details"]["mcp_server_count"] == 7
    assert gate["details"]["mcp_tool_count"] == 44
    assert gate["details"]["mcp_contract_matches_existing_7_44_baseline"] is True
    assert gate["details"]["live_service_probe_performed"] is False
    assert gate["details"]["live_service_verified"] is False
    assert all(gate["details"]["workbench_routes"].values())

    inventory = phase5_view["service_inventory"]
    assert inventory["presence_probe_executed"] is True
    assert inventory["running_service_detected"] is False
    assert inventory["network_requests_executed"] is False
    assert inventory["protocol_level_live_acceptance_executed"] is False
    assert inventory["live_verified"] is False
    assert len(inventory["mcp_servers"]) == 7
    assert sum(item["tool_count"] for item in inventory["mcp_servers"]) == 44
    assert all(item["live_verified"] is False for item in inventory["mcp_servers"])


def test_phase5_authorization_requirements_are_not_recorded_or_executed(
    phase5_view: dict,
) -> None:
    requirements = phase5_view["authorization_requirements"]
    assert len(requirements) == 4
    assert all(item["recorded"] is False for item in requirements)
    assert requirements[0]["executed_scope"] == "read_only_service_presence_probe_only"
    assert {item["authorization_id"] for item in requirements} == {
        "AUTH-PHASE5-LIVE",
        "AUTH-PHASE5-ISOLATED-DEPLOY",
        "AUTH-PHASE5-ROLLBACK",
        "AUTH-PHASE5-MANIFEST",
    }
    rollback = phase5_view["rollback"]
    assert rollback["executed"] is False
    assert rollback["actual_rollback_verified"] is False
    assert rollback["production_state_modified"] is False
    assert rollback["prerequisites_met"] is False
    assert "previous_stable_release_missing" in rollback["preflight_blockers"]
    assert "formal_release_manifest_missing" in rollback["preflight_blockers"]


def test_phase5_evidence_refs_exist_and_do_not_leak_local_absolute_paths(
    phase5_view: dict,
) -> None:
    for record in phase5_view["input_fingerprints"]:
        assert record["exists"] is True
        assert len(str(record["sha256"])) == 64
        assert not str(record["path"]).startswith("/")
    for gate in phase5_view["gates"]:
        for ref in gate["evidence_refs"]:
            assert (ROOT / ref).is_file(), ref
            assert not ref.startswith("/")
    serialized = json.dumps(phase5_view, ensure_ascii=False)
    assert "/root/" not in serialized
    assert "/home/" not in serialized


def test_phase5_view_is_read_only_for_all_inputs(phase5_view: dict) -> None:
    del phase5_view
    before = input_fingerprints(ROOT, PHASE5_INPUT_FILES)
    build_phase5_release_preflight_view(
        ROOT,
        generated_at="2026-12-30T12:00:00Z",
    )
    after = input_fingerprints(ROOT, PHASE5_INPUT_FILES)
    assert before == after


def test_phase5_generated_artifacts_preserve_boundaries() -> None:
    assert MATRIX.is_file()
    assert ACCEPTANCE.is_file()
    assert REPORT.is_file()
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    acceptance = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))
    report = REPORT.read_text(encoding="utf-8")
    assert matrix["decision"]["live_verified"] is False
    assert matrix["decision"]["release_manifest_created"] is False
    assert acceptance["phase5_preflight_complete"] is True
    assert acceptance["phase5_full_complete"] is False
    assert acceptance["decision"]["release_ready"] is False
    assert acceptance["decision"]["roadmap_complete"] is False
    assert "Phase 5 全量完成：`false`" in report
    assert "正式 Release Manifest 已创建：`false`" in report
    assert "/root/" not in report and "/home/" not in report
    assert not (ROOT / "data/release_manifest.json").exists()


def test_phase5_generator_check_mode_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/build_roadmap_phase5.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ROADMAP_PHASE5_CHECK=passed" in result.stdout
