from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PHASE5_DIR = ROOT / "docs/roadmap/phase5"
EVIDENCE = PHASE5_DIR / "MAT_AI_LIVE_SERVICE_ACCEPTANCE.json"
REPORT = PHASE5_DIR / "MAT_AI_LIVE_SERVICE_ACCEPTANCE_REPORT.md"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_phase5_live_acceptance_is_separate_and_fail_closed() -> None:
    evidence = load_evidence()
    assert evidence["schema_version"] == (
        "mat-ai/roadmap-phase5-live-service-acceptance/v1"
    )
    assert evidence["scope"] == "strict_read_only_phase5_live_service_acceptance"
    assert evidence["status"] in {
        "partial_read_only_live_checks_passed",
        "live_verified",
    }

    decisions = evidence["decisions"]
    assert decisions["live_verified"] is False
    assert decisions["phase5_full_complete"] is False
    assert decisions["isolated_deployment_verified"] is False
    assert decisions["rollback_verified"] is False
    assert decisions["release_manifest_created"] is False
    assert decisions["release_ready"] is False
    assert decisions["production_promotion_allowed"] is False
    assert decisions["worker_execution_live_verified"] is False
    assert decisions["mcp_read_only_call_contract_verified"] is True
    assert evidence["status"] != "live_verified"
    assert evidence["blocking_reasons"]


def test_phase5_live_acceptance_records_strict_read_only_boundaries() -> None:
    evidence = load_evidence()
    assert evidence["boundaries"] == {
        "services_started_stopped_or_restarted_by_acceptance": False,
        "job_created": False,
        "business_data_or_database_modified": False,
        "production_configuration_modified": False,
        "model_or_data_downloaded": False,
        "dependencies_installed_or_modified": False,
        "holdout_accessed_or_modified": False,
        "formal_release_manifest_created": False,
        "git_write_operation_performed": False,
    }
    assert not (ROOT / "data/release_manifest.json").exists()


def test_phase5_live_acceptance_preserves_verified_partial_scope() -> None:
    evidence = load_evidence()
    api = evidence["api"]
    mcp = evidence["mcp"]
    worker = evidence["worker"]
    workbench = evidence["workbench"]

    assert api["api_health_and_ready_verified"] is True
    assert api["mcp_registry"]["matches_7_servers_44_tools"] is True
    assert mcp["server_count"] == 7
    assert mcp["initialized_server_count"] == 7
    assert mcp["list_tools_server_count"] == 7
    assert mcp["tool_count"] == 44
    assert mcp["mcp_protocol_live_verified"] is True
    assert mcp["read_only_call_count"] == 7
    assert mcp["read_only_call_verified_count"] == 7
    assert mcp["mcp_full_read_only_tool_live_verified"] is True
    eln_snapshot = mcp["eln_sqlite_read_only_evidence"]
    assert eln_snapshot["database"] == "data/eln/materials_agent.db"
    assert eln_snapshot["unchanged"] is True
    assert eln_snapshot["sidecar_files_absent"] is True

    assert worker["worker_runtime_verified"] is True
    assert worker["worker_execution_live_verified"] is False
    assert worker["queue_snapshot"]["read_only_connection"] is True
    assert worker["queue_snapshot"]["active_count"] == 0

    assert workbench["live_api_verified"] is True
    assert workbench["owner_workbench_http_ok"] is True
    assert workbench["cross_user_workbench_hidden"] is True
    assert workbench["missing_job_returns_404"] is True
    assert workbench["browser_e2e_verified"] is False

    assert evidence["unix_socket_services"]["ocr-paddle"]["ok"] is True
    assert evidence["unix_socket_services"]["plottracer"]["ok"] is True
    assert evidence["processes"]["all_alive_and_command_matched"] is True


def test_phase5_live_acceptance_has_no_local_absolute_paths() -> None:
    serialized = EVIDENCE.read_text(encoding="utf-8")
    report = REPORT.read_text(encoding="utf-8")
    assert "/root/" not in serialized
    assert "/home/" not in serialized
    assert "/root/" not in report
    assert "/home/" not in report


def test_phase5_live_acceptance_source_hashes_match() -> None:
    evidence = load_evidence()
    assert evidence["source_refs"]
    for record in evidence["source_refs"]:
        path = ROOT / record["path"]
        assert record["exists"] is True
        assert path.is_file(), record["path"]
        assert len(record["sha256"]) == 64
        assert sha256_file(path) == record["sha256"], record["path"]


def test_phase5_live_report_matches_non_release_state() -> None:
    evidence = load_evidence()
    report = REPORT.read_text(encoding="utf-8")
    assert evidence["status"] in report
    assert "live_verified=false" in report
    assert "release_ready=false" in report
    assert "Phase 5 全量 live 验收仍未完成" in report
