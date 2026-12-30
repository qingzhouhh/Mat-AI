from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import model_services.e2e_acceptance as e2e_acceptance
from model_services.common import sha256_file
from model_services.e2e_acceptance import (
    PROTECTED_RELATIVE_PATHS,
    RELEASE_CHECKLIST_NAME,
    REPORT_JSON_NAME,
    REPORT_MD_NAME,
    SERVICE_HEALTH_NAME,
    TRACE_BUNDLES_NAME,
    TRACE_REQUIRED_FIELDS,
    collect_service_health,
    run_stage12_e2e_acceptance,
)


ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TASK_IDS = {
    "single_material_structure_and_property",
    "mp_jarvis_cross_query",
    "experimental_curve_query",
    "computed_experimental_comparison",
    "model_property_prediction",
    "insufficient_evidence_and_conflict",
    "source_unavailable_degradation",
}


@pytest.fixture(scope="module")
def stage12_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    output_dir = tmp_path_factory.mktemp("stage12-e2e")
    protected_before = {
        relative: sha256_file(ROOT / relative)
        for relative in PROTECTED_RELATIVE_PATHS
    }
    health = collect_service_health(ROOT)
    report = run_stage12_e2e_acceptance(
        ROOT,
        output_dir=output_dir,
        service_health=health,
    )
    protected_after = {
        relative: sha256_file(ROOT / relative)
        for relative in PROTECTED_RELATIVE_PATHS
    }
    return {
        "output_dir": output_dir,
        "health": health,
        "report": report,
        "protected_before": protected_before,
        "protected_after": protected_after,
        "trace_payload": json.loads(
            (output_dir / TRACE_BUNDLES_NAME).read_text(encoding="utf-8")
        ),
        "checklist": json.loads(
            (output_dir / RELEASE_CHECKLIST_NAME).read_text(encoding="utf-8")
        ),
    }


def _tasks_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {task["task_id"]: task for task in report["tasks"]}


def test_stage12_reports_all_seven_tasks_with_explicit_boundaries(
    stage12_run: dict[str, Any],
) -> None:
    report = stage12_run["report"]
    tasks = _tasks_by_id(report)

    assert report["status"] == "verified_with_boundaries"
    assert report["ok"] is True
    assert set(tasks) == EXPECTED_TASK_IDS
    assert report["summary"]["task_count"] == 7
    assert report["summary"]["accepted_task_count"] == 7
    assert report["summary"]["failed_task_count"] == 0
    assert report["summary"]["trace_complete_task_count"] == 7
    assert tasks["computed_experimental_comparison"]["execution_status"] == "needs_review"
    assert tasks["insufficient_evidence_and_conflict"]["execution_status"] == "needs_review"
    assert tasks["source_unavailable_degradation"]["execution_status"] == "degraded"

    for task in tasks.values():
        assert task["acceptance_status"] == "verified"
        assert task["passed"] is True
        assert task["execution_status"] in {"verified", "needs_review", "degraded"}
        assert task["scientific_status"]
        assert task["boundary"]
        assert task["citations"]
        assert task["tool_calls"]
        assert isinstance(task["review_required"], bool)


def test_stage12_preserves_protected_files_and_output_contract(
    stage12_run: dict[str, Any],
) -> None:
    report = stage12_run["report"]
    before = stage12_run["protected_before"]
    after = stage12_run["protected_after"]
    output_dir = stage12_run["output_dir"]

    assert before == after
    assert before["config.json"] == after["config.json"]
    assert (
        before["data/reports/stage12/stage12_acceptance.json"]
        == after["data/reports/stage12/stage12_acceptance.json"]
    )
    assert all(
        item["unchanged"] is True
        for item in report["protected_project_files"].values()
    )
    assert report["production_weights_modified"] is False
    assert report["production_service_modified"] is False
    assert report["training_or_holdout_modified"] is False
    assert report["external_data_modified"] is False
    for name in (
        REPORT_JSON_NAME,
        REPORT_MD_NAME,
        TRACE_BUNDLES_NAME,
        SERVICE_HEALTH_NAME,
        RELEASE_CHECKLIST_NAME,
    ):
        assert (output_dir / name).is_file()


def test_stage12_traces_are_complete_and_link_each_task(
    stage12_run: dict[str, Any],
) -> None:
    report = stage12_run["report"]
    traces = stage12_run["trace_payload"]["traces"]

    assert stage12_run["trace_payload"]["task_count"] == 7
    assert set(traces) == EXPECTED_TASK_IDS
    assert len({trace["trace_id"] for trace in traces.values()}) == 7
    for task in report["tasks"]:
        trace = traces[task["task_id"]]
        assert trace["trace_id"] == task["trace_id"]
        assert trace["final_status"] == task["execution_status"]
        assert all(field in trace for field in TRACE_REQUIRED_FIELDS)

    first_trace = traces["single_material_structure_and_property"]
    parse_call = next(
        call for call in first_trace["tool_calls"]
        if call["tool"] == "parse_composition"
    )
    assert parse_call["envelope"]["status"] == "ok"
    assert parse_call["envelope"]["result"]["formula"] == "Si"


def test_stage12_real_data_and_model_evidence_keep_units_versions_and_uncertainty(
    stage12_run: dict[str, Any],
) -> None:
    report = stage12_run["report"]
    tasks = _tasks_by_id(report)

    structure = tasks["single_material_structure_and_property"]["summary"]["structure"]
    bandgap = tasks["single_material_structure_and_property"]["summary"]["bandgap"]
    assert structure["raw_status"] == "verified"
    assert structure["formula"] == "Si"
    assert structure["atom_count"] == 8
    assert structure["input_sha256"]
    assert isinstance(bandgap["prediction"], (int, float))
    assert bandgap["unit"] == "eV"
    assert len(bandgap["model_sha256"]) == 64
    assert bandgap["input_hash"]
    assert bandgap["uncertainty"] is None
    assert bandgap["uncertainty_status"] == "unavailable"

    cross = tasks["mp_jarvis_cross_query"]["summary"]
    mp_version = cross["materials_project"]["records"][0]["source_version"]
    jarvis_version = cross["jarvis"]["records"][0]["source_version"]
    assert mp_version and jarvis_version and mp_version != jarvis_version
    assert "reference_is_cross_source_hint_not_merged_identity" in (
        cross["jarvis"]["records"][0]["warnings"]
    )
    jarvis_properties = {
        item["property"]: item for item in cross["jarvis_properties"]["properties"]
    }
    assert jarvis_properties["ehull"]["value"] is None
    assert jarvis_properties["ehull"]["unit"] == "pending_review"

    curves = tasks["experimental_curve_query"]["summary"]
    assert curves["raw_status"] == "ok"
    assert curves["record_count"] > 0
    assert set(curves["properties"]) >= {"Discharge capacity", "Voltage"}
    assert set(curves["units"]) >= {"A*s/kg", "V"}
    assert curves["source_versions"]
    assert curves["trace_ids"]
    assert "records" not in curves

    comparison = tasks["computed_experimental_comparison"]["summary"]
    assert comparison["raw_status"] == "needs_review"
    assert comparison["comparable"] is False
    assert comparison["reason"] == "experimental_records_are_curves_not_scalar_values"

    prediction = tasks["model_property_prediction"]["summary"]
    assert isinstance(prediction["prediction"], (int, float))
    assert len(prediction["model_sha256"]) == 64
    assert prediction["input_hash"]
    assert prediction["uncertainty"] is None
    assert prediction["uncertainty_status"] == "unavailable"


def test_stage12_missing_evidence_conflict_and_degradation_are_explicit(
    stage12_run: dict[str, Any],
) -> None:
    report = stage12_run["report"]
    tasks = _tasks_by_id(report)
    traces = stage12_run["trace_payload"]["traces"]

    insufficient = tasks["insufficient_evidence_and_conflict"]["summary"]
    assert insufficient["missing_material"]["raw_status"] == "not_found"
    assert insufficient["missing_material"]["record_count"] == 0
    assert insufficient["review_queue"]["raw_status"] == "requires_live_dataset"
    assert insufficient["review_queue"]["training_ingestion_allowed"] is False
    conflict = insufficient["conflict_contract_probe"]
    assert conflict["fixture_only"] is True
    assert conflict["production_evidence"] is False
    assert conflict["detected"] is True
    assert "structured_value_conflict" in conflict["conflict_codes"]

    degraded = tasks["source_unavailable_degradation"]["summary"]
    for source in ("materials_project", "jarvis", "starrydata2"):
        assert degraded[source]["raw_status"] == "blocked_by_access_policy"
        assert degraded[source]["access_mode"] == "production"
        assert degraded[source]["record_count"] == 0
    assert degraded["materials_project"]["records"] == []
    assert degraded["jarvis"]["records"] == []
    assert degraded["starrydata2"]["properties"] == []
    assert degraded["materials_project"]["external_data_exposed_as_production"] is False
    assert degraded["jarvis"]["external_data_exposed_as_production"] is False
    assert degraded["mlip"]["raw_status"] == "requires_live_model"
    assert degraded["mlip"]["prediction"] is None
    for call in traces["source_unavailable_degradation"]["tool_calls"]:
        assert not call["envelope"].get("fallback")


def test_stage12_service_health_separates_isolated_and_live_scopes(
    stage12_run: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolated = stage12_run["health"]
    assert isolated["status"] == "contract_verified"
    assert isolated["ok"] is True
    assert isolated["api_scope"] == "isolated_contract_only"
    assert isolated["live_api"]["requested"] is False
    assert isolated["isolated_api_contract"]["verified"] is True
    assert isolated["error_localization_probe"]["localized"] is True
    assert isolated["error_localization_probe"]["error_code"] == "tool_not_found"

    def healthy_probe(url: str, *, timeout: float) -> dict[str, Any]:
        if url.endswith("/health"):
            return {
                "ok": True,
                "status_code": 200,
                "payload": {"status": "ok"},
            }
        return {
            "ok": True,
            "status_code": 200,
            "payload": {"ready": True, "core_ready": True},
        }

    monkeypatch.setattr(e2e_acceptance, "_http_json_probe", healthy_probe)
    live = collect_service_health(
        ROOT,
        api_base_url="http://127.0.0.1:8090",
    )
    assert live["status"] == "verified"
    assert live["ok"] is True
    assert live["api_scope"] == "local_loopback"
    assert live["live_api"]["requested"] is True
    assert live["live_api"]["verified"] is True

    monkeypatch.setattr(
        e2e_acceptance,
        "_http_json_probe",
        lambda url, *, timeout: {
            "ok": False,
            "status_code": None,
            "payload": {},
            "error": "connection refused",
        },
    )
    unavailable = collect_service_health(
        ROOT,
        api_base_url="http://127.0.0.1:9",
    )
    assert unavailable["status"] == "unavailable"
    assert unavailable["ok"] is False
    assert unavailable["api_scope"] == "local_loopback"
    assert unavailable["live_api"]["verified"] is False
    assert unavailable["isolated_api_contract"]["verified"] is True


def test_stage12_release_checklist_remains_blocked(
    stage12_run: dict[str, Any],
) -> None:
    report = stage12_run["report"]
    checklist = stage12_run["checklist"]

    assert report["release_ready"] is False
    assert checklist["release_ready"] is False
    assert checklist["release_manifest"] is False
    assert checklist["checklist_complete"] is True
    blockers = set(checklist["blockers"])
    for check in checklist["checks"]:
        if check["required"]:
            assert (check["status"] == "verified") == (check["id"] not in blockers)
    if checklist["official_release_manifest"] is False:
        manifest_check = next(
            item for item in checklist["checks"]
            if item["id"] == "official_release_manifest"
        )
        assert manifest_check["status"] == "needs_review"

    stage8_path = ROOT / "data/reports/stage8/stage8_acceptance.json"
    if stage8_path.is_file():
        stage8 = json.loads(stage8_path.read_text(encoding="utf-8"))
        assert checklist["stage8"]["status"] == stage8.get("status")
        assert checklist["stage8"]["release_ready"] == stage8.get("release_ready")
        assert checklist["stage8"]["release_ready"] is not True


def test_stage12_refuses_to_overwrite_existing_outputs_by_default(
    stage12_run: dict[str, Any],
) -> None:
    output_dir = stage12_run["output_dir"]
    before = {
        name: sha256_file(output_dir / name)
        for name in (
            REPORT_JSON_NAME,
            REPORT_MD_NAME,
            TRACE_BUNDLES_NAME,
            SERVICE_HEALTH_NAME,
            RELEASE_CHECKLIST_NAME,
        )
    }

    with pytest.raises(FileExistsError, match="already exist"):
        run_stage12_e2e_acceptance(
            ROOT,
            output_dir=output_dir,
            service_health=stage12_run["health"],
        )

    after = {
        name: sha256_file(output_dir / name)
        for name in before
    }
    assert after == before
