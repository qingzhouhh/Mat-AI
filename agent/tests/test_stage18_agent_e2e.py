from __future__ import annotations

import hashlib
from pathlib import Path

from agent.stage18_acceptance import (
    _classify_chain_status,
    _coordinate_space_evidence_consistent,
    _model_trace_for_prediction,
    run_stage18_job_recovery_audit,
    run_stage18_review_revision_audit,
    sanitize_report_value,
)


def test_report_sanitization_removes_workspace_and_temp_prefixes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project_root"
    temp_root = tmp_path / "temp_root"
    payload = {
        "project_path": str(root / "data" / "result.json"),
        "temp_path": str(temp_root / "runtime" / "curve.csv"),
        "nested": [str(root / "nested"), "/tmp/example/cache.json"],
    }

    clean = sanitize_report_value(payload, root=root, temp_root=temp_root)
    rendered = str(clean)

    assert str(root) not in rendered
    assert str(temp_root) not in rendered
    assert "/root/" not in rendered
    assert "/tmp/" not in rendered
    assert clean["project_path"] == "<project>/data/result.json"
    assert clean["temp_path"] == "<temp>/runtime/curve.csv"


def test_job_recovery_audit_covers_persisted_state_and_retry_fixture(
    tmp_path: Path,
) -> None:
    report = run_stage18_job_recovery_audit(tmp_path / "job_audit")

    assert report["ok"] is True
    assert report["scope"] == "temporary_sqlite_state_machine_and_tool_executor_fixture"
    assert len(report["checks"]) == 7
    assert all(item["passed"] for item in report["checks"])
    assert report["flags"]["persisted_state_machine_verified"] is True
    assert report["flags"]["worker_process_execution_verified"] is False
    assert report["flags"]["production_job_db_modified"] is False


def test_review_revision_audit_preserves_parent_and_is_idempotent(
    tmp_path: Path,
) -> None:
    report = run_stage18_review_revision_audit(tmp_path / "review_audit")

    assert report["ok"] is True
    assert all(item["passed"] for item in report["checks"])
    assert report["flags"]["parent_extraction_immutable"] is True
    assert any(
        item["name"] == "repeated_correction_is_idempotent" and item["passed"]
        for item in report["checks"]
    )
    assert report["flags"]["production_artifacts_modified"] is False


def test_model_trace_links_to_predict_property_tool_call(tmp_path: Path) -> None:
    model_file = tmp_path / "models" / "band_gap_rf.pkl"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"fixture bandgap model")
    expected_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    call = {
        "step_id": 4,
        "tool": "predict_property",
        "envelope": {
            "status": "ok",
            "duration_ms": 12.5,
            "fallback": {"used": False},
            "result": {
                "target": "band_gap",
                "value": 1.2,
                "unit": "eV",
                "model": "fixture",
                "source": "local_model",
            },
        },
    }

    trace = _model_trace_for_prediction(
        trace_id="trace_stage18_fixture",
        root=tmp_path,
        call=call,
        formula="Si",
    )

    assert trace["model_sha256"] == expected_sha
    assert trace["linked_tool_call"] == {
        "trace_id": "trace_stage18_fixture",
        "step_id": 4,
        "tool": "predict_property",
        "status": "ok",
    }
    assert trace["output"]["value"] == 1.2
    assert trace["output"]["unit"] == "eV"


def test_chain_status_keeps_errors_degradation_and_review_distinct() -> None:
    ok_call = {"envelope": {"status": "ok", "review_required": False}}
    degraded_call = {
        "envelope": {"status": "degraded", "review_required": True},
    }
    error_call = {"envelope": {"status": "error", "review_required": False}}
    clean_verification = {
        "status": "verified",
        "error_count": 0,
        "degraded_count": 0,
        "review_required": False,
        "missing_tools": [],
    }

    assert _classify_chain_status([error_call], clean_verification) == "failed"
    assert (
        _classify_chain_status([degraded_call], clean_verification)
        == "degraded_behavior"
    )
    assert (
        _classify_chain_status(
            [ok_call],
            clean_verification,
            extra_review_boundary=True,
        )
        == "needs_review_boundary"
    )
    assert _classify_chain_status([ok_call], clean_verification) == "verified_behavior"


def test_coordinate_space_must_match_calibration_evidence() -> None:
    ticks = [{"pixel": 10, "value": 1}, {"pixel": 20, "value": 2}, {"pixel": 30, "value": 3}]
    full = {
        "coordinate_space": "real",
        "calibration": {
            "x_axis_calibrated": True,
            "y_axis_calibrated": True,
            "x": {"ticks": ticks},
            "y": {"ticks": ticks},
        },
    }
    x_only = {
        "coordinate_space": "x_real_y_pixel",
        "calibration": {
            "x_axis_calibrated": True,
            "y_axis_calibrated": False,
            "x": {"ticks": ticks},
            "y": {"ticks": []},
        },
    }
    invalid_real = {
        "coordinate_space": "real",
        "calibration": {
            "x_axis_calibrated": True,
            "y_axis_calibrated": False,
            "x": {"ticks": ticks},
            "y": {"ticks": []},
        },
    }

    assert _coordinate_space_evidence_consistent(full) is True
    assert _coordinate_space_evidence_consistent(x_only) is True
    assert _coordinate_space_evidence_consistent(invalid_real) is False
