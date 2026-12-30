from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from matcurvs_patch.model_optimization.axis_calibration_optimization import (
    audit_governance_axis_calibration,
    evaluate_axis_mapping,
    evaluate_control_cases,
    evaluate_mapping_against_truth,
    evaluate_reference_benchmark,
    load_axis_calibration_contract,
    mapping_value,
    parse_axis_ticks,
    permissive_axis_mapping,
    verify_wp10_6_axis_calibration,
    write_wp10_6_axis_calibration,
)
from matcurvs_patch.model_optimization.reference_benchmarks import (
    validate_frozen_benchmark,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def contract() -> dict:
    _, config = load_axis_calibration_contract(PROJECT_ROOT)
    return config


def _ticks(values: list[tuple[float, float]]) -> list[dict[str, float]]:
    return [{"value": value, "pixel": pixel} for value, pixel in values]


def test_wp10_6_contract_keeps_science_and_release_boundaries_closed(contract: dict) -> None:
    assert contract["stage"] == "WP10.6"
    assert contract["scope"]["allow_historical_stage4_holdout"] is False
    assert contract["scope"]["historical_round2_holdout_allowed"] is False
    assert contract["claim_boundaries"] == {
        "governed_real_paper_axis_accuracy_claim_allowed": False,
        "log_axis_benchmark_verified": False,
        "nonuniform_tick_benchmark_verified": False,
        "y_axis_numeric_calibration_verified": False,
        "human_gold_claimed": False,
        "scientific_validation_complete": False,
        "model_promotion_allowed": False,
        "release_ready": False,
        "wp10_7_started": False,
    }


def test_wp10_6_v2_refreeze_preserves_v1_and_pins_current_ocr_script() -> None:
    current_path, current = load_axis_calibration_contract(PROJECT_ROOT)
    legacy_path, legacy = load_axis_calibration_contract(
        PROJECT_ROOT,
        "configs/model_optimization/axis_calibration_v1.json",
    )
    assert current_path.name == "axis_calibration_v2.json"
    assert current["schema_version"] == "mat-ai/wp10.6-axis-calibration-config/v2"
    assert current["freeze_version"] == "v2"
    assert current["revision_id"] == "wp10.6-axis-calibration-v2"
    assert legacy["schema_version"] == "mat-ai/wp10.6-axis-calibration-config/v1"
    current_script_sha = hashlib.sha256(
        (PROJECT_ROOT / "scripts/calibrate_axis_ocr.py").read_bytes()
    ).hexdigest()
    legacy_config_sha = hashlib.sha256(legacy_path.read_bytes()).hexdigest()
    assert current["source_integrity"]["scripts/calibrate_axis_ocr.py"] == current_script_sha
    assert legacy_config_sha == "888d18df13163ecc294fa2ec91ee429f5e54804ab9282c076da728962ebeb9f0"
    assert legacy["source_integrity"]["scripts/calibrate_axis_ocr.py"] == (
        "d73159b0919f9e924c58e1b5654d79ec392880a731e12ac2aa2cc93802a5aff6"
    )
    assert current["supersedes"]["config_path"] == (
        "configs/model_optimization/axis_calibration_v1.json"
    )
    assert current["supersedes"]["config_sha256"] == legacy_config_sha
    assert current["supersedes"]["frozen_source_sha256"] == (
        legacy["source_integrity"]["scripts/calibrate_axis_ocr.py"]
    )
    legacy_audit = PROJECT_ROOT / "docs/audit/wp10_6_axis_calibration_20261229T143916Z"
    assert hashlib.sha256((legacy_audit / "WP10_6_ACCEPTANCE.json").read_bytes()).hexdigest() == (
        "1781d93acd454d747912e835ec8d0220d24be609fa427b3007b9bfb8988bbbc3"
    )
    assert hashlib.sha256((legacy_audit / "WP10_6_AXIS_CALIBRATION.json").read_bytes()).hexdigest() == (
        "266e62750548c1db2f3c1c2d3c46453d07056be409a49840c2a02f4285eff6e4"
    )


def test_guarded_mapping_accepts_linear_irregular_ticks_but_not_two_tick_ambiguity(contract: dict) -> None:
    policy = contract["mapping_policy"]
    linear = evaluate_axis_mapping(
        _ticks([(0.0, 0.0), (1.0, 100.0), (2.7, 270.0), (5.0, 500.0)]),
        axis="x",
        pixel_bounds=(0.0, 500.0),
        policy=policy,
    )
    assert linear["status"] == "verified"
    assert linear["mapping_ready"] is True
    assert linear["selected_scale"] == "linear"
    assert mapping_value(linear, 250.0) == pytest.approx(2.5)

    ambiguous = evaluate_axis_mapping(
        _ticks([(1.0, 0.0), (100.0, 250.0)]),
        axis="x",
        pixel_bounds=(0.0, 500.0),
        policy=policy,
    )
    assert ambiguous["status"] == "abstained"
    assert ambiguous["mapping_ready"] is False
    assert "ambiguous_two_tick_scale" in ambiguous["reasons"]


def test_guarded_mapping_distinguishes_log10_from_near_constant_positive_ticks(contract: dict) -> None:
    policy = contract["mapping_policy"]
    log_map = evaluate_axis_mapping(
        _ticks([(1.0, 40.0), (10.0, 220.0), (100.0, 400.0), (1000.0, 580.0)]),
        axis="x",
        pixel_bounds=(40.0, 600.0),
        policy=policy,
    )
    assert log_map["status"] == "verified"
    assert log_map["selected_scale"] == "log10"
    assert mapping_value(log_map, 310.0) == pytest.approx(31.6227766, rel=1e-6)

    near_constant = evaluate_axis_mapping(
        _ticks([(103.0, 0.0), (102.0, 100.0), (101.0, 200.0), (100.0, 300.0)]),
        axis="y",
        pixel_bounds=(0.0, 300.0),
        policy=policy,
    )
    assert near_constant["status"] == "verified"
    assert near_constant["selected_scale"] == "linear"


def test_guarded_mapping_removes_outlier_and_out_of_bounds_ticks(contract: dict) -> None:
    policy = contract["mapping_policy"]
    result = evaluate_axis_mapping(
        _ticks([
            (0.0, 0.0),
            (25.0, 25.0),
            (50.0, 50.0),
            (75.0, 75.0),
            (400.0, 80.0),
            (100.0, 100.0),
            (50.0, 130.0),
        ]),
        axis="x",
        pixel_bounds=(0.0, 100.0),
        policy=policy,
    )
    assert result["status"] == "verified"
    assert result["selected_scale"] == "linear"
    assert result["diagnostics"]["inlier_count"] == 5
    assert len(result["rejected_ticks"]) == 2
    assert mapping_value(result, 50.0) == pytest.approx(50.0)


def test_guarded_mapping_fails_closed_on_nonlinear_placeholder_and_scale_conflict(contract: dict) -> None:
    policy = contract["mapping_policy"]
    nonlinear_ticks = _ticks([(0.0, 0.0), (1.0, 100.0), (9.0, 200.0), (10.0, 300.0)])
    nonlinear = evaluate_axis_mapping(
        nonlinear_ticks,
        axis="x",
        pixel_bounds=(0.0, 300.0),
        policy=policy,
    )
    assert nonlinear["status"] == "abstained"
    assert nonlinear["mapping_ready"] is False
    assert mapping_value(nonlinear, 150.0) is None

    permissive = permissive_axis_mapping(nonlinear_ticks, axis="x", policy=policy)
    assert permissive["mapping_ready"] is True
    assert permissive["status"] == "mapping_emitted"

    placeholder = evaluate_axis_mapping(
        _ticks([(40.0, 40.0), (560.0, 560.0)]),
        axis="x",
        pixel_bounds=(40.0, 560.0),
        policy=policy,
    )
    assert placeholder["mapping_ready"] is False
    assert "placeholder_tick_values_match_pixel_coordinates" in placeholder["reasons"]

    conflict = evaluate_axis_mapping(
        _ticks([(1.0, 0.0), (10.0, 200.0), (100.0, 400.0), (1000.0, 600.0)]),
        axis="x",
        pixel_bounds=(0.0, 600.0),
        declared_scale="linear",
        policy=policy,
    )
    assert conflict["status"] == "abstained"
    assert "declared_scale_conflict" in conflict["reasons"]


def test_two_tick_mapping_is_review_only_and_low_coverage_is_rejected(contract: dict) -> None:
    policy = contract["mapping_policy"]
    review = evaluate_axis_mapping(
        _ticks([(10.0, 0.0), (20.0, 100.0)]),
        axis="x",
        pixel_bounds=(0.0, 100.0),
        policy=policy,
    )
    assert review["status"] == "needs_review"
    assert review["mapping_ready"] is False
    assert mapping_value(review, 50.0) is None
    assert "two_tick_mapping_requires_review" in review["reasons"]

    low_coverage = evaluate_axis_mapping(
        _ticks([(10.0, 0.0), (20.0, 100.0)]),
        axis="x",
        pixel_bounds=(0.0, 400.0),
        policy=policy,
    )
    assert low_coverage["status"] == "abstained"
    assert "insufficient_pixel_coverage" in low_coverage["reasons"]


def test_truth_error_evaluation_handles_linear_and_log_axes(contract: dict) -> None:
    policy = contract["mapping_policy"]
    for ticks in (
        _ticks([(0.0, 0.0), (5.0, 250.0), (10.0, 500.0)]),
        _ticks([(1.0, 0.0), (10.0, 200.0), (100.0, 400.0), (1000.0, 600.0)]),
    ):
        mapping = evaluate_axis_mapping(
            ticks,
            axis="x",
            pixel_bounds=(0.0, 600.0),
            policy=policy,
        )
        errors = evaluate_mapping_against_truth(mapping, ticks)
        assert errors["evaluated"] is True
        assert errors["max_normalized_error"] == 0.0
        assert errors["rmse_normalized_error"] == 0.0


def test_governance_audit_reports_x_risk_and_y_truth_gap(contract: dict) -> None:
    governance, rows = audit_governance_axis_calibration(PROJECT_ROOT, contract)
    assert len(rows) == 44
    assert governance["status"] == "partially_audited_insufficient_axis_truth"
    assert governance["live_ocr_execution_performed"] is False
    x_axis = governance["by_axis"]["x"]
    y_axis = governance["by_axis"]["y"]
    assert x_axis["axes_total"] == 22
    assert x_axis["baseline_mapping_calibrated_count"] == 22
    assert x_axis["trusted_truth_axes"] == 21
    assert x_axis["calibrated_with_trusted_truth_count"] == 21
    assert x_axis["exceeds_error_gate_count"] == 3
    assert x_axis["max_normalized_axis_error"] == pytest.approx(0.172295479)
    assert y_axis["axes_total"] == 22
    assert y_axis["trusted_truth_axes"] == 1
    assert y_axis["calibrated_with_trusted_truth_count"] == 0
    assert y_axis["error_evaluated_axes"] == 0
    assert governance["human_gold_claimed"] is False


def test_frozen_wp9_replay_is_limited_to_linear_ground_truth(contract: dict) -> None:
    benchmark_root = PROJECT_ROOT / contract["scope"]["independent_benchmark"]
    validation = validate_frozen_benchmark(
        benchmark_root,
        project_root=PROJECT_ROOT,
        expected_freeze_sha256=contract["scope"]["independent_benchmark_freeze_sha256"],
    )
    assert validation["ok"] is True
    validation_summary, validation_rows = evaluate_reference_benchmark(
        PROJECT_ROOT,
        benchmark_root,
        contract,
        split="validation",
    )
    test_summary, test_rows = evaluate_reference_benchmark(
        PROJECT_ROOT,
        benchmark_root,
        contract,
        split="test",
    )
    assert validation_summary["axes_total"] == 24
    assert validation_summary["guarded"]["mapping_ready_count"] == 24
    assert validation_summary["guarded"]["scale_correct_rate"] == 1.0
    assert validation_summary["guarded"]["max_normalized_error"] == 0.0
    assert validation_summary["truth_scale_counts"] == {"linear": 24}
    assert validation_summary["nonuniform_tick_axis_count"] == 0
    assert validation_summary["gate"]["passed"] is True
    assert test_summary["axes_total"] == 18
    assert test_summary["guarded"]["mapping_ready_count"] == 18
    assert test_summary["guarded"]["scale_correct_rate"] == 1.0
    assert test_summary["truth_scale_counts"] == {"linear": 18}
    assert test_summary["gate"]["passed"] is True
    assert len(validation_rows) == 24
    assert len(test_rows) == 18
    assert all(row["truth_scale"] == "linear" for row in validation_rows + test_rows)


def test_controlled_axis_cases_cover_fail_closed_behaviors(contract: dict) -> None:
    summary, rows = evaluate_control_cases(contract)
    assert summary["control_count"] == 17
    assert summary["passed_control_count"] == 17
    assert summary["all_passed"] is True
    assert summary["guarded_not_mapping_ready_count"] == 11
    assert summary["permissive_ready_when_guarded_rejected_count"] == 11
    by_id = {row["control_id"]: row for row in rows}
    assert by_id["log10_decade_ticks"]["guarded"]["selected_scale"] == "log10"
    assert by_id["linear_nonuniform_tick_spacing"]["observed_nonuniform_tick_spacing"] is True
    assert by_id["two_tick_ambiguous_decades_rejected"]["guarded"]["mapping_ready"] is False
    assert by_id["pixel_placeholder_ticks_rejected"]["guarded"]["mapping_ready"] is False


def test_audit_artifacts_are_self_verifying_and_keep_release_closed(tmp_path: Path) -> None:
    audit_dir = tmp_path / "wp10_6_axis_calibration_test"
    result = write_wp10_6_axis_calibration(PROJECT_ROOT, audit_dir)
    assert result["ok"] is True
    assert result["model_promotion_allowed"] is False
    assert result["release_ready"] is False
    assert result["wp10_7_started"] is False
    verification = verify_wp10_6_axis_calibration(PROJECT_ROOT, audit_dir)
    assert verification["ok"] is True
    assert verification["errors"] == []

    report = json.loads((audit_dir / "WP10_6_AXIS_CALIBRATION.json").read_text())
    acceptance = json.loads((audit_dir / "WP10_6_ACCEPTANCE.json").read_text())
    assert report["schema_version"] == "mat-ai/wp10.6-axis-calibration/v2"
    assert report["freeze_version"] == "v2"
    assert report["revision"]["supersedes"]["config_sha256"] == (
        "888d18df13163ecc294fa2ec91ee429f5e54804ab9282c076da728962ebeb9f0"
    )
    assert report["boundary"]["scientific_validation_complete"] is False
    assert report["boundary"]["y_axis_numeric_calibration_verified"] is False
    assert acceptance["wp10_6_axis_calibration_complete"] is True
    assert acceptance["release_ready"] is False
    assert acceptance["wp10_7_started"] is False
    assert "/root/" not in json.dumps(report, ensure_ascii=False)
    assert "/autodl-tmp/" not in json.dumps(report, ensure_ascii=False)
