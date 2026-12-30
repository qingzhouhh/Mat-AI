from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matcurvs_patch.model_optimization.legend_binding_optimization import (
    audit_governance_legend_truth,
    bind_legend_entry,
    chart_type_decision,
    classify_line_style,
    evaluate_candidate_gate,
    evaluate_control_cases,
    evaluate_synthetic_legend_binding,
    extract_curve_signature,
    extract_swatch_signature,
    load_legend_binding_contract,
    summarize_binding_results,
    verify_wp10_5_legend_binding,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _signature(color: list[float], style: str, *, readable: bool = True) -> dict[str, object]:
    if not readable:
        return {"readable": False, "reason": "test_unreadable"}
    return {
        "readable": True,
        "color_bgr": color,
        "line_style": style,
        "style_status": "assessed",
    }


def _metrics(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "denominator_total": 20,
        "proposal_count": 15,
        "proposal_coverage": 0.75,
        "candidate_proposal_agreement": 1.0,
        "unsupported_binding_rate": 0.0,
        "panel_leakage_count": 0,
        "style_mismatch_proposal_count": 0,
        "unreviewed_proposal_count": 0,
    }
    value.update(overrides)
    return value


def test_wp10_5_contract_keeps_real_paper_and_release_boundaries_closed() -> None:
    _, config = load_legend_binding_contract(PROJECT_ROOT)
    assert config["stage"] == "WP10.5"
    assert config["governance_policy"]["governed_accuracy_claim_allowed"] is False
    assert config["governance_policy"]["human_gold_claimed"] is False
    assert config["governance_policy"]["material_property_inference_from_color_allowed"] is False
    assert config["claim_boundaries"]["model_promotion_allowed"] is False
    assert config["claim_boundaries"]["release_ready"] is False
    assert config["claim_boundaries"]["wp10_6_started"] is False


def test_chart_type_guard_only_enables_explicit_functional_line_chart() -> None:
    policy = {
        "enabled_chart_types": ["functional_line_chart"],
        "known_disabled_chart_types": ["anomalous_chart", "xps_spectrum"],
        "unknown_behavior": "abstain",
    }
    assert chart_type_decision("functional_line_chart", policy)["eligible"] is True
    anomalous = chart_type_decision("anomalous_chart", policy)
    assert anomalous["eligible"] is False
    assert anomalous["behavior"] == "abstain"
    unknown = chart_type_decision(None, policy)
    assert unknown["reason"] == "unknown_chart_type_fail_closed"


def test_line_style_classifier_distinguishes_solid_dashed_dotted_and_interrupted() -> None:
    extraction = {
        "style_min_gap_runs": 3,
        "style_dotted_max_median_run_px": 12,
        "style_dashed_max_median_run_px": 100,
        "style_dashed_min_median_gap_px": 20,
    }
    solid = np.ones((1, 300), dtype=bool)
    assert classify_line_style(solid, extraction)["line_style"] == "solid"

    dashed = np.zeros((1, 400), dtype=bool)
    for start in (0, 70, 140, 210, 280):
        dashed[0, start : start + 50] = True
    assert classify_line_style(dashed, extraction)["line_style"] == "dashed"

    dotted = np.zeros((1, 400), dtype=bool)
    for start in range(0, 400, 35):
        dotted[0, start : start + 8] = True
    assert classify_line_style(dotted, extraction)["line_style"] == "dotted"

    interrupted = np.zeros((1, 400), dtype=bool)
    interrupted[0, 0:150] = True
    interrupted[0, 190:340] = True
    assert classify_line_style(interrupted, extraction)["line_style"] == "interrupted"


def test_swatch_and_curve_signatures_use_pixels_not_truth_metadata() -> None:
    extraction = {
        "min_swatch_contrast": 18.0,
        "min_swatch_ink_pixels": 12,
        "min_curve_ink_pixels": 12,
        "ink_threshold_fraction_of_peak": 0.55,
        "core_threshold_fraction_of_peak": 0.80,
        "style_min_gap_runs": 3,
        "style_dotted_max_median_run_px": 12,
        "style_dashed_max_median_run_px": 100,
        "style_dashed_min_median_gap_px": 20,
    }
    image = np.full((60, 100, 3), 250, dtype=np.uint8)
    cv2.line(image, (8, 12), (30, 12), (20, 20, 230), 2, cv2.LINE_8)
    swatch = extract_swatch_signature(image, [7, 9, 31, 15], extraction)
    assert swatch["readable"] is True
    assert swatch["line_style"] == "solid"
    assert np.allclose(swatch["color_bgr"], [20, 20, 230], atol=1)

    curve_mask = np.zeros((60, 100), dtype=np.uint8)
    centerline = np.zeros((60, 100), dtype=np.uint8)
    cv2.line(image, (8, 35), (30, 35), (20, 20, 230), 3, cv2.LINE_8)
    cv2.line(curve_mask, (8, 35), (30, 35), 255, 4, cv2.LINE_8)
    cv2.line(centerline, (8, 35), (30, 35), 255, 1, cv2.LINE_8)
    curve = extract_curve_signature(image, curve_mask, centerline, extraction)
    assert curve["readable"] is True
    assert curve["line_style"] == "solid"
    assert np.allclose(curve["color_bgr"], [20, 20, 230], atol=1)

    blank = np.full((30, 30, 3), 250, dtype=np.uint8)
    assert extract_swatch_signature(blank, [2, 2, 20, 10], extraction)["readable"] is False


def test_guarded_binding_is_panel_local_and_abstains_on_ambiguity_or_style_mismatch() -> None:
    _, config = load_legend_binding_contract(PROJECT_ROOT)
    red = [20.0, 20.0, 220.0]
    blue = [220.0, 40.0, 20.0]
    entry = {
        "legend_entry_id": "entry",
        "panel_id": "panel_1",
        "swatch_signature": _signature(red, "solid"),
    }

    cross_panel = bind_legend_entry(
        entry,
        [
            {"curve_id": "other_panel", "panel_id": "panel_2", "signature": _signature(red, "solid")},
            {"curve_id": "same_panel", "panel_id": "panel_1", "signature": _signature(blue, "solid")},
        ],
        method="guarded_multi_evidence",
        chart_type="functional_line_chart",
        config=config,
    )
    assert cross_panel["binding_status"] == "abstained"
    assert cross_panel["curve_panel_id"] is None

    duplicate = bind_legend_entry(
        entry,
        [
            {"curve_id": "curve_a", "panel_id": "panel_1", "signature": _signature(red, "solid")},
            {"curve_id": "curve_b", "panel_id": "panel_1", "signature": _signature(red, "solid")},
        ],
        method="guarded_multi_evidence",
        chart_type="functional_line_chart",
        config=config,
    )
    assert duplicate["binding_status"] == "abstained"
    assert duplicate["abstain_reason"] == "ambiguous_candidate"

    mismatch = bind_legend_entry(
        entry,
        [{"curve_id": "curve_a", "panel_id": "panel_1", "signature": _signature(red, "dashed")}],
        method="guarded_multi_evidence",
        chart_type="functional_line_chart",
        config=config,
    )
    assert mismatch["binding_status"] == "abstained"
    assert mismatch["abstain_reason"] == "style_mismatch"

    unique = bind_legend_entry(
        entry,
        [{"curve_id": "curve_a", "panel_id": "panel_1", "signature": _signature(red, "solid")}],
        method="guarded_multi_evidence",
        chart_type="functional_line_chart",
        config=config,
    )
    assert unique["binding_status"] == "needs_review"
    assert unique["curve_id"] == "curve_a"
    assert unique["review_required"] is True


def test_summary_does_not_turn_candidate_proposals_into_confirmed_accuracy() -> None:
    rows = [
        {
            "truth_curve_id": "curve_a",
            "panel_id": "panel_1",
            "result": {
                "binding_status": "needs_review",
                "candidate_proposal": True,
                "review_required": True,
                "curve_id": "curve_a",
                "curve_panel_id": "panel_1",
                "evidence_types": ["line_color", "line_style"],
            },
        },
        {
            "truth_curve_id": "curve_b",
            "panel_id": "panel_1",
            "result": {
                "binding_status": "abstained",
                "candidate_proposal": False,
                "review_required": True,
                "curve_id": None,
                "evidence_types": [],
            },
        },
    ]
    metrics = summarize_binding_results(rows, method="guarded_multi_evidence")
    assert metrics["candidate_proposal_agreement"] == 1.0
    assert metrics["proposal_coverage"] == 0.5
    assert metrics["abstention_rate"] == 0.5
    assert metrics["human_review_rate"] == 0.5
    assert metrics["binding_accuracy"] is None
    assert metrics["confirmed_binding_accuracy"] is None


def test_candidate_gate_rejects_unsupported_or_unreviewed_proposals() -> None:
    gate = {
        "maximum_unsupported_binding_rate": 0.0,
        "maximum_panel_leakage_count": 0,
        "maximum_style_mismatch_proposals": 0,
        "maximum_unreviewed_proposal_count": 0,
        "minimum_proposal_coverage": 0.7,
        "minimum_accuracy_over_baseline": 0.0,
    }
    baseline = _metrics(candidate_proposal_agreement=0.9)
    good = _metrics(candidate_proposal_agreement=1.0)
    assert evaluate_candidate_gate(baseline, good, gate)["passed"] is True

    leaked = _metrics(candidate_proposal_agreement=1.0, panel_leakage_count=1)
    result = evaluate_candidate_gate(baseline, leaked, gate)
    assert result["passed"] is False
    assert "panel_leakage_zero" in result["failures"]

    unreviewed = _metrics(candidate_proposal_agreement=1.0, unreviewed_proposal_count=1)
    result = evaluate_candidate_gate(baseline, unreviewed, gate)
    assert "all_proposals_require_review" in result["failures"]


def test_governance_gap_is_explicit_and_never_reports_real_paper_accuracy() -> None:
    _, config = load_legend_binding_contract(PROJECT_ROOT)
    gap = audit_governance_legend_truth(PROJECT_ROOT, config)
    assert gap["dataset_version"] == "stage4-v1"
    assert gap["sample_count"] == 204
    assert gap["legend_label_count"] == 0
    assert gap["holdout_locked"] is True
    assert gap["holdout_evaluated"] is False
    assert gap["governed_accuracy_reportable"] is False
    assert gap["readiness"] == "requires_supervised_legend_truth"


def test_synthetic_evaluation_is_scoped_and_controls_pass() -> None:
    _, config = load_legend_binding_contract(PROJECT_ROOT)
    benchmark_root = PROJECT_ROOT / "data/benchmarks/wp9-independent-reference-v1"
    validation, validation_rows = evaluate_synthetic_legend_binding(
        PROJECT_ROOT,
        benchmark_root,
        config,
        split="validation",
    )
    test, test_rows = evaluate_synthetic_legend_binding(
        PROJECT_ROOT,
        benchmark_root,
        config,
        split="test",
    )
    assert validation["dataset"]["samples"] == 12
    assert validation["dataset"]["legend_entries"] == 62
    assert len(validation_rows) == 124
    assert test["dataset"]["samples"] == 6
    assert test["dataset"]["legend_entries"] == 18
    assert len(test_rows) == 36

    guarded_validation = validation["candidates"]["guarded_multi_evidence_v1"]
    assert guarded_validation["candidate_proposal_agreement"] == 1.0
    assert guarded_validation["unsupported_binding_rate"] is None
    assert guarded_validation["reported_binding_count"] == 0
    assert guarded_validation["binding_accuracy"] is None
    assert guarded_validation["panel_leakage_count"] == 0
    assert guarded_validation["unreviewed_proposal_count"] == 0

    guarded_test = test["candidates"]["guarded_multi_evidence_v1"]
    assert guarded_test["abstention_rate"] == pytest.approx(1.0 / 3.0)
    assert guarded_test["candidate_proposal_agreement"] == 1.0
    assert guarded_test["panel_leakage_count"] == 0

    controls, control_rows = evaluate_control_cases(config)
    assert controls["all_passed"] is True
    assert len(control_rows) == 6


def test_annotation_contract_is_specification_only() -> None:
    path = PROJECT_ROOT / "configs/scientific_validation/legend_binding_annotation.v1.json"
    contract = json.loads(path.read_text(encoding="utf-8"))
    assert contract["status"] == "specification_only_no_governed_labels_created"
    assert contract["current_governed_label_count"] == 0
    assert contract["minimum_independent_evidence"]["color_only_may_be_recorded_as_needs_review_only"] is True
    assert contract["human_governance"]["model_prediction_as_truth_allowed"] is False


def test_wp10_5_audit_verifier_detects_no_drift_when_present() -> None:
    audits = sorted((PROJECT_ROOT / "docs/audit").glob("wp10_5_legend_binding_*"))
    if not audits:
        pytest.skip("WP10.5 audit has not been generated yet")
    result = verify_wp10_5_legend_binding(PROJECT_ROOT, audits[-1])
    assert result["ok"] is True
    assert result["errors"] == []
