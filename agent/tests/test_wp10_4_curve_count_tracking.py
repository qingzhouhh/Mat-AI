from __future__ import annotations

import math
from pathlib import Path

import pytest

from matcurvs_patch.model_optimization.curve_count_tracking_optimization import (
    _sanitized_tracking_model_config,
    apply_curve_count_candidate,
    chart_type_decision,
    confirm_curve_count_direction,
    confirm_tracking_direction,
    evaluate_curve_count_gate,
    evaluate_tracking_gate,
    load_curve_count_tracking_contract,
    reconstruct_guarded_components,
    verify_wp10_4_curve_count_tracking,
)
from matcurvs_patch.model_optimization.tracking import TrackSegment


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _tracking_features() -> dict[str, float]:
    return {
        "bias": 1.0,
        "dy_norm": 0.0,
        "direction_mismatch": 0.0,
        "gap_norm": 0.1,
        "curvature_mismatch": 0.0,
        "color_delta_norm": 0.0,
        "width_delta_norm": 0.0,
        "overlap_fraction": 0.0,
    }


def _score_model(target_score: float) -> dict[str, object]:
    logit = math.log(target_score / (1.0 - target_score))
    return {
        "weights": [0.0] * 8,
        "intercept": logit,
    }


def _segment(uid: str, *, x0: float, width: float) -> TrackSegment:
    return TrackSegment(
        uid=uid,
        curve_id="curve_001",
        curve_index=0,
        chunk_index=0 if uid.endswith("0") else 1,
        points=((x0, 10.0), (x0 + width / 2.0, 10.0), (x0 + width, 10.0)),
    )


def _tracking_context(first: TrackSegment, second: TrackSegment) -> dict[str, object]:
    return {
        "row": {"sample_id": "synthetic-panel"},
        "segments": [first, second],
        "curves": [],
        "image": None,
        "crop_rect": (0, 0, 100, 100),
        "tags": [],
    }


def _pair_rows(first: TrackSegment, second: TrackSegment) -> list[dict[str, object]]:
    return [{
        "sample_id": "synthetic-panel",
        "left_id": first.uid,
        "right_id": second.uid,
        "features": _tracking_features(),
        "label": 1,
    }]


def _count_metrics(**overrides: float) -> dict[str, float]:
    metrics = {
        "exact_k_rate": 0.50,
        "mean_abs_error": 0.70,
        "ece": 0.36,
        "within_1_rate": 0.82,
        "over_prediction_rate": 0.32,
        "under_prediction_rate": 0.18,
        "coverage_rate": 1.0,
    }
    metrics.update(overrides)
    return metrics


def _tracking_metrics(**overrides: float) -> dict[str, float]:
    metrics = {
        "curve_lr05": 0.42,
        "curve_lr06": 0.34,
        "curve_lr07": 0.19,
        "mean_matched_iou": 0.53,
        "false_merge_rate": 0.012,
        "false_split_rate": 0.91,
        "track_continuity": 0.50,
    }
    metrics.update(overrides)
    return metrics


def test_chart_type_guard_enables_only_explicit_functional_line_chart() -> None:
    policy = {
        "enabled_chart_types": ["functional_line_chart"],
        "known_disabled_chart_types": ["xps_spectrum", "eis_nyquist", "xrd_pattern"],
        "unknown_behavior": "baseline_fallback",
    }
    assert chart_type_decision("functional_line_chart", policy)["eligible"] is True
    assert chart_type_decision("xps_spectrum", policy)["eligible"] is False
    assert chart_type_decision("eis_nyquist", policy)["reason"] == "known_disabled_chart_type"
    unknown = chart_type_decision(None, policy)
    assert unknown["eligible"] is False
    assert unknown["reason"] == "unknown_chart_type_fail_closed"
    assert unknown["behavior"] == "baseline_fallback"


def test_curve_count_color_rescue_is_bounded_and_fails_closed() -> None:
    config = {
        "chart_type_policy": {
            "enabled_chart_types": ["functional_line_chart"],
            "known_disabled_chart_types": ["xps_spectrum"],
            "unknown_behavior": "baseline_fallback",
        },
        "curve_count": {
            "max_count": 8,
            "min_confidence_for_rescue": 0.5,
            "min_color_clusters_for_rescue": 2,
            "max_color_clusters_for_rescue": 8,
            "low_confidence_shrink_threshold": 0.35,
        },
    }
    candidate = {"method": "bounded_color_rescue"}
    signals = {
        "cv_count": 1,
        "cv_confidence": 0.6,
        "features": {"color_clusters": 4.0},
    }
    rescued = apply_curve_count_candidate(
        signals,
        baseline_prediction=1,
        candidate=candidate,
        chart_type="functional_line_chart",
        config=config,
    )
    assert rescued["prediction"] == 4
    assert rescued["applied"] is True

    disabled = apply_curve_count_candidate(
        signals,
        baseline_prediction=1,
        candidate=candidate,
        chart_type="xps_spectrum",
        config=config,
    )
    assert disabled["prediction"] == 1
    assert disabled["applied"] is False

    low_confidence = dict(signals, cv_confidence=0.2)
    fallback = apply_curve_count_candidate(
        low_confidence,
        baseline_prediction=1,
        candidate=candidate,
        chart_type="functional_line_chart",
        config=config,
    )
    assert fallback["prediction"] == 1


def test_curve_count_gate_requires_joint_count_and_calibration_gain() -> None:
    gate = {
        "minimum_exact_k_gain": 0.02,
        "maximum_mean_abs_error_increase": 0.02,
        "maximum_ece_increase": 0.02,
        "maximum_within_1_drop": 0.02,
        "maximum_over_prediction_increase": 0.02,
        "maximum_under_prediction_increase": 0.02,
        "maximum_coverage_drop": 0.0,
        "maximum_latency_p95_overhead_ms": 5.0,
        "maximum_latency_p95_ratio": 2.0,
    }
    baseline = {
        "metrics": _count_metrics(),
        "latency_ms": {"postprocess_p95": 1.0},
    }
    good = {
        "metrics": _count_metrics(exact_k_rate=0.55, mean_abs_error=0.60, ece=0.30),
        "latency_ms": {"postprocess_p95": 1.1},
    }
    assert evaluate_curve_count_gate(baseline, good, gate)["passed"] is True

    bad_ece = {
        "metrics": _count_metrics(exact_k_rate=0.55, mean_abs_error=0.55, ece=0.45),
        "latency_ms": {"postprocess_p95": 1.1},
    }
    result = evaluate_curve_count_gate(baseline, bad_ece, gate)
    assert result["passed"] is False
    assert "ece_increased" in result["failures"]


def test_tracking_gate_rejects_false_merge_side_effect() -> None:
    gate = {
        "minimum_curve_lr05_gain": 0.02,
        "maximum_curve_lr06_drop": 0.01,
        "maximum_curve_lr07_drop": 0.01,
        "maximum_matched_iou_drop": 0.005,
        "maximum_false_merge_increase": 0.0,
        "maximum_false_split_increase": 0.02,
        "maximum_continuity_drop": 0.01,
        "hard_subset_max_curve_lr05_drop": {"crossing": 0.02},
        "maximum_hard_subset_false_merge_increase": 0.0,
        "maximum_latency_p95_overhead_ms": 25.0,
        "maximum_latency_p95_ratio": 1.25,
    }
    subset = {"crossing": {"curve_lr05": 0.1, "false_merge_rate": 0.02}}
    baseline = {
        "metrics": _tracking_metrics(),
        "hard_subsets": subset,
        "latency_ms": {"selection_p95": 2.0},
    }
    good = {
        "metrics": _tracking_metrics(
            curve_lr05=0.50,
            curve_lr06=0.40,
            curve_lr07=0.24,
            mean_matched_iou=0.59,
            false_merge_rate=0.012,
            false_split_rate=0.85,
            track_continuity=0.56,
        ),
        "hard_subsets": subset,
        "latency_ms": {"selection_p95": 2.5},
    }
    assert evaluate_tracking_gate(baseline, good, gate)["passed"] is True

    merged = {
        "metrics": _tracking_metrics(curve_lr05=0.50, false_merge_rate=0.013),
        "hard_subsets": subset,
        "latency_ms": {"selection_p95": 2.5},
    }
    result = evaluate_tracking_gate(baseline, merged, gate)
    assert result["passed"] is False
    assert "false_merge_rate_increased" in result["failures"]


def test_guarded_tracking_requires_long_segments_and_known_chart_type() -> None:
    config = {
        "chart_type_policy": {
            "enabled_chart_types": ["functional_line_chart"],
            "known_disabled_chart_types": ["xps_spectrum"],
            "unknown_behavior": "baseline_fallback",
        },
        "curve_tracking": {
            "max_gap_norm": 2.0,
            "risk_guards_for_recovered_edges": {
                "maximum_gap_norm": 1.25,
                "maximum_dy_norm": 1.0,
                "maximum_direction_mismatch": 1.0,
                "maximum_overlap_fraction": 0.25,
                "minimum_segment_span_px": 18.0,
            },
        },
    }
    candidate = {
        "method": "guarded_threshold_recovery",
        "high_threshold": 0.5,
        "low_threshold": 0.4,
    }
    first = _segment("curve_001:chunk_0", x0=0.0, width=30.0)
    second = _segment("curve_001:chunk_1", x0=40.0, width=30.0)
    context = _tracking_context(first, second)
    rows = _pair_rows(first, second)
    model = _score_model(0.45)

    components, decision = reconstruct_guarded_components(
        context,
        rows,
        model=model,
        candidate=candidate,
        chart_type="functional_line_chart",
        config=config,
    )
    assert len(components) == 1
    assert decision["applied"] is True

    disabled, disabled_decision = reconstruct_guarded_components(
        context,
        rows,
        model=model,
        candidate=candidate,
        chart_type="xps_spectrum",
        config=config,
    )
    assert len(disabled) == 2
    assert disabled_decision["reason"] == "known_disabled_chart_type"

    short = _segment("curve_001:chunk_0", x0=0.0, width=10.0)
    short_context = _tracking_context(short, second)
    short_rows = _pair_rows(short, second)
    protected, _ = reconstruct_guarded_components(
        short_context,
        short_rows,
        model=model,
        candidate=candidate,
        chart_type="functional_line_chart",
        config=config,
    )
    assert len(protected) == 2


def test_direction_confirmations_are_asymmetric_checks_not_selection() -> None:
    count_base = _count_metrics()
    count_candidate = _count_metrics(exact_k_rate=0.50, mean_abs_error=0.70, ece=0.36)
    assert confirm_curve_count_direction(
        {"metrics": count_base},
        {"metrics": count_candidate},
    )["passed"] is True

    tracking_base = _tracking_metrics()
    tracking_candidate = _tracking_metrics(false_merge_rate=0.013)
    confirmed = confirm_tracking_direction(
        {"metrics": tracking_base},
        {"metrics": tracking_candidate},
    )
    assert confirmed["passed"] is False
    assert confirmed["checks"]["false_merge_not_increased"] is False
    assert confirmed["selection_allowed_on_this_split"] is False


def test_model_config_sanitizer_removes_local_absolute_paths() -> None:
    sanitized = _sanitized_tracking_model_config({
        "schema_version": "schema",
        "feature_names": ["bias"],
        "weights": [1.0],
        "intercept": 0.0,
        "metadata": {
            "train_manifest": "/root/private/train.json",
            "excluded_hold_file": "/root/private/hold.txt",
            "regularization_C": 0.05,
        },
    })
    assert "train_manifest" not in sanitized["metadata"]
    assert "excluded_hold_file" not in sanitized["metadata"]
    assert sanitized["metadata"]["regularization_C"] == 0.05
    assert "/root/" not in str(sanitized)


def test_wp10_4_contract_is_valid_and_type_guard_is_fail_closed() -> None:
    _, config = load_curve_count_tracking_contract(PROJECT_ROOT)
    assert config["stage"] == "WP10.4"
    assert config["scope"]["allow_historical_stage4_holdout"] is False
    assert config["chart_type_policy"]["unknown_behavior"] == "baseline_fallback"
    assert config["curve_tracking"]["selection_gate"]["maximum_false_merge_increase"] == 0.0


@pytest.mark.skipif(
    not (PROJECT_ROOT / "docs/audit").is_dir(),
    reason="WP10.4 audit directory is not available in this checkout",
)
def test_wp10_4_audit_verifier_detects_no_drift_when_present() -> None:
    audits = sorted(
        (PROJECT_ROOT / "docs/audit").glob("wp10_4_curve_count_tracking_*")
    )
    if not audits:
        pytest.skip("WP10.4 audit has not been generated yet")
    result = verify_wp10_4_curve_count_tracking(PROJECT_ROOT, audits[-1])
    assert result["ok"] is True
    assert result["errors"] == []
