from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "evaluate_agent_hybrid_hold90.py"
SPEC = importlib.util.spec_from_file_location("evaluate_agent_hybrid_hold90", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
hold90_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hold90_eval)


ABLATION_SCRIPT = ROOT / "scripts" / "run_matcurvs_rule_ablation.py"
ABLATION_SPEC = importlib.util.spec_from_file_location(
    "run_matcurvs_rule_ablation",
    ABLATION_SCRIPT,
)
assert ABLATION_SPEC is not None and ABLATION_SPEC.loader is not None
rule_ablation = importlib.util.module_from_spec(ABLATION_SPEC)
ABLATION_SPEC.loader.exec_module(rule_ablation)


def test_rule_ablation_profile_env_enables_opt_in_only_for_current(tmp_path) -> None:
    current = rule_ablation._profile_environment(
        rule_ablation.PROFILES["current"],
        tmp_path / "current",
    )
    disabled = rule_ablation._profile_environment(
        rule_ablation.PROFILES["without_steep_segment_densification"],
        tmp_path / "disabled",
    )

    current_rules = set(
        filter(
            None,
            current[rule_ablation.EXPERIMENTAL_RULES_ENV].split(","),
        )
    )
    disabled_rules = set(
        filter(
            None,
            disabled[rule_ablation.EXPERIMENTAL_RULES_ENV].split(","),
        )
    )
    assert current_rules == set(rule_ablation.EXPERIMENTAL_RULES)
    assert disabled_rules == set(rule_ablation.EXPERIMENTAL_RULES) - {
        "steep_segment_densification"
    }
    assert current["MATCURVS_OUTPUT_ROOT"] != disabled["MATCURVS_OUTPUT_ROOT"]


def test_auto_k_summary_does_not_misclassify_request_local_semantic_reuse() -> None:
    record = {
        "n_gt": 2,
        "auto_k_run": {
            "n_gt": 2,
            "exact_count": True,
            "abs_count_error": 0,
            "trajectory_cache_hit": False,
            "semantic_cache_hit": True,
            "preexisting_cache_file_count": 0,
            "cold_cache_namespace_verified": True,
        },
    }

    summary = hold90_eval._auto_k_summary([record])["metrics"]

    assert summary["cache_hit_panels"] == 0
    assert summary["trajectory_cache_hits"] == 0
    assert summary["preexisting_cache_panels"] == 0
    assert summary["request_local_semantic_reuses"] == 1
    assert summary["cold_cache_verified"] is True


def test_auto_k_summary_flags_preexisting_or_trajectory_cache_hits() -> None:
    records = [
        {
            "n_gt": 1,
            "auto_k_run": {
                "n_gt": 1,
                "exact_count": True,
                "abs_count_error": 0,
                "trajectory_cache_hit": False,
                "semantic_cache_hit": False,
                "preexisting_cache_file_count": 1,
                "cold_cache_namespace_verified": False,
            },
        },
        {
            "n_gt": 1,
            "auto_k_run": {
                "n_gt": 1,
                "exact_count": True,
                "abs_count_error": 0,
                "trajectory_cache_hit": True,
                "semantic_cache_hit": False,
                "preexisting_cache_file_count": 0,
                "cold_cache_namespace_verified": True,
            },
        },
    ]

    summary = hold90_eval._auto_k_summary(records)["metrics"]

    assert summary["cache_hit_panels"] == 2
    assert summary["preexisting_cache_panels"] == 1
    assert summary["trajectory_cache_hits"] == 1
    assert summary["cold_cache_verified"] is False


def test_tracking_rule_activity_distinguishes_dormant_rules_from_zero_gain() -> None:
    dormant = hold90_eval._tracking_rule_activity_record({
        "curves": [
            {"pixel_points": [[0, 1], [1, 1]]},
            {"pixel_points": [[0, 2], [1, 2]]},
        ],
    })
    assert dormant["occlusion_bridges"] == 0
    assert dormant["tangent_repairs"] == 0
    assert dormant["assignment_methods"] == {}

    active = hold90_eval._tracking_rule_activity_record({
        "curves": [{
            "occlusion_bridges": [{"left_x": 2, "right_x": 8}],
            "tangent_identity_repairs": [{"switch_x": 5}],
            "endpoint_recovery": {
                "front": {"applied": True},
                "back": {"applied": False},
            },
            "tracking_assignment": {
                "method": "hungarian_velocity_with_shared_crossing",
                "connection_model_used": True,
            },
        }],
    })
    assert active["occlusion_bridge_curves"] == 1
    assert active["tangent_repair_curves"] == 1
    assert active["endpoint_recovery_applied_curves"] == 1
    assert active["connection_model_curves"] == 1
    assert active["global_cluster_assignment_curves"] == 1
    assert active["shared_assignment_curves"] == 0
    assert active["assignment_methods"] == {
        "hungarian_velocity_with_shared_crossing": 1,
    }

    disabled = hold90_eval._tracking_rule_activity_record({
        "curves": [{
            "tracking_assignment": {
                "method": "greedy_cluster_assignment",
                "ablation_path": "greedy_cluster_assignment",
            },
        }],
    })
    assert disabled["global_cluster_assignment_curves"] == 0
    assert disabled["ablation_paths"] == {
        "greedy_cluster_assignment": 1,
    }

    summary = hold90_eval._tracking_rule_activity_summary([
        {"tracking_rule_activity": dormant},
        {"tracking_rule_activity": active},
    ])
    assert summary["panels_with_activity"] == 1
    assert summary["occlusion_bridges"] == 1
    assert summary["tangent_repairs"] == 1
    assert summary["connection_model_curves"] == 1
    assert summary["global_cluster_assignment_curves"] == 1


def test_auto_k_summary_reports_arbiter_coverage_and_overrides() -> None:
    records = [{
        "n_gt": 2,
        "auto_k_run": {
            "n_gt": 2,
            "exact_count": True,
            "abs_count_error": 0,
            "count_resolution_source": "evidence_arbitrated_auto_k",
            "auto_k_arbiter_source": "multi_source_consensus_override",
        },
    }]

    summary = hold90_eval._auto_k_summary(records)["metrics"]

    assert summary["arbiter_evaluated_panels"] == 1
    assert summary["arbiter_overrides"] == 1
    assert summary["arbiter_sources"] == {
        "multi_source_consensus_override": 1,
    }
    assert summary["resolution_sources"] == {
        "evidence_arbitrated_auto_k": 1,
    }


def test_auto_k_arbiter_distinguishes_evaluation_from_actual_override() -> None:
    report = {
        "metrics": {
            "five_segment_summary": {
                "auto_k": {
                    "metrics": {
                        "arbiter_evaluated_panels": 90,
                        "arbiter_overrides": 0,
                    }
                }
            }
        }
    }

    activations = rule_ablation._auto_k_arbiter_activations(report)

    assert activations == {"evaluated": 90, "overrides": 0}
    assert rule_ablation._auto_k_non_gain_reason(activations) == (
        "arbiter_evaluated_without_override"
    )
    assert rule_ablation._auto_k_non_gain_reason(
        {"evaluated": 0, "overrides": 0}
    ) == "rule_not_exercised_on_hold90"
    assert rule_ablation._auto_k_non_gain_reason(
        {"evaluated": 90, "overrides": 3}
    ) == "activated_without_net_metric_gain"


def test_annotation_frame_prefers_axis_lines_over_tick_label_padding() -> None:
    annotation = {
        "axis_detection": {
            "x_axis_line": [50.0, 200.0, 350.0, 200.0],
            "y_axis_line": [50.0, 20.0, 50.0, 200.0],
            "x_ticks": [
                [0.0, [50.0, 214.0]],
                [100.0, [350.0, 214.0]],
            ],
            "y_ticks": [
                [0.0, [38.0, 208.0]],
                [10.0, [38.0, 20.0]],
            ],
        }
    }

    frame = hold90_eval._frame_from_annotation(annotation, (240, 400))

    assert frame is not None
    assert all(abs(a - b) < 1e-6 for a, b in zip(frame, (50.0, 20.0, 350.0, 200.0)))


def test_annotation_frame_rejects_tiny_spine_and_uses_tick_extent() -> None:
    annotation = {
        "axis_detection": {
            "x_axis_line": [44.7, 265.3, 51.6, 268.9],
            "y_axis_line": [44.7, 14.6, 44.7, 315.1],
            "x_ticks": [
                [100.0, [44.7, 315.1]],
                [3000.0, [448.2, 315.1]],
            ],
            "y_ticks": [
                [315.1, [44.7, 14.6]],
                [14.6, [44.7, 315.1]],
            ],
        }
    }

    frame = hold90_eval._frame_from_annotation(annotation, (379, 470))

    assert frame is not None
    assert all(abs(a - b) < 1e-6 for a, b in zip(frame, (44.7, 14.6, 448.2, 315.1)))


def test_annotation_frame_falls_back_to_axis_ticks_when_spines_absent() -> None:
    annotation = {
        "axis_detection": {
            "x_ticks": [
                [0.0, [20.0, 210.0]],
                [100.0, [380.0, 210.0]],
            ],
            "y_ticks": [
                [0.0, [10.0, 200.0]],
                [1.0, [10.0, 30.0]],
            ],
        }
    }

    frame = hold90_eval._frame_from_annotation(annotation, (240, 400))

    assert frame is not None
    assert all(abs(a - b) < 1e-6 for a, b in zip(frame, (20.0, 30.0, 380.0, 200.0)))


def test_range_aligned_evaluation_maps_same_structure_to_perfect_lr_and_iou() -> None:
    annotation = {
        "axis_detection": {
            "x_axis_line": [50.0, 200.0, 350.0, 200.0],
            "y_axis_line": [50.0, 20.0, 50.0, 200.0],
        }
    }
    points = [[float(x), 160.0 - 40.0 * abs((x - 200.0) / 150.0)] for x in range(50, 351, 5)]
    result = {
        "result": {
            "curves": [
                {"pixel_points": points},
            ],
            "calibration": {
                "axis_detection": {
                    "plot_area": [50.0, 20.0, 350.0, 200.0],
                }
            },
        }
    }

    metrics = hold90_eval._range_aligned_evaluation(
        [points],
        [points],
        annotation,
        result,
        (240, 400),
    )

    assert metrics["range_aligned_frame_source"] == "annotation_axis_detection_xy_lines"
    assert metrics["range_aligned_lr05"] == 1.0
    assert metrics["range_aligned_lr06"] == 1.0
    assert metrics["range_aligned_lr07"] == 1.0
    assert metrics["range_aligned_mean_matched_iou"] > 0.99


def test_range_aligned_frame_breakdown_keeps_axis_and_fallback_separate() -> None:
    records = [
        {
            "n_gt": 2,
            "range_aligned_frame_source": "annotation_axis_detection_xy_lines",
            "range_aligned_lr05": 1.0,
            "range_aligned_lr06": 1.0,
            "range_aligned_lr07": 0.5,
            "range_aligned_matched_counts": {"lr05": 2, "lr06": 2, "lr07": 1},
            "range_aligned_mean_matched_iou": 0.8,
        },
        {
            "n_gt": 3,
            "range_aligned_frame_source": "result_calibration_axis_detection_plot_area",
            "range_aligned_lr05": 0.6667,
            "range_aligned_lr06": 0.3333,
            "range_aligned_lr07": 0.0,
            "range_aligned_matched_counts": {"lr05": 2, "lr06": 1, "lr07": 0},
            "range_aligned_mean_matched_iou": 0.5,
        },
    ]

    breakdown = hold90_eval._range_aligned_frame_breakdown(records)

    assert breakdown["annotation_axis_frame"]["panels"] == 1
    assert breakdown["annotation_axis_frame"]["curves_gt"] == 2
    assert breakdown["annotation_axis_frame"]["lr05"] == 1.0
    assert breakdown["prediction_frame_fallback"]["panels"] == 1
    assert breakdown["prediction_frame_fallback"]["curves_gt"] == 3
    assert abs(breakdown["prediction_frame_fallback"]["curve_weighted_lr05"] - 2 / 3) < 1e-9
    assert breakdown["image_fallback"]["panels"] == 0
