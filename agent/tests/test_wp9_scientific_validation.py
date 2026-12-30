from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

from agent.quality_contract import AgentQualityAssessment, assess_tool_quality
from matcurvs_patch.model_optimization.scientific_validation import (
    audit_historical_results,
    build_gold_dataset_manifest,
    build_pre_g7_readiness,
    curve_count_metrics_with_direction,
    evaluate_curve_scientific_validity,
    load_wp9_contracts,
    numeric_recovery_metrics,
    panel_detection_metrics,
    validate_annotation_record,
    validate_gold_dataset_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_wp9_contracts_have_required_boundaries() -> None:
    contracts = load_wp9_contracts(PROJECT_ROOT)
    annotation = contracts["annotation_protocol"]
    metrics = contracts["metrics"]
    gold = contracts["gold_dataset"]
    schema = contracts["tool_quality_schema"]

    assert annotation["schema_version"] == "mat-ai/wp9-annotation-protocol/v1"
    assert annotation["ground_truth_origin"] == "human_manual"
    assert set(annotation["annotation_statuses"]) == {
        "accepted",
        "rejected",
        "request_changes",
        "abstain",
        "needs_review",
    }
    assert annotation["independence"]["minimum_annotators_for_accepted_record"] == 2
    assert annotation["quality_controls"]["cannot_promote_pseudo_label_to_human_truth"] is True

    assert metrics["schema_version"] == "mat-ai/wp9-metrics-contract/v1"
    assert metrics["threshold_status"] == "proposed_pending_g7"
    assert metrics["aggregation_rules"]["missing_data_is_null_not_zero"] is True
    assert metrics["end_to_end_scientific_validity"]["no_gold_dataset_result"] is None

    assert gold["schema_version"] == "mat-ai/wp9-gold-dataset-spec/v1"
    assert gold["label_requirements"]["minimum_independent_annotators"] == 2
    assert gold["independence_requirements"]["exclude_round2_holdout_panels"] is True
    assert gold["forbidden"]

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["required"]
    assert set(schema["properties"]["status"]["enum"]) == {
        "verified",
        "degraded",
        "needs_review",
        "failed",
    }


def test_wp9_historical_audit_closes_boundary_without_reusing_holdout() -> None:
    audit = audit_historical_results(
        PROJECT_ROOT,
        generated_at="2026-12-29T00:00:00+00:00",
        verify_hashes=False,
    )

    assert audit["status"] == "verified_historical_audit"
    assert audit["scope"] == "read_only_stage4_stage10_model_data_metric_and_serving_audit"
    assert audit["historical_boundary"]["historical_holdout_consumed_for_round2"] is True
    assert audit["historical_boundary"]["holdout_reuse_allowed"] is False
    assert "training_data" in audit["historical_boundary"]["forbidden_use"]
    assert "independent_gold_dataset_replacement" in audit["historical_boundary"]["forbidden_use"]
    assert all(audit["audit_checks"].values())
    assert audit["historical_error_propagation"]["auto_k_overall"]["exact_count_panels"] == 55
    assert (
        audit["historical_error_propagation"]["error_propagation"]["wrong_count_panels"]["panels"]
        == 35
    )


def test_wp9_gold_manifest_is_explicitly_blocked_before_g7() -> None:
    audit = audit_historical_results(PROJECT_ROOT, verify_hashes=False)
    manifest = build_gold_dataset_manifest(PROJECT_ROOT, audit)
    readiness = build_pre_g7_readiness(PROJECT_ROOT, audit, manifest)

    assert manifest["materialized"] is False
    assert manifest["sample_count"] == 0
    assert manifest["samples"] == []
    assert manifest["g7_ready"] is False
    assert manifest["historical_holdout_reuse_allowed"] is False

    assert readiness["wp9_started"] is True
    assert readiness["g7_ready"] is False
    assert readiness["formal_evaluation_executed"] is False
    assert readiness["scientifically_verified"] is False
    assert readiness["wp9_complete"] is False
    assert readiness["release_ready"] is False


def test_wp9_annotation_requires_human_origin_and_two_independent_views() -> None:
    annotation = load_wp9_contracts(PROJECT_ROOT)["annotation_protocol"]
    record = {
        "annotation_id": "ann-1",
        "sample_id": "sample-1",
        "paper_group_id": "paper-1",
        "source_image_sha256": "a" * 64,
        "annotation_version": "1.0.0",
        "label_origin": "human_manual",
        "status": "accepted",
        "annotator_id": "human-a",
        "annotated_at": "2026-12-29T00:00:00+00:00",
        "objects": {"panel": []},
        "provenance": {"paper_id": "paper-1"},
        "independent_annotation_ids": ["view-a", "view-b"],
        "reviewer_id": "human-reviewer",
    }

    assert validate_annotation_record(record, annotation)["ok"] is True

    pseudo = deepcopy(record)
    pseudo["label_origin"] = "model_prediction"
    pseudo_result = validate_annotation_record(pseudo, annotation)
    assert pseudo_result["ok"] is False
    assert "label_origin_must_be_human_manual" in pseudo_result["errors"]

    single_view = deepcopy(record)
    single_view["independent_annotation_ids"] = ["view-a"]
    single_view_result = validate_annotation_record(single_view, annotation)
    assert single_view_result["ok"] is False
    assert "accepted_annotation_requires_two_independent_annotations" in single_view_result["errors"]

    no_reviewer = deepcopy(record)
    no_reviewer.pop("reviewer_id")
    no_reviewer_result = validate_annotation_record(no_reviewer, annotation)
    assert no_reviewer_result["ok"] is False
    assert "accepted_annotation_requires_reviewer_id" in no_reviewer_result["errors"]


def test_wp9_gold_validator_rejects_fake_truth_leakage_and_holdout_reuse() -> None:
    sample = {
        "sample_id": "gold-sample-1",
        "panel_id": "panel-1",
        "paper_group_id": "gold-paper-1",
        "source_image_sha256": "a" * 64,
        "annotation_sha256": "b" * 64,
        "label_origin": "human_manual",
        "rights_evidence_id": "rights-1",
        "split": "train",
    }
    manifest = {
        "schema_version": "mat-ai/wp9-gold-dataset-manifest/v1",
        "materialized": True,
        "label_origin": "human_manual",
        "samples": [sample],
    }
    assert validate_gold_dataset_manifest(manifest)["ok"] is True

    pseudo = deepcopy(manifest)
    pseudo["samples"][0]["label_origin"] = "pseudo_label"
    pseudo_result = validate_gold_dataset_manifest(pseudo)
    assert pseudo_result["ok"] is False
    assert any("label_origin_not_human_manual" in item for item in pseudo_result["errors"])

    leakage = deepcopy(manifest)
    second = deepcopy(sample)
    second["sample_id"] = "gold-sample-2"
    second["panel_id"] = "panel-2"
    second["split"] = "holdout"
    leakage["samples"].append(second)
    leakage_result = validate_gold_dataset_manifest(leakage)
    assert leakage_result["ok"] is False
    assert "samples[1]_paper_group_crosses_splits" in leakage_result["errors"]

    reused = validate_gold_dataset_manifest(
        manifest,
        historical_panel_ids={"panel-1"},
    )
    assert reused["ok"] is False
    assert "samples[0]_reuses_historical_holdout_panel" in reused["errors"]


def test_wp9_metrics_keep_direction_and_missing_values_explicit() -> None:
    detection = panel_detection_metrics(
        [[0, 0, 10, 10]],
        [[0, 0, 10, 10]],
    )
    assert detection["precision"] == 1.0
    assert detection["recall"] == 1.0
    assert detection["iou"] == 1.0

    missing_detection = panel_detection_metrics([[0, 0, 10, 10]], [])
    assert missing_detection["matched_iou"] is None
    assert missing_detection["false_negative"] == 1

    counts = curve_count_metrics_with_direction(
        [2, 2, 1],
        [2, 3, None],
    )
    assert counts["exact_k_rate"] == 1 / 3
    assert counts["mean_abs_error"] == 0.5
    assert counts["overcount_rate"] == 1 / 3
    assert counts["undercount_rate"] == 0.0
    assert counts["abstention_rate"] == 1 / 3

    missing_recovery = numeric_recovery_metrics([1.0, 2.0, 3.0], [None, None, None])
    assert missing_recovery["pointwise_mae"] is None
    assert missing_recovery["normalized_coordinate_error"] is None
    assert missing_recovery["p95_error"] is None
    assert missing_recovery["missing_point_rate"] == 1.0
    assert missing_recovery["evaluated_points"] == 0

    no_gold = evaluate_curve_scientific_validity([])
    assert no_gold["scientifically_valid_result_rate"] is None
    assert no_gold["eligible_curves"] == 0


def test_wp9_tool_quality_assessments_match_schema() -> None:
    schema = load_wp9_contracts(PROJECT_ROOT)["tool_quality_schema"]
    validator = Draft202012Validator(schema)
    payloads = [
        {"status": "ok", "result": {"results": [{"id": 1}]}, "source": "fixture"},
        {"status": "degraded", "result": {"curves": [{}]}, "caveat": "partial result"},
        {"status": "needs_review", "result": {"results": []}, "caveat": "evidence missing"},
        {
            "status": "error",
            "error": {"code": "invalid_input", "detail": "bad input", "retryable": False},
        },
    ]
    assessments = [assess_tool_quality(payload).as_dict() for payload in payloads]
    assessments.append(AgentQualityAssessment().as_dict())

    for assessment in assessments:
        validator.validate(assessment)
        assert set(assessment) == set(schema["required"])
