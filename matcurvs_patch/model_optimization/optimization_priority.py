"""Read-only WP10.2 optimization-priority assessment for MatCurvs.

The module turns the frozen WP10.1 baseline, WP9 error-propagation evidence,
historical Stage 4 task reports, governed-data metadata, and the frozen WP9.2
reference benchmark into an auditable priority plan.  It does not train a
model, run inference, change a threshold, reuse a historical holdout, download
data, or promote a candidate.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from matcurvs_patch.data_governance.contracts import (
    iter_jsonl,
    read_json,
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.model_optimization.reference_benchmarks import (
    validate_frozen_benchmark,
)


STAGE = "WP10.2"
PRIORITY_SCHEMA = "mat-ai/wp10.2-optimization-priority/v1"
ACCEPTANCE_SCHEMA = "mat-ai/wp10.2-acceptance/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/wp10.2-artifact-manifest/v1"

PRIORITY_FILENAME = "WP10_2_OPTIMIZATION_PRIORITY.json"
REPORT_FILENAME = "WP10_2_OPTIMIZATION_PRIORITY.md"
ACCEPTANCE_FILENAME = "WP10_2_ACCEPTANCE.json"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"

ERROR_PROPAGATION_REL = "data/reports/stage1_matcurvs/error_propagation_baseline.json"
GOVERNED_DATASET_REL = "data/governance/matcurvs_l1_stage4_v1"
WP9_BENCHMARK_REL = "data/benchmarks/wp9-independent-reference-v1"
WP10_0_AUDIT_REL = (
    "docs/audit/wp10_0_model_history_audit_20261229T110610Z/WP10_0_AUDIT.json"
)

TASK_EVIDENCE_FILES = {
    "foreground_baseline": (
        "data/model_optimization_pilot/foreground_baseline_holdout_v1.json",
        "foreground",
    ),
    "foreground_candidate_v2": (
        "data/model_optimization_pilot/foreground_candidate_holdout_v2_official_iou.json",
        "foreground",
    ),
    "foreground_candidate_v3": (
        "data/model_optimization_pilot/foreground_candidate_holdout_v3_synth2000.json",
        "foreground",
    ),
    "embedding_baseline": (
        "data/model_optimization_pilot/embedding_baseline_holdout_v1.json",
        "embedding_centerline",
    ),
    "embedding_candidate_v2": (
        "data/model_optimization_pilot/embedding_candidate_v2_holdout.json",
        "embedding_centerline",
    ),
    "tracking_baseline": (
        "data/model_optimization_pilot/tracking_production_baseline_holdout_v1.json",
        "curve_tracking",
    ),
    "tracking_candidate_v1": (
        "data/model_optimization_pilot/tracking_candidate_v1_holdout.json",
        "curve_tracking",
    ),
    "curve_count_baseline": (
        "data/model_optimization_pilot/curve_count_deterministic_baseline_holdout_v1.json",
        "curve_count",
    ),
    "curve_count_candidate_v1": (
        "data/model_optimization_pilot/curve_count_candidate_v1_holdout.json",
        "curve_count",
    ),
    "axis_calibration_baseline": (
        "data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json",
        "axis_calibration",
    ),
    "evidence_fusion_availability": (
        "data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json",
        "evidence_fusion",
    ),
}

FOCUS_AREA_LABELS = {
    "instance_separation": "Instance Separation",
    "false_merge": "False Merge",
    "false_split": "False Split",
    "curve_count": "Curve Count",
    "trajectory_continuity": "Trajectory Continuity",
    "legend_binding": "Legend Binding",
    "axis_calibration": "Axis Calibration",
    "numeric_recovery": "Numeric Recovery",
}

SCORE_WEIGHTS = {
    "downstream_impact": 0.35,
    "bottleneck_severity": 0.25,
    "upstream_leverage": 0.20,
    "evidence_grounding": 0.10,
    "data_readiness": 0.10,
}

METRIC_CONTRACT = {
    "instance_separation": {
        "required_metrics": [
            "embedding_lr05",
            "embedding_lr06",
            "embedding_lr07",
            "instance_f1",
            "mean_matched_iou",
            "centerline_f1",
        ],
        "guard_metrics": [
            "crossing_subset_lr05",
            "crowded_subset_lr05",
            "long_curve_subset_lr05",
            "false_merge_rate",
            "false_split_rate",
            "latency",
        ],
        "rule": "A candidate cannot be accepted on centerline or aggregate metrics alone.",
        "claim_ceiling": "scoped_reference_evaluation_only",
    },
    "curve_count_and_auto_k": {
        "required_metrics": [
            "exact_k_rate",
            "mean_abs_error",
            "ece",
            "over_prediction_rate",
            "under_prediction_rate",
        ],
        "guard_metrics": [
            "within_1_rate",
            "coverage_rate",
            "abstention_rate",
            "panel_lr05",
        ],
        "rule": "Within-1 alone cannot justify a count-model change.",
        "claim_ceiling": "scoped_reference_evaluation_only",
    },
    "trajectory_continuity_false_merge_false_split": {
        "required_metrics": [
            "curve_lr05",
            "curve_lr06",
            "curve_lr07",
            "false_merge_rate",
            "false_split_rate",
            "track_continuity",
            "mean_matched_iou",
        ],
        "guard_metrics": [
            "pair_accuracy",
            "pair_roc_auc",
            "latency",
            "short_curve_retention",
        ],
        "rule": "LR@0.5 improvement cannot compensate for a false-merge increase.",
        "claim_ceiling": "scoped_reference_evaluation_only",
    },
    "foreground_precision_hard_subsets": {
        "required_metrics": [
            "iou",
            "precision",
            "recall",
            "f1",
            "thin_line_recall",
            "background_false_positive",
        ],
        "guard_metrics": [
            "crossing_iou",
            "long_curve_iou",
            "latency",
        ],
        "rule": "Recall and thin-line gains cannot compensate for background false-positive or IoU regressions.",
        "claim_ceiling": "scoped_reference_evaluation_only",
    },
    "axis_calibration_and_tick_coverage": {
        "required_metrics": [
            "axis_detection_f1",
            "tick_detection_strict_f1",
            "tick_truth_coverage",
            "calibration_success_rate",
            "coordinate_error_mean",
            "coordinate_error_median",
            "coordinate_error_p90",
        ],
        "guard_metrics": [
            "x_axis_metrics",
            "y_axis_metrics",
            "unavailable_rate",
        ],
        "rule": "Calibration success rate is insufficient when coverage or tail error is poor.",
        "claim_ceiling": "scoped_reference_evaluation_only",
    },
    "legend_binding_groundwork": {
        "required_metrics": [
            "binding_accuracy",
            "unsupported_binding_rate",
            "abstention_rate",
        ],
        "guard_metrics": [
            "paper_group_separation",
            "color_style_confusion",
            "ocr_dependency_rate",
        ],
        "rule": "No accuracy report until governed legend truth exists; unsupported bindings must abstain.",
        "claim_ceiling": "evaluation_contract_only_not_accuracy",
    },
    "numeric_recovery_composite": {
        "required_metrics": [
            "pointwise_mae",
            "pointwise_rmse",
            "p95_abs_error",
            "normalized_coordinate_error",
            "missing_point_rate",
        ],
        "guard_metrics": [
            "coverage_rate",
            "abstention_rate",
            "upstream_failure_attribution",
        ],
        "rule": "Numeric metrics cannot be reported as accuracy without an independent image-level reference.",
        "claim_ceiling": "agreement_or_missing_only",
    },
    "evidence_fusion_governance_first": {
        "required_metrics": [
            "split_coverage",
            "candidate_governance_binding_rate",
            "same_path_on_off_delta",
        ],
        "guard_metrics": [
            "fallback_rate",
            "false_confidence_rate",
            "trace_completeness",
        ],
        "rule": "No ranker training or evaluation until candidate data is governance-bound and split-complete.",
        "claim_ceiling": "not_evaluable_until_regoverned",
    },
}


def _register_source(
    root: Path,
    sources: dict[str, dict[str, Any]],
    relative: str,
    role: str,
) -> None:
    key = Path(relative).as_posix()
    if key not in sources:
        sources[key] = _file_ref(root, key, role)
        sources[key]["roles"] = []
    sources[key]["roles"].append(role)


def _source_errors(sources: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return sorted(
        f"required_source_missing:{path}"
        for path, item in sources.items()
        if not item.get("exists")
    )


def _baseline_binding(
    root: Path,
    baseline_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    errors: list[str] = []
    try:
        relative = _project_relative(root, baseline_path)
    except ValueError:
        return (
            {
                "path": baseline_path.name,
                "available": False,
                "content_digest": None,
                "candidate_baseline_frozen": False,
            },
            {},
            ["wp10_1_baseline_outside_project"],
        )
    if not baseline_path.is_file():
        return (
            {
                "path": relative,
                "available": False,
                "content_digest": None,
                "candidate_baseline_frozen": False,
            },
            {},
            ["wp10_1_baseline_missing"],
        )
    try:
        payload = read_json(baseline_path)
    except (OSError, json.JSONDecodeError):
        return (
            {
                "path": relative,
                "available": False,
                "content_digest": None,
                "candidate_baseline_frozen": False,
            },
            {},
            ["wp10_1_baseline_invalid_json"],
        )
    digest = payload.get("content_digest")
    content = {key: value for key, value in payload.items() if key != "content_digest"}
    digest_matches = bool(digest) and stable_sha256(content) == digest
    if not digest_matches:
        errors.append("wp10_1_baseline_content_digest_mismatch")
    if payload.get("stage") != "WP10.1":
        errors.append("wp10_1_baseline_stage_mismatch")
    acceptance = payload.get("acceptance") if isinstance(payload.get("acceptance"), Mapping) else {}
    if acceptance.get("candidate_baseline_frozen") is not True:
        errors.append("wp10_1_candidate_baseline_not_frozen")
    binding = {
        "path": relative,
        "available": True,
        "sha256": sha256_file(baseline_path),
        "content_digest": digest,
        "content_digest_verified": digest_matches,
        "stage": payload.get("stage"),
        "baseline_id": payload.get("baseline_id"),
        "candidate_baseline_frozen": acceptance.get("candidate_baseline_frozen") is True,
        "frozen_artifact_count": (
            (payload.get("verification") or {}).get("frozen_artifact_count")
            if isinstance(payload.get("verification"), Mapping)
            else None
        ),
        "g7_ready": acceptance.get("g7_ready") is True,
        "release_ready": acceptance.get("release_ready") is True,
    }
    return binding, payload, errors


def build_wp10_2_optimization_priority(
    project_root: str | Path,
    *,
    baseline_freeze_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    generated_at = utc_now()
    errors: list[str] = []

    if baseline_freeze_path is None:
        try:
            baseline_path = _discover_wp10_1_baseline(root)
        except FileNotFoundError:
            baseline_path = root / "docs" / "audit" / "missing" / "WP10_1_BASELINE_FREEZE.json"
    else:
        candidate = Path(baseline_freeze_path).expanduser()
        baseline_path = candidate if candidate.is_absolute() else root / candidate
        baseline_path = baseline_path.resolve()

    binding, baseline, binding_errors = _baseline_binding(root, baseline_path)
    errors.extend(binding_errors)

    sources: dict[str, dict[str, Any]] = {}
    _register_source(root, sources, binding.get("path") or baseline_path.name, "frozen_baseline")
    _register_source(root, sources, ERROR_PROPAGATION_REL, "error_propagation")
    for evidence_id, (relative, _) in TASK_EVIDENCE_FILES.items():
        _register_source(root, sources, relative, f"task_evidence:{evidence_id}")
    for relative, role in (
        (f"{GOVERNED_DATASET_REL}/dataset_manifest.json", "governed_dataset_manifest"),
        (f"{GOVERNED_DATASET_REL}/manifest.jsonl", "governed_sample_manifest"),
        (f"{GOVERNED_DATASET_REL}/label_manifest.jsonl", "governed_label_manifest"),
        (f"{GOVERNED_DATASET_REL}/split_manifest.json", "governed_split_manifest"),
        (f"{WP9_BENCHMARK_REL}/manifest.json", "wp9_reference_manifest"),
        (f"{WP9_BENCHMARK_REL}/freeze.json", "wp9_reference_freeze"),
        (f"{WP9_BENCHMARK_REL}/synthetic/manifest.json", "wp9_synthetic_manifest"),
        (f"{WP9_BENCHMARK_REL}/external/manifest.json", "wp9_external_manifest"),
        (f"{WP9_BENCHMARK_REL}/real_world/manifest.json", "wp9_real_world_manifest"),
        (f"{WP9_BENCHMARK_REL}/metrics_contract.json", "wp9_metric_contract"),
        (f"{WP9_BENCHMARK_REL}/source_and_license.json", "wp9_source_license"),
        (WP10_0_AUDIT_REL, "previous_wp10_priority_audit"),
    ):
        _register_source(root, sources, relative, role)
    errors.extend(_source_errors(sources))

    task_evidence, task_errors = _load_task_evidence(root)
    errors.extend(task_errors)
    for evidence_id, (relative, task_name) in TASK_EVIDENCE_FILES.items():
        task_evidence.setdefault(
            evidence_id,
            {
                "path": relative,
                "task": task_name,
                "status": "missing",
                "metrics": {},
                "hard_subsets": {},
                "dataset": {},
            },
        )

    error_propagation, propagation_errors = _load_error_propagation(root)
    errors.extend(propagation_errors)
    error_propagation.setdefault(
        "auto_k",
        {
            "panels": 0,
            "exact_count_panels": 0,
            "count_error_panels": 0,
            "count_error_panel_rate": 0.0,
        },
    )
    error_propagation.setdefault("derived", {})
    error_propagation.setdefault("by_count_direction", {})

    governed, governed_errors = _load_governed_data(root)
    errors.extend(governed_errors)
    governed.setdefault("task_label_counts", {})
    governed.setdefault("legend_label_count", 0)

    reference = baseline.get("reference_benchmark") if isinstance(baseline.get("reference_benchmark"), Mapping) else {}
    benchmark, benchmark_errors = _load_wp9_benchmark(
        root,
        expected_freeze_sha256=reference.get("freeze_sha256"),
    )
    errors.extend(benchmark_errors)

    evidence_fusion, fusion_errors = _load_evidence_fusion_audit(root)
    errors.extend(fusion_errors)

    ranked = build_ranked_priorities(
        task_evidence=task_evidence,
        error_propagation=error_propagation,
        governed=governed,
        benchmark=benchmark,
        evidence_fusion=evidence_fusion,
    )
    focus_map = _focus_area_map(ranked)
    required_focus_areas_present = all(
        item.get("covered") for item in focus_map.values()
    )
    if not required_focus_areas_present:
        errors.append("not_all_wp10_2_focus_areas_ranked")

    source_refs = [
        {
            "path": path,
            **{
                key: value
                for key, value in record.items()
                if key not in {"path", "source_id", "role"}
            },
        }
        for path, record in sorted(sources.items())
    ]
    all_sources_present = all(item.get("exists") for item in source_refs)
    if not all_sources_present:
        errors.append("not_all_evidence_sources_present")

    wp10_1_audit_ref = sources.get(WP10_0_AUDIT_REL) or {}
    previous_priorities: list[dict[str, Any]] = []
    if wp10_1_audit_ref.get("exists"):
        try:
            previous = read_json(root / WP10_0_AUDIT_REL)
            previous_priorities = [
                {
                    "task": item.get("task"),
                    "priority": item.get("priority"),
                    "decision": item.get("decision"),
                }
                for item in previous.get("optimization_priorities") or []
                if isinstance(item, Mapping)
            ]
        except (OSError, json.JSONDecodeError):
            errors.append("previous_wp10_priority_audit_invalid")

    metric_gate_contract = {
        priority_id: {
            "priority_id": priority_id,
            **dict(contract),
        }
        for priority_id, contract in METRIC_CONTRACT.items()
    }

    optimization_candidates = [
        {
            "candidate_group_id": item["priority_id"],
            "priority_rank": item["rank"],
            "directions": item["candidate_directions"],
            "hard_gates": item["hard_gates"],
            "side_effects_to_guard": item["side_effects_to_guard"],
            "execution_state": "not_executed_planning_only",
            "next_action": item["next_action"],
        }
        for item in ranked
    ]

    blocked_items = [
        {
            "blocker_id": "historical_stage4_holdout_consumed",
            "status": "blocked_for_new_evaluation",
            "evidence": "WP10.1 freeze and governed dataset lock; WP9 diagnostic analysis used the same historical holdout lineage.",
            "required_to_close": "Create and lock a new independent evaluation layer without modifying historical MatCurvs splits.",
        },
        {
            "blocker_id": "human_gold_not_materialized",
            "status": "blocked",
            "evidence": "WP9.2 manifest human_gold.materialized=false and G7 remains open.",
            "required_to_close": "Independent annotation, rights, adjudication, deduplication and custodian approval.",
        },
        {
            "blocker_id": "real_world_consistency_not_materialized",
            "status": "blocked",
            "evidence": f"real_world.status={benchmark.get('real_world_consistency', {}).get('status')}",
            "required_to_close": "Explicit per-image usage rights and, where claimed, a paired independent numeric reference.",
        },
        {
            "blocker_id": "legend_governed_labels_missing",
            "status": "blocked",
            "evidence": f"governed legend_label_count={governed.get('legend_label_count')}",
            "required_to_close": "Governed legend truth with sample/image/annotation hashes and paper-group isolation.",
        },
        {
            "blocker_id": "ocr_governed_labels_missing",
            "status": "blocked",
            "evidence": f"governed ocr_label_count={governed.get('ocr_label_count')}",
            "required_to_close": "Character-level governed OCR annotation and review.",
        },
        {
            "blocker_id": "evidence_fusion_candidate_governance_missing",
            "status": "blocked",
            "evidence": f"eligible_for_training={evidence_fusion.get('eligible_for_training')}; eligible_for_holdout_evaluation={evidence_fusion.get('eligible_for_holdout_evaluation')}",
            "required_to_close": "Regenerate governance-bound candidates covering the required splits and preserve deterministic fallback.",
        },
        {
            "blocker_id": "axis_holdout_diagnostic_only",
            "status": "blocked",
            "evidence": "Stage 4 axis results were used for coordinate debugging and are diagnostic, not promotion evidence.",
            "required_to_close": "New independent axis/tick evaluation layer with adequate y-axis truth coverage.",
        },
        {
            "blocker_id": "numeric_recovery_independent_reference_missing",
            "status": "blocked",
            "evidence": "No independent image-level numeric recovery reference is materialized.",
            "required_to_close": "Frozen image/curve/reference mapping with legal evaluation rights.",
        },
    ]

    cross_task_error_paths = [
        {
            "path_id": "count_over_to_panel_match",
            "chain": "curve_count_over -> extra_instances -> panel_lr_drop",
            "evidence": (
                f"WP9 auto-K count errors={error_propagation.get('auto_k', {}).get('count_error_panels')}/"
                f"{error_propagation.get('auto_k', {}).get('panels')}; over-count panels="
                f"{(error_propagation.get('by_count_direction', {}).get('over') or {}).get('panels')}."
            ),
            "decision": "curve_count_and_auto_k ranks above count-only aggregate tuning",
        },
        {
            "path_id": "instance_to_tracking_identity",
            "chain": "foreground -> instance_separation -> trajectory_link -> false_merge_false_split",
            "evidence": "Embedding candidate v2 regressed LR@0.5 on crossing, crowded and long-curve subsets; tracking v1 traded false split for higher false merge.",
            "decision": "Coordinate instance and tracking guards; do not promote a single metric improvement.",
        },
        {
            "path_id": "semantic_to_numeric_grounding",
            "chain": "legend_binding -> curve_identity -> numeric_recovery -> scientific_interpretation",
            "evidence": "No governed real-paper legend labels and no independent image-level numeric reference exist.",
            "decision": "Keep semantic and numeric claims at needs_review or blocked.",
        },
        {
            "path_id": "axis_to_numeric",
            "chain": "axis_tick_detection -> coordinate_mapping -> numeric_recovery",
            "evidence": "Strict tick F1 and y-axis truth coverage are low; invalid mappings must fail closed.",
            "decision": "Do not optimize numeric recovery independently of axis status.",
        },
    ]

    out_of_scope_items = [
        {
            "item_id": "rag_retrieval",
            "stage_mapping": "WP10.7",
            "decision": "deferred_later_stage",
            "reason": "Not part of the MatCurvs curve-extraction error chain prioritized in WP10.2.",
        },
        {
            "item_id": "bandgap_model",
            "stage_mapping": "WP10.8",
            "decision": "deferred_with_governance_prerequisites",
            "reason": "Different model family; source/license and independent evaluation split must be resolved first.",
        },
        {
            "item_id": "mlip",
            "stage_mapping": "not_current_delivery",
            "decision": "blocked",
            "reason": "Not required for the current Agent-platform delivery and remains fail-closed.",
        },
    ]

    boundary = {
        "training_executed": False,
        "inference_executed": False,
        "model_weights_modified": False,
        "dataset_modified": False,
        "holdout_modified_or_reused": False,
        "service_started_or_stopped": False,
        "external_download": False,
        "dependency_install": False,
        "git_write_operations": False,
        "formal_release_manifest_created": False,
        "historical_reports_overwritten": False,
        "model_promotion_allowed": False,
        "g7_ready": False,
        "release_ready": False,
    }

    validation_results = {
        "all_evidence_sources_present": all_sources_present,
        "baseline_content_digest_verified": binding.get("content_digest_verified") is True,
        "wp9_benchmark_freeze_verified": bool(
            (benchmark.get("freeze_validation") or {}).get("ok")
        ),
        "governed_dataset_available": bool(governed.get("available")),
        "all_focus_areas_ranked": required_focus_areas_present,
        "ranked_priority_count": len(ranked),
        "errors": sorted(set(errors)),
    }
    complete = (
        all_sources_present
        and binding.get("content_digest_verified") is True
        and bool((benchmark.get("freeze_validation") or {}).get("ok"))
        and bool(governed.get("available"))
        and required_focus_areas_present
        and len(ranked) >= 8
        and not errors
    )
    acceptance = {
        "wp10_2_optimization_priority_complete": complete,
        "priority_ranking_generated": bool(ranked),
        "training_executed": False,
        "inference_executed": False,
        "model_promotion_allowed": False,
        "wp10_3_started": False,
        "g7_ready": False,
        "release_ready": False,
        "human_gold_evaluation_complete": False,
        "scientific_validation_complete": False,
        "historical_reports_overwritten": False,
    }

    content: dict[str, Any] = {
        "schema_version": PRIORITY_SCHEMA,
        "stage": STAGE,
        "generated_at": generated_at,
        "priority_id": "matcurvs-wp10_2-priority-v1",
        "status": "planning_complete" if complete else "planning_incomplete",
        "scope": {
            "project": "Mat-AI / MatCurvs",
            "objective": "Rank optimization work from frozen WP9/WP10 evidence before any new experiment.",
            "curve_focus": list(FOCUS_AREA_LABELS.values()),
            "planning_only": True,
        },
        "source_state": _git_snapshot(root),
        "baseline_binding": binding,
        "source_refs": source_refs,
        "scoring_method": {
            "weights": dict(SCORE_WEIGHTS),
            "scale": "0-100 planning score; not probability or accuracy",
            "components": {
                "downstream_impact": "Measured or bounded effect on downstream panel/curve/numeric recovery",
                "bottleneck_severity": "Distance from current baseline behavior and observed candidate side effects",
                "upstream_leverage": "Position in the error-propagation dependency graph",
                "evidence_grounding": "Directness and completeness of task and WP9 evidence",
                "data_readiness": "Availability of permitted governed data and frozen reference without training",
            },
            "hard_rule": (
                "No priority is selected from one metric. Hard gates and side effects are "
                "reported independently and can block a candidate even when its planning score is high."
            ),
        },
        "evidence_summary": {
            "wp10_1_baseline": {
                "status": (
                    "verified_candidate_baseline_frozen"
                    if binding.get("candidate_baseline_frozen")
                    else "not_verified"
                ),
                "path": binding.get("path"),
                "content_digest": binding.get("content_digest"),
                "frozen_artifact_count": binding.get("frozen_artifact_count"),
            },
            "error_propagation": error_propagation,
            "governed_data_readiness": governed,
            "wp9_reference_benchmark": benchmark,
            "stage4_task_reports": task_evidence,
            "evidence_fusion": evidence_fusion,
            "previous_wp10_0_priorities": previous_priorities,
        },
        "ranked_priorities": ranked,
        "focus_area_map": focus_map,
        "cross_task_error_paths": cross_task_error_paths,
        "optimization_candidates": optimization_candidates,
        "metric_and_gate_contract": metric_gate_contract,
        "blocked_items": blocked_items,
        "out_of_scope_items": out_of_scope_items,
        "next_stage_recommendation": {
            "next_stage": "WP10.3",
            "stage_title": "MatCurvs Instance Separation",
            "started": False,
            "requires_separate_authorization": True,
            "input_baseline_content_digest": binding.get("content_digest"),
            "entry_conditions": [
                "Use only governed Train/Validation and frozen non-holdout references for candidate design.",
                "Define false-merge, false-split, hard-subset and latency guards before running an experiment.",
                "Do not train or promote without explicit authorization and leave the historical Stage 4 Holdout untouched.",
            ],
            "stop_conditions": [
                "A candidate improves aggregate metrics while regressing a hard subset or false-merge guard.",
                "Any evaluation depends on the consumed historical holdout.",
                "A data or license boundary is unclear.",
            ],
        },
        "boundary": boundary,
        "validation_results": validation_results,
        "acceptance": acceptance,
    }
    content = _normalize_no_absolute_paths(content)
    content["content_digest"] = stable_sha256(content)
    return content


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def render_report(payload: Mapping[str, Any]) -> str:
    binding = payload.get("baseline_binding") or {}
    evidence = payload.get("evidence_summary") or {}
    error_prop = evidence.get("error_propagation") or {}
    governed = evidence.get("governed_data_readiness") or {}
    benchmark = evidence.get("wp9_reference_benchmark") or {}
    fusion = evidence.get("evidence_fusion") or {}
    ranked = payload.get("ranked_priorities") or []
    blocked = payload.get("blocked_items") or []
    acceptance = payload.get("acceptance") or {}
    validation = payload.get("validation_results") or {}

    priority_rows = []
    for item in ranked:
        priority_rows.append([
            item.get("rank"),
            item.get("priority_level"),
            f"`{item.get('priority_id')}`",
            item.get("planning_score"),
            ", ".join(item.get("focus_areas") or []) or "—",
        ])

    auto = error_prop.get("auto_k") or {}
    direction = error_prop.get("by_count_direction") or {}
    exact = direction.get("exact") or {}
    over = direction.get("over") or {}
    under = direction.get("under") or {}
    synthetic = benchmark.get("synthetic_ground_truth") or {}
    external = benchmark.get("external_reference") or {}
    real_world = benchmark.get("real_world_consistency") or {}
    human_gold = benchmark.get("human_gold") or {}

    detail_lines: list[str] = []
    for item in ranked:
        detail_lines.extend([
            f"### {item.get('rank')}. {item.get('title')} (`{item.get('priority_id')}`)",
            "",
            f"- 规划分：`{item.get('planning_score')}` / 100（计划优先级，不是概率或准确率）。",
            f"- 对应阶段：`{item.get('stage_mapping')}`；当前只做排序，未执行实验或训练。",
            f"- 当前瓶颈：{item.get('current_bottleneck')}",
            f"- 影响路径：{'；'.join(item.get('impact_path') or [])}",
            f"- 建议动作：{item.get('next_action')}",
            "- 证据：",
        ])
        for evidence_item in item.get("evidence") or []:
            detail_lines.append(
                f"  - `{evidence_item.get('source')}` (`{evidence_item.get('path')}`): "
                f"{evidence_item.get('fact')}"
            )
        detail_lines.extend([
            "- 必须同时看的指标/门禁：",
        ])
        for gate in item.get("hard_gates") or []:
            detail_lines.append(f"  - {gate}")
        detail_lines.append("- 副作用与阻断：")
        for side_effect in item.get("side_effects_to_guard") or []:
            detail_lines.append(f"  - {side_effect}")
        for blocker in item.get("blockers") or []:
            detail_lines.append(f"  - 阻断：{blocker}")
        detail_lines.append("")

    blocked_rows = [
        [f"`{item.get('blocker_id')}`", item.get("status"), item.get("evidence")]
        for item in blocked
    ]
    focus_rows = []
    for focus, item in (payload.get("focus_area_map") or {}).items():
        focus_rows.append([
            item.get("label"),
            f"`{item.get('priority_id')}`" if item.get("priority_id") else "—",
            item.get("priority_rank"),
            str(item.get("covered")),
        ])

    warnings = validation.get("errors") or []
    error_lines = "\n".join(f"- `{item}`" for item in warnings) or "- 无"

    return f"""# WP10.2 优化优先级

生成时间：`{payload.get('generated_at')}`  
状态：`{payload.get('status')}`  
优先级内容摘要：`{payload.get('content_digest')}`  
Candidate Baseline：`{binding.get('path')}`  
Candidate Baseline digest：`{binding.get('content_digest')}`  

## 范围与边界

本轮只依据冻结的 WP10.1 Baseline、WP9 错误传播、Stage 4 历史任务报告、治理数据清单和 WP9.2 冻结参考基准，生成优化优先级。它不训练模型、不执行推理、不启动服务、不下载数据、不修改权重/数据/Holdout，也不创建正式 Release Manifest。

排序分数是人工可复核的规划分数，不是统计概率。任何候选都必须同时通过对应硬门禁；不能因为单项指标上升就晋级。

## 先看结论

{_markdown_table(["排名", "级别", "优先级", "规划分", "覆盖重点"], priority_rows)}

{_markdown_table(["重点", "归入优先级", "排名", "已覆盖"], focus_rows)}

## 关键证据

### WP9 错误传播

- Auto-K Exact Count：`{auto.get('exact_count_panels')}` / `{auto.get('panels')}` 面板；计数错误 `{auto.get('count_error_panels')}` 个。
- Auto-K Panel LR@0.5：`{auto.get('panel_lr05')}`；Mean matched IoU：`{auto.get('mean_matched_iou')}`。
- 计数方向：exact `{exact.get('panels')}` 面板，over `{over.get('panels')}` 面板，under `{under.get('panels')}` 面板。
- Exact 与 Over 的 Panel LR@0.5 差值：`{((error_prop.get('derived') or {}).get('exact_minus_over_panel_lr05'))}`。
- Oracle-K 与 Auto-K 的 Panel LR@0.5 差值：`{((error_prop.get('derived') or {}).get('oracle_minus_auto_panel_lr05'))}`。

### 数据与参考基准

- 治理 MatCurvs 数据：`{governed.get('dataset_version')}`，`{governed.get('sample_count')}` 样本，`{governed.get('curve_count')}` 曲线，split=`{governed.get('split_counts')}`。
- 治理 legend 标签：`{governed.get('legend_label_count')}`；OCR 标签：`{governed.get('ocr_label_count')}`。
- WP9.2 Synthetic：`{synthetic.get('samples')}` 样本 / `{synthetic.get('curves')}` 曲线，split=`{synthetic.get('split_counts')}`；允许范围仅限生成域内的 scoped benchmark。
- WP9.2 External：`{external.get('record_counts')}`；claim ceiling=`{external.get('claim_ceiling')}`。
- WP9.2 Real-world：materialized=`{real_world.get('materialized')}`；Human Gold：materialized=`{human_gold.get('materialized')}`。
- Evidence Fusion：eligible_for_training=`{fusion.get('eligible_for_training')}`；eligible_for_holdout_evaluation=`{fusion.get('eligible_for_holdout_evaluation')}`。
- 历史 Round 2 Holdout：未复用；Stage 4 Holdout：未作为 WP10 新调参/晋级集。

## 逐项优先级

{chr(10).join(detail_lines)}

## 阻断项

{_markdown_table(["阻断 ID", "状态", "证据"], blocked_rows)}

## 指标与门禁原则

1. Instance Separation 必须同时看 instance/embedding 指标、false merge/split、matched IoU、hard subsets 和延迟。
2. Curve Count 必须同时看 Exact-K、MAE、ECE、over/under；Within-1 只能作辅助。
3. Tracking 必须同时看 false merge、false split、trajectory continuity 和 matched IoU；不能只看 LR@0.5。
4. Foreground 必须同时看 IoU、precision/recall、thin-line recall 和 background false positive。
5. Axis 必须同时看 strict tick F1、truth coverage、x/y 分开误差、mean/median/p90 和 fail-closed 状态；不能只看 calibrated-rate。
6. Legend Binding 没有治理真值时不得报告准确率，也不得用合成数据冒充 Human Gold。
7. Numeric Recovery 是下游组合指标，没有独立 image-level reference 时不得单独宣称准确率。
8. Evidence Fusion 必须保留 deterministic fallback；候选数据没有治理绑定和完整覆盖时不得训练。

## 已确认未执行

- `training_executed={acceptance.get('training_executed')}`
- `inference_executed={acceptance.get('inference_executed')}`
- `model_promotion_allowed={acceptance.get('model_promotion_allowed')}`
- `wp10_3_started={acceptance.get('wp10_3_started')}`
- `g7_ready={acceptance.get('g7_ready')}`
- `release_ready={acceptance.get('release_ready')}`
- `historical_reports_overwritten={acceptance.get('historical_reports_overwritten')}`

## 下一步

WP10.3 仍是建议的下一步，但必须单独授权。进入 WP10.3 前，先固定 instance separation 的实验输入、false-merge/split 与 hard-subset 门禁、以及禁止复用历史 Holdout 的检查。

## 校验

- 全部证据源存在：`{validation.get('all_evidence_sources_present')}`
- WP10.1 Baseline digest 校验：`{validation.get('baseline_content_digest_verified')}`
- WP9.2 benchmark freeze 校验：`{validation.get('wp9_benchmark_freeze_verified')}`
- 八个重点全部入表：`{validation.get('all_focus_areas_ranked')}`
- 错误：{error_lines}

## 停止条件

WP10.2 到此停止；不自动进入 WP10.3，不训练、不晋级、不发布。
"""


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _artifact_path(project_root: Path, destination: Path, path: Path) -> str:
    resolved = path.resolve()
    for base in (project_root, destination):
        try:
            relative = resolved.relative_to(base.resolve()).as_posix()
            return relative if relative != "." else resolved.name
        except ValueError:
            continue
    return resolved.name


def write_wp10_2_optimization_priority(
    project_root: str | Path,
    audit_dir: str | Path,
    *,
    baseline_freeze_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(f"audit path exists and is not a directory: {destination.name}")
        if any(destination.iterdir()):
            raise FileExistsError(f"audit directory is not empty: {destination.name}")

    priority = build_wp10_2_optimization_priority(
        root,
        baseline_freeze_path=baseline_freeze_path,
    )
    destination.mkdir(parents=True, exist_ok=True)
    _write_json(destination / PRIORITY_FILENAME, priority)
    _write_text(destination / REPORT_FILENAME, render_report(priority))

    acceptance_payload = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": STAGE,
        "generated_at": priority["generated_at"],
        "priority_content_digest": priority["content_digest"],
        **dict(priority.get("acceptance") or {}),
        "verification_errors": (priority.get("validation_results") or {}).get("errors") or [],
    }
    _write_json(destination / ACCEPTANCE_FILENAME, acceptance_payload)

    candidate_paths = [
        path for path in destination.iterdir()
        if path.is_file() and path.name not in {ARTIFACT_MANIFEST_FILENAME, SHA256SUMS_FILENAME}
    ]
    for relative in (
        "matcurvs_patch/model_optimization/optimization_priority.py",
        "scripts/run_wp10_2_optimization_priority.py",
        "agent/tests/test_wp10_2_optimization_priority.py",
    ):
        source_path = root / relative
        if source_path.is_file():
            candidate_paths.append(source_path)

    unique_paths = sorted(
        {path.resolve(): path for path in candidate_paths}.values(),
        key=lambda path: _artifact_path(root, destination, path),
    )
    report_artifacts = [
        {
            "path": _artifact_path(root, destination, path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in unique_paths
    ]
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "stage": STAGE,
        "generated_at": priority["generated_at"],
        "artifact_count": len(report_artifacts),
        "artifacts": report_artifacts,
    }
    _write_json(destination / ARTIFACT_MANIFEST_FILENAME, manifest)
    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    all_hashes = report_artifacts + [{
        "path": _artifact_path(root, destination, manifest_path),
        "sha256": sha256_file(manifest_path),
    }]
    _write_text(
        destination / SHA256SUMS_FILENAME,
        "\n".join(f"{item['sha256']}  {item['path']}" for item in all_hashes),
    )

    display_dir = _artifact_path(root, destination, destination)
    return {
        "ok": bool(priority["acceptance"]["wp10_2_optimization_priority_complete"]),
        "audit_dir": display_dir,
        "artifact_count": len(report_artifacts),
        "priority_content_digest": priority["content_digest"],
        "wp10_2_optimization_priority_complete": bool(
            priority["acceptance"]["wp10_2_optimization_priority_complete"]
        ),
        "top_priority": (
            priority["ranked_priorities"][0]["priority_id"]
            if priority.get("ranked_priorities")
            else None
        ),
        "wp10_3_started": False,
        "release_ready": False,
        "errors": (priority.get("validation_results") or {}).get("errors") or [],
    }


def _verify_source_refs(root: Path, refs: Sequence[Mapping[str, Any]]) -> tuple[int, list[str]]:
    errors: list[str] = []
    checked = 0
    for item in refs:
        relative = str(item.get("path") or "")
        try:
            path = _project_path(root, relative)
        except ValueError:
            errors.append(f"source_path_invalid:{relative}")
            continue
        checked += 1
        if not path.is_file():
            errors.append(f"source_missing:{relative}")
            continue
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"source_sha256_mismatch:{relative}")
        if path.stat().st_size != item.get("bytes"):
            errors.append(f"source_size_mismatch:{relative}")
    return checked, errors


def _verify_artifact_manifest(
    root: Path,
    audit_dir: Path,
) -> tuple[int, list[str]]:
    errors: list[str] = []
    manifest_path = audit_dir / ARTIFACT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return 0, ["artifact_manifest_missing"]
    try:
        manifest = read_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return 0, ["artifact_manifest_invalid_json"]
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), list) else []
    checked = 0
    for item in artifacts:
        if not isinstance(item, Mapping):
            errors.append("artifact_manifest_entry_invalid")
            continue
        relative = str(item.get("path") or "")
        candidates = [audit_dir / relative, root / relative]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            errors.append(f"artifact_missing:{relative}")
            continue
        checked += 1
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"artifact_sha256_mismatch:{relative}")
        if path.stat().st_size != item.get("bytes"):
            errors.append(f"artifact_size_mismatch:{relative}")
    return checked, errors


def verify_wp10_2_optimization_priority(
    project_root: str | Path,
    audit_dir_or_manifest: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    target = Path(audit_dir_or_manifest).expanduser().resolve()
    manifest_path = target / PRIORITY_FILENAME if target.is_dir() else target
    if not manifest_path.is_file():
        return {"ok": False, "checked_artifacts": 0, "errors": ["priority_manifest_missing"]}
    try:
        payload = read_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return {"ok": False, "checked_artifacts": 0, "errors": ["priority_manifest_invalid_json"]}

    errors: list[str] = []
    if payload.get("schema_version") != PRIORITY_SCHEMA or payload.get("stage") != STAGE:
        errors.append("priority_schema_mismatch")
    content = {key: value for key, value in payload.items() if key != "content_digest"}
    if stable_sha256(content) != payload.get("content_digest"):
        errors.append("priority_content_digest_mismatch")

    checked_sources, source_errors = _verify_source_refs(
        root,
        payload.get("source_refs") or [],
    )
    errors.extend(source_errors)

    ranked = payload.get("ranked_priorities") if isinstance(payload.get("ranked_priorities"), list) else []
    scores = [_as_float(item.get("planning_score")) for item in ranked if isinstance(item, Mapping)]
    if scores != sorted(scores, reverse=True):
        errors.append("priority_ranking_not_descending")
    if [item.get("rank") for item in ranked if isinstance(item, Mapping)] != list(
        range(1, len(ranked) + 1)
    ):
        errors.append("priority_ranks_not_sequential")
    focus_map = payload.get("focus_area_map") if isinstance(payload.get("focus_area_map"), Mapping) else {}
    if set(focus_map) != set(FOCUS_AREA_LABELS):
        errors.append("focus_area_map_incomplete")
    elif not all((focus_map.get(name) or {}).get("covered") for name in FOCUS_AREA_LABELS):
        errors.append("focus_area_uncovered")
    for item in ranked:
        if not isinstance(item, Mapping):
            continue
        if item.get("training_allowed_now") is not False:
            errors.append(f"training_allowed_now_must_be_false:{item.get('priority_id')}")
        if item.get("promotion_allowed_now") is not False:
            errors.append(f"promotion_allowed_now_must_be_false:{item.get('priority_id')}")
        if item.get("experiment_executed") is not False:
            errors.append(f"experiment_executed_must_be_false:{item.get('priority_id')}")

    boundary = payload.get("boundary") if isinstance(payload.get("boundary"), Mapping) else {}
    for key in (
        "training_executed",
        "inference_executed",
        "model_weights_modified",
        "dataset_modified",
        "holdout_modified_or_reused",
        "service_started_or_stopped",
        "external_download",
        "dependency_install",
        "git_write_operations",
        "formal_release_manifest_created",
        "historical_reports_overwritten",
        "model_promotion_allowed",
        "g7_ready",
        "release_ready",
    ):
        if boundary.get(key) is not False:
            errors.append(f"boundary_must_remain_false:{key}")

    acceptance = payload.get("acceptance") if isinstance(payload.get("acceptance"), Mapping) else {}
    for key in (
        "training_executed",
        "inference_executed",
        "model_promotion_allowed",
        "wp10_3_started",
        "g7_ready",
        "release_ready",
        "human_gold_evaluation_complete",
        "scientific_validation_complete",
        "historical_reports_overwritten",
    ):
        if acceptance.get(key) is not False:
            errors.append(f"acceptance_flag_must_be_false:{key}")

    if str(root) in json.dumps(payload, ensure_ascii=False):
        errors.append("absolute_project_path_present")

    checked_artifacts = 0
    if target.is_dir() or manifest_path.parent.joinpath(ARTIFACT_MANIFEST_FILENAME).is_file():
        checked_artifacts, artifact_errors = _verify_artifact_manifest(
            root, manifest_path.parent
        )
        errors.extend(artifact_errors)

    errors = sorted(set(errors))
    return {
        "ok": not errors,
        "checked_sources": checked_sources,
        "checked_artifacts": checked_artifacts,
        "priority_content_digest": payload.get("content_digest"),
        "errors": errors,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def audit_dir_name(timestamp: datetime | None = None) -> str:
    stamp = (timestamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_2_optimization_priority_{stamp}"


def _project_relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"path must stay inside project: {path.name}") from exc


def _project_path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"unsafe project-relative path: {relative}")
    return root / candidate


def _file_ref(root: Path, relative: str, role: str) -> dict[str, Any]:
    path = _project_path(root, relative)
    exists = path.is_file()
    return {
        "source_id": role,
        "path": relative,
        "role": role,
        "exists": exists,
        "bytes": path.stat().st_size if exists else None,
        "sha256": sha256_file(path) if exists else None,
    }


def _discover_wp10_1_baseline(root: Path) -> Path:
    matches = sorted(
        (root / "docs" / "audit").glob(
            "wp10_1_baseline_freeze_*/WP10_1_BASELINE_FREEZE.json"
        )
    )
    if not matches:
        raise FileNotFoundError("WP10.1 baseline freeze manifest not found")
    return matches[-1]


def _git_snapshot(root: Path) -> dict[str, Any]:
    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            check=False,
        )

    head = run("rev-parse", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    status = run("status", "--porcelain=v1")
    if head.returncode != 0 or status.returncode != 0:
        return {
            "available": False,
            "git_head": None,
            "branch": None,
            "worktree_dirty": None,
            "status_entry_count": None,
            "status_digest": None,
        }
    lines = [line for line in status.stdout.decode("utf-8", "replace").splitlines() if line]
    return {
        "available": True,
        "git_head": head.stdout.decode("utf-8", "replace").strip() or None,
        "branch": branch.stdout.decode("utf-8", "replace").strip() or None,
        "worktree_dirty": bool(lines),
        "status_entry_count": len(lines),
        "status_digest": hashlib.sha256(status.stdout).hexdigest(),
        "note": "Read-only snapshot; uncommitted work is preserved and not attributed to WP10.2.",
    }


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(5.0, float(value))), 3)


def _weighted_score(components: Mapping[str, float]) -> float:
    score = sum(
        float(components[name]) * weight
        for name, weight in SCORE_WEIGHTS.items()
    )
    return round(score * 20.0, 2)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _task_payload(report: Mapping[str, Any], task_name: str) -> dict[str, Any]:
    tasks = report.get("tasks") if isinstance(report.get("tasks"), Mapping) else {}
    payload = tasks.get(task_name) if isinstance(tasks.get(task_name), Mapping) else {}
    return dict(payload)


def _load_task_evidence(root: Path) -> tuple[dict[str, Any], list[str]]:
    evidence: dict[str, Any] = {}
    errors: list[str] = []
    for evidence_id, (relative, task_name) in TASK_EVIDENCE_FILES.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"task_evidence_missing:{evidence_id}")
            continue
        try:
            report = read_json(path)
        except (OSError, json.JSONDecodeError):
            errors.append(f"task_evidence_invalid_json:{evidence_id}")
            continue
        task = _task_payload(report, task_name)
        metrics = task.get("metrics") if isinstance(task.get("metrics"), Mapping) else {}
        tasks = report.get("tasks") if isinstance(report.get("tasks"), Mapping) else {}
        task_metrics = {
            str(name): dict(values.get("metrics") or {})
            for name, values in tasks.items()
            if isinstance(values, Mapping)
        }
        hard_subsets = (
            task.get("hard_subsets")
            if isinstance(task.get("hard_subsets"), Mapping)
            else {}
        )
        if (
            task.get("status") != "evaluated"
            and evidence_id != "evidence_fusion_availability"
        ):
            errors.append(f"task_evidence_not_evaluated:{evidence_id}")
        evidence[evidence_id] = {
            "path": relative,
            "task": task_name,
            "status": task.get("status"),
            "metrics": dict(metrics),
            "task_metrics": task_metrics,
            "hard_subsets": dict(hard_subsets),
            "dataset": {
                key: (report.get("dataset") or {}).get(key)
                for key in (
                    "id",
                    "version",
                    "split",
                    "locked",
                    "tuning_allowed",
                    "manifest_sha256",
                    "dataset_digest",
                )
                if isinstance(report.get("dataset"), Mapping)
                and key in (report.get("dataset") or {})
            },
        }
    return evidence, errors


def _load_error_propagation(root: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    path = root / ERROR_PROPAGATION_REL
    if not path.is_file():
        return {"available": False}, ["error_propagation_missing"]
    try:
        source = read_json(path)
    except (OSError, json.JSONDecodeError):
        return {"available": False}, ["error_propagation_invalid_json"]
    auto = source.get("auto_k") if isinstance(source.get("auto_k"), Mapping) else {}
    oracle = source.get("oracle_k") if isinstance(source.get("oracle_k"), Mapping) else {}
    auto_overall = auto.get("overall") if isinstance(auto.get("overall"), Mapping) else {}
    oracle_overall = (
        oracle.get("overall") if isinstance(oracle.get("overall"), Mapping) else {}
    )
    directions = (
        auto.get("by_count_direction")
        if isinstance(auto.get("by_count_direction"), Mapping)
        else {}
    )
    exact = directions.get("exact") if isinstance(directions.get("exact"), Mapping) else {}
    over = directions.get("over") if isinstance(directions.get("over"), Mapping) else {}
    under = directions.get("under") if isinstance(directions.get("under"), Mapping) else {}
    panels = int(_as_float(auto_overall.get("panels")))
    exact_panels = int(_as_float(auto_overall.get("exact_count_panels")))
    if panels <= 0 or not directions:
        errors.append("error_propagation_required_fields_missing")
    panel_errors = max(0, panels - exact_panels)
    summary = {
        "available": not errors,
        "path": ERROR_PROPAGATION_REL,
        "scope": source.get("scope"),
        "auto_k": {
            "panels": panels,
            "exact_count_panels": exact_panels,
            "count_error_panels": panel_errors,
            "count_error_panel_rate": round(panel_errors / panels, 6) if panels else None,
            "panel_lr05": auto_overall.get("panel_lr05"),
            "mean_matched_iou": auto_overall.get("mean_matched_iou"),
            "mean_abs_count_error": auto_overall.get("mean_abs_count_error"),
        },
        "oracle_k": {
            "panel_lr05": oracle_overall.get("panel_lr05"),
            "mean_matched_iou": oracle_overall.get("mean_matched_iou"),
        },
        "by_count_direction": {
            "exact": {
                "panels": exact.get("panels"),
                "panel_lr05": exact.get("panel_lr05"),
                "zero_lr05_panels": exact.get("zero_lr05_panels"),
            },
            "over": {
                "panels": over.get("panels"),
                "panel_lr05": over.get("panel_lr05"),
                "zero_lr05_panels": over.get("zero_lr05_panels"),
                "mean_matched_iou": over.get("mean_matched_iou"),
            },
            "under": {
                "panels": under.get("panels"),
                "panel_lr05": under.get("panel_lr05"),
                "zero_lr05_panels": under.get("zero_lr05_panels"),
                "mean_matched_iou": under.get("mean_matched_iou"),
            },
        },
        "derived": {
            "exact_minus_over_panel_lr05": round(
                _as_float(exact.get("panel_lr05"))
                - _as_float(over.get("panel_lr05")),
                6,
            ),
            "oracle_minus_auto_panel_lr05": round(
                _as_float(oracle_overall.get("panel_lr05"))
                - _as_float(auto_overall.get("panel_lr05")),
                6,
            ),
        },
        "claim_boundary": (
            "Historical locked-baseline diagnostic; not reusable as a new "
            "WP10 evaluation or promotion set."
        ),
    }
    return summary, errors


def _load_governed_data(root: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    dataset_dir = root / GOVERNED_DATASET_REL
    manifest_path = dataset_dir / "dataset_manifest.json"
    samples_path = dataset_dir / "manifest.jsonl"
    labels_path = dataset_dir / "label_manifest.jsonl"
    if not manifest_path.is_file() or not samples_path.is_file() or not labels_path.is_file():
        return {"available": False}, ["governed_dataset_files_missing"]
    try:
        manifest = read_json(manifest_path)
        sample_split = {
            str(row.get("sample_id")): str(row.get("split"))
            for row in iter_jsonl(samples_path)
            if row.get("sample_id")
        }
        label_rows = list(iter_jsonl(labels_path))
    except (OSError, json.JSONDecodeError, ValueError):
        return {"available": False}, ["governed_dataset_invalid"]
    task_counts: Counter[str] = Counter()
    task_by_split: dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "holdout": Counter(),
    }
    origin_counts: Counter[str] = Counter()
    for row in label_rows:
        split = sample_split.get(str(row.get("sample_id")), "unknown")
        origin = str(row.get("label_origin") or "unknown")
        origin_counts[origin] += 1
        for task in row.get("task_labels") or []:
            name = str(task)
            task_counts[name] += 1
            if split in task_by_split:
                task_by_split[split][name] += 1
    legend_count = task_counts.get("legend", 0)
    ocr_count = task_counts.get("ocr", 0)
    summary = {
        "available": True,
        "path": GOVERNED_DATASET_REL,
        "dataset_id": manifest.get("source"),
        "dataset_version": manifest.get("dataset_version"),
        "dataset_digest": manifest.get("dataset_digest"),
        "sample_count": manifest.get("sample_count"),
        "curve_count": manifest.get("curve_count"),
        "split_counts": manifest.get("split_counts") or {},
        "holdout_locked": manifest.get("holdout_locked"),
        "task_label_counts": dict(sorted(task_counts.items())),
        "task_label_counts_by_split": {
            split: dict(sorted(counts.items()))
            for split, counts in task_by_split.items()
        },
        "label_origin_counts": dict(sorted(origin_counts.items())),
        "legend_label_count": legend_count,
        "ocr_label_count": ocr_count,
        "historical_holdout_reuse_allowed": False,
    }
    if manifest.get("holdout_locked") is not True:
        errors.append("governed_holdout_not_locked")
    return summary, errors


def _load_wp9_benchmark(
    root: Path,
    *,
    expected_freeze_sha256: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    benchmark_root = root / WP9_BENCHMARK_REL
    manifest_path = benchmark_root / "manifest.json"
    if not manifest_path.is_file():
        return {"available": False}, ["wp9_benchmark_manifest_missing"]
    try:
        manifest = read_json(manifest_path)
        synthetic = read_json(benchmark_root / "synthetic" / "manifest.json")
        external = read_json(benchmark_root / "external" / "manifest.json")
        real_world = read_json(benchmark_root / "real_world" / "manifest.json")
    except (OSError, json.JSONDecodeError):
        return {"available": False}, ["wp9_benchmark_manifest_invalid"]
    validation = validate_frozen_benchmark(
        benchmark_root,
        project_root=root,
        expected_freeze_sha256=expected_freeze_sha256,
    )
    if not validation.get("ok"):
        errors.extend(
            f"wp9_benchmark:{item}" for item in validation.get("errors") or []
        )

    task_counts: Counter[str] = Counter()
    legend_truth_samples = 0
    annotation_root = benchmark_root / "synthetic" / "annotations"
    for path in sorted(annotation_root.rglob("*.json")):
        try:
            row = read_json(path)
        except (OSError, json.JSONDecodeError):
            errors.append(f"wp9_synthetic_annotation_invalid:{path.name}")
            continue
        for task in row.get("task_labels") or []:
            task_counts[str(task)] += 1
        if row.get("legend"):
            legend_truth_samples += 1
    layers = manifest.get("layers") if isinstance(manifest.get("layers"), Mapping) else {}
    summary = {
        "available": True,
        "path": WP9_BENCHMARK_REL,
        "benchmark_id": manifest.get("benchmark_id"),
        "benchmark_version": manifest.get("benchmark_version"),
        "status": manifest.get("status"),
        "freeze_validation": {
            "ok": bool(validation.get("ok")),
            "checked_files": validation.get("checked_files"),
            "external_bindings_checked": validation.get("external_bindings_checked"),
            "freeze_sha256": validation.get("freeze_sha256"),
            "errors": validation.get("errors") or [],
        },
        "synthetic_ground_truth": {
            "status": (layers.get("synthetic_ground_truth") or {}).get("status"),
            "materialized": (layers.get("synthetic_ground_truth") or {}).get("materialized"),
            "claim_ceiling": (layers.get("synthetic_ground_truth") or {}).get("claim_ceiling"),
            "samples": synthetic.get("sample_count"),
            "curves": synthetic.get("curve_count"),
            "split_counts": synthetic.get("split_counts") or {},
            "scenario_count": (synthetic.get("validation") or {}).get("scenario_count"),
            "scenario_family_count": (synthetic.get("validation") or {}).get(
                "scenario_family_count"
            ),
            "truth_origin": synthetic.get("truth_origin"),
            "task_label_counts": dict(sorted(task_counts.items())),
            "legend_truth_sample_count": legend_truth_samples,
            "usable_as_frozen_evaluation_reference": True,
            "usable_as_real_paper_gold": False,
        },
        "external_reference": {
            "status": external.get("status"),
            "claim_ceiling": external.get("claim_ceiling"),
            "record_counts": external.get("record_counts") or {},
            "pixel_truth_materialized": external.get("pixel_truth_materialized"),
            "starrydata2_csv_is_image_truth": external.get("starrydata2_csv_is_image_truth"),
        },
        "real_world_consistency": {
            "status": real_world.get("status"),
            "materialized": real_world.get("materialized"),
            "sample_count": real_world.get("sample_count"),
            "blocking_reasons": real_world.get("blocking_reasons") or [],
        },
        "human_gold": {
            "materialized": (layers.get("human_gold") or {}).get("materialized"),
            "status": (layers.get("human_gold") or {}).get("status"),
        },
        "g7_ready": manifest.get("g7_policy", {}).get("g7_ready"),
        "release_ready": manifest.get("release_ready"),
        "scientifically_verified": manifest.get("scientifically_verified"),
        "historical_holdout_reused": manifest.get("historical_holdout_reused"),
        "historical_round2_holdout_reused": manifest.get(
            "historical_round2_holdout_reused"
        ),
    }
    return summary, errors


def _load_evidence_fusion_audit(root: Path) -> tuple[dict[str, Any], list[str]]:
    relative = TASK_EVIDENCE_FILES["evidence_fusion_availability"][0]
    path = root / relative
    if not path.is_file():
        return {"available": False, "path": relative}, ["evidence_fusion_audit_missing"]
    try:
        report = read_json(path)
    except (OSError, json.JSONDecodeError):
        return {"available": False, "path": relative}, [
            "evidence_fusion_audit_invalid_json"
        ]
    task = _task_payload(report, "evidence_fusion")
    provenance = report.get("provenance") if isinstance(report.get("provenance"), Mapping) else {}
    audit = (
        provenance.get("candidate_dataset_audit")
        if isinstance(provenance.get("candidate_dataset_audit"), Mapping)
        else {}
    )
    coverage = audit.get("coverage_by_split") if isinstance(audit.get("coverage_by_split"), Mapping) else {}
    compact_coverage = {
        split: {
            key: values.get(key)
            for key in (
                "candidate_count",
                "expected_panels",
                "matched_panels",
                "unaccounted_panels",
                "explicitly_omitted_panels",
            )
            if isinstance(values, Mapping) and key in values
        }
        for split, values in coverage.items()
        if isinstance(values, Mapping)
    }
    summary = {
        "available": True,
        "path": relative,
        "task_status": task.get("status"),
        "reason": task.get("reason"),
        "decision": audit.get("decision"),
        "eligible_for_training": audit.get("eligible_for_training"),
        "eligible_for_holdout_evaluation": audit.get("eligible_for_holdout_evaluation"),
        "blocking_findings": list(audit.get("blocking_findings") or []),
        "coverage_by_split": compact_coverage,
        "candidate_generator_version": (
            (audit.get("governance_binding") or {}).get("candidate_generator_version") or {}
        ).get("actual"),
        "expected_generator_version": (
            (audit.get("governance_binding") or {}).get("candidate_generator_version") or {}
        ).get("expected"),
        "raw_candidate_path_omitted": True,
    }
    errors: list[str] = []
    if audit.get("eligible_for_training") is not False:
        errors.append("evidence_fusion_training_eligibility_must_be_false")
    return summary, errors


def _normalize_no_absolute_paths(value: Any) -> Any:
    """Drop any raw absolute path field that might have entered an evidence copy."""
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).endswith("_path") and isinstance(item, str) and item.startswith("/"):
                continue
            result[str(key)] = _normalize_no_absolute_paths(item)
        return result
    if isinstance(value, list):
        return [_normalize_no_absolute_paths(item) for item in value]
    if isinstance(value, str) and value.startswith("/root/"):
        return "<local-path-omitted>"
    return value


def _readiness_score(
    *,
    governed_labels_present: bool,
    frozen_reference_applicable: bool,
    formal_evaluation_ready: bool = False,
    partial_coverage: bool = False,
) -> tuple[float, dict[str, Any]]:
    raw = (
        (2.5 if governed_labels_present else 0.0)
        + (1.5 if frozen_reference_applicable else 0.0)
        + (1.0 if formal_evaluation_ready else 0.0)
    )
    if partial_coverage:
        raw *= 0.75
    return _clamp_score(raw), {
        "governed_labels_present": governed_labels_present,
        "frozen_reference_applicable": frozen_reference_applicable,
        "formal_evaluation_ready": formal_evaluation_ready,
        "partial_coverage": partial_coverage,
        "scale": "0-5",
    }


def _priority_item(
    *,
    priority_id: str,
    title: str,
    stage_mapping: str,
    focus_areas: Sequence[str],
    components: Mapping[str, float],
    score_basis: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
    impact_path: Sequence[str],
    current_bottleneck: str,
    candidate_directions: Sequence[str],
    side_effects_to_guard: Sequence[str],
    hard_gates: Sequence[str],
    blockers: Sequence[str],
    next_action: str,
) -> dict[str, Any]:
    normalized = {
        name: _clamp_score(components.get(name, 0.0))
        for name in SCORE_WEIGHTS
    }
    score = _weighted_score(normalized)
    if score >= 80:
        level = "P1"
    elif score >= 65:
        level = "P2"
    elif score >= 45:
        level = "P3"
    else:
        level = "P4"
    return {
        "priority_id": priority_id,
        "priority_level": level,
        "title": title,
        "stage_mapping": stage_mapping,
        "focus_areas": list(focus_areas),
        "planning_score": score,
        "score_scale": "0-100 planning score; not a probability or accuracy estimate",
        "score_components_0_to_5": normalized,
        "score_weights": dict(SCORE_WEIGHTS),
        "score_basis": dict(score_basis),
        "evidence": [dict(item) for item in evidence],
        "impact_path": list(impact_path),
        "current_bottleneck": current_bottleneck,
        "candidate_directions": list(candidate_directions),
        "side_effects_to_guard": list(side_effects_to_guard),
        "hard_gates": list(hard_gates),
        "blockers": list(blockers),
        "next_action": next_action,
        "execution_state": "planning_only",
        "training_allowed_now": False,
        "promotion_allowed_now": False,
        "experiment_executed": False,
    }


def _build_instance_priority(task: Mapping[str, Any]) -> dict[str, Any]:
    base = ((task.get("embedding_baseline") or {}).get("metrics") or {})
    cand = ((task.get("embedding_candidate_v2") or {}).get("metrics") or {})
    base_lr = _as_float(base.get("embedding_lr05"))
    cand_lr = _as_float(cand.get("embedding_lr05"))
    deficit = 1.0 - base_lr
    regression = max(0.0, base_lr - cand_lr)
    base_subsets = (
        (task.get("embedding_baseline") or {}).get("hard_subsets") or {}
    )
    cand_subsets = (
        (task.get("embedding_candidate_v2") or {}).get("hard_subsets") or {}
    )
    subset_names = sorted(set(base_subsets) & set(cand_subsets))
    subset_results = {
        name: {
            "baseline_embedding_lr05": (base_subsets.get(name) or {}).get(
                "embedding_lr05"
            ),
            "candidate_embedding_lr05": (cand_subsets.get(name) or {}).get(
                "embedding_lr05"
            ),
            "regressed": _as_float((cand_subsets.get(name) or {}).get("embedding_lr05"))
            < _as_float((base_subsets.get(name) or {}).get("embedding_lr05")),
        }
        for name in subset_names
    }
    regressed_count = sum(
        1 for item in subset_results.values() if item.get("regressed")
    )
    hard_subset_regression_fraction = (
        regressed_count / len(subset_names) if subset_names else 0.0
    )
    downstream = _clamp_score(
        5.0 * deficit
        + 2.0 * regression
        + 0.5 * hard_subset_regression_fraction
    )
    severity = _clamp_score(
        5.0 * deficit
        + 3.0 * regression
        + 0.5 * hard_subset_regression_fraction
    )
    readiness, readiness_basis = _readiness_score(
        governed_labels_present=True,
        frozen_reference_applicable=True,
    )
    components = {
        "downstream_impact": downstream,
        "bottleneck_severity": severity,
        "upstream_leverage": 5.0,
        "evidence_grounding": 5.0,
        "data_readiness": readiness,
    }
    return _priority_item(
        priority_id="instance_separation",
        title="Instance Separation（实例分离）",
        stage_mapping="WP10.3",
        focus_areas=["instance_separation"],
        components=components,
        score_basis={
            "embedding_lr05_baseline": base_lr,
            "embedding_lr05_candidate_v2": cand_lr,
            "embedding_lr05_deficit": round(deficit, 6),
            "candidate_lr05_regression": round(regression, 6),
            "hard_subset_results": subset_results,
            "hard_subset_regression_fraction": round(
                hard_subset_regression_fraction, 6
            ),
            "upstream_leverage_note": (
                "Topology: instance separation feeds false-merge/split control, "
                "curve count, tracking continuity, and numeric recovery."
            ),
            "data_readiness": readiness_basis,
        },
        evidence=[
            {
                "source": "task_evidence:embedding_baseline",
                "path": task["embedding_baseline"]["path"],
                "fact": (
                    f"Oracle-K embedding LR@0.5={base_lr:.6f}; mean matched "
                    f"IoU={base.get('mean_matched_iou')}."
                ),
            },
            {
                "source": "task_evidence:embedding_candidate_v2",
                "path": task["embedding_candidate_v2"]["path"],
                "fact": (
                    f"Candidate v2 embedding LR@0.5={cand_lr:.6f}, a "
                    f"{regression:.6f} absolute regression; centerline F1 "
                    f"{base.get('centerline_f1')} -> {cand.get('centerline_f1')}."
                ),
            },
            {
                "source": "task_evidence:embedding_hard_subsets",
                "path": task["embedding_candidate_v2"]["path"],
                "fact": (
                    f"{regressed_count}/{len(subset_names)} available hard subsets "
                    "regressed on embedding LR@0.5."
                ),
            },
        ],
        impact_path=[
            "foreground masks -> instance separation -> false merge/split",
            "instance separation -> curve count -> trajectory continuity",
            "instance separation -> axis-constrained numeric recovery",
        ],
        current_bottleneck=(
            "Baseline embedding LR@0.5 remains low and the v2 candidate improves "
            "centerline F1 while worsening instance matching and all available hard subsets."
        ),
        candidate_directions=[
            "Instance embedding and boundary separation",
            "Geometry constraints and graph-based association",
            "Local refinement and Hungarian matching",
            "Post-processing changes only after side-effect controls are defined",
        ],
        side_effects_to_guard=[
            "False merge may rise when separation score is forced upward",
            "Centerline F1 can improve while instance LR and matched IoU regress",
            "Dense, crossing, and long-curve subsets must be reported separately",
        ],
        hard_gates=[
            "Report embedding LR@0.5/0.6/0.7, instance F1, pair accuracy and matched IoU together",
            "Do not accept a candidate that improves mean metrics while regressing crossing, crowded, or long-curve subsets",
            "False merge and false split must stay within the locked baseline guard",
            "Report latency and coordinate-space changes with the comparison",
        ],
        blockers=[
            "Historical Stage 4 Holdout was already consumed and cannot be reused for WP10 selection or promotion",
            "Formal Human Gold remains unmaterialized; frozen synthetic results are scoped benchmark results only",
        ],
        next_action=(
            "In WP10.3, define a controlled Train/Validation experiment and side-effect "
            "guard first; do not train or promote until separate authorization."
        ),
    )


def _build_curve_count_priority(
    task: Mapping[str, Any], error_propagation: Mapping[str, Any]
) -> dict[str, Any]:
    base = ((task.get("curve_count_baseline") or {}).get("metrics") or {})
    cand = ((task.get("curve_count_candidate_v1") or {}).get("metrics") or {})
    auto = error_propagation.get("auto_k") if isinstance(error_propagation.get("auto_k"), Mapping) else {}
    derived = error_propagation.get("derived") if isinstance(error_propagation.get("derived"), Mapping) else {}
    error_rate = _as_float(auto.get("count_error_panel_rate"))
    exact_minus_over = _as_float(derived.get("exact_minus_over_panel_lr05"))
    base_exact = _as_float(base.get("exact_k_rate"))
    cand_exact = _as_float(cand.get("exact_k_rate"))
    base_over = _as_float(base.get("over_prediction_rate"))
    exact_regression = max(0.0, base_exact - cand_exact)
    ece_regression = max(0.0, _as_float(cand.get("ece")) - _as_float(base.get("ece")))
    downstream = _clamp_score(5.0 * error_rate + 5.0 * exact_minus_over)
    severity = _clamp_score(
        5.0 * (1.0 - base_exact)
        + 5.0 * base_over
        + 5.0 * exact_regression
        + 3.0 * ece_regression
    )
    readiness, readiness_basis = _readiness_score(
        governed_labels_present=True,
        frozen_reference_applicable=True,
    )
    components = {
        "downstream_impact": downstream,
        "bottleneck_severity": severity,
        "upstream_leverage": 3.25,
        "evidence_grounding": 5.0,
        "data_readiness": readiness,
    }
    return _priority_item(
        priority_id="curve_count_and_auto_k",
        title="Curve Count / Auto-K 过计数治理",
        stage_mapping="WP10.4",
        focus_areas=["curve_count"],
        components=components,
        score_basis={
            "wp9_count_error_panel_rate": error_rate,
            "wp9_exact_minus_over_panel_lr05": exact_minus_over,
            "baseline_exact_k_rate": base_exact,
            "baseline_over_prediction_rate": base_over,
            "candidate_exact_k_regression": round(exact_regression, 6),
            "candidate_ece_regression": round(ece_regression, 6),
            "upstream_leverage_note": (
                "Count errors are downstream of foreground/instance/tracking and "
                "amplify matching loss before numeric recovery."
            ),
            "data_readiness": readiness_basis,
        },
        evidence=[
            {
                "source": "wp9_error_propagation",
                "path": ERROR_PROPAGATION_REL,
                "fact": (
                    f"Exact-count panels={auto.get('exact_count_panels')}/"
                    f"{auto.get('panels')}; count-error panels="
                    f"{auto.get('count_error_panels')} ({error_rate:.1%})."
                ),
            },
            {
                "source": "wp9_error_propagation",
                "path": ERROR_PROPAGATION_REL,
                "fact": (
                    "Exact-count Panel LR@0.5 exceeds over-count Panel LR@0.5 by "
                    f"{exact_minus_over:.6f}; over-count direction has "
                    f"{((error_propagation.get('by_count_direction') or {}).get('over') or {}).get('panels')} "
                    "panels."
                ),
            },
            {
                "source": "task_evidence:curve_count",
                "path": task["curve_count_candidate_v1"]["path"],
                "fact": (
                    f"Ridge candidate exact-K {base_exact:.3%} -> {cand_exact:.3%}, "
                    f"MAE {base.get('mean_abs_error')} -> {cand.get('mean_abs_error')}, "
                    f"ECE {base.get('ece')} -> {cand.get('ece')}."
                ),
            },
        ],
        impact_path=[
            "over-count -> extra candidate instances -> unmatched/fragmented curves",
            "curve count -> panel-level matching loss",
            "under-count -> merged/dropped trajectories -> numeric point loss",
        ],
        current_bottleneck=(
            "Auto-K misses 35/90 historical panels and over-count panels have a "
            "substantially lower Panel LR@0.5 than exact-count panels."
        ),
        candidate_directions=[
            "Bounded count intervals that preserve uncertainty instead of forcing one integer",
            "Short-fragment filtering protected against removing genuine short trajectories",
            "Chart-type guards so EIS, GCD, XPS and other geometries do not share one rule blindly",
            "Calibration-aware count model only after governed train/validation features exist",
        ],
        side_effects_to_guard=[
            "Raising Within-1 while reducing Exact-K and worsening ECE is not an improvement",
            "Aggressive filtering can increase under-count and delete short real curves",
            "Count calibration can hide errors if abstain/missing predictions are scored as correct",
        ],
        hard_gates=[
            "Exact-K, MAE and ECE must be reported together; Within-1 is secondary only",
            "Over-count and under-count rates must be reported separately",
            "Coverage and abstention must remain separate from accuracy",
            "Use Train/Validation selection and do not reuse the historical Stage 4 Holdout",
        ],
        blockers=[
            "No new locked independent Holdout exists for count promotion",
            "Historical WP9 count-error bins are diagnostic and cannot be reused as a new test set",
        ],
        next_action=(
            "In WP10.4, prototype deterministic count guards on permitted Validation data "
            "and require exact-K/ECE non-regression before any later independent evaluation."
        ),
    )


def _build_tracking_priority(task: Mapping[str, Any]) -> dict[str, Any]:
    base = ((task.get("tracking_baseline") or {}).get("metrics") or {})
    cand = ((task.get("tracking_candidate_v1") or {}).get("metrics") or {})
    base_lr = _as_float(base.get("curve_lr05"))
    cand_lr = _as_float(cand.get("curve_lr05"))
    base_split = _as_float(base.get("false_split_rate"))
    cand_split = _as_float(cand.get("false_split_rate"))
    base_merge = _as_float(base.get("false_merge_rate"))
    cand_merge = _as_float(cand.get("false_merge_rate"))
    base_cont = _as_float(base.get("track_continuity"))
    cand_cont = _as_float(cand.get("track_continuity"))
    merge_excess = max(0.0, cand_merge - base_merge)
    merge_excess_ratio = merge_excess / max(base_merge, 1e-6)
    downstream = _clamp_score(
        5.0 * (0.55 * base_split + 0.45 * (1.0 - base_lr))
        + 5.0 * 0.25 * merge_excess
    )
    risk_normalized = min(1.0, merge_excess_ratio)
    severity = _clamp_score(
        5.0
        * (
            base_split
            + (1.0 - base_cont)
            + risk_normalized
        )
        / 3.0
    )
    readiness, readiness_basis = _readiness_score(
        governed_labels_present=True,
        frozen_reference_applicable=True,
    )
    components = {
        "downstream_impact": downstream,
        "bottleneck_severity": severity,
        "upstream_leverage": 4.0,
        "evidence_grounding": 5.0,
        "data_readiness": readiness,
    }
    return _priority_item(
        priority_id="trajectory_continuity_false_merge_false_split",
        title="Trajectory Continuity / False Merge / False Split 联合治理",
        stage_mapping="WP10.4",
        focus_areas=["trajectory_continuity", "false_merge", "false_split"],
        components=components,
        score_basis={
            "baseline_curve_lr05": base_lr,
            "candidate_curve_lr05": cand_lr,
            "baseline_false_split_rate": base_split,
            "candidate_false_split_rate": cand_split,
            "baseline_false_merge_rate": base_merge,
            "candidate_false_merge_rate": cand_merge,
            "candidate_false_merge_excess": round(merge_excess, 6),
            "candidate_false_merge_excess_ratio": round(merge_excess_ratio, 6),
            "baseline_continuity": base_cont,
            "candidate_continuity": cand_cont,
            "data_readiness": readiness_basis,
        },
        evidence=[
            {
                "source": "task_evidence:tracking_baseline",
                "path": task["tracking_baseline"]["path"],
                "fact": (
                    f"Baseline curve LR@0.5={base_lr:.6f}, false split={base_split:.6f}, "
                    f"false merge={base_merge:.6f}, continuity={base_cont:.6f}."
                ),
            },
            {
                "source": "task_evidence:tracking_candidate_v1",
                "path": task["tracking_candidate_v1"]["path"],
                "fact": (
                    f"Candidate v1 curve LR@0.5={cand_lr:.6f} and false split="
                    f"{cand_split:.6f}, but false merge={cand_merge:.6f} "
                    f"({merge_excess_ratio:.2f}x baseline)."
                ),
            },
        ],
        impact_path=[
            "trajectory breaks -> false split -> extra curve count",
            "different-curve linkage -> false merge -> lost instance identity",
            "tracking continuity -> numeric point recovery and matched IoU",
        ],
        current_bottleneck=(
            "The baseline false-split rate is high. The strong v1 candidate reduces "
            "splits and raises LR@0.5 but increases false merge several-fold."
        ),
        candidate_directions=[
            "False-merge guard on same-curve versus different-curve decisions",
            "Continuity-aware graph association with intersection/dense-cluster safeguards",
            "Paired ablation of deterministic and model connection scores on identical panels",
            "Short-trajectory protection so fragment cleanup does not create under-count",
        ],
        side_effects_to_guard=[
            "Higher LR@0.5 can conceal destructive false merges",
            "Aggressive fragment removal can delete legitimate short curves",
            "Lower false split can be purchased by merging different curves",
        ],
        hard_gates=[
            "Curve LR@0.5/0.6/0.7, false merge, false split, continuity and matched IoU must move in a documented trade-off",
            "False-merge rate must remain within a locked tolerance against the baseline",
            "Pair ROC AUC alone is not a promotion gate",
            "Use identical panels for paired algorithm comparisons and report latency",
        ],
        blockers=[
            "Historical Stage 4 Holdout was already used by the historical candidate and cannot select WP10 parameters",
            "The candidate remains experimental and is not eligible for promotion",
        ],
        next_action=(
            "After instance separation controls are defined, run a controlled WP10.4 false-merge "
            "guard study on permitted data; do not promote on LR@0.5 alone."
        ),
    )


def _build_foreground_priority(task: Mapping[str, Any]) -> dict[str, Any]:
    base = ((task.get("foreground_baseline") or {}).get("metrics") or {})
    cand_v2 = ((task.get("foreground_candidate_v2") or {}).get("metrics") or {})
    cand_v3 = ((task.get("foreground_candidate_v3") or {}).get("metrics") or {})
    base_iou = _as_float(base.get("iou"))
    iou_v2 = _as_float(cand_v2.get("iou"))
    iou_v3 = _as_float(cand_v3.get("iou"))
    best_iou = max(iou_v2, iou_v3)
    gain = max(0.0, best_iou - base_iou)
    promotion_gap = 0.02
    gate_shortfall_ratio = max(0.0, promotion_gap - gain) / promotion_gap
    iou_deficit = 1.0 - base_iou
    base_bg_fp = _as_float(base.get("background_false_positive"))
    v3_bg_fp = _as_float(cand_v3.get("background_false_positive"))
    bg_fp_increase_ratio = max(0.0, (v3_bg_fp / max(base_bg_fp, 1e-6)) - 1.0)
    downstream = _clamp_score(5.0 * iou_deficit + 0.5 * gate_shortfall_ratio)
    severity = _clamp_score(
        5.0 * iou_deficit
        + 0.5 * gate_shortfall_ratio
        + 2.0 * bg_fp_increase_ratio
    )
    readiness, readiness_basis = _readiness_score(
        governed_labels_present=True,
        frozen_reference_applicable=True,
    )
    components = {
        "downstream_impact": downstream,
        "bottleneck_severity": severity,
        "upstream_leverage": 4.0,
        "evidence_grounding": 5.0,
        "data_readiness": readiness,
    }
    return _priority_item(
        priority_id="foreground_precision_hard_subsets",
        title="Foreground Precision / Thin-line / Hard-subset 治理",
        stage_mapping="WP10.3 prerequisite and WP10.4 guard",
        focus_areas=["instance_separation", "false_merge", "false_split"],
        components=components,
        score_basis={
            "baseline_iou": base_iou,
            "candidate_v2_iou": iou_v2,
            "candidate_v3_iou": iou_v3,
            "best_iou_gain": round(gain, 6),
            "historical_2pp_iou_gate_shortfall_ratio": round(
                gate_shortfall_ratio, 6
            ),
            "background_false_positive_baseline": base_bg_fp,
            "background_false_positive_candidate_v3": v3_bg_fp,
            "background_false_positive_increase_ratio": round(
                bg_fp_increase_ratio, 6
            ),
            "data_readiness": readiness_basis,
        },
        evidence=[
            {
                "source": "task_evidence:foreground",
                "path": task["foreground_candidate_v3"]["path"],
                "fact": (
                    f"Baseline IoU={base_iou:.6f}; candidates v2/v3 IoU="
                    f"{iou_v2:.6f}/{iou_v3:.6f}; best gain={gain:.6f}, below the "
                    f"historical 0.02 gate."
                ),
            },
            {
                "source": "task_evidence:foreground",
                "path": task["foreground_candidate_v3"]["path"],
                "fact": (
                    f"Candidate v3 thin-line recall={cand_v3.get('thin_line_recall')} "
                    f"but background false positive={v3_bg_fp:.6f} vs baseline "
                    f"{base_bg_fp:.6f}."
                ),
            },
        ],
        impact_path=[
            "foreground misses -> lost curve pixels -> reduced recall",
            "foreground false positives -> spurious instances -> false split/merge",
            "thin-line handling -> dense and faint curve recovery",
        ],
        current_bottleneck=(
            "Foreground metrics are far below saturation and both historical candidates "
            "miss the 2 percentage-point IoU gate; the higher-recall candidate also raises background false positives."
        ),
        candidate_directions=[
            "Controlled hard-subset training with fixed scenario sampling and source weighting",
            "Background false-positive penalty and thin-line protection",
            "Crossing/long-curve guards evaluated separately from aggregate IoU",
            "Avoid a recall-only candidate unless background false positives remain controlled",
        ],
        side_effects_to_guard=[
            "Higher recall can increase background false positives and downstream false splits",
            "Thin-line recall gains can come from a thicker mask that changes IoU",
            "Synthetic additions can overfit a generator family if scenario coverage is not frozen",
        ],
        hard_gates=[
            "Report IoU, precision, recall, thin-line recall and background false positive together",
            "Evaluate all, crossing, crowded, long-curve and thin-line subsets",
            "Use the historical 2pp IoU gate as a comparison threshold, not as release approval",
            "Do not train on the frozen WP9.2 evaluation benchmark",
        ],
        blockers=[
            "Historical Stage 4 Holdout is exhausted for new selection",
            "No new independent image-level Holdout or Human Gold is available",
        ],
        next_action=(
            "Keep foreground as an upstream guard in WP10.3/WP10.4; only test controlled "
            "hard-subset changes after WP10.3 defines the instance-separation contract."
        ),
    )


def _build_axis_priority(task: Mapping[str, Any]) -> dict[str, Any]:
    axis_report = task.get("axis_calibration_baseline") or {}
    axis = axis_report.get("metrics") or {}
    coordinate = (axis_report.get("task_metrics") or {}).get(
        "coordinate_calibration"
    ) or {}
    strict_f1 = _as_float(axis.get("tick_detection_strict_f1"))
    tick_coverage = _as_float(axis.get("tick_truth_coverage"))
    y_coverage = _as_float(axis.get("y_tick_truth_coverage"))
    y_mean_norm = _as_float(coordinate.get("y_tick_error_mean_norm"))
    y_median_norm = _as_float(coordinate.get("y_tick_error_median_norm"))
    x_calibrated = _as_float(coordinate.get("x_axis_calibrated_rate"))
    y_calibrated = _as_float(coordinate.get("y_axis_calibrated_rate"))
    y_tail_norm = min(1.0, y_mean_norm / 0.10)
    downstream = _clamp_score(
        5.0
        * (
            (1.0 - strict_f1) + (1.0 - y_coverage)
        )
        / 2.0
    )
    severity = _clamp_score(
        5.0
        * (
            (1.0 - strict_f1)
            + (1.0 - tick_coverage)
            + (1.0 - y_coverage)
            + y_tail_norm
        )
        / 4.0
    )
    readiness, readiness_basis = _readiness_score(
        governed_labels_present=True,
        frozen_reference_applicable=True,
        partial_coverage=True,
    )
    components = {
        "downstream_impact": downstream,
        "bottleneck_severity": severity,
        "upstream_leverage": 3.75,
        "evidence_grounding": 4.0,
        "data_readiness": readiness,
    }
    return _priority_item(
        priority_id="axis_calibration_and_tick_coverage",
        title="Axis Calibration / Tick Detection / 覆盖治理",
        stage_mapping="WP10.6",
        focus_areas=["axis_calibration"],
        components=components,
        score_basis={
            "tick_detection_strict_f1": strict_f1,
            "tick_truth_coverage": tick_coverage,
            "y_tick_truth_coverage": y_coverage,
            "x_axis_calibrated_rate": x_calibrated,
            "y_axis_calibrated_rate": y_calibrated,
            "y_tick_error_mean_norm": y_mean_norm,
            "y_tick_error_median_norm": y_median_norm,
            "data_readiness": readiness_basis,
        },
        evidence=[
            {
                "source": "task_evidence:axis_calibration",
                "path": task["axis_calibration_baseline"]["path"],
                "fact": (
                    f"Strict tick F1={strict_f1:.6f}, tick truth coverage="
                    f"{tick_coverage:.6f}, y tick coverage={y_coverage:.6f}."
                ),
            },
            {
                "source": "task_evidence:axis_calibration",
                "path": task["axis_calibration_baseline"]["path"],
                "fact": (
                    f"y normalized error mean={y_mean_norm:.6f} and median="
                    f"{y_median_norm:.6f}; x/y calibrated rates={x_calibrated:.6f}/"
                    f"{y_calibrated:.6f}."
                ),
            },
        ],
        impact_path=[
            "axis/tick detection -> coordinate mapping -> numeric recovery",
            "weak y-axis truth -> uncertain y mapping -> unsafe quantitative formula",
        ],
        current_bottleneck=(
            "Axis geometry is strong, but strict tick F1, tick truth coverage and "
            "y-axis evidence coverage are insufficient for general quantitative claims."
        ),
        candidate_directions=[
            "Tick detection and strict position refinement",
            "x/y separation with explicit y-axis coverage reporting",
            "Log/linear/non-uniform axis type checks and outlier rejection",
            "Abstain from mapping when calibration evidence is insufficient",
        ],
        side_effects_to_guard=[
            "A high tick recall can include unannotated/duplicate ticks",
            "A forced mapping can create plausible-looking but wrong numeric coordinates",
            "A small number of extreme y errors can dominate mean error",
        ],
        hard_gates=[
            "Report axis F1, strict tick F1, tick truth coverage, calibration status, mean/median/p90 error and abstention",
            "Mapping must fail closed when scale, ticks or unit evidence is unstable",
            "Do not promote on calibrated-rate alone",
            "Evaluate x and y separately; sparse y evidence cannot justify a general y claim",
        ],
        blockers=[
            "The Stage 4 coordinate Holdout is diagnostic after prior problem debugging",
            "Valid y tick evidence remains sparse and is not a formal independent promotion set",
        ],
        next_action=(
            "In WP10.6, first expand governed tick evidence and define fail-closed mapping "
            "status; do not tune against the diagnostic Holdout."
        ),
    )


def _build_legend_priority(
    task: Mapping[str, Any], governed: Mapping[str, Any], benchmark: Mapping[str, Any]
) -> dict[str, Any]:
    governed_count = int(governed.get("legend_label_count") or 0)
    synthetic = benchmark.get("synthetic_ground_truth") or {}
    synthetic_count = int(synthetic.get("samples") or 0)
    legend_truth_samples = int(synthetic.get("legend_truth_sample_count") or 0)
    synthetic_coverage = (
        legend_truth_samples / synthetic_count if synthetic_count else 0.0
    )
    proxy_impact = min(1.0, synthetic_coverage) * 0.25 * 5.0
    conservative_severity = 1.0 + 5.0 * (1.0 - min(1.0, synthetic_coverage))
    readiness, readiness_basis = _readiness_score(
        governed_labels_present=governed_count > 0,
        frozen_reference_applicable=synthetic_count > 0 and legend_truth_samples > 0,
    )
    components = {
        "downstream_impact": _clamp_score(proxy_impact),
        "bottleneck_severity": _clamp_score(conservative_severity),
        "upstream_leverage": 3.25,
        "evidence_grounding": 3.0,
        "data_readiness": readiness,
    }
    return _priority_item(
        priority_id="legend_binding_groundwork",
        title="Legend Binding：先补治理真值，再谈模型优化",
        stage_mapping="WP10.5",
        focus_areas=["legend_binding"],
        components=components,
        score_basis={
            "governed_legend_label_count": governed_count,
            "governed_sample_count": governed.get("sample_count"),
            "wp9_synthetic_samples": synthetic_count,
            "wp9_synthetic_legend_truth_samples": legend_truth_samples,
            "wp9_synthetic_legend_coverage": round(synthetic_coverage, 6),
            "proxy_impact_discount": 0.25,
            "evidence_note": (
                "No governed real-paper legend binding labels exist; only the frozen "
                "synthetic reference exposes legend correspondence."
            ),
            "data_readiness": readiness_basis,
        },
        evidence=[
            {
                "source": "governed_dataset_manifest",
                "path": f"{GOVERNED_DATASET_REL}/label_manifest.jsonl",
                "fact": (
                    f"Governed dataset has {governed_count} legend task labels across "
                    f"{governed.get('sample_count')} samples."
                ),
            },
            {
                "source": "wp9_reference_benchmark",
                "path": f"{WP9_BENCHMARK_REL}/synthetic/manifest.json",
                "fact": (
                    f"Frozen synthetic benchmark contains legend truth for "
                    f"{legend_truth_samples}/{synthetic_count} samples; this is "
                    "evaluation reference data, not real-paper training truth."
                ),
            },
        ],
        impact_path=[
            "legend style/text -> curve identity binding -> material/sample semantic label",
            "missing binding -> unlabeled curves -> weaker scientific interpretation",
        ],
        current_bottleneck=(
            "There are no governed legend labels in the MatCurvs dataset. The frozen "
            "synthetic benchmark can support scoped evaluation design but cannot substitute for real-paper training truth."
        ),
        candidate_directions=[
            "First define a governed legend annotation schema and paper-group isolation",
            "Then test color/style/marker matching with abstention",
            "Keep OCR and legend evidence separate until OCR truth exists",
            "Do not derive legend truth from model predictions or paper metadata alone",
        ],
        side_effects_to_guard=[
            "Color matching can confuse similar curves or multiple panels",
            "A binding can be semantically plausible but unsupported by image evidence",
            "Synthetic legend style coverage can overstate real-paper generalization",
        ],
        hard_gates=[
            "No Legend Binding accuracy may be reported from synthetic-only labels as Human Gold",
            "No model training until governed labels have sample/image/annotation hashes and paper-group splits",
            "Unsupported bindings must abstain or enter needs_review",
            "Legend binding must not silently turn into a material-phase identification claim",
        ],
        blockers=[
            "Governed legend label count is zero",
            "Frozen WP9.2 synthetic benchmark is an evaluation reference, not a training/release dataset",
            "OCR character-level truth is also absent",
        ],
        next_action=(
            "Treat WP10.5 as data-governance groundwork only for now: define annotation "
            "fields and an abstention contract before any training request."
        ),
    )


def _build_numeric_priority(governed: Mapping[str, Any], benchmark: Mapping[str, Any]) -> dict[str, Any]:
    synthetic = benchmark.get("synthetic_ground_truth") or {}
    real_world = benchmark.get("real_world_consistency") or {}
    components = {
        "downstream_impact": 1.0,
        "bottleneck_severity": 1.0,
        "upstream_leverage": 2.5,
        "evidence_grounding": 2.0,
        "data_readiness": 3.0,
    }
    return _priority_item(
        priority_id="numeric_recovery_composite",
        title="Numeric Recovery：作为组合指标，不单独抢先优化",
        stage_mapping="WP10.6 downstream composite",
        focus_areas=["numeric_recovery"],
        components=components,
        score_basis={
            "isolated_task_report_available": False,
            "governed_real_coordinate_labels": (
                (governed.get("task_label_counts") or {}).get("real_coordinates")
            ),
            "wp9_synthetic_samples": synthetic.get("samples"),
            "wp9_real_world_materialized": real_world.get("materialized"),
            "note": (
                "Numeric recovery combines foreground, instance separation, tracking, "
                "curve count, legend and axis calibration; no independent image-level numeric task report exists."
            ),
        },
        evidence=[
            {
                "source": "governed_dataset_manifest",
                "path": f"{GOVERNED_DATASET_REL}/label_manifest.jsonl",
                "fact": (
                    "Governed labels expose real_coordinates, but there is no separate "
                    "numeric-recovery evaluation result for a current candidate."
                ),
            },
            {
                "source": "wp9_reference_benchmark",
                "path": f"{WP9_BENCHMARK_REL}/real_world/manifest.json",
                "fact": (
                    f"Real-world consistency materialized={real_world.get('materialized')}; "
                    "no independent paired image-level numeric reference is available."
                ),
            },
        ],
        impact_path=[
            "axis mapping + curve instance + trajectory -> numeric point recovery",
            "any upstream merge/split/calibration error -> numeric point loss",
        ],
        current_bottleneck=(
            "Numeric recovery has no isolated candidate evaluation and inherits errors from "
            "every upstream layer; optimizing it in isolation would hide the error source."
        ),
        candidate_directions=[
            "Define a composite metric after upstream contracts are frozen",
            "Trace pointwise error back to instance, tracking and axis status",
            "Require independent numeric reference before reporting accuracy",
        ],
        side_effects_to_guard=[
            "Aggregate numeric MAE can hide missing points or abstentions",
            "A plausible curve can be numerically wrong because of axis or unit calibration",
            "Proxy agreement must not be reported as Human Gold accuracy",
        ],
        hard_gates=[
            "Report pointwise coverage, missing-point rate, MAE/RMSE and p95 separately",
            "Numeric claims require applicable axis/unit coordinate space and provenance",
            "Do not use Starrydata2 CSV as image segmentation, mask or legend truth",
            "Do not report accuracy without an independent image-level numeric reference",
        ],
        blockers=[
            "Real-world consistency benchmark is not materialized",
            "No independent image-level numeric ground truth is available",
            "Upstream axis, instance and tracking uncertainties remain open",
        ],
        next_action=(
            "Keep numeric recovery as a composite acceptance metric after WP10.3–WP10.6; "
            "do not create a separate optimization model now."
        ),
    )


def _build_evidence_fusion_priority(evidence_fusion: Mapping[str, Any]) -> dict[str, Any]:
    components = {
        "downstream_impact": 1.0,
        "bottleneck_severity": 1.5,
        "upstream_leverage": 2.0,
        "evidence_grounding": 4.0,
        "data_readiness": 0.5,
    }
    coverage = evidence_fusion.get("coverage_by_split") or {}
    return _priority_item(
        priority_id="evidence_fusion_governance_first",
        title="Evidence Fusion：治理候选数据优先于模型训练",
        stage_mapping="WP10.4 support only",
        focus_areas=[],
        components=components,
        score_basis={
            "decision": evidence_fusion.get("decision"),
            "eligible_for_training": evidence_fusion.get("eligible_for_training"),
            "eligible_for_holdout_evaluation": evidence_fusion.get(
                "eligible_for_holdout_evaluation"
            ),
            "coverage_by_split": coverage,
            "blocking_finding_count": len(
                evidence_fusion.get("blocking_findings") or []
            ),
            "note": (
                "Production keeps deterministic evidence rules; the old candidate file "
                "lacks governed bindings and has no Holdout coverage."
            ),
        },
        evidence=[
            {
                "source": "task_evidence:evidence_fusion_availability",
                "path": evidence_fusion.get("path"),
                "fact": (
                    f"eligible_for_training={evidence_fusion.get('eligible_for_training')}, "
                    f"eligible_for_holdout_evaluation={evidence_fusion.get('eligible_for_holdout_evaluation')}; "
                    f"blocking findings={len(evidence_fusion.get('blocking_findings') or [])}."
                ),
            },
        ],
        impact_path=[
            "governed candidate generation -> evidence fusion -> fallback selection",
            "missing candidate coverage -> no safe model comparison",
        ],
        current_bottleneck=(
            "Existing Evidence Fusion candidates are not governance-bound and cover "
            "only part of Validation and none of Holdout."
        ),
        candidate_directions=[
            "Retain deterministic evidence rules",
            "Regenerate candidate data with dataset/sample/image/annotation hashes",
            "Require same-path on/off ablation after coverage is complete",
        ],
        side_effects_to_guard=[
            "High model confidence is not evidence quality",
            "Candidate ranking can amplify already-missing or mis-bound panels",
            "Fusion should not hide upstream abstentions or failures",
        ],
        hard_gates=[
            "No training until every candidate binds governance digest, sample ID and image/annotation hashes",
            "No evaluation claim without complete split coverage and explicit omissions",
            "Compare fusion on/off on identical paths and preserve deterministic fallback",
            "Do not treat model score or trigger count as scientific correctness",
        ],
        blockers=[
            "Candidate dataset governance binding is missing",
            "Holdout candidate coverage is zero in the historical audit",
            "The historical candidate file cannot be reused as a WP10 training set",
        ],
        next_action=(
            "Keep deterministic Evidence Fusion and schedule data regeneration as a "
            "separate governance task; do not train a ranker in WP10.2."
        ),
    )


def build_ranked_priorities(
    *,
    task_evidence: Mapping[str, Any],
    error_propagation: Mapping[str, Any],
    governed: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    evidence_fusion: Mapping[str, Any],
) -> list[dict[str, Any]]:
    items = [
        _build_instance_priority(task_evidence),
        _build_curve_count_priority(task_evidence, error_propagation),
        _build_tracking_priority(task_evidence),
        _build_foreground_priority(task_evidence),
        _build_axis_priority(task_evidence),
        _build_legend_priority(task_evidence, governed, benchmark),
        _build_numeric_priority(governed, benchmark),
        _build_evidence_fusion_priority(evidence_fusion),
    ]
    items.sort(key=lambda item: (-_as_float(item.get("planning_score")), item["priority_id"]))
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank
    return items


def _focus_area_map(ranked: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for focus, label in FOCUS_AREA_LABELS.items():
        matches = [item for item in ranked if focus in (item.get("focus_areas") or [])]
        parent = matches[0] if matches else None
        result[focus] = {
            "label": label,
            "priority_id": parent.get("priority_id") if parent else None,
            "priority_rank": parent.get("rank") if parent else None,
            "priority_level": parent.get("priority_level") if parent else None,
            "covered": bool(parent),
        }
    return result
