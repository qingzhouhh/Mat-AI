from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.round2_gate import (
    ROUND2_CANDIDATE_FREEZE_SCHEMA,
    ROUND2_CANDIDATE_ID,
    ROUND2_RULE_NAME,
    ROUND2_RULE_THRESHOLD,
    assess_holdout_gate,
    candidate_freeze_digest,
    paired_exact_count_audit,
    validate_candidate_freeze,
)
from matcurvs_patch.model_optimization.round2_validation import (
    build_batch_manifest,
    require_round2_split,
)


ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = ROOT / "scripts" / "run_matcurvs_round2_holdout_gate.py"


def _load_gate_script():
    spec = importlib.util.spec_from_file_location(
        "run_matcurvs_round2_holdout_gate",
        GATE_SCRIPT,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _freeze() -> dict:
    models = [{
        "role": "foreground",
        "present": True,
        "shares_sha256": "1" * 64,
        "size_bytes": 100,
    }]
    freeze = {
        "schema_version": ROUND2_CANDIDATE_FREEZE_SCHEMA,
        "created_at": "2026-12-27T00:00:00+00:00",
        "candidate_id": ROUND2_CANDIDATE_ID,
        "candidate_version": "1.0.0",
        "candidate_snapshot": True,
        "release_manifest": False,
        "official": False,
        "release_ready": False,
        "holdout_evaluated_before_freeze": False,
        "production_applied": False,
        "rule": {
            "name": ROUND2_RULE_NAME,
            "threshold": ROUND2_RULE_THRESHOLD,
            "default_enabled": False,
        },
        "source_fingerprints": {
            "pipeline_source_fingerprint": "pipeline-v1",
            "rule_runtime_fingerprint_default": "rules-off",
            "rule_runtime_fingerprint_candidate": "rules-on",
            "source_tree_sha256": "2" * 64,
            "source_files_sha256": {"a.py": "3" * 64},
        },
        "config_sha256": "4" * 64,
        "model_fingerprints": models,
        "dataset": {
            "id": "matcurvs_l1",
            "version": "stage4-v1",
            "digest": "5" * 64,
            "sample_manifest_sha256": "6" * 64,
            "holdout_lock_digest": "7" * 64,
        },
        "gate_policy": {
            "exact_k_rate": {
                "direction": "maximize",
                "min_gain": 0.02,
                "strict": True,
            },
            "mean_abs_error": {
                "direction": "minimize",
                "min_reduction": 0.02,
                "strict": True,
            },
            "within_1_rate": {"direction": "maximize", "max_drop": 0.0},
            "panel_lr05": {"direction": "maximize", "max_drop": 0.01},
            "curve_weighted_lr05": {
                "direction": "maximize",
                "max_drop": 0.01,
            },
            "mean_matched_iou": {"direction": "maximize", "max_drop": 0.005},
            "execution_error_rate": {
                "direction": "minimize",
                "max_increase": 0.0,
            },
            "fallback_rate": {"direction": "minimize", "max_increase": 0.0},
            "review_required_rate": {
                "direction": "minimize",
                "max_increase": 0.0,
            },
            "latency_p95_seconds": {
                "direction": "minimize",
                "max_relative_increase": 0.25,
            },
            "paired_exact_count": {
                "max_regressions": 1,
                "require_regressions_lt_fixes": True,
            },
        },
        "gate_contract": {
            "split": "holdout",
            "single_use": True,
            "expected_output_dir": "data/reports/test_gate",
        },
    }
    freeze["freeze_digest"] = candidate_freeze_digest(freeze)
    return freeze


def _report(metrics: dict, *, rule_fingerprint: str, rules: list[str]) -> dict:
    return {
        "dataset": {
            "id": "matcurvs_l1",
            "version": "stage4-v1",
            "digest": "5" * 64,
            "sample_manifest_sha256": "6" * 64,
            "split": "holdout",
            "usage_view_counts": {"panels": 10, "curves": 20, "papers": 4},
        },
        "protocol": {"experimental_rules": rules},
        "batch": {
            "batch_digest": "8" * 64,
            "panel_count": 10,
            "curve_count": 20,
            "paper_count": 4,
        },
        "metrics": metrics,
        "provenance": {
            "pipeline_source_fingerprint": "pipeline-v1",
            "rule_runtime_fingerprint": rule_fingerprint,
            "config_sha256": "4" * 64,
            "completed_panels": 10,
            "planned_panels": 10,
            "model_fingerprints": [{
                "role": "foreground",
                "present": True,
                "shares_sha256": "1" * 64,
                "size_bytes": 100,
            }],
        },
    }


def _records(exact_indices: set[int]) -> list[dict]:
    return [
        {
            "sample_id": f"sample_{index}",
            "n_gt": 2,
            "n_pred": 2 if index in exact_indices else 3,
            "execution_error": False,
            "curve_fragment_filter": None,
        }
        for index in range(10)
    ]


def _metrics(exact: float, mae: float) -> dict:
    return {
        "panels": 10,
        "exact_k_rate": exact,
        "mean_abs_error": mae,
        "within_1_rate": 0.9,
        "panel_lr05": 0.5,
        "curve_weighted_lr05": 0.5,
        "mean_matched_iou": 0.5,
        "execution_error_rate": 0.0,
        "fallback_rate": 0.0,
        "review_required_rate": 0.0,
        "latency_p95_seconds": 10.0,
    }


def test_round2_holdout_is_only_available_through_explicit_internal_opt_in() -> None:
    with pytest.raises(ModelOptimizationError):
        require_round2_split("holdout")
    assert require_round2_split("holdout", allow_holdout=True) == "holdout"

    rows = [{
        "sample_id": f"s{index}",
        "paper_id": f"p{index}",
        "annotation_curve_count": 1,
        "difficulty_tags": [],
        "image_sha256": "a" * 64,
        "normalized_annotation_sha256": "b" * 64,
    } for index in range(3)]
    batch = build_batch_manifest(
        dataset_id="matcurvs_l1",
        dataset_version="stage4-v1",
        dataset_digest="c" * 64,
        sample_manifest_sha256="d" * 64,
        usage_snapshot_digest="e" * 64,
        split="holdout",
        rows=rows,
        excluded=[],
        allow_holdout=True,
    )
    assert batch["holdout_used"] is True
    assert batch["grouped_cv"] is None


def test_candidate_freeze_detects_tampering_and_forbids_release_flags() -> None:
    freeze = _freeze()
    assert validate_candidate_freeze(freeze)["candidate_id"] == ROUND2_CANDIDATE_ID

    tampered = copy.deepcopy(freeze)
    tampered["rule"]["threshold"] = 0.5
    with pytest.raises(ModelOptimizationError) as caught:
        validate_candidate_freeze(tampered)
    assert caught.value.code == "candidate_freeze_digest_mismatch"

    release_flag = copy.deepcopy(freeze)
    release_flag["release_ready"] = True
    release_flag["freeze_digest"] = candidate_freeze_digest(release_flag)
    with pytest.raises(ModelOptimizationError) as caught:
        validate_candidate_freeze(release_flag)
    assert caught.value.code == "candidate_freeze_flag_invalid"


def test_paired_exact_audit_counts_fixes_and_regressions_by_panel() -> None:
    audit = paired_exact_count_audit(
        _records({0, 1}),
        _records({1, 2}),
    )
    assert audit["fixes"] == 1
    assert audit["regressions"] == 1
    assert audit["net_exact_panel_change"] == 0
    assert audit["regression_sample_ids"] == ["sample_0"]


def test_holdout_gate_passes_only_when_all_frozen_checks_pass() -> None:
    freeze = _freeze()
    baseline_metrics = _metrics(0.6, 0.5)
    candidate_metrics = _metrics(0.65, 0.45)
    candidate_metrics["panel_lr05"] = 0.49
    candidate_metrics["curve_weighted_lr05"] = 0.495
    candidate_metrics["mean_matched_iou"] = 0.496
    candidate_metrics["latency_p95_seconds"] = 11.0
    result = assess_holdout_gate(
        baseline_report=_report(
            baseline_metrics,
            rule_fingerprint="rules-off",
            rules=[],
        ),
        candidate_report=_report(
            candidate_metrics,
            rule_fingerprint="rules-on",
            rules=[ROUND2_RULE_NAME],
        ),
        baseline_records=_records({0, 1, 2, 3, 4, 5}),
        candidate_records=_records({0, 1, 2, 3, 4, 5, 6}),
        freeze=freeze,
    )
    assert result["passed"] is True
    assert result["decision"] == "candidate_passed_gate"
    assert result["production"]["production_applied"] is False
    assert result["production"]["release_ready"] is False


def test_holdout_gate_retains_baseline_when_primary_gain_is_insufficient() -> None:
    freeze = _freeze()
    result = assess_holdout_gate(
        baseline_report=_report(
            _metrics(0.6, 0.5),
            rule_fingerprint="rules-off",
            rules=[],
        ),
        candidate_report=_report(
            _metrics(0.61, 0.49),
            rule_fingerprint="rules-on",
            rules=[ROUND2_RULE_NAME],
        ),
        baseline_records=_records({0, 1, 2, 3, 4, 5}),
        candidate_records=_records({0, 1, 2, 3, 4, 5, 6}),
        freeze=freeze,
    )
    assert result["passed"] is False
    assert result["decision"] == "retain_baseline"
    assert any(
        item["check"] == "exact_k_rate"
        for item in result["violations"]
    )


def test_one_shot_ledger_rejects_a_second_reservation(tmp_path) -> None:
    script = _load_gate_script()
    freeze = _freeze()
    output = tmp_path / "data/reports/test_gate"
    output.parent.mkdir(parents=True)
    first_ledger, _ = script._reserve_one_shot_execution(
        output_dir=output,
        project_root=tmp_path,
        freeze=freeze,
        command="first",
    )
    assert first_ledger.is_file()
    with pytest.raises(ModelOptimizationError) as caught:
        script._reserve_one_shot_execution(
            output_dir=output,
            project_root=tmp_path,
            freeze=freeze,
            command="second",
        )
    assert caught.value.code == "formal_holdout_gate_already_executed"


def test_formal_gate_rejects_output_that_differs_from_freeze(tmp_path) -> None:
    script = _load_gate_script()
    freeze = _freeze()
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    with pytest.raises(ModelOptimizationError) as caught:
        script.run_formal_holdout_gate(
            candidate_freeze_path=freeze_path,
            dataset_dir=tmp_path / "dataset",
            output_dir=tmp_path / "unexpected",
            project_root=tmp_path,
        )
    assert caught.value.code == "frozen_output_dir_mismatch"
