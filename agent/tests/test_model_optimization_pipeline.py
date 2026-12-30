from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matcurvs_patch.data_governance.contracts import (
    read_json,
    read_jsonl,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.data_governance.manifest import MANIFEST_FILENAMES
from matcurvs_patch.data_governance.manifest import build_governance_dataset
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.dataset import load_governed_dataset
from matcurvs_patch.model_optimization.metrics import (
    binary_mask_metrics,
    curve_structure_metrics,
    matched_curve_ious,
)
from matcurvs_patch.model_optimization.promotion import (
    assess_promotion,
    load_promotion_policy,
)
from matcurvs_patch.model_optimization.registry import (
    append_experiment_record,
    build_experiment_record,
    validate_experiment_registry,
)


ROOT = Path(__file__).resolve().parents[2]
FOREGROUND_POLICY = ROOT / "configs" / "model_optimization" / "foreground_promotion_v1.json"


def _write_panel(root: Path, paper: str, panel: int, *, duplicate: bool = False) -> str:
    source_id = f"{paper}_{panel}"
    image_dir = root / "images"
    annotation_dir = root / "annotations"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    image = np.full((140, 220, 3), 255, dtype=np.uint8)
    signature = (
        999 if duplicate else sum(ord(char) for char in paper) + panel * 17
    )
    rng = np.random.default_rng(signature)
    for _ in range(10):
        x = int(rng.integers(5, 185))
        y = int(rng.integers(5, 110))
        color = tuple(int(value) for value in rng.integers(20, 230, 3))
        cv2.rectangle(
            image,
            (x, y),
            (min(219, x + int(rng.integers(8, 28))), min(139, y + int(rng.integers(8, 24)))),
            color,
            -1,
        )
    x0 = 12 + signature % 30
    y0 = 20 + (signature * 3) % 60
    x1 = 180 + signature % 25
    y1 = 75 + (signature * 5) % 40
    color = (30 + signature % 80, 80 + signature % 70, 190 - signature % 60)
    cv2.line(image, (x0, y0), (x1, y1), color, 2)
    image_path = image_dir / f"{source_id}.png"
    cv2.imwrite(str(image_path), image)
    points = [
        {"pixel": [20 + index * 4, 50 + (index % 5)], "real": [index * 0.1, 1.0]}
        for index in range(40)
    ]
    annotation = {
        "image_path": f"images/{source_id}.png",
        "image_size": [220, 140],
        "axis_range": {"x_min": 0, "x_max": 10, "y_min": 0, "y_max": 1},
        "axis_detection": {
            "x_axis_line": [10, 125, 210, 125],
            "y_axis_line": [10, 10, 10, 125],
            "x_ticks": [[0.0, [10.0, 125.0]], [10.0, [210.0, 125.0]]],
            "y_ticks": [[0.0, [10.0, 125.0]], [1.0, [10.0, 10.0]]],
            "mapping_ready": True,
        },
        "lines": {"Line_1": {"points": points}},
    }
    (annotation_dir / f"{source_id}.json").write_text(
        json.dumps(annotation, indent=2),
        encoding="utf-8",
    )
    return source_id


def _build_governance_fixture(tmp_path: Path) -> Path:
    source = tmp_path / "raw_l1"
    for paper in (
        "paper_a",
        "paper_b",
        "paper_c",
        "paper_d",
        "paper_e",
        "paper_f",
    ):
        _write_panel(source, paper, 1)
        _write_panel(
            source,
            paper,
            2,
            duplicate=paper in {"paper_b", "paper_d"},
        )
    holdout = source / "leakage_clean_hold.txt"
    holdout.write_text("paper_a_1\npaper_c_2\n", encoding="utf-8")
    output = tmp_path / "governance"
    build_governance_dataset(
        data_root=source,
        output_dir=output,
        hold_file=holdout,
        seed=7,
        val_fraction=0.5,
        label_origin="human_manual",
        review_status="approved",
        created_at="2026-12-24T00:00:00+00:00",
    )
    return output


def _rewrite_sample_manifest(root: Path, rows: list[dict]) -> None:
    samples_path = root / MANIFEST_FILENAMES["samples"]
    write_jsonl(samples_path, rows)
    dataset_path = root / MANIFEST_FILENAMES["dataset"]
    manifest = read_json(dataset_path)
    manifest["manifest_sha256"]["samples"] = hashlib.sha256(
        samples_path.read_bytes()
    ).hexdigest()
    manifest.pop("dataset_digest", None)
    manifest["dataset_digest"] = stable_sha256(manifest)
    write_json(dataset_path, manifest)


def test_governance_manifest_integrity_cannot_be_skipped_and_holdout_is_immutable(
    tmp_path: Path,
) -> None:
    governance = _build_governance_fixture(tmp_path)
    rows_before = read_jsonl(governance / MANIFEST_FILENAMES["samples"])
    holdout_before = [row for row in rows_before if row["split"] == "holdout"]

    view = load_governed_dataset(
        governance,
        "foreground",
        splits=("train", "val", "holdout"),
        verify_dataset=False,
        verify_image_quality=False,
    )
    assert {row["sample_id"] for row in view.records("holdout")} == {
        row["sample_id"] for row in holdout_before
    }
    duplicate_report = read_json(governance / MANIFEST_FILENAMES["duplicates"])
    assert duplicate_report["counts"]["exact_groups"] == 1

    with (governance / MANIFEST_FILENAMES["samples"]).open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ModelOptimizationError) as error:
        load_governed_dataset(
            governance,
            "foreground",
            splits=("train", "val"),
            verify_dataset=False,
            verify_image_quality=False,
        )
    assert error.value.code == "governance_manifest_hash_mismatch"

    rows_after = read_jsonl(governance / MANIFEST_FILENAMES["samples"])
    assert rows_after == rows_before
    assert [row for row in rows_after if row["split"] == "holdout"] == holdout_before


def test_governance_gates_record_exact_exclusion_reasons(tmp_path: Path) -> None:
    governance = _build_governance_fixture(tmp_path)
    rows = read_jsonl(governance / MANIFEST_FILENAMES["samples"])
    train_rows = [row for row in rows if row["split"] == "train"]
    assert len(train_rows) >= 2
    train_rows[0]["review_status"] = "pending"
    train_rows[0]["quality_level"] = "C"
    train_rows[0]["task_labels"] = ["instance", "trajectory"]
    _rewrite_sample_manifest(governance, rows)

    view = load_governed_dataset(
        governance,
        "foreground",
        splits=("train",),
        verify_dataset=False,
        verify_image_quality=False,
    )
    excluded = {item["sample_id"]: item for item in view.exclusions}
    reasons = set(excluded[train_rows[0]["sample_id"]]["reasons"])
    assert {
        "quality_not_allowed",
        "review_not_approved",
        "task_label_missing:foreground",
    }.issubset(reasons)
    assert view.records("train")

    with pytest.raises(ModelOptimizationError) as error:
        load_governed_dataset(
            governance,
            "ocr",
            splits=("train",),
            verify_dataset=False,
            verify_image_quality=False,
        )
    assert error.value.code == "empty_governed_split"


def test_foreground_hungarian_metrics_and_hard_subset_counts() -> None:
    truth_a = np.zeros((20, 20), dtype=bool)
    truth_b = np.zeros((20, 20), dtype=bool)
    truth_a[:10, :5] = True
    truth_b[10:, 15:] = True
    predicted_a = truth_a.copy()
    predicted_b = np.zeros((20, 20), dtype=bool)
    predicted_b[10:, 15:18] = True

    matched = matched_curve_ious([truth_a, truth_b], [predicted_b, predicted_a])
    assert sorted(matched) == pytest.approx([0.6, 1.0])
    structure = curve_structure_metrics(
        [{"matched_ious": matched, "ground_truth_curves": 2}]
    )
    assert structure["panel_lr05"] == pytest.approx(1.0)
    assert structure["panel_lr07"] == pytest.approx(0.5)
    assert structure["curve_weighted_lr06"] == pytest.approx(1.0)

    counts = binary_mask_metrics(predicted_a, truth_a)
    assert counts["iou"] == pytest.approx(1.0)

    from matcurvs_patch.model_optimization.foreground import _subset_metrics

    subsets = _subset_metrics([
        {
            "counts": {
                "true_positive": 8,
                "false_positive": 1,
                "false_negative": 2,
                "true_negative": 89,
                "positive": 10,
                "predicted_positive": 9,
                "background_pixels": 90,
            },
            "iou": 8 / 11,
            "precision": 8 / 9,
            "recall": 8 / 10,
            "f1": 16 / 19,
            "background_false_positive": 1 / 90,
            "thin_line_recall": 0.8,
            "difficulty_tags": ["crossing"],
        },
        {
            "counts": {
                "true_positive": 9,
                "false_positive": 0,
                "false_negative": 1,
                "true_negative": 90,
                "positive": 10,
                "predicted_positive": 9,
                "background_pixels": 90,
            },
            "iou": 0.9,
            "precision": 1.0,
            "recall": 0.9,
            "f1": 18 / 19,
            "background_false_positive": 0.0,
            "thin_line_recall": 0.9,
            "difficulty_tags": [],
        },
    ])
    assert subsets["all"]["samples"] == 2.0
    assert subsets["crossing"]["samples"] == 1.0
    assert "long_curve" not in subsets


def _evaluation_report(
    *,
    evaluation_id: str = "foreground-candidate-holdout",
    split: str = "holdout",
    manifest_sha256: str = "b" * 64,
    iou: float = 0.47,
    f1: float = 0.615,
    thin_line_recall: float = 0.77,
    background_false_positive: float = 0.028,
    cache: str = "cold",
    threshold: float = 0.5,
    image_size: int = 640,
) -> dict:
    locked = split == "holdout"
    return {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": evaluation_id,
        "dataset": {
            "id": "matcurvs_l1",
            "version": "stage4-v1",
            "split": split,
            "manifest_sha256": manifest_sha256,
            "locked": locked,
            "tuning_allowed": not locked,
            "counts": {"panels": 90, "curves": 203, "papers": 72},
        },
        "settings": {
            "mode": "not_applicable",
            "coordinate_space": "pixel",
            "scale": "native",
            "cache": cache,
            "image_size": image_size,
            "threshold": threshold,
            "inference_head": "fused",
            "seeds": [0],
            "code_commit": None,
        },
        "tasks": {
            "foreground": {
                "status": "evaluated",
                "metrics": {
                    "iou": iou,
                    "precision": 0.55,
                    "recall": 0.75,
                    "f1": f1,
                    "thin_line_recall": thin_line_recall,
                    "background_false_positive": background_false_positive,
                },
                "threshold": threshold,
                "mask_thickness": 3,
                "thin_line_thickness": 1,
                "aggregation": {
                    "required_metrics": "micro_mask",
                    "thin_line_recall": "macro_panel_skeleton_recall",
                    "macro_metrics": "macro_panel",
                },
                "hard_subsets": {
                    "crossing": {"samples": 28, "iou": 0.46},
                    "crowded": {"samples": 5, "iou": 0.50},
                    "long_curve": {"samples": 89, "iou": 0.445},
                },
            }
        },
        "performance": {
            "gpu_integrity": "passed",
            "latency_ms": {
                "cold_p50": 95.0,
                "cold_p95": 102.0,
                "warm_p50": 95.0,
                "warm_p95": 99.0,
            },
        },
        "provenance": {
            "command": "pytest",
            "generated_at": "2026-12-24T00:00:00Z",
        },
    }


def test_promotion_gate_accepts_real_improvement_and_fails_closed() -> None:
    policy = load_promotion_policy(FOREGROUND_POLICY)
    baseline = _evaluation_report(
        evaluation_id="foreground-baseline-holdout",
        iou=0.4407,
        f1=0.6118,
        thin_line_recall=0.7763,
        background_false_positive=0.0277,
    )
    baseline["tasks"]["foreground"]["hard_subsets"] = {
        "crossing": {"samples": 28, "iou": 0.459},
        "crowded": {"samples": 5, "iou": 0.501},
        "long_curve": {"samples": 89, "iou": 0.441},
    }
    candidate = copy.deepcopy(baseline)
    candidate["evaluation_id"] = "foreground-candidate-holdout"
    candidate["tasks"]["foreground"]["metrics"].update({
        "iou": 0.470,
        "f1": 0.620,
        "thin_line_recall": 0.780,
        "background_false_positive": 0.027,
    })
    candidate["tasks"]["foreground"]["hard_subsets"] = {
        "crossing": {"samples": 28, "iou": 0.470},
        "crowded": {"samples": 5, "iou": 0.505},
        "long_curve": {"samples": 89, "iou": 0.472},
    }

    promoted = assess_promotion(candidate, baseline, policy)
    assert promoted["passed"] is True
    assert promoted["production_promoted"] is True
    assert promoted["checks"]["cold_cache"] is True

    warm = copy.deepcopy(candidate)
    warm["settings"]["cache"] = "warm"
    warm_decision = assess_promotion(warm, baseline, policy)
    assert warm_decision["passed"] is False
    assert warm_decision["checks"]["cold_cache"] is False
    assert any(reason["code"] == "cache_not_cold" for reason in warm_decision["reasons"])

    validation = copy.deepcopy(candidate)
    validation["dataset"]["split"] = "validation"
    validation["dataset"]["locked"] = False
    validation["dataset"]["tuning_allowed"] = True
    validation_decision = assess_promotion(validation, baseline, policy)
    assert validation_decision["passed"] is False
    assert validation_decision["checks"]["candidate_locked_holdout"] is False

    changed_threshold = copy.deepcopy(candidate)
    changed_threshold["settings"]["threshold"] = 0.35
    threshold_decision = assess_promotion(changed_threshold, baseline, policy)
    assert threshold_decision["passed"] is False
    assert threshold_decision["checks"]["same_condition"] is False

    regressed_guard = copy.deepcopy(candidate)
    regressed_guard["tasks"]["foreground"]["metrics"]["f1"] = 0.60
    guard_decision = assess_promotion(regressed_guard, baseline, policy)
    assert guard_decision["passed"] is False
    assert guard_decision["checks"]["guard_metrics"] is False


def test_promotion_rejects_non_holdout_baseline_and_reports_all_reasons() -> None:
    policy = load_promotion_policy(FOREGROUND_POLICY)
    candidate = _evaluation_report(iou=0.47)
    baseline = _evaluation_report(
        evaluation_id="validation-baseline",
        split="validation",
        iou=0.44,
    )
    decision = assess_promotion(candidate, baseline, policy)
    assert decision["passed"] is False
    assert decision["checks"]["baseline_locked_holdout"] is False
    codes = {reason["code"] for reason in decision["reasons"]}
    assert "baseline_not_locked_holdout" in codes
    assert "dataset_split_mismatch" in codes


def test_experiment_registry_is_immutable_and_checks_checkpoint_hashes(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"checkpoint-v1")
    manifest_sha = "b" * 64
    candidate = _evaluation_report(
        evaluation_id="foreground-candidate-holdout",
        manifest_sha256=manifest_sha,
        iou=0.47,
    )
    baseline = _evaluation_report(
        evaluation_id="foreground-baseline-holdout",
        manifest_sha256=manifest_sha,
        iou=0.44,
    )
    policy = load_promotion_policy(FOREGROUND_POLICY)
    decision = assess_promotion(candidate, baseline, policy)
    assert decision["production_promoted"] is True
    snapshot = {
        "schema_version": "mat-ai/dataset-usage-snapshot/v1",
        "dataset_id": "matcurvs_l1",
        "dataset_version": "stage4-v1",
        "dataset_digest": "a" * 64,
        "sample_manifest_sha256": manifest_sha,
        "task": "foreground",
        "requested_splits": ["train", "val"],
        "included_sample_counts_by_split": {"train": 1, "val": 1},
    }
    snapshot["snapshot_digest"] = stable_sha256(snapshot)
    record = build_experiment_record(
        experiment_id="fg-stage4-v1-seed42",
        task="foreground",
        model_id="foreground-mask2former",
        model_config={"encoder": "mit_b3"},
        training_script="scripts/train_l1_foreground.py",
        training_command="python scripts/train_l1_foreground.py --help",
        dataset_usage_snapshot=snapshot,
        evaluation_report=candidate,
        promotion_decision=decision,
        checkpoint=checkpoint,
        created_at="2026-12-24T00:00:00+00:00",
    )
    registry = tmp_path / "model_experiments.jsonl"
    first = append_experiment_record(registry, record)
    second = append_experiment_record(registry, record)
    assert first["appended"] is True
    assert second["appended"] is False
    assert validate_experiment_registry(registry)["ok"] is True

    conflicting = copy.deepcopy(record)
    conflicting["model_id"] = "different-model"
    conflicting.pop("record_digest")
    conflicting["record_digest"] = stable_sha256(conflicting)
    with pytest.raises(ModelOptimizationError) as error:
        append_experiment_record(registry, conflicting)
    assert error.value.code == "experiment_id_conflict"

    checkpoint.write_bytes(b"checkpoint-v2")
    validation = validate_experiment_registry(registry)
    assert validation["ok"] is False
    assert any(
        error["code"] == "experiment_checkpoint_hash_mismatch"
        for error in validation["errors"]
    )

    mismatched_report = copy.deepcopy(candidate)
    mismatched_report["dataset"]["manifest_sha256"] = "d" * 64
    with pytest.raises(ModelOptimizationError) as mismatch_error:
        build_experiment_record(
            experiment_id="fg-mismatched",
            task="foreground",
            model_id="foreground-mask2former",
            model_config={},
            training_script="scripts/train_l1_foreground.py",
            training_command="python scripts/train_l1_foreground.py --help",
            dataset_usage_snapshot=snapshot,
            evaluation_report=mismatched_report,
            promotion_decision=decision,
            checkpoint=checkpoint,
        )
    assert mismatch_error.value.code == "experiment_dataset_manifest_mismatch"


def test_experiment_registry_tracks_and_verifies_synthetic_data_snapshot(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"checkpoint-v1")
    manifest_sha = "b" * 64
    candidate = _evaluation_report(
        evaluation_id="foreground-candidate-holdout",
        manifest_sha256=manifest_sha,
        iou=0.47,
    )
    baseline = _evaluation_report(
        evaluation_id="foreground-baseline-holdout",
        manifest_sha256=manifest_sha,
        iou=0.44,
    )
    decision = assess_promotion(
        candidate,
        baseline,
        load_promotion_policy(FOREGROUND_POLICY),
    )
    dataset_snapshot = {
        "schema_version": "mat-ai/dataset-usage-snapshot/v1",
        "dataset_id": "matcurvs_l1",
        "dataset_version": "stage4-v1",
        "dataset_digest": "a" * 64,
        "sample_manifest_sha256": manifest_sha,
        "task": "foreground",
        "requested_splits": ["train", "val"],
        "included_sample_counts_by_split": {"train": 1, "val": 1},
    }
    dataset_snapshot["snapshot_digest"] = stable_sha256(dataset_snapshot)

    synthetic_dir = tmp_path / "synthetic"
    synthetic_dir.mkdir()
    synthetic_manifest_rows = synthetic_dir / "manifest.jsonl"
    synthetic_manifest_rows.write_text('{"sample_id": "s1"}\n', encoding="utf-8")
    synthetic_manifest = {
        "schema_version": "mat-ai/synthetic-dataset/v1",
        "sample_count": 1,
    }
    synthetic_manifest["dataset_digest"] = stable_sha256(synthetic_manifest)
    synthetic_manifest_path = synthetic_dir / "dataset_manifest.json"
    write_json(synthetic_manifest_path, synthetic_manifest)
    synthetic_snapshot = {
        "schema_version": "mat-ai/synthetic-usage-snapshot/v1",
        "components": [
            {
                "dataset_dir": str(synthetic_dir),
                "dataset_digest": synthetic_manifest["dataset_digest"],
                "dataset_manifest_sha256": hashlib.sha256(
                    synthetic_manifest_path.read_bytes()
                ).hexdigest(),
                "manifest_sha256": hashlib.sha256(
                    synthetic_manifest_rows.read_bytes()
                ).hexdigest(),
                "available_foreground_samples": 1,
                "selected_samples": 1,
            }
        ],
        "available_foreground_samples": 1,
        "selected_samples": 1,
        "requested_limit": 1,
        "selection_seed": 42,
        "selection_policy": "deterministic_scenario_round_robin",
        "selected_scenario_counts": {"crossing": 1},
        "selected_sample_ids_sha256": hashlib.sha256(b"s1").hexdigest(),
    }
    synthetic_snapshot["snapshot_digest"] = stable_sha256(synthetic_snapshot)

    record = build_experiment_record(
        experiment_id="fg-synthetic-stage4-v1",
        task="foreground",
        model_id="foreground-mask2former",
        model_config={"loss": "official_iou"},
        training_script="scripts/train_l1_foreground.py",
        training_command="python scripts/train_l1_foreground.py --help",
        dataset_usage_snapshot=dataset_snapshot,
        synthetic_usage_snapshot=synthetic_snapshot,
        evaluation_report=candidate,
        promotion_decision=decision,
        checkpoint=checkpoint,
        created_at="2026-12-24T00:00:00+00:00",
    )
    training = record["training"]
    assert training["synthetic_usage_snapshot"]["selected_samples"] == 1
    assert (
        training["synthetic_usage_snapshot_digest"]
        == synthetic_snapshot["snapshot_digest"]
    )

    tampered = copy.deepcopy(synthetic_snapshot)
    tampered["selected_samples"] = 2
    tampered["selected_scenario_counts"] = {"crossing": 2}
    with pytest.raises(ModelOptimizationError) as digest_error:
        build_experiment_record(
            experiment_id="fg-synthetic-tampered",
            task="foreground",
            model_id="foreground-mask2former",
            model_config={},
            training_script="scripts/train_l1_foreground.py",
            training_command="python scripts/train_l1_foreground.py --help",
            dataset_usage_snapshot=dataset_snapshot,
            synthetic_usage_snapshot=tampered,
            evaluation_report=candidate,
            promotion_decision=decision,
            checkpoint=checkpoint,
        )
    assert digest_error.value.code == "experiment_snapshot_digest_mismatch"

    tampered["snapshot_digest"] = stable_sha256(
        {key: value for key, value in tampered.items() if key != "snapshot_digest"}
    )
    with pytest.raises(ModelOptimizationError) as count_error:
        build_experiment_record(
            experiment_id="fg-synthetic-count-mismatch",
            task="foreground",
            model_id="foreground-mask2former",
            model_config={},
            training_script="scripts/train_l1_foreground.py",
            training_command="python scripts/train_l1_foreground.py --help",
            dataset_usage_snapshot=dataset_snapshot,
            synthetic_usage_snapshot=tampered,
            evaluation_report=candidate,
            promotion_decision=decision,
            checkpoint=checkpoint,
        )
    assert count_error.value.code == "experiment_synthetic_snapshot_count_invalid"
