from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matcurvs_patch.model_optimization.instance_separation import (
    _false_merge_and_split,
    _instance_detection_metrics,
    evaluate_separation_panel,
    evaluate_selection_gate,
    load_instance_separation_contract,
    verify_wp10_3_instance_separation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _line_mask(y: int, *, x0: int = 10, x1: int = 90) -> np.ndarray:
    mask = np.zeros((100, 120), dtype=bool)
    mask[y - 2 : y + 3, x0:x1] = True
    return mask


def _metric_block(
    *,
    instance_f1: float = 0.60,
    embedding_lr05: float = 0.50,
    matched_iou: float = 0.55,
    false_merge: float = 0.05,
    false_split: float = 0.05,
    continuity: float = 0.90,
    latency_p95: float = 120.0,
) -> dict:
    return {
        "instance_f1": instance_f1,
        "embedding_lr05": embedding_lr05,
        "mean_matched_iou": matched_iou,
        "false_merge_rate": false_merge,
        "false_split_rate": false_split,
        "instance_continuity": continuity,
        "latency_ms": {
            "total": {
                "p95_ms": latency_p95,
            }
        },
    }


def _hard_subsets(
    *,
    instance_f1: float = 0.50,
    embedding_lr05: float = 0.40,
    false_merge: float = 0.05,
    false_split: float = 0.05,
) -> dict[str, dict[str, float]]:
    return {
        name: {
            "instance_f1": instance_f1,
            "embedding_lr05": embedding_lr05,
            "false_merge_rate": false_merge,
            "false_split_rate": false_split,
        }
        for name in ("crossing", "crowded", "long_curve")
    }


def test_wp10_3_contract_pins_validation_and_disables_historical_holdout() -> None:
    contract = load_instance_separation_contract(PROJECT_ROOT)
    experiment = contract["experiment"]
    assert contract["stage"] == "WP10.3"
    assert experiment["governance_split"] == "val"
    assert experiment["allow_historical_stage4_holdout"] is False
    assert experiment["checkpoint_sha256"] == (
        "0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd"
    )
    assert contract["claim_boundaries"]["formal_promotion_allowed"] is False


def test_instance_metrics_reward_exact_masks_and_expose_merge_and_split() -> None:
    truth = [_line_mask(25), _line_mask(70)]
    perfect = [mask.copy() for mask in truth]
    detection = _instance_detection_metrics(truth, perfect, iou_threshold=0.5)
    assert detection["instance_precision"] == pytest.approx(1.0)
    assert detection["instance_recall"] == pytest.approx(1.0)
    assert detection["instance_f1"] == pytest.approx(1.0)
    assert detection["mean_matched_iou"] == pytest.approx(1.0)

    merged_mask = np.logical_or(truth[0], truth[1])
    merge = _false_merge_and_split(
        truth,
        [merged_mask, np.zeros_like(merged_mask)],
        false_merge_min_fraction=0.1,
        false_merge_min_pixels=10,
        false_split_min_fraction=0.2,
        false_split_min_pixels=10,
    )
    assert merge["false_merge_events"] == 1
    assert merge["false_merge_rate"] == pytest.approx(1.0)

    split_mask = truth[0]
    _, columns = np.where(split_mask)
    midpoint = int(np.median(columns))
    left = split_mask.copy()
    right = split_mask.copy()
    left[:, midpoint:] = False
    right[:, :midpoint] = False
    split = _false_merge_and_split(
        [split_mask],
        [left, right],
        false_merge_min_fraction=0.1,
        false_merge_min_pixels=10,
        false_split_min_fraction=0.2,
        false_split_min_pixels=10,
    )
    assert split["false_split_events"] == 1
    assert split["false_split_rate"] == pytest.approx(1.0)
    assert split["false_merge_events"] == 0


def test_panel_separation_computes_required_metrics_and_continuity() -> None:
    height, width = 100, 120
    truth = (_line_mask(25), _line_mask(70))
    centerlines = []
    for mask in truth:
        centerline = np.zeros_like(mask)
        centerline[24:27] = mask[24:27]
        centerlines.append(centerline)
    embeddings = np.zeros((2, height, width), dtype=np.float32)
    embeddings[0][truth[0]] = 1.0
    embeddings[1][truth[1]] = 1.0
    foreground = np.logical_or(truth[0], truth[1])
    prediction = {
        "foreground_probability": foreground.astype(np.float32),
        "embeddings": embeddings,
        "centerline_probability": np.logical_or(
            centerlines[0], centerlines[1]
        ).astype(np.float32),
    }
    candidate = {
        "candidate_id": "baseline_kmeans",
        "method": "embedding_kmeans",
        "parameters": {
            "smooth_sigma": 0.0,
            "color_weight": 0.0,
            "spatial_weight": 0.0,
        },
    }
    row = evaluate_separation_panel(
        prediction=prediction,
        crop=np.zeros((height, width, 3), dtype=np.uint8),
        truth_masks=truth,
        truth_centerlines=tuple(centerlines),
        sample_id="synthetic-panel",
        panel_id="panel_1",
        paper_id="paper",
        difficulty_tags=("crossing",),
        candidate=candidate,
        foreground_threshold=0.5,
        metric_contract={
            "instance_iou_threshold": 0.5,
            "false_merge_min_fraction": 0.1,
            "false_merge_min_pixels": 10,
            "false_split_min_fraction": 0.2,
            "false_split_min_pixels": 10,
        },
    )
    assert row["metrics"]["instance_f1"] == pytest.approx(1.0)
    assert row["metrics"]["embedding_lr05"] == pytest.approx(1.0)
    assert row["metrics"]["false_merge_rate"] == pytest.approx(0.0)
    assert row["metrics"]["false_split_rate"] == pytest.approx(0.0)
    assert row["metrics"]["instance_continuity"] == pytest.approx(1.0)
    assert row["metrics"]["centerline_f1"] == pytest.approx(1.0)


def test_selection_gate_rejects_single_metric_wins_and_side_effect_regressions() -> None:
    gate = {
        "minimum_instance_f1_gain": 0.005,
        "maximum_embedding_lr05_drop": 0.005,
        "maximum_matched_iou_drop": 0.005,
        "maximum_false_merge_increase": 0.01,
        "maximum_false_split_increase": 0.01,
        "maximum_continuity_drop": 0.01,
        "hard_subsets": ["crossing", "crowded", "long_curve"],
        "maximum_hard_subset_embedding_lr05_drop": 0.02,
        "maximum_hard_subset_instance_f1_drop": 0.02,
        "maximum_hard_subset_false_merge_increase": 0.02,
        "maximum_hard_subset_false_split_increase": 0.02,
        "maximum_latency_p95_overhead_ms": 50.0,
        "maximum_latency_p95_ratio": 1.25,
    }
    baseline = _metric_block()
    base_subsets = _hard_subsets()
    good = evaluate_selection_gate(
        baseline,
        _metric_block(
            instance_f1=0.63,
            embedding_lr05=0.51,
            matched_iou=0.57,
            false_merge=0.04,
            false_split=0.04,
            continuity=0.91,
            latency_p95=130.0,
        ),
        baseline_hard_subsets=base_subsets,
        candidate_hard_subsets=_hard_subsets(
            instance_f1=0.51,
            embedding_lr05=0.41,
        ),
        gate=gate,
    )
    assert good["passed"] is True

    merged = evaluate_selection_gate(
        baseline,
        _metric_block(instance_f1=0.70, false_merge=0.07),
        baseline_hard_subsets=base_subsets,
        candidate_hard_subsets=base_subsets,
        gate=gate,
    )
    assert merged["passed"] is False
    assert "false_merge_rate_increased" in merged["failures"]

    hard_regression = evaluate_selection_gate(
        baseline,
        _metric_block(instance_f1=0.70),
        baseline_hard_subsets=base_subsets,
        candidate_hard_subsets=_hard_subsets(
            instance_f1=0.45,
            embedding_lr05=0.35,
        ),
        gate=gate,
    )
    assert hard_regression["passed"] is False
    assert any(
        failure.startswith("hard_subset_instance_f1_regressed:")
        for failure in hard_regression["failures"]
    )


@pytest.mark.skipif(
    not (PROJECT_ROOT / "docs/audit").is_dir(),
    reason="WP10.3 audit directory is not available in this checkout",
)
def test_wp10_3_audit_verifier_detects_no_drift_when_present() -> None:
    audits = sorted(
        (PROJECT_ROOT / "docs/audit").glob("wp10_3_instance_separation_*")
    )
    if not audits:
        pytest.skip("WP10.3 audit has not been generated yet")
    result = verify_wp10_3_instance_separation(PROJECT_ROOT, audits[-1])
    assert result["ok"] is True
    assert result["errors"] == []
