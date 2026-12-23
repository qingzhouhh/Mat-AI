from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.matcurvs_eval_gate import (
    AUTO_K_METRICS,
    TRACKING_METRICS,
    auto_k_metrics_from_report,
    compare_auto_k_to_baseline,
    compare_tracking_to_baseline,
    rule_gain,
)


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "eval/baselines/matcurvs_hold90_locked_baseline_v1.json"
V92 = ROOT / "eval/agent_hybrid_hold90_20261217/v92_hold90_merged_20261219.json"
V93 = ROOT / "eval/agent_hybrid_hold90_20261217/v93_hold90_final_20261220.json"
V95 = ROOT / "eval/agent_hybrid_hold90_20261217/p0p1p2_hold90_final_20261221.json"
PRIVATE_EVAL_READY = all(path.is_file() for path in (BASELINE, V92, V93, V95))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tracking_metrics(value: float = 0.5) -> dict[str, float]:
    return {name: value for name in TRACKING_METRICS}


@pytest.mark.skipif(
    not PRIVATE_EVAL_READY,
    reason="private Hold90 evaluation reports are not distributed with the public source tree",
)
def test_locked_v92_gate_accepts_v92_and_rejects_plateau_v95() -> None:
    baseline = _json(BASELINE)
    locked = baseline["tracking_oracle_k"]["metrics"]

    v92_result = compare_tracking_to_baseline(_json(V92), locked)
    assert v92_result["passed"] is True

    v95_result = compare_tracking_to_baseline(_json(V95), locked)
    assert v95_result["passed"] is False
    assert "lr05" in v95_result["failed_metrics"]
    assert "mean_matched_iou" in v95_result["failed_metrics"]


@pytest.mark.skipif(
    not PRIVATE_EVAL_READY,
    reason="private Hold90 evaluation reports are not distributed with the public source tree",
)
def test_auto_k_gate_accepts_v93_and_rejects_report_without_auto_k() -> None:
    baseline = _json(BASELINE)
    locked = baseline["automatic_k"]["metrics"]

    assert auto_k_metrics_from_report(_json(V93)) == locked
    assert compare_auto_k_to_baseline(_json(V93), locked)["passed"] is True
    assert compare_auto_k_to_baseline(_json(V95), locked)["passed"] is False
    assert set(AUTO_K_METRICS) == set(locked)


def test_rule_gain_requires_improvement_without_regression() -> None:
    disabled = _tracking_metrics(0.5)
    improved = {**_tracking_metrics(0.5), "mean_matched_iou": 0.52}
    result = rule_gain(improved, disabled)
    assert result["retain_rule"] is True
    assert result["improved_metrics"] == ["mean_matched_iou"]

    traded = {
        **_tracking_metrics(0.5),
        "lr05": 0.52,
        "mean_matched_iou": 0.49,
    }
    # All unspecialized metrics are equal, while enabling the rule improves
    # LR0.5 and worsens IoU. A mixed trade-off must not be retained.
    mixed = rule_gain(traded, disabled)
    assert mixed["retain_rule"] is False
    assert mixed["has_any_gain"] is True
    assert mixed["has_any_regression"] is True

    no_gain = rule_gain(_tracking_metrics(0.5), disabled)
    assert no_gain["retain_rule"] is False


def test_tracking_gate_is_testable_without_private_eval_assets() -> None:
    baseline = _tracking_metrics(0.5)
    equal = compare_tracking_to_baseline({"metrics": baseline}, baseline)
    assert equal["passed"] is True

    regressed = {**baseline, "mean_matched_iou": 0.49}
    result = compare_tracking_to_baseline({"metrics": regressed}, baseline)
    assert result["passed"] is False
    assert result["failed_metrics"] == ["mean_matched_iou"]


def test_auto_k_gate_rejects_missing_evaluation() -> None:
    baseline = {
        "auto_k_exact_rate": 0.8,
        "auto_k_mean_abs_error": 0.1,
    }
    result = compare_auto_k_to_baseline({"metrics": {}}, baseline)
    assert result["passed"] is False
    assert result["missing_metrics"] == list(AUTO_K_METRICS)
