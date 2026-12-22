"""Pure comparison helpers for locked MatCurvs regression gates.

The locked Hold90 baseline is intentionally stricter than "no large drop":
every tracked LR/IoU metric must be at least the locked value before a candidate
rule set can be promoted to the default production path.
"""
from __future__ import annotations

from typing import Any, Iterable


TRACKING_METRICS = (
    "lr05",
    "lr06",
    "lr07",
    "curve_weighted_lr05",
    "curve_weighted_lr06",
    "curve_weighted_lr07",
    "mean_matched_iou",
)

RANGE_ALIGNED_METRICS = (
    "range_aligned_lr05",
    "range_aligned_lr06",
    "range_aligned_lr07",
    "range_aligned_curve_weighted_lr05",
    "range_aligned_curve_weighted_lr06",
    "range_aligned_curve_weighted_lr07",
    "range_aligned_mean_matched_iou",
)

AUTO_K_METRICS = (
    "auto_k_exact_rate",
    "auto_k_mean_abs_error",
)

LOWER_IS_BETTER = {"auto_k_mean_abs_error"}


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def compare_metric_maps(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    metric_names: Iterable[str] = TRACKING_METRICS,
    *,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Compare candidate metrics with a locked baseline, metric by metric."""
    checks: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    failed: list[str] = []
    improved: list[str] = []
    for name in metric_names:
        baseline_value = _finite_number(baseline.get(name))
        candidate_value = _finite_number(candidate.get(name))
        if baseline_value is None or candidate_value is None:
            missing.append(name)
            checks[name] = {
                "baseline": baseline_value,
                "candidate": candidate_value,
                "delta": None,
                "direction": (
                    "lower_is_better" if name in LOWER_IS_BETTER else "higher_is_better"
                ),
                "passed": False,
                "reason": "missing_metric",
            }
            continue
        delta = candidate_value - baseline_value
        lower_is_better = name in LOWER_IS_BETTER
        passed = delta <= tolerance if lower_is_better else delta >= -tolerance
        gain = -delta if lower_is_better else delta
        if not passed:
            failed.append(name)
        elif gain > tolerance:
            improved.append(name)
        checks[name] = {
            "baseline": baseline_value,
            "candidate": candidate_value,
            "delta": delta,
            "gain": gain,
            "direction": "lower_is_better" if lower_is_better else "higher_is_better",
            "passed": passed,
        }
    return {
        "passed": not missing and not failed,
        "missing_metrics": missing,
        "failed_metrics": failed,
        "improved_metrics": improved,
        "checks": checks,
    }


def tracking_metrics_from_report(report: dict[str, Any]) -> dict[str, Any]:
    metrics = report.get("metrics")
    return dict(metrics) if isinstance(metrics, dict) else {}


def auto_k_metrics_from_report(report: dict[str, Any]) -> dict[str, Any] | None:
    metrics = tracking_metrics_from_report(report)
    five = metrics.get("five_segment_summary")
    if not isinstance(five, dict):
        return None
    auto_k = five.get("auto_k")
    if not isinstance(auto_k, dict) or auto_k.get("status") != "evaluated":
        return None
    values = auto_k.get("metrics")
    if not isinstance(values, dict):
        return None
    exact_rate = _finite_number(values.get("panel_accuracy"))
    mean_abs_error = _finite_number(values.get("mean_abs_count_error"))
    if exact_rate is None or mean_abs_error is None:
        return None
    return {
        "auto_k_exact_rate": exact_rate,
        "auto_k_mean_abs_error": mean_abs_error,
    }


def compare_tracking_to_baseline(
    candidate_report: dict[str, Any],
    baseline_metrics: dict[str, Any],
    *,
    include_range_aligned: bool = False,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    names = TRACKING_METRICS
    if include_range_aligned:
        names = (*TRACKING_METRICS, *RANGE_ALIGNED_METRICS)
    return compare_metric_maps(
        tracking_metrics_from_report(candidate_report),
        baseline_metrics,
        names,
        tolerance=tolerance,
    )


def compare_auto_k_to_baseline(
    candidate_report: dict[str, Any],
    baseline_metrics: dict[str, Any],
    *,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    candidate_metrics = auto_k_metrics_from_report(candidate_report)
    if candidate_metrics is None:
        return {
            "passed": False,
            "missing_metrics": list(AUTO_K_METRICS),
            "failed_metrics": [],
            "improved_metrics": [],
            "checks": {
                name: {
                    "baseline": _finite_number(baseline_metrics.get(name)),
                    "candidate": None,
                    "delta": None,
                    "direction": (
                        "lower_is_better"
                        if name in LOWER_IS_BETTER
                        else "higher_is_better"
                    ),
                    "passed": False,
                    "reason": "auto_k_not_evaluated",
                }
                for name in AUTO_K_METRICS
            },
        }
    return compare_metric_maps(
        candidate_metrics,
        baseline_metrics,
        AUTO_K_METRICS,
        tolerance=tolerance,
    )


def rule_gain(current_metrics: dict[str, Any], disabled_metrics: dict[str, Any]) -> dict[str, Any]:
    """Summarize what enabling one rule contributes relative to its disabled path."""
    comparison = compare_metric_maps(
        current_metrics,
        disabled_metrics,
        TRACKING_METRICS,
        tolerance=1e-9,
    )
    gains = {
        name: float(item["gain"])
        for name, item in comparison["checks"].items()
        if item.get("gain") is not None
    }
    regressions = [
        name for name, delta in gains.items() if delta < -1e-9
    ]
    improvements = [
        name for name, delta in gains.items() if delta > 1e-9
    ]
    return {
        "gains_when_enabled": gains,
        "improved_metrics": improvements,
        "regressed_metrics": regressions,
        "has_any_gain": bool(improvements),
        "has_any_regression": bool(regressions),
        "retain_rule": bool(improvements) and not regressions,
    }
