"""Task-agnostic promotion gates driven by locked Holdout evaluations."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import read_json, stable_sha256
from matcurvs_patch.model_optimization.contracts import (
    MODEL_PROMOTION_DECISION_SCHEMA,
    MODEL_PROMOTION_POLICY_SCHEMA,
    SUPPORTED_TASKS,
    ModelOptimizationError,
)


DATASET_CONDITION_KEYS = (
    "id",
    "version",
    "manifest_sha256",
    "split",
    "locked",
    "tuning_allowed",
)
SETTINGS_CONDITION_KEYS = (
    "mode",
    "coordinate_space",
    "scale",
    "cache",
    "image_size",
    "threshold",
    "inference_head",
    "seeds",
)
TASK_CONDITION_KEYS = (
    "threshold",
    "mask_thickness",
    "thin_line_thickness",
    "aggregation",
    "metric_unit",
)


def load_promotion_policy(path: str | Path) -> dict[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "promotion_policy_invalid",
            "promotion policy must be a JSON object",
        )
    policy = dict(payload)
    validate_promotion_policy(policy)
    return policy


def validate_promotion_policy(policy: Mapping[str, Any]) -> None:
    if policy.get("schema_version") != MODEL_PROMOTION_POLICY_SCHEMA:
        raise ModelOptimizationError(
            "promotion_policy_schema_mismatch",
            "unexpected promotion policy schema",
        )
    task = str(policy.get("task") or "").strip()
    if not task:
        raise ModelOptimizationError(
            "promotion_policy_task_missing",
            "promotion policy requires a task",
        )
    if task not in SUPPORTED_TASKS:
        raise ModelOptimizationError(
            "promotion_policy_task_unsupported",
            f"unsupported promotion policy task: {task!r}",
        )
    primary = policy.get("primary_metrics")
    if not isinstance(primary, Mapping) or not primary:
        raise ModelOptimizationError(
            "promotion_policy_primary_metrics_missing",
            "promotion policy requires at least one primary metric",
        )
    for metric, rule in primary.items():
        _validate_metric_rule(metric, rule, bound_key="min_gain")

    for collection_name in ("guard_metrics",):
        collection = policy.get(collection_name, {})
        if collection is not None and not isinstance(collection, Mapping):
            raise ModelOptimizationError(
                "promotion_policy_guard_metrics_invalid",
                f"{collection_name} must be an object",
            )
        for metric, rule in (collection or {}).items():
            _validate_metric_rule(metric, rule, bound_key="max_drop")

    subsets = policy.get("subset_guards", {})
    if subsets is not None and not isinstance(subsets, Mapping):
        raise ModelOptimizationError(
            "promotion_policy_subset_guards_invalid",
            "subset_guards must be an object",
        )
    for subset, rules in (subsets or {}).items():
        if not isinstance(rules, Mapping) or not rules:
            raise ModelOptimizationError(
                "promotion_policy_subset_rule_invalid",
                f"subset guard {subset!r} must contain at least one metric rule",
            )
        for metric, rule in rules.items():
            _validate_metric_rule(
                f"{subset}.{metric}",
                rule,
                bound_key="max_drop",
            )

    required = policy.get("required_conditions", {})
    if required is not None and not isinstance(required, Mapping):
        raise ModelOptimizationError(
            "promotion_policy_required_conditions_invalid",
            "required_conditions must be an object",
        )
    min_seeds = (required or {}).get("min_seeds", 1)
    if (
        not isinstance(min_seeds, int)
        or isinstance(min_seeds, bool)
        or min_seeds < 1
    ):
        raise ModelOptimizationError(
            "promotion_policy_min_seeds_invalid",
            "required_conditions.min_seeds must be a positive integer",
        )

    required_settings = policy.get("required_settings", {})
    if required_settings is not None and not isinstance(required_settings, Mapping):
        raise ModelOptimizationError(
            "promotion_policy_required_settings_invalid",
            "required_settings must be an object",
        )

    performance = policy.get("performance", {})
    if performance is not None and not isinstance(performance, Mapping):
        raise ModelOptimizationError(
            "promotion_policy_performance_invalid",
            "performance must be an object",
        )
    max_p95 = (performance or {}).get("max_cold_p95_ms")
    if max_p95 is not None and (not _finite(max_p95) or float(max_p95) < 0):
        raise ModelOptimizationError(
            "promotion_policy_latency_invalid",
            "performance.max_cold_p95_ms must be a non-negative finite number",
        )
    allowed_gpu = (performance or {}).get("allowed_gpu_integrity")
    if allowed_gpu is not None and (
        not isinstance(allowed_gpu, list)
        or not allowed_gpu
        or any(value not in {"passed", "failed", "not_checked"} for value in allowed_gpu)
    ):
        raise ModelOptimizationError(
            "promotion_policy_gpu_integrity_invalid",
            "performance.allowed_gpu_integrity must be a non-empty status list",
        )


def _validate_metric_rule(
    label: str,
    rule: Any,
    *,
    bound_key: str,
) -> None:
    if not isinstance(rule, Mapping):
        raise ModelOptimizationError(
            "promotion_policy_metric_invalid",
            f"metric rule {label!r} must be an object",
        )
    if rule.get("direction") not in {"maximize", "minimize"}:
        raise ModelOptimizationError(
            "promotion_policy_direction_invalid",
            f"metric rule {label!r} has an invalid direction",
        )
    bound = rule.get(bound_key, 0.0)
    if not _finite(bound) or float(bound) < 0:
        raise ModelOptimizationError(
            "promotion_policy_bound_invalid",
            f"metric rule {label!r}.{bound_key} must be non-negative and finite",
        )


def _finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and number not in {float("inf"), float("-inf")}


def _improvement(
    candidate: float,
    baseline: float,
    direction: str,
) -> float:
    return candidate - baseline if direction == "maximize" else baseline - candidate


def _task_metrics(report: Mapping[str, Any], task: str) -> Mapping[str, Any]:
    tasks = report.get("tasks")
    if not isinstance(tasks, Mapping):
        return {}
    task_report = tasks.get(task)
    if not isinstance(task_report, Mapping):
        return {}
    if task_report.get("status") != "evaluated":
        return {}
    metrics = task_report.get("metrics")
    return metrics if isinstance(metrics, Mapping) else {}


def _same_condition(
    candidate_report: Mapping[str, Any],
    baseline_report: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    candidate_dataset = candidate_report.get("dataset") or {}
    baseline_dataset = baseline_report.get("dataset") or {}
    for key in DATASET_CONDITION_KEYS:
        if candidate_dataset.get(key) != baseline_dataset.get(key):
            errors.append(f"dataset_{key}_mismatch")
    candidate_settings = candidate_report.get("settings") or {}
    baseline_settings = baseline_report.get("settings") or {}
    for key in SETTINGS_CONDITION_KEYS:
        if candidate_settings.get(key) != baseline_settings.get(key):
            errors.append(f"settings_{key}_mismatch")

    candidate_tasks = candidate_report.get("tasks") or {}
    baseline_tasks = baseline_report.get("tasks") or {}
    for task_name in sorted(set(candidate_tasks) | set(baseline_tasks)):
        candidate_task = candidate_tasks.get(task_name) or {}
        baseline_task = baseline_tasks.get(task_name) or {}
        for key in TASK_CONDITION_KEYS:
            if candidate_task.get(key) != baseline_task.get(key):
                errors.append(f"task_{task_name}_{key}_mismatch")
    return not errors, errors


def assess_promotion(
    candidate_report: Mapping[str, Any],
    baseline_report: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare candidate and baseline under one locked evaluation condition."""
    validate_promotion_policy(policy)
    task = str(policy["task"])
    reasons: list[dict[str, Any]] = []
    checks: dict[str, bool] = {}

    candidate_dataset = candidate_report.get("dataset") or {}
    baseline_dataset = baseline_report.get("dataset") or {}
    candidate_settings = candidate_report.get("settings") or {}
    required = policy.get("required_conditions") or {}

    def _is_locked_holdout(report_dataset: Mapping[str, Any]) -> bool:
        return (
            report_dataset.get("split") == "holdout"
            and report_dataset.get("locked") is True
            and report_dataset.get("tuning_allowed") is False
        )

    candidate_holdout = _is_locked_holdout(candidate_dataset)
    baseline_holdout = _is_locked_holdout(baseline_dataset)
    if not candidate_holdout:
        reasons.append({
            "code": "candidate_not_locked_holdout",
            "message": "promotion requires a locked Holdout candidate evaluation",
        })
    if not baseline_holdout:
        reasons.append({
            "code": "baseline_not_locked_holdout",
            "message": "baseline must use the same locked Holdout evaluation",
        })

    cold_cache = candidate_settings.get("cache") == "cold"
    if not cold_cache:
        reasons.append({
            "code": "cache_not_cold",
            "message": "promotion performance must use a cold cache",
        })

    required_conditions_passed = True
    for key in ("coordinate_space", "scale", "mode"):
        expected = required.get(key)
        if expected is not None and candidate_settings.get(key) != expected:
            required_conditions_passed = False
            reasons.append({
                "code": f"{key}_mismatch",
                "message": f"candidate {key} differs from policy",
            })

    required_settings_passed = True
    for key, expected in (policy.get("required_settings") or {}).items():
        if candidate_settings.get(key) != expected:
            required_settings_passed = False
            reasons.append({
                "code": f"required_setting_mismatch:{key}",
                "message": f"candidate {key} does not satisfy the promotion policy",
            })

    same_condition, condition_errors = _same_condition(
        candidate_report,
        baseline_report,
    )
    if not same_condition:
        reasons.extend({
            "code": code,
            "message": "candidate and baseline evaluation conditions differ",
        } for code in condition_errors)

    seeds = candidate_settings.get("seeds")
    required_seeds = int(required.get("min_seeds") or 1)
    seeds_passed = isinstance(seeds, list) and len(set(seeds)) >= required_seeds
    if not seeds_passed:
        reasons.append({
            "code": "insufficient_seeds",
            "message": f"promotion requires at least {required_seeds} distinct seeds",
        })
    checks["candidate_locked_holdout"] = candidate_holdout
    checks["baseline_locked_holdout"] = baseline_holdout
    checks["cold_cache"] = cold_cache
    checks["required_conditions"] = required_conditions_passed
    checks["required_settings"] = required_settings_passed
    checks["seeds"] = seeds_passed
    checks["same_condition"] = same_condition

    candidate_metrics = _task_metrics(candidate_report, task)
    baseline_metrics = _task_metrics(baseline_report, task)
    primary_passed = True
    for metric_name, rule in (policy.get("primary_metrics") or {}).items():
        candidate_value = candidate_metrics.get(metric_name)
        baseline_value = baseline_metrics.get(metric_name)
        if candidate_value is None or baseline_value is None:
            primary_passed = False
            reasons.append({
                "code": f"primary_metric_missing:{metric_name}",
                "message": f"metric {metric_name!r} is missing from one report",
            })
            continue
        candidate_number = float(candidate_value)
        baseline_number = float(baseline_value)
        if not (_finite(candidate_number) and _finite(baseline_number)):
            primary_passed = False
            reasons.append({
                "code": f"primary_metric_non_finite:{metric_name}",
                "message": f"metric {metric_name!r} must be finite",
            })
            continue
        gain = _improvement(
            candidate_number,
            baseline_number,
            str(rule.get("direction")),
        )
        minimum_gain = float(rule.get("min_gain", 0.0))
        if gain + 1e-12 < minimum_gain:
            primary_passed = False
            reasons.append({
                "code": f"primary_metric_gain_insufficient:{metric_name}",
                "message": (
                    f"{metric_name} gain {gain:.6g} is below {minimum_gain:.6g}"
                ),
            })
    checks["primary_metrics"] = primary_passed

    guards_passed = True
    for metric_name, rule in (policy.get("guard_metrics") or {}).items():
        candidate_value = candidate_metrics.get(metric_name)
        baseline_value = baseline_metrics.get(metric_name)
        if candidate_value is None or baseline_value is None:
            guards_passed = False
            reasons.append({
                "code": f"guard_metric_missing:{metric_name}",
                "message": f"guard metric {metric_name!r} is missing",
            })
            continue
        if not (_finite(candidate_value) and _finite(baseline_value)):
            guards_passed = False
            reasons.append({
                "code": f"guard_metric_non_finite:{metric_name}",
                "message": f"guard metric {metric_name!r} must be finite",
            })
            continue
        direction = str(rule.get("direction") or "maximize")
        max_drop = float(rule.get("max_drop", 0.0))
        change = _improvement(
            float(candidate_value),
            float(baseline_value),
            direction,
        )
        if change + 1e-12 < -max_drop:
            guards_passed = False
            reasons.append({
                "code": f"guard_metric_regressed:{metric_name}",
                "message": f"{metric_name} changed by {change:.6g}",
            })
    checks["guard_metrics"] = guards_passed

    subset_passed = True
    candidate_task = (candidate_report.get("tasks") or {}).get(task) or {}
    baseline_task = (baseline_report.get("tasks") or {}).get(task) or {}
    candidate_subsets = candidate_task.get("hard_subsets") or {}
    baseline_subsets = baseline_task.get("hard_subsets") or {}
    for subset_name, rules in (policy.get("subset_guards") or {}).items():
        candidate_subset = candidate_subsets.get(subset_name)
        baseline_subset = baseline_subsets.get(subset_name)
        if not isinstance(candidate_subset, Mapping):
            subset_passed = False
            reasons.append({
                "code": f"subset_missing:{subset_name}",
                "message": f"hard subset {subset_name!r} is missing",
            })
            continue
        if not isinstance(baseline_subset, Mapping):
            subset_passed = False
            reasons.append({
                "code": f"baseline_subset_missing:{subset_name}",
                "message": f"baseline hard subset {subset_name!r} is missing",
            })
            continue
        for metric_name, rule in (rules or {}).items():
            candidate_value = candidate_subset.get(metric_name)
            baseline_value = baseline_subset.get(metric_name)
            if candidate_value is None or baseline_value is None:
                subset_passed = False
                reasons.append({
                    "code": f"subset_metric_missing:{subset_name}:{metric_name}",
                    "message": "subset metric is missing",
                })
                continue
            if not (_finite(candidate_value) and _finite(baseline_value)):
                subset_passed = False
                reasons.append({
                    "code": f"subset_metric_non_finite:{subset_name}:{metric_name}",
                    "message": "subset metric must be finite",
                })
                continue
            direction = str(rule.get("direction") or "maximize")
            max_drop = float(rule.get("max_drop", 0.0))
            change = _improvement(
                float(candidate_value),
                float(baseline_value),
                direction,
            )
            if change + 1e-12 < -max_drop:
                subset_passed = False
                reasons.append({
                    "code": f"subset_regressed:{subset_name}:{metric_name}",
                    "message": (
                        f"{subset_name}.{metric_name} changed by {change:.6g}"
                    ),
                })
    checks["hard_subsets"] = subset_passed

    performance = candidate_report.get("performance") or {}
    gpu_integrity = performance.get("gpu_integrity")
    allowed_gpu = set(
        (policy.get("performance") or {}).get("allowed_gpu_integrity")
        or ["passed"]
    )
    gpu_passed = gpu_integrity in allowed_gpu
    if not gpu_passed:
        reasons.append({
            "code": "gpu_integrity_not_passed",
            "message": f"GPU integrity is {gpu_integrity!r}",
        })
    max_p95 = (policy.get("performance") or {}).get("max_cold_p95_ms")
    latency = (performance.get("latency_ms") or {}).get("cold_p95")
    latency_passed = True
    if max_p95 is not None:
        if latency is None or float(latency) > float(max_p95):
            latency_passed = False
            reasons.append({
                "code": "latency_budget_exceeded",
                "message": f"cold P95 latency {latency!r} exceeds {max_p95}",
            })
    checks["gpu_integrity"] = gpu_passed
    checks["latency"] = latency_passed

    # Every recorded reason is a veto. This makes future policy checks fail
    # closed even if a caller adds a new reason without a matching check key.
    passed = all(checks.values()) and not reasons
    decision = "promote_candidate" if passed else "retain_baseline"
    core = {
        "schema_version": MODEL_PROMOTION_DECISION_SCHEMA,
        "task": task,
        "decision": decision,
        "production_promoted": passed,
        "passed": passed,
        "checks": checks,
        "reasons": reasons,
        "candidate_evaluation_id": candidate_report.get("evaluation_id"),
        "baseline_evaluation_id": baseline_report.get("evaluation_id"),
        "policy_digest": stable_sha256(policy),
    }
    return {**core, "decision_digest": stable_sha256(core)}
