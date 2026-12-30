"""Frozen-candidate contract and one-shot Holdout gate for MatCurvs round 2."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.round2_validation import utc_now_iso


ROUND2_CANDIDATE_FREEZE_SCHEMA = "mat-ai/matcurvs-round2-candidate-freeze/v1"
ROUND2_HOLDOUT_GATE_SCHEMA = "mat-ai/matcurvs-round2-holdout-gate/v1"
ROUND2_HOLDOUT_EXECUTION_SCHEMA = "mat-ai/matcurvs-round2-holdout-execution/v1"
ROUND2_CANDIDATE_ID = "matcurvs-round2-short-span-v1"
ROUND2_RULE_NAME = "short_span_curve_filter"
ROUND2_RULE_THRESHOLD = 0.45
REFERENCE_REPORT_METRICS = (
    "exact_k_rate",
    "mean_abs_error",
    "within_1_rate",
    "over_prediction_rate",
    "under_prediction_rate",
    "panel_lr05",
    "panel_lr06",
    "panel_lr07",
    "curve_weighted_lr05",
    "curve_weighted_lr06",
    "curve_weighted_lr07",
    "mean_matched_iou",
    "latency_p50_seconds",
    "latency_p95_seconds",
    "execution_error_rate",
    "fallback_rate",
    "review_required_rate",
)


def candidate_freeze_digest(freeze: Mapping[str, Any]) -> str:
    """Return the stable digest of a candidate freeze without its digest field."""
    core = dict(freeze)
    core.pop("freeze_digest", None)
    return stable_sha256(core)


def _require_finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool):
        raise ModelOptimizationError(
            "candidate_freeze_invalid",
            f"{path} must be a finite number",
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelOptimizationError(
            "candidate_freeze_invalid",
            f"{path} must be a finite number",
        ) from exc
    if not math.isfinite(number):
        raise ModelOptimizationError(
            "candidate_freeze_invalid",
            f"{path} must be a finite number",
        )
    return number


def validate_candidate_freeze(freeze: Mapping[str, Any]) -> dict[str, Any]:
    """Validate identity, immutability flags and the precommitted gate policy."""
    if not isinstance(freeze, Mapping):
        raise ModelOptimizationError(
            "candidate_freeze_invalid",
            "candidate freeze must be a JSON object",
        )
    payload = dict(freeze)
    if payload.get("schema_version") != ROUND2_CANDIDATE_FREEZE_SCHEMA:
        raise ModelOptimizationError(
            "candidate_freeze_schema_mismatch",
            "unexpected candidate freeze schema",
        )
    declared_digest = str(payload.get("freeze_digest") or "")
    actual_digest = candidate_freeze_digest(payload)
    if declared_digest != actual_digest:
        raise ModelOptimizationError(
            "candidate_freeze_digest_mismatch",
            "candidate freeze contents do not match freeze_digest",
        )

    required_flags = {
        "candidate_snapshot": True,
        "release_manifest": False,
        "official": False,
        "release_ready": False,
        "holdout_evaluated_before_freeze": False,
        "production_applied": False,
    }
    for key, expected in required_flags.items():
        if payload.get(key) is not expected:
            raise ModelOptimizationError(
                "candidate_freeze_flag_invalid",
                f"candidate freeze flag {key!r} must be {expected!r}",
            )
    if payload.get("candidate_id") != ROUND2_CANDIDATE_ID:
        raise ModelOptimizationError(
            "candidate_freeze_identity_mismatch",
            "candidate_id is not the frozen round-2 candidate",
        )

    rule = payload.get("rule")
    if not isinstance(rule, Mapping):
        raise ModelOptimizationError(
            "candidate_freeze_rule_missing",
            "candidate freeze requires a rule object",
        )
    if rule.get("name") != ROUND2_RULE_NAME:
        raise ModelOptimizationError(
            "candidate_freeze_rule_mismatch",
            "candidate rule name does not match the round-2 rule",
        )
    if _require_finite_number(rule.get("threshold"), "rule.threshold") != (
        ROUND2_RULE_THRESHOLD
    ):
        raise ModelOptimizationError(
            "candidate_freeze_rule_mismatch",
            "candidate rule threshold does not match the round-2 rule",
        )
    if rule.get("default_enabled") is not False:
        raise ModelOptimizationError(
            "candidate_freeze_rule_default_invalid",
            "the candidate rule must remain disabled by default",
        )

    gate_policy = payload.get("gate_policy")
    if not isinstance(gate_policy, Mapping):
        raise ModelOptimizationError(
            "candidate_freeze_gate_policy_missing",
            "candidate freeze requires gate_policy",
        )
    for metric in (
        "exact_k_rate",
        "mean_abs_error",
        "within_1_rate",
        "panel_lr05",
        "curve_weighted_lr05",
        "mean_matched_iou",
        "execution_error_rate",
        "fallback_rate",
        "review_required_rate",
        "latency_p95_seconds",
    ):
        rule_value = gate_policy.get(metric)
        if not isinstance(rule_value, Mapping):
            raise ModelOptimizationError(
                "candidate_freeze_gate_policy_invalid",
                f"gate_policy.{metric} must be an object",
            )
        for key, value in rule_value.items():
            if key == "direction":
                if value not in {"maximize", "minimize"}:
                    raise ModelOptimizationError(
                        "candidate_freeze_gate_policy_invalid",
                        f"gate_policy.{metric}.direction is invalid",
                    )
            elif key == "strict":
                if not isinstance(value, bool):
                    raise ModelOptimizationError(
                        "candidate_freeze_gate_policy_invalid",
                        f"gate_policy.{metric}.strict must be boolean",
                    )
            else:
                _require_finite_number(
                    value,
                    f"gate_policy.{metric}.{key}",
                )
    paired = gate_policy.get("paired_exact_count")
    if not isinstance(paired, Mapping):
        raise ModelOptimizationError(
            "candidate_freeze_gate_policy_invalid",
            "gate_policy.paired_exact_count must be an object",
        )
    _require_finite_number(
        paired.get("max_regressions"),
        "gate_policy.paired_exact_count.max_regressions",
    )
    if paired.get("require_regressions_lt_fixes") is not True:
        raise ModelOptimizationError(
            "candidate_freeze_gate_policy_invalid",
            "paired exact-count regressions must be lower than fixes",
        )
    return payload


def reference_report_summary(
    report: Mapping[str, Any],
    *,
    kind: str,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Extract the stable evidence summary stored in a candidate freeze."""
    if kind == "round2_baseline_report":
        metrics = report.get("metrics")
        if not isinstance(metrics, Mapping):
            raise ModelOptimizationError(
                "reference_report_invalid",
                "round-2 baseline report is missing metrics",
            )
        return {
            "metrics": {
                key: metrics.get(key)
                for key in REFERENCE_REPORT_METRICS
            },
            "execution_rules": list(
                (report.get("protocol") or {}).get("experimental_rules") or []
            ),
        }
    if kind == "round2_span_filter_report":
        selected = float(threshold if threshold is not None else ROUND2_RULE_THRESHOLD)
        rows = report.get("threshold_results")
        if not isinstance(rows, list):
            raise ModelOptimizationError(
                "reference_report_invalid",
                "span-filter report is missing threshold_results",
            )
        match = next(
            (
                row for row in rows
                if isinstance(row, Mapping)
                and abs(float(row.get("threshold") or -1.0) - selected) < 1e-9
            ),
            None,
        )
        if match is None:
            raise ModelOptimizationError(
                "reference_report_threshold_missing",
                f"span-filter report is missing threshold {selected}",
            )
        return {
            "threshold": selected,
            "metrics": {
                split: {
                    key: (match.get(split) or {}).get(key)
                    for key in REFERENCE_REPORT_METRICS
                }
                for split in ("train", "validation")
            },
        }
    raise ModelOptimizationError(
        "reference_report_kind_invalid",
        f"unsupported reference report kind: {kind!r}",
    )


def validate_reference_reports(
    entries: Any,
    *,
    freeze: Mapping[str, Any],
    project_root: str | Path,
) -> None:
    """Verify the Train/Validation evidence bound into a candidate freeze."""
    if not isinstance(entries, list) or not entries:
        raise ModelOptimizationError(
            "reference_reports_missing",
            "candidate freeze requires reference_reports",
        )
    root = Path(project_root).resolve()
    frozen_dataset = freeze.get("dataset") or {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ModelOptimizationError(
                "reference_report_invalid",
                "reference report entry must be an object",
            )
        relative = str(entry.get("path") or "")
        path = (root / relative).resolve()
        if not relative or not path.is_relative_to(root) or not path.is_file():
            raise ModelOptimizationError(
                "reference_report_missing",
                f"reference report is missing or escapes the project root: {relative}",
            )
        if sha256_file(path) != entry.get("sha256"):
            raise ModelOptimizationError(
                "reference_report_hash_mismatch",
                f"reference report SHA256 changed: {relative}",
            )
        report = read_json(path)
        summary = reference_report_summary(
            report,
            kind=str(entry.get("kind") or ""),
            threshold=float(entry.get("threshold") or ROUND2_RULE_THRESHOLD),
        )
        if summary != entry.get("summary"):
            raise ModelOptimizationError(
                "reference_report_summary_mismatch",
                f"reference report summary changed: {relative}",
            )
        dataset = report.get("dataset") or {}
        for key in ("digest", "id", "version"):
            if dataset.get(key) != frozen_dataset.get(key):
                raise ModelOptimizationError(
                    "reference_report_dataset_mismatch",
                    f"reference report dataset differs for {relative}: {key}",
                )
        provenance = report.get("provenance") or {}
        expected_pipeline = entry.get("expected_pipeline_source_fingerprint")
        if expected_pipeline is not None and provenance.get(
            "pipeline_source_fingerprint"
        ) != expected_pipeline:
            raise ModelOptimizationError(
                "reference_report_fingerprint_mismatch",
                f"pipeline fingerprint differs for {relative}",
            )
        expected_rules = entry.get("expected_rule_runtime_fingerprint")
        if expected_rules is not None and provenance.get(
            "rule_runtime_fingerprint"
        ) != expected_rules:
            raise ModelOptimizationError(
                "reference_report_fingerprint_mismatch",
                f"rule fingerprint differs for {relative}",
            )
        samples_relative = entry.get("samples_path")
        if samples_relative:
            samples_path = (root / str(samples_relative)).resolve()
            if not samples_path.is_relative_to(root) or not samples_path.is_file():
                raise ModelOptimizationError(
                    "reference_samples_missing",
                    f"reference samples are missing or escape the project root: {samples_relative}",
                )
            if sha256_file(samples_path) != entry.get("samples_sha256"):
                raise ModelOptimizationError(
                    "reference_samples_hash_mismatch",
                    f"reference samples SHA256 changed: {samples_relative}",
                )


def _file_map_digest(paths: Sequence[Path], base: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for path in sorted({item.resolve() for item in paths if item.is_file()}):
        try:
            relative = str(path.relative_to(base.resolve()))
        except ValueError:
            relative = path.name
        files[relative] = sha256_file(path)
    return {
        "file_count": len(files),
        "tree_sha256": stable_sha256(files),
    }


def _resolve_component_path(raw: Any, project_root: Path) -> Path | None:
    if not raw:
        return None
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def runtime_component_fingerprints(
    cfg: Mapping[str, Any],
    project_root: str | Path,
) -> dict[str, Any]:
    """Fingerprint external code and inference assets that affect extraction."""
    root = Path(project_root).resolve()
    result: dict[str, Any] = {}

    repo_dir = _resolve_component_path(cfg.get("repo_dir"), root)
    if repo_dir is None or not repo_dir.is_dir():
        result["external_matcurvs_repo"] = {"present": False}
    else:
        candidates: list[Path] = []
        for folder, pattern in (("src", "*.py"), ("scripts", "*.py")):
            base = repo_dir / folder
            if base.is_dir():
                candidates.extend(base.rglob(pattern))
        for pattern in (
            "pyproject.toml",
            "requirements*.txt",
            "configs/*.json",
            "models/*.json",
        ):
            candidates.extend(repo_dir.glob(pattern))
        digest = _file_map_digest(candidates, repo_dir)
        result["external_matcurvs_repo"] = {
            "present": True,
            **digest,
        }

    plottracer_bin = _resolve_component_path(cfg.get("plottracer_bin"), root)
    if plottracer_bin is None or not plottracer_bin.is_file():
        result["plottracer"] = {"present": False}
    else:
        environment_root = plottracer_bin.parent.parent
        package_files: list[Path] = []
        metadata_files: list[Path] = []
        for package_dir in sorted(
            environment_root.glob("lib/python*/site-packages/plottracer")
        ):
            package_files.extend(
                path for path in package_dir.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )
        for dist_info in sorted(
            environment_root.glob("lib/python*/site-packages/plottracer-*.dist-info")
        ):
            for name in ("METADATA", "RECORD", "WHEEL"):
                metadata = dist_info / name
                if metadata.is_file():
                    metadata_files.append(metadata)
        package_digest = _file_map_digest(
            [plottracer_bin, *package_files, *metadata_files],
            environment_root,
        )
        result["plottracer"] = {
            "present": True,
            **package_digest,
        }

    paddle_home = _resolve_component_path(cfg.get("paddle_ocr_cache_home"), root)
    paddle_models: dict[str, Any] = {}
    for role, key in (
        ("det", "paddle_ocr_det_model"),
        ("rec", "paddle_ocr_rec_model"),
    ):
        model_name = str(cfg.get(key) or "")
        model_dir = (
            paddle_home / "official_models" / model_name
            if paddle_home is not None and model_name
            else None
        )
        if model_dir is None or not model_dir.is_dir():
            paddle_models[role] = {
                "present": False,
                "model_name": model_name or None,
            }
            continue
        files = [
            path for path in model_dir.rglob("*")
            if path.is_file()
            and ".ipynb_checkpoints" not in path.parts
        ]
        paddle_models[role] = {
            "present": True,
            "model_name": model_name,
            "files_sha256": {
                str(path.relative_to(model_dir.resolve())): sha256_file(path)
                for path in sorted(files)
                if path.is_file()
            },
        }
    result["paddle_ocr_models"] = paddle_models
    return result


def _record_map(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for record in records:
        sample_id = str(record.get("sample_id") or "")
        if not sample_id:
            raise ModelOptimizationError(
                "holdout_record_invalid",
                "holdout sample record is missing sample_id",
            )
        if sample_id in result:
            raise ModelOptimizationError(
                "holdout_record_duplicate",
                f"duplicate holdout sample record: {sample_id}",
            )
        result[sample_id] = record
    return result


def _is_exact(record: Mapping[str, Any]) -> bool:
    if bool(record.get("execution_error")):
        return False
    truth = record.get("n_gt")
    prediction = record.get("n_pred")
    try:
        return int(truth) == int(prediction)
    except (TypeError, ValueError):
        return False


def paired_exact_count_audit(
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure exact-count fixes and regressions on the same Holdout panels."""
    baseline = _record_map(baseline_records)
    candidate = _record_map(candidate_records)
    if not baseline or set(baseline) != set(candidate):
        raise ModelOptimizationError(
            "holdout_panel_set_mismatch",
            "baseline and candidate must evaluate the same Holdout panels",
        )
    fixes = []
    regressions = []
    unchanged_exact = 0
    unchanged_non_exact = 0
    for sample_id in sorted(baseline):
        before = _is_exact(baseline[sample_id])
        after = _is_exact(candidate[sample_id])
        if before and after:
            unchanged_exact += 1
        elif not before and not after:
            unchanged_non_exact += 1
        elif after:
            fixes.append(sample_id)
        else:
            regressions.append(sample_id)
    return {
        "panels_compared": len(baseline),
        "fixes": len(fixes),
        "regressions": len(regressions),
        "unchanged_exact": unchanged_exact,
        "unchanged_non_exact": unchanged_non_exact,
        "net_exact_panel_change": len(fixes) - len(regressions),
        "fix_sample_ids": fixes,
        "regression_sample_ids": regressions,
    }


def _canonical_model_fingerprints(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    result = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        result.append({
            "role": str(row.get("role") or ""),
            "present": bool(row.get("present")),
            "shares_sha256": row.get("shares_sha256"),
            "size_bytes": row.get("size_bytes"),
        })
    return sorted(result, key=lambda item: item["role"])


def _same_run_context(
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    freeze: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    baseline_dataset = baseline_report.get("dataset") or {}
    candidate_dataset = candidate_report.get("dataset") or {}
    for key in (
        "id",
        "version",
        "digest",
        "sample_manifest_sha256",
        "split",
    ):
        if baseline_dataset.get(key) != candidate_dataset.get(key):
            errors.append(f"dataset.{key}_mismatch")
    if baseline_dataset.get("split") != "holdout":
        errors.append("dataset.split_not_holdout")
    frozen_dataset = freeze.get("dataset") or {}
    for key in ("id", "version", "digest", "sample_manifest_sha256"):
        if candidate_dataset.get(key) != frozen_dataset.get(key):
            errors.append(f"frozen_dataset.{key}_mismatch")

    baseline_batch = baseline_report.get("batch") or {}
    candidate_batch = candidate_report.get("batch") or {}
    for key in ("batch_digest", "panel_count", "curve_count", "paper_count"):
        if baseline_batch.get(key) != candidate_batch.get(key):
            errors.append(f"batch.{key}_mismatch")
    if baseline_batch.get("batch_digest") != (freeze.get("dataset") or {}).get(
        "holdout_batch_digest"
    ):
        # The batch digest is also recorded directly by the gate script.  A
        # missing optional freeze field is not an error; a present mismatch is.
        if "holdout_batch_digest" in (freeze.get("dataset") or {}):
            errors.append("frozen_dataset.holdout_batch_digest_mismatch")

    baseline_provenance = baseline_report.get("provenance") or {}
    candidate_provenance = candidate_report.get("provenance") or {}
    for key in ("pipeline_source_fingerprint", "config_sha256"):
        if baseline_provenance.get(key) != candidate_provenance.get(key):
            errors.append(f"provenance.{key}_mismatch")
    if _canonical_model_fingerprints(
        baseline_provenance.get("model_fingerprints")
    ) != _canonical_model_fingerprints(
        candidate_provenance.get("model_fingerprints")
    ):
        errors.append("provenance.model_fingerprints_mismatch")

    baseline_rules = list((baseline_report.get("protocol") or {}).get("experimental_rules") or [])
    candidate_rules = list((candidate_report.get("protocol") or {}).get("experimental_rules") or [])
    if baseline_rules:
        errors.append("baseline_experimental_rules_not_empty")
    if candidate_rules != [ROUND2_RULE_NAME]:
        errors.append("candidate_experimental_rules_mismatch")

    source_fingerprints = freeze.get("source_fingerprints") or {}
    if candidate_provenance.get("pipeline_source_fingerprint") != source_fingerprints.get(
        "pipeline_source_fingerprint"
    ):
        errors.append("frozen_pipeline_source_fingerprint_mismatch")
    if baseline_provenance.get("rule_runtime_fingerprint") != source_fingerprints.get(
        "rule_runtime_fingerprint_default"
    ):
        errors.append("baseline_rule_runtime_fingerprint_mismatch")
    if candidate_provenance.get("rule_runtime_fingerprint") != source_fingerprints.get(
        "rule_runtime_fingerprint_candidate"
    ):
        errors.append("candidate_rule_runtime_fingerprint_mismatch")
    if candidate_provenance.get("config_sha256") != freeze.get("config_sha256"):
        errors.append("frozen_config_sha256_mismatch")
    if _canonical_model_fingerprints(
        candidate_provenance.get("model_fingerprints")
    ) != _canonical_model_fingerprints(freeze.get("model_fingerprints")):
        errors.append("frozen_model_fingerprints_mismatch")
    return errors


def _filter_audit(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    filtered_panels = 0
    rule_rejected_curves = 0
    for record in records:
        audit = record.get("curve_fragment_filter")
        if not isinstance(audit, Mapping):
            continue
        rejected = audit.get("rejected") or []
        count = sum(
            isinstance(item, Mapping)
            and item.get("experimental_rule") == ROUND2_RULE_NAME
            for item in rejected
        )
        if count:
            filtered_panels += 1
            rule_rejected_curves += count
    return {
        "filtered_panels": filtered_panels,
        "rule_rejected_curves": rule_rejected_curves,
    }


def _finite_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    raw = report.get("metrics") or {}
    required = (
        "exact_k_rate",
        "mean_abs_error",
        "within_1_rate",
        "panel_lr05",
        "curve_weighted_lr05",
        "mean_matched_iou",
        "execution_error_rate",
        "fallback_rate",
        "review_required_rate",
        "latency_p95_seconds",
    )
    result: dict[str, float] = {}
    for key in required:
        result[key] = _require_finite_number(raw.get(key), f"metrics.{key}")
    return result


def _record_completeness_errors(
    report: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    arm: str,
) -> list[str]:
    batch_count = (report.get("batch") or {}).get("panel_count")
    metric_count = (report.get("metrics") or {}).get("panels")
    view_count = (
        (report.get("dataset") or {}).get("usage_view_counts") or {}
    ).get("panels")
    provenance = report.get("provenance") or {}
    expected_values = {
        "batch.panel_count": batch_count,
        "metrics.panels": metric_count,
        "dataset.usage_view_counts.panels": view_count,
        "provenance.completed_panels": provenance.get("completed_panels"),
        "provenance.planned_panels": provenance.get("planned_panels"),
    }
    errors = []
    for name, value in expected_values.items():
        if value is None or int(value) != len(records):
            errors.append(f"{arm}.{name}_record_count_mismatch")
    return errors


def assess_holdout_gate(
    *,
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the precommitted gate policy; this never changes production."""
    frozen = validate_candidate_freeze(freeze)
    context_errors = _same_run_context(baseline_report, candidate_report, frozen)
    context_errors.extend(
        _record_completeness_errors(baseline_report, baseline_records, arm="baseline")
    )
    context_errors.extend(
        _record_completeness_errors(candidate_report, candidate_records, arm="candidate")
    )
    paired = paired_exact_count_audit(baseline_records, candidate_records)
    baseline_metrics = _finite_metrics(baseline_report)
    candidate_metrics = _finite_metrics(candidate_report)
    policy = frozen["gate_policy"]
    checks: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, Any]] = []

    def record_check(
        name: str,
        passed: bool,
        baseline_value: Any,
        candidate_value: Any,
        requirement: str,
    ) -> None:
        checks[name] = {
            "passed": bool(passed),
            "baseline": baseline_value,
            "candidate": candidate_value,
            "requirement": requirement,
        }
        if not passed:
            violations.append({"check": name, "requirement": requirement})

    exact_rule = policy["exact_k_rate"]
    exact_gain = candidate_metrics["exact_k_rate"] - baseline_metrics["exact_k_rate"]
    exact_min = float(exact_rule.get("min_gain", 0.0))
    exact_ok = exact_gain + 1e-12 >= exact_min
    if exact_rule.get("strict") and exact_gain <= 0:
        exact_ok = False
    record_check(
        "exact_k_rate",
        exact_ok,
        baseline_metrics["exact_k_rate"],
        candidate_metrics["exact_k_rate"],
        f"gain >= {exact_min:.6g}" + (" and strictly > 0" if exact_rule.get("strict") else ""),
    )

    mae_rule = policy["mean_abs_error"]
    mae_reduction = baseline_metrics["mean_abs_error"] - candidate_metrics["mean_abs_error"]
    mae_min = float(mae_rule.get("min_reduction", 0.0))
    mae_ok = mae_reduction + 1e-12 >= mae_min
    if mae_rule.get("strict") and mae_reduction <= 0:
        mae_ok = False
    record_check(
        "mean_abs_error",
        mae_ok,
        baseline_metrics["mean_abs_error"],
        candidate_metrics["mean_abs_error"],
        f"reduction >= {mae_min:.6g}" + (" and strictly > 0" if mae_rule.get("strict") else ""),
    )

    for name in (
        "within_1_rate",
        "panel_lr05",
        "curve_weighted_lr05",
        "mean_matched_iou",
    ):
        max_drop = float(policy[name].get("max_drop", 0.0))
        change = candidate_metrics[name] - baseline_metrics[name]
        record_check(
            name,
            change + 1e-12 >= -max_drop,
            baseline_metrics[name],
            candidate_metrics[name],
            f"drop <= {max_drop:.6g}",
        )

    for name in (
        "execution_error_rate",
        "fallback_rate",
        "review_required_rate",
    ):
        max_increase = float(policy[name].get("max_increase", 0.0))
        change = candidate_metrics[name] - baseline_metrics[name]
        record_check(
            name,
            change <= max_increase + 1e-12,
            baseline_metrics[name],
            candidate_metrics[name],
            f"increase <= {max_increase:.6g}",
        )

    max_relative_increase = float(
        policy["latency_p95_seconds"].get("max_relative_increase", 0.0)
    )
    baseline_p95 = baseline_metrics["latency_p95_seconds"]
    candidate_p95 = candidate_metrics["latency_p95_seconds"]
    if baseline_p95 > 0:
        relative_increase = (candidate_p95 / baseline_p95) - 1.0
        latency_ok = relative_increase <= max_relative_increase + 1e-12
    else:
        relative_increase = 0.0 if candidate_p95 == 0 else math.inf
        latency_ok = candidate_p95 == 0
    record_check(
        "latency_p95_seconds",
        latency_ok,
        baseline_p95,
        candidate_p95,
        f"relative increase <= {max_relative_increase:.6g}",
    )
    checks["latency_p95_seconds"]["relative_increase"] = relative_increase

    paired_rule = policy["paired_exact_count"]
    max_regressions = int(paired_rule["max_regressions"])
    paired_ok = paired["regressions"] <= max_regressions
    if paired_rule.get("require_regressions_lt_fixes"):
        paired_ok = paired_ok and paired["regressions"] < paired["fixes"]
    record_check(
        "paired_exact_count",
        paired_ok,
        {"fixes": paired["fixes"], "regressions": paired["regressions"]},
        {"fixes": paired["fixes"], "regressions": paired["regressions"]},
        f"regressions <= {max_regressions} and regressions < fixes",
    )

    context_ok = not context_errors
    checks["same_run_context"] = {
        "passed": context_ok,
        "errors": context_errors,
        "requirement": "identical dataset, code, config and model context",
    }
    if not context_ok:
        violations.extend(
            {"check": "same_run_context", "requirement": error}
            for error in context_errors
        )

    passed = context_ok and not violations
    deltas = {
        key: round(candidate_metrics[key] - baseline_metrics[key], 6)
        for key in baseline_metrics
    }
    baseline_filter_audit = _filter_audit(baseline_records)
    candidate_filter_audit = _filter_audit(candidate_records)
    if baseline_filter_audit["rule_rejected_curves"] != 0:
        checks["baseline_rule_isolation"] = {
            "passed": False,
            "errors": ["baseline contains candidate-rule rejections"],
            "requirement": "baseline must not apply the candidate rule",
        }
        violations.append({
            "check": "baseline_rule_isolation",
            "requirement": "baseline must not apply the candidate rule",
        })
        passed = False
    else:
        checks["baseline_rule_isolation"] = {
            "passed": True,
            "errors": [],
            "requirement": "baseline must not apply the candidate rule",
        }

    return {
        "schema_version": ROUND2_HOLDOUT_GATE_SCHEMA,
        "created_at": utc_now_iso(),
        "candidate_id": frozen["candidate_id"],
        "freeze_digest": frozen["freeze_digest"],
        "protocol": {
            "split": "holdout",
            "locked": True,
            "tuning_allowed": False,
            "one_shot": True,
            "baseline_experimental_rules": [],
            "candidate_experimental_rules": [ROUND2_RULE_NAME],
        },
        "metrics": {
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "delta": deltas,
        },
        "paired_exact_count": paired,
        "filter_audit": {
            "baseline": baseline_filter_audit,
            "candidate": candidate_filter_audit,
        },
        "checks": checks,
        "violations": violations,
        "passed": passed,
        "decision": "candidate_passed_gate" if passed else "retain_baseline",
        "production": {
            "production_applied": False,
            "production_default_changed": False,
            "release_ready": False,
            "release_manifest_created": False,
        },
    }
