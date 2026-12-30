"""Immutable model experiment records for traceable weight versions."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import (
    DATASET_USAGE_SNAPSHOT_SCHEMA,
    MODEL_EXPERIMENT_RECORD_SCHEMA,
    SYNTHETIC_USAGE_SNAPSHOT_SCHEMA,
    ModelOptimizationError,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _required_text(value: Any, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ModelOptimizationError(
            "experiment_record_field_missing",
            f"required field is empty: {field}",
        )
    return text


def _is_sha256(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelOptimizationError(
            "experiment_snapshot_count_invalid",
            f"{field} must be a non-negative integer",
        )
    return value


def _verified_snapshot(
    snapshot: Mapping[str, Any],
    *,
    label: str,
    allow_missing_digest: bool = False,
) -> dict[str, Any]:
    """Return a copy whose self-digest is verified, never merely trusted."""
    if not isinstance(snapshot, Mapping):
        raise ModelOptimizationError(
            "experiment_snapshot_invalid",
            f"{label} must be an object",
        )
    result = dict(snapshot)
    core = {key: value for key, value in result.items() if key != "snapshot_digest"}
    declared = str(result.get("snapshot_digest") or "").strip()
    computed = stable_sha256(core)
    if not declared:
        if not allow_missing_digest:
            raise ModelOptimizationError(
                "experiment_snapshot_digest_missing",
                f"{label} is missing snapshot_digest",
            )
        result["snapshot_digest"] = computed
    elif declared != computed:
        raise ModelOptimizationError(
            "experiment_snapshot_digest_mismatch",
            f"{label} snapshot_digest does not match its contents",
        )
    return result


def _validate_snapshot_component_files(component: Mapping[str, Any]) -> None:
    """Verify immutable source files when their recorded paths are available."""
    dataset_dir = Path(str(component.get("dataset_dir") or ""))
    manifest = dataset_dir / "dataset_manifest.json"
    rows = dataset_dir / "manifest.jsonl"
    if manifest.is_file() and sha256_file(manifest) != component.get("dataset_manifest_sha256"):
        raise ModelOptimizationError(
            "experiment_synthetic_manifest_hash_mismatch",
            f"synthetic dataset manifest changed: {manifest}",
        )
    if rows.is_file() and sha256_file(rows) != component.get("manifest_sha256"):
        raise ModelOptimizationError(
            "experiment_synthetic_manifest_hash_mismatch",
            f"synthetic sample manifest changed: {rows}",
        )
    if manifest.is_file():
        try:
            payload = read_json(manifest)
        except (OSError, ValueError) as exc:
            raise ModelOptimizationError(
                "experiment_synthetic_manifest_invalid",
                f"cannot parse synthetic dataset manifest: {manifest}",
            ) from exc
        if str(payload.get("dataset_digest") or "") != component.get("dataset_digest"):
            raise ModelOptimizationError(
                "experiment_synthetic_dataset_digest_mismatch",
                f"synthetic dataset digest changed: {manifest}",
            )


def _validate_synthetic_usage_snapshot(
    snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    verified = _verified_snapshot(snapshot, label="synthetic_usage_snapshot")
    if verified.get("schema_version") != SYNTHETIC_USAGE_SNAPSHOT_SCHEMA:
        raise ModelOptimizationError(
            "experiment_synthetic_snapshot_schema_mismatch",
            "unsupported synthetic usage snapshot schema",
        )
    components = verified.get("components")
    if not isinstance(components, list) or not components:
        raise ModelOptimizationError(
            "experiment_synthetic_snapshot_components_invalid",
            "synthetic usage snapshot must contain at least one component",
        )
    available_total = 0
    selected_total = 0
    seen_dirs: set[str] = set()
    for index, raw in enumerate(components, start=1):
        if not isinstance(raw, Mapping):
            raise ModelOptimizationError(
                "experiment_synthetic_snapshot_components_invalid",
                f"component {index} must be an object",
            )
        dataset_dir = _required_text(
            raw.get("dataset_dir"),
            f"synthetic_usage_snapshot.components[{index}].dataset_dir",
        )
        if dataset_dir in seen_dirs:
            raise ModelOptimizationError(
                "experiment_synthetic_snapshot_component_duplicate",
                f"duplicate synthetic dataset directory: {dataset_dir}",
            )
        seen_dirs.add(dataset_dir)
        for field in ("dataset_digest", "dataset_manifest_sha256", "manifest_sha256"):
            if not _is_sha256(raw.get(field)):
                raise ModelOptimizationError(
                    "experiment_synthetic_snapshot_digest_invalid",
                    f"component {index} has an invalid {field}",
                )
        available_raw = (
            raw.get("available_samples")
            if raw.get("available_samples") is not None
            else raw.get("available_foreground_samples")
        )
        available = _non_negative_int(
            available_raw,
            f"synthetic_usage_snapshot.components[{index}].available_samples",
        )
        selected = _non_negative_int(
            raw.get("selected_samples"),
            f"synthetic_usage_snapshot.components[{index}].selected_samples",
        )
        if selected > available:
            raise ModelOptimizationError(
                "experiment_synthetic_snapshot_count_invalid",
                f"component {index} selects more samples than are available",
            )
        _validate_snapshot_component_files(raw)
        available_total += available
        selected_total += selected

    declared_available_raw = (
        verified.get("available_samples")
        if verified.get("available_samples") is not None
        else verified.get("available_foreground_samples")
    )
    declared_available = _non_negative_int(
        declared_available_raw,
        "synthetic_usage_snapshot.available_samples",
    )
    declared_selected = _non_negative_int(
        verified.get("selected_samples"),
        "synthetic_usage_snapshot.selected_samples",
    )
    requested_limit = _non_negative_int(
        verified.get("requested_limit"),
        "synthetic_usage_snapshot.requested_limit",
    )
    if declared_available != available_total or declared_selected != selected_total:
        raise ModelOptimizationError(
            "experiment_synthetic_snapshot_count_invalid",
            "synthetic usage snapshot totals do not match component counts",
        )
    if declared_selected > requested_limit:
        raise ModelOptimizationError(
            "experiment_synthetic_snapshot_count_invalid",
            "selected synthetic samples exceed requested_limit",
        )
    scenario_counts = verified.get("selected_scenario_counts")
    if not isinstance(scenario_counts, Mapping):
        raise ModelOptimizationError(
            "experiment_synthetic_snapshot_scenario_invalid",
            "selected_scenario_counts must be an object",
        )
    scenario_total = 0
    for scenario, count in scenario_counts.items():
        if not str(scenario).strip():
            raise ModelOptimizationError(
                "experiment_synthetic_snapshot_scenario_invalid",
                "scenario names must be non-empty",
            )
        scenario_total += _non_negative_int(
            count,
            f"synthetic_usage_snapshot.selected_scenario_counts[{scenario}]",
        )
    if scenario_total != declared_selected:
        raise ModelOptimizationError(
            "experiment_synthetic_snapshot_scenario_invalid",
            "selected scenario counts do not sum to selected_samples",
        )
    if not _is_sha256(verified.get("selected_sample_ids_sha256")):
        raise ModelOptimizationError(
            "experiment_synthetic_snapshot_digest_invalid",
            "selected_sample_ids_sha256 must be a SHA-256 digest",
        )
    return verified


def _validate_dataset_usage_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    verified = _verified_snapshot(
        snapshot,
        label="dataset_usage_snapshot",
        allow_missing_digest=True,
    )
    if verified.get("schema_version") != DATASET_USAGE_SNAPSHOT_SCHEMA:
        raise ModelOptimizationError(
            "experiment_snapshot_schema_mismatch",
            "unsupported dataset usage snapshot schema",
        )
    for field in ("dataset_digest", "sample_manifest_sha256"):
        if not _is_sha256(verified.get(field)):
            raise ModelOptimizationError(
                "experiment_snapshot_digest_invalid",
                f"dataset_usage_snapshot.{field} must be a SHA-256 digest",
            )
    requested_splits = verified.get("requested_splits") or []
    if not isinstance(requested_splits, list) or "holdout" in requested_splits:
        raise ModelOptimizationError(
            "experiment_training_snapshot_contains_holdout",
            "training usage snapshot must never include Holdout",
        )
    included_counts = verified.get("included_sample_counts_by_split") or {}
    if not isinstance(included_counts, Mapping) or set(included_counts) - {"train", "val"}:
        raise ModelOptimizationError(
            "experiment_training_snapshot_contains_holdout",
            "training usage counts must contain only Train and Validation",
        )
    return verified


def build_experiment_record(
    *,
    experiment_id: str,
    task: str,
    model_id: str,
    model_config: Mapping[str, Any],
    training_script: str,
    training_command: str,
    dataset_usage_snapshot: Mapping[str, Any],
    synthetic_usage_snapshot: Mapping[str, Any] | None = None,
    evaluation_report: Mapping[str, Any],
    promotion_decision: Mapping[str, Any],
    checkpoint: str | Path,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Create one self-verifying experiment record."""
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise ModelOptimizationError(
            "experiment_checkpoint_missing",
            f"missing checkpoint: {checkpoint_path}",
        )
    timestamp = created_at or utc_now_iso()
    training_snapshot = _validate_dataset_usage_snapshot(dataset_usage_snapshot)
    if training_snapshot.get("task") != task:
        raise ModelOptimizationError(
            "experiment_dataset_task_mismatch",
            "training snapshot task differs from experiment task",
        )
    dataset_digest = _required_text(
        training_snapshot.get("dataset_digest"),
        "dataset_usage_snapshot.dataset_digest",
    )
    training_manifest_sha256 = _required_text(
        training_snapshot.get("sample_manifest_sha256"),
        "dataset_usage_snapshot.sample_manifest_sha256",
    )
    report_dataset = evaluation_report.get("dataset") or {}
    if not isinstance(report_dataset, Mapping):
        raise ModelOptimizationError(
            "experiment_evaluation_invalid",
            "evaluation report dataset must be an object",
        )
    if report_dataset.get("split") != "holdout":
        raise ModelOptimizationError(
            "experiment_evaluation_not_holdout",
            "experiment registration requires a locked Holdout evaluation",
        )
    if report_dataset.get("locked") is not True or report_dataset.get("tuning_allowed") is not False:
        raise ModelOptimizationError(
            "experiment_holdout_not_locked",
            "experiment evaluation must use a locked, non-tuning Holdout",
        )
    if report_dataset.get("manifest_sha256") != training_manifest_sha256:
        raise ModelOptimizationError(
            "experiment_dataset_manifest_mismatch",
            "training snapshot and Holdout report use different sample manifests",
        )
    if (
        report_dataset.get("id") != training_snapshot.get("dataset_id")
        or report_dataset.get("version") != training_snapshot.get("dataset_version")
    ):
        raise ModelOptimizationError(
            "experiment_dataset_version_mismatch",
            "training snapshot and Holdout report use different dataset versions",
        )
    promotion_digest = _required_text(
        promotion_decision.get("decision_digest"),
        "promotion_decision.decision_digest",
    )
    promotion_core = dict(promotion_decision)
    promotion_core.pop("decision_digest", None)
    if stable_sha256(promotion_core) != promotion_digest:
        raise ModelOptimizationError(
            "experiment_promotion_digest_mismatch",
            "promotion decision digest does not match its contents",
        )
    if promotion_decision.get("task") != task:
        raise ModelOptimizationError(
            "experiment_promotion_task_mismatch",
            "promotion decision task differs from experiment task",
        )
    if promotion_decision.get("candidate_evaluation_id") != evaluation_report.get("evaluation_id"):
        raise ModelOptimizationError(
            "experiment_promotion_evaluation_mismatch",
            "promotion decision does not refer to this evaluation report",
        )
    decision = promotion_decision.get("decision")
    promoted = bool(promotion_decision.get("production_promoted"))
    if decision not in {"promote_candidate", "retain_baseline"}:
        raise ModelOptimizationError(
            "experiment_promotion_decision_invalid",
            f"unsupported promotion decision: {decision!r}",
        )
    if promoted != (decision == "promote_candidate"):
        raise ModelOptimizationError(
            "experiment_promotion_state_inconsistent",
            "promotion decision and production flag are inconsistent",
        )
    if bool(promotion_decision.get("passed")) != promoted:
        raise ModelOptimizationError(
            "experiment_promotion_state_inconsistent",
            "promotion passed flag and production flag are inconsistent",
        )
    snapshot_digest = str(training_snapshot["snapshot_digest"])
    verified_synthetic = (
        _validate_synthetic_usage_snapshot(synthetic_usage_snapshot)
        if synthetic_usage_snapshot is not None
        else None
    )
    if (
        verified_synthetic is not None
        and verified_synthetic.get("task") not in (None, task)
    ):
        raise ModelOptimizationError(
            "experiment_synthetic_task_mismatch",
            "synthetic usage snapshot task differs from experiment task",
        )
    task_report = (evaluation_report.get("tasks") or {}).get(task) or {}
    metrics = dict(task_report.get("metrics") or {})
    core: dict[str, Any] = {
        "schema_version": MODEL_EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": _required_text(experiment_id, "experiment_id"),
        "task": _required_text(task, "task"),
        "model_id": _required_text(model_id, "model_id"),
        "created_at": timestamp,
        "model_config": dict(model_config),
        "training": {
            "script": _required_text(training_script, "training_script"),
            "command": _required_text(training_command, "training_command"),
            "dataset_usage_snapshot": training_snapshot,
            "synthetic_usage_snapshot": verified_synthetic,
            "synthetic_usage_snapshot_digest": (
                verified_synthetic["snapshot_digest"] if verified_synthetic else None
            ),
        },
        "dataset": {
            "dataset_id": training_snapshot.get("dataset_id"),
            "dataset_version": training_snapshot.get("dataset_version"),
            "dataset_digest": dataset_digest,
            "usage_snapshot_digest": snapshot_digest,
            "synthetic_usage_snapshot_digest": (
                verified_synthetic["snapshot_digest"] if verified_synthetic else None
            ),
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
        },
        "evaluation": {
            "evaluation_id": evaluation_report.get("evaluation_id"),
            "report_schema_version": evaluation_report.get("schema_version"),
            "split": report_dataset.get("split"),
            "locked": report_dataset.get("locked"),
            "tuning_allowed": report_dataset.get("tuning_allowed"),
            "manifest_sha256": report_dataset.get("manifest_sha256"),
            "dataset_id": report_dataset.get("id"),
            "dataset_version": report_dataset.get("version"),
            "settings": dict(evaluation_report.get("settings") or {}),
            "metrics": metrics,
            "hard_subsets": task_report.get("hard_subsets") or {},
            "performance": dict(evaluation_report.get("performance") or {}),
        },
        "promotion": {
            "decision": decision,
            "passed": bool(promotion_decision.get("passed")),
            "production_promoted": promoted,
            "decision_digest": promotion_digest,
            "policy_digest": promotion_decision.get("policy_digest"),
            "candidate_evaluation_id": promotion_decision.get("candidate_evaluation_id"),
            "baseline_evaluation_id": promotion_decision.get("baseline_evaluation_id"),
            "checks": dict(promotion_decision.get("checks") or {}),
            "reasons": list(promotion_decision.get("reasons") or []),
        },
    }
    return {**core, "record_digest": stable_sha256(core)}


def validate_experiment_record(record: Mapping[str, Any]) -> None:
    if record.get("schema_version") != MODEL_EXPERIMENT_RECORD_SCHEMA:
        raise ModelOptimizationError(
            "experiment_record_schema_mismatch",
            "unexpected experiment record schema",
        )
    required = ("experiment_id", "task", "model_id", "checkpoint", "evaluation", "promotion")
    missing = [key for key in required if not record.get(key)]
    if missing:
        raise ModelOptimizationError(
            "experiment_record_incomplete",
            "missing fields: " + ", ".join(missing),
        )
    core = dict(record)
    digest = core.pop("record_digest", None)
    if digest != stable_sha256(core):
        raise ModelOptimizationError(
            "experiment_record_digest_mismatch",
            "experiment record digest does not match its contents",
        )
    evaluation = record.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ModelOptimizationError(
            "experiment_evaluation_invalid",
            "experiment evaluation must be an object",
        )
    if evaluation.get("split") != "holdout" or evaluation.get("locked") is not True or evaluation.get("tuning_allowed") is not False:
        raise ModelOptimizationError(
            "experiment_evaluation_not_locked_holdout",
            "experiment evaluation must remain a locked, non-tuning Holdout",
        )
    promotion = record.get("promotion")
    if not isinstance(promotion, Mapping):
        raise ModelOptimizationError(
            "experiment_promotion_invalid",
            "experiment promotion must be an object",
        )
    promoted = bool(promotion.get("production_promoted"))
    if promotion.get("decision") not in {"promote_candidate", "retain_baseline"}:
        raise ModelOptimizationError(
            "experiment_promotion_decision_invalid",
            "experiment has an unsupported promotion decision",
        )
    if promoted != (promotion.get("decision") == "promote_candidate"):
        raise ModelOptimizationError(
            "experiment_promotion_state_inconsistent",
            "experiment decision and production flag are inconsistent",
        )
    if bool(promotion.get("passed")) != promoted:
        raise ModelOptimizationError(
            "experiment_promotion_state_inconsistent",
            "experiment passed flag and production flag are inconsistent",
        )
    if promotion.get("candidate_evaluation_id") != evaluation.get("evaluation_id"):
        raise ModelOptimizationError(
            "experiment_promotion_evaluation_mismatch",
            "experiment promotion does not refer to its evaluation",
        )
    training = record.get("training") or {}
    snapshot = training.get("dataset_usage_snapshot") if isinstance(training, Mapping) else None
    if not isinstance(snapshot, Mapping) or snapshot.get("sample_manifest_sha256") != evaluation.get("manifest_sha256"):
        raise ModelOptimizationError(
            "experiment_dataset_manifest_mismatch",
            "experiment training snapshot and Holdout manifest differ",
        )
    checked_snapshot = _validate_dataset_usage_snapshot(snapshot)
    dataset = record.get("dataset") or {}
    if (
        not isinstance(dataset, Mapping)
        or dataset.get("dataset_digest") != checked_snapshot.get("dataset_digest")
        or dataset.get("usage_snapshot_digest") != checked_snapshot.get("snapshot_digest")
    ):
        raise ModelOptimizationError(
            "experiment_snapshot_digest_mismatch",
            "experiment dataset metadata does not match its usage snapshot",
        )
    synthetic = training.get("synthetic_usage_snapshot") if isinstance(training, Mapping) else None
    if synthetic is not None:
        checked_synthetic = _validate_synthetic_usage_snapshot(synthetic)
        if dataset.get("synthetic_usage_snapshot_digest") != checked_synthetic.get("snapshot_digest"):
            raise ModelOptimizationError(
                "experiment_snapshot_digest_mismatch",
                "experiment synthetic snapshot metadata does not match its contents",
            )
    elif isinstance(dataset, Mapping) and dataset.get("synthetic_usage_snapshot_digest") is not None:
        raise ModelOptimizationError(
            "experiment_snapshot_digest_mismatch",
            "experiment records a synthetic digest without the corresponding snapshot",
        )
    checkpoint = record.get("checkpoint") or {}
    path = Path(str(checkpoint.get("path") or ""))
    if path.is_file() and checkpoint.get("sha256") != sha256_file(path):
        raise ModelOptimizationError(
            "experiment_checkpoint_hash_mismatch",
            "checkpoint hash no longer matches the experiment record",
        )


def append_experiment_record(
    registry_path: str | Path,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Append idempotently; an existing experiment ID is immutable."""
    validate_experiment_record(record)
    path = Path(registry_path)
    existing = read_jsonl(path) if path.is_file() else []
    by_id = {str(item.get("experiment_id")): item for item in existing}
    experiment_id = str(record["experiment_id"])
    if experiment_id in by_id:
        if by_id[experiment_id] != dict(record):
            raise ModelOptimizationError(
                "experiment_id_conflict",
                f"experiment {experiment_id!r} already exists with different content",
            )
        return {"ok": True, "appended": False, "experiment_id": experiment_id}
    existing.append(dict(record))
    existing.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("experiment_id") or "")))
    write_jsonl(path, existing)
    return {"ok": True, "appended": True, "experiment_id": experiment_id}


def validate_experiment_registry(path: str | Path) -> dict[str, Any]:
    records = read_jsonl(path)
    seen: set[str] = set()
    errors: list[dict[str, str]] = []
    for index, record in enumerate(records, start=1):
        experiment_id = str(record.get("experiment_id") or "")
        if experiment_id in seen:
            errors.append({
                "code": "duplicate_experiment_id",
                "message": f"row {index}: {experiment_id}",
            })
        seen.add(experiment_id)
        try:
            validate_experiment_record(record)
        except ModelOptimizationError as exc:
            errors.append({
                "code": exc.code,
                "message": f"row {index}: {exc.message}",
            })
    return {
        "ok": not errors,
        "record_count": len(records),
        "failure_count": len(errors),
        "errors": errors,
    }
