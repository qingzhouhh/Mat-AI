"""Stage 10 MatCurvs baseline freeze and model-optimization gate audit.

This module does not train, tune, or promote models.  It freezes the evidence
that defines the current baseline and checks whether every candidate has a
locked Holdout report, an immutable experiment record, and an auditable
promotion decision under the existing policy.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import stable_sha256, write_json
from matcurvs_patch.model_optimization.contracts import (
    MODEL_EXPERIMENT_RECORD_SCHEMA,
    MODEL_PROMOTION_DECISION_SCHEMA,
    SUPPORTED_TASKS,
)
from matcurvs_patch.model_optimization.promotion import load_promotion_policy
from matcurvs_patch.model_optimization.registry import validate_experiment_record


STAGE10_REPORT_SCHEMA = "materials-agent/stage10-acceptance/v1"
BASELINE_MANIFEST_SCHEMA = "materials-agent/stage10-baseline-manifest/v1"
EVALUATION_AUDIT_SCHEMA = "materials-agent/stage10-evaluation-audit/v1"
EXPERIMENT_AUDIT_SCHEMA = "materials-agent/stage10-experiment-audit/v1"
PROMOTION_AUDIT_SCHEMA = "materials-agent/stage10-promotion-audit/v1"

REPORT_FILENAMES = {
    "baseline_manifest": "baseline_manifest.json",
    "evaluation_protocol_audit": "evaluation_protocol_audit.json",
    "experiment_registry_audit": "experiment_registry_audit.json",
    "promotion_decision_audit": "promotion_decision_audit.json",
    "task_coverage": "task_coverage.json",
}

STAGE10_REQUIRED_METRICS: dict[str, tuple[str, ...]] = {
    "foreground": ("iou", "precision", "recall", "f1"),
    "embedding_centerline": (
        "embedding_lr05",
        "embedding_lr06",
        "embedding_lr07",
        "centerline_f1",
    ),
    "curve_tracking": (
        "curve_lr05",
        "curve_lr06",
        "curve_lr07",
        "false_merge_rate",
        "false_split_rate",
        "mean_matched_iou",
    ),
    "curve_count": ("exact_k_rate", "mean_abs_error"),
    "axis_calibration": ("axis_detection_f1", "tick_detection_f1"),
    "ocr": ("cer", "wer"),
    "legend_binding": ("binding_coverage", "binding_accuracy"),
    "evidence_fusion": (
        "top1_accuracy",
        "ndcg",
        "curve_lr05",
        "curve_lr06",
        "curve_lr07",
        "review_rate",
    ),
}

BASELINE_REPORT_FILENAMES: dict[str, str] = {
    "foreground": "foreground_baseline_holdout_v1.json",
    "embedding_centerline": "embedding_baseline_holdout_v1.json",
    "curve_tracking": "tracking_production_baseline_holdout_v1.json",
    "curve_count": "curve_count_deterministic_baseline_holdout_v1.json",
    "axis_calibration": "axis_calibration_baseline_holdout_v1.json",
    "evidence_fusion": "evidence_fusion_availability_holdout_v1.json",
}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > 64 * 1024 * 1024:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _scan_json_documents(root: Path, directories: Sequence[str]) -> list[tuple[Path, dict[str, Any]]]:
    rows: list[tuple[Path, dict[str, Any]]] = []
    seen: set[Path] = set()
    for relative in directories:
        base = root / relative
        if not base.exists():
            continue
        paths = [base] if base.is_file() else sorted(base.rglob("*.json"))
        for path in paths:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            payload = _read_json(path)
            if payload is not None:
                rows.append((path, payload))
    return rows


def _model_baseline(
    root: Path,
    *,
    verify_hashes: bool,
) -> dict[str, Any]:
    manifest_path = root / "deploy" / "model_assets.manifest.json"
    if not manifest_path.is_file():
        return {
            "status": "unavailable",
            "ok": False,
            "manifest": str(manifest_path),
            "reason": "model_manifest_missing",
            "models": [],
        }
    try:
        from matcurvs_patch.runtime.model_registry import ModelRegistry

        registry = ModelRegistry.from_manifest(manifest_path, root=root)
        health = registry.verify_all(profile="project_models", verify_hash=verify_hashes)
    except Exception as exc:
        return {
            "status": "unavailable",
            "ok": False,
            "manifest": str(manifest_path),
            "reason": f"model_verification_failed:{type(exc).__name__}:{exc}",
            "models": [],
        }
    models = []
    for item in health.get("models") or []:
        if not isinstance(item, Mapping):
            continue
        models.append({
            "model_id": item.get("model_id"),
            "status": item.get("status"),
            "relative_path": item.get("relative_path"),
            "expected_sha256": item.get("expected_sha256"),
            "actual_sha256": item.get("actual_sha256"),
            "sha256_verified": bool(item.get("verified")),
            "location": "project_models",
        })
    ok = bool(health.get("ok") and models)
    return {
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "verify_hashes": verify_hashes,
        "models": models,
        "reason": None if ok else "project_model_assets_not_verified",
    }


def _evaluation_report_summary(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    tasks = payload.get("tasks") if isinstance(payload.get("tasks"), Mapping) else {}
    task_rows: dict[str, Any] = {}
    for task_name, raw in tasks.items():
        if not isinstance(raw, Mapping):
            continue
        status = str(raw.get("status") or "unknown")
        metrics = raw.get("metrics") if isinstance(raw.get("metrics"), Mapping) else {}
        required = STAGE10_REQUIRED_METRICS.get(str(task_name), ())
        missing = [name for name in required if not _finite(metrics.get(name))]
        task_rows[str(task_name)] = {
            "status": status,
            "metrics": dict(metrics),
            "stage10_required_metrics_missing": missing,
        }
    dataset = payload.get("dataset") if isinstance(payload.get("dataset"), Mapping) else {}
    settings = payload.get("settings") if isinstance(payload.get("settings"), Mapping) else {}
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "evaluation_id": payload.get("evaluation_id"),
        "dataset": {
            "id": dataset.get("id"),
            "version": dataset.get("version"),
            "split": dataset.get("split"),
            "locked": dataset.get("locked"),
            "tuning_allowed": dataset.get("tuning_allowed"),
            "manifest_sha256": dataset.get("manifest_sha256"),
            "counts": dataset.get("counts"),
        },
        "settings": dict(settings),
        "performance": payload.get("performance") if isinstance(payload.get("performance"), Mapping) else {},
        "tasks": task_rows,
    }


def audit_evaluation_reports(
    root: Path,
    *,
    protocol_path: Path,
) -> dict[str, Any]:
    from scripts.validate_evaluation_report import validate_evaluation_report

    protocol = _read_json(protocol_path)
    if protocol is None:
        return {
            "schema_version": EVALUATION_AUDIT_SCHEMA,
            "generated_at": _now(),
            "status": "unavailable",
            "ok": False,
            "reason": f"evaluation_protocol_missing_or_invalid:{protocol_path}",
            "reports": [],
        }
    docs = _scan_json_documents(root, ("data/model_optimization_pilot", "data/model_optimization"))
    rows: list[dict[str, Any]] = []
    for path, payload in docs:
        if payload.get("schema_version") != "materials-agent/evaluation-report/v1":
            continue
        validation = validate_evaluation_report(payload, protocol)
        summary = _evaluation_report_summary(path, payload)
        incomplete_metrics = [
            f"{task}:{metric}"
            for task, task_row in summary["tasks"].items()
            if task_row["status"] == "evaluated"
            for metric in task_row["stage10_required_metrics_missing"]
        ]
        summary.update({
            "protocol_validation": validation,
            "stage10_metric_contract_ok": not incomplete_metrics,
            "stage10_missing_metrics": incomplete_metrics,
        })
        rows.append(summary)
    invalid = [row for row in rows if not row["protocol_validation"].get("ok")]
    metric_violations = [row for row in rows if not row.get("stage10_metric_contract_ok")]
    if not rows:
        status = "requires_live_dataset"
    elif invalid or metric_violations:
        status = "needs_review"
    else:
        status = "verified"
    return {
        "schema_version": EVALUATION_AUDIT_SCHEMA,
        "generated_at": _now(),
        "status": status,
        "ok": status in {"verified", "requires_live_dataset"},
        "protocol_path": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "report_count": len(rows),
        "invalid_report_count": len(invalid),
        "metric_violation_count": len(metric_violations),
        "reports": rows,
    }


def audit_experiment_records(root: Path) -> dict[str, Any]:
    docs = _scan_json_documents(root, ("data/model_optimization_pilot", "data/model_optimization"))
    records: list[dict[str, Any]] = []
    for path, payload in docs:
        if payload.get("schema_version") != MODEL_EXPERIMENT_RECORD_SCHEMA:
            continue
        try:
            validate_experiment_record(payload)
            validation = {"ok": True, "error": None}
        except Exception as exc:
            validation = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        records.append({
            "path": str(path),
            "sha256": _sha256(path),
            "experiment_id": payload.get("experiment_id"),
            "task": payload.get("task"),
            "model_id": payload.get("model_id"),
            "checkpoint": payload.get("checkpoint"),
            "evaluation_id": (payload.get("evaluation") or {}).get("evaluation_id")
            if isinstance(payload.get("evaluation"), Mapping) else None,
            "validation": validation,
        })
    invalid = [row for row in records if not row["validation"].get("ok")]
    return {
        "schema_version": EXPERIMENT_AUDIT_SCHEMA,
        "generated_at": _now(),
        "status": "unavailable" if invalid else "verified" if records else "requires_live_dataset",
        "ok": not invalid,
        "record_count": len(records),
        "invalid_record_count": len(invalid),
        "records": records,
    }


def audit_promotion_decisions(
    root: Path,
    *,
    evaluation_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    docs = _scan_json_documents(root, ("data/model_optimization_pilot", "data/model_optimization"))
    evaluation_by_id = {
        str(row.get("evaluation_id")): str(row.get("path"))
        for row in evaluation_reports
        if row.get("evaluation_id")
    }
    decisions: list[dict[str, Any]] = []
    for path, payload in docs:
        if payload.get("schema_version") != MODEL_PROMOTION_DECISION_SCHEMA:
            continue
        declared = str(payload.get("decision_digest") or "")
        core = {key: value for key, value in payload.items() if key != "decision_digest"}
        digest_ok = bool(declared and declared == stable_sha256(core))
        decision = str(payload.get("decision") or "")
        passed = payload.get("passed")
        promoted = payload.get("production_promoted")
        reasons = payload.get("reasons") if isinstance(payload.get("reasons"), list) else []
        semantics_ok = (
            (decision == "promote_candidate" and passed is True and promoted is True and not reasons)
            or (decision == "retain_baseline" and passed is False and promoted is False and bool(reasons))
        )
        candidate_id = payload.get("candidate_evaluation_id")
        baseline_id = payload.get("baseline_evaluation_id")
        candidate_bound = bool(candidate_id and str(candidate_id) in evaluation_by_id)
        baseline_bound = bool(baseline_id and str(baseline_id) in evaluation_by_id)
        decisions.append({
            "path": str(path),
            "sha256": _sha256(path),
            "task": payload.get("task"),
            "decision": decision,
            "passed": passed,
            "production_promoted": promoted,
            "reason_count": len(reasons),
            "reasons": reasons,
            "digest_ok": digest_ok,
            "semantics_ok": semantics_ok,
            "candidate_evaluation_bound": candidate_bound,
            "baseline_evaluation_bound": baseline_bound,
        })

    policies: list[dict[str, Any]] = []
    for path in sorted((root / "configs" / "model_optimization").glob("*promotion*.json")):
        try:
            policy = load_promotion_policy(path)
            policies.append({
                "path": str(path),
                "sha256": _sha256(path),
                "task": policy.get("task"),
                "valid": True,
            })
        except Exception as exc:
            policies.append({
                "path": str(path),
                "sha256": _sha256(path),
                "task": None,
                "valid": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
    invalid_decisions = [
        item for item in decisions
        if not item["digest_ok"] or not item["semantics_ok"]
        or not item["candidate_evaluation_bound"] or not item["baseline_evaluation_bound"]
    ]
    invalid_policies = [item for item in policies if not item["valid"]]
    ok = not invalid_decisions and not invalid_policies
    return {
        "schema_version": PROMOTION_AUDIT_SCHEMA,
        "generated_at": _now(),
        "status": "verified" if ok and decisions else "needs_review" if not ok else "requires_live_dataset",
        "ok": ok,
        "decision_count": len(decisions),
        "invalid_decision_count": len(invalid_decisions),
        "policy_count": len(policies),
        "invalid_policy_count": len(invalid_policies),
        "decisions": decisions,
        "policies": policies,
        "production_promotion_performed_by_this_audit": False,
    }


def build_baseline_manifest(
    root: Path,
    *,
    evaluation_audit: Mapping[str, Any],
    model_baseline: Mapping[str, Any],
    baseline_config_path: Path,
) -> dict[str, Any]:
    config_payload = _read_json(baseline_config_path)
    config_row: dict[str, Any]
    if config_payload is None:
        config_row = {
            "path": str(baseline_config_path),
            "present": False,
            "sha256": None,
            "payload": None,
        }
    else:
        config_row = {
            "path": str(baseline_config_path),
            "present": True,
            "sha256": _sha256(baseline_config_path),
            "baseline_id": config_payload.get("baseline_id"),
            "locked_at": config_payload.get("locked_at"),
            "dataset": config_payload.get("dataset"),
            "locked_regression_baseline": config_payload.get("locked_regression_baseline"),
            "locked_auto_k": config_payload.get("locked_auto_k"),
        }
    reports = [
        row for row in (evaluation_audit.get("reports") or [])
        if isinstance(row, Mapping)
    ]
    by_name = {Path(str(row.get("path"))).name: row for row in reports}
    baseline_reports: dict[str, Any] = {}
    for task, filename in BASELINE_REPORT_FILENAMES.items():
        row = by_name.get(filename)
        if row is None:
            baseline_reports[task] = {
                "status": "requires_live_dataset",
                "path": None,
                "metrics": {},
            }
            continue
        metrics: dict[str, Any] = {}
        for task_name, task_row in (row.get("tasks") or {}).items():
            if isinstance(task_row, Mapping) and task_row.get("status") == "evaluated":
                metrics[task_name] = task_row.get("metrics") or {}
        baseline_reports[task] = {
            "status": "verified" if row.get("protocol_validation", {}).get("ok") else "needs_review",
            "path": row.get("path"),
            "sha256": row.get("sha256"),
            "evaluation_id": row.get("evaluation_id"),
            "dataset": row.get("dataset"),
            "settings": row.get("settings"),
            "performance": row.get("performance"),
            "metrics": metrics,
        }
    core = {
        "schema_version": BASELINE_MANIFEST_SCHEMA,
        "generated_at": _now(),
        "scope": "read_only_stage10_baseline_freeze",
        "release_baseline_config": config_row,
        "model_baseline": model_baseline,
        "baseline_reports": baseline_reports,
        "production_weights_modified": False,
        "holdout_modified": False,
        "note": "Only recorded evidence is frozen. Missing task baselines remain missing and are never synthesized.",
    }
    core["baseline_digest"] = stable_sha256(core)
    ok = bool(
        config_row.get("present")
        and model_baseline.get("ok")
        and any(item.get("status") == "verified" for item in baseline_reports.values())
    )
    core.update({
        "status": "verified" if ok else "needs_review",
        "ok": ok,
    })
    return core


def build_task_coverage(
    evaluation_audit: Mapping[str, Any],
    experiment_audit: Mapping[str, Any],
    promotion_audit: Mapping[str, Any],
) -> dict[str, Any]:
    reports = [
        row for row in (evaluation_audit.get("reports") or [])
        if isinstance(row, Mapping)
    ]
    by_name = {Path(str(row.get("path"))).name: row for row in reports}
    tasks: dict[str, Any] = {}
    for task in sorted(SUPPORTED_TASKS):
        filename = BASELINE_REPORT_FILENAMES.get(task)
        baseline = by_name.get(filename) if filename else None
        baseline_evaluated = bool(
            baseline
            and baseline.get("protocol_validation", {}).get("ok")
            and isinstance((baseline.get("tasks") or {}).get(task), Mapping)
            and (baseline.get("tasks") or {}).get(task, {}).get("status") == "evaluated"
        )
        candidate_reports = [
            row for row in reports
            if "candidate" in Path(str(row.get("path"))).name.lower()
            and isinstance((row.get("tasks") or {}).get(task), Mapping)
        ]
        bad_candidates = [
            row for row in candidate_reports
            if not row.get("protocol_validation", {}).get("ok")
            or (row.get("dataset") or {}).get("split") != "holdout"
            or (row.get("dataset") or {}).get("locked") is not True
            or (row.get("dataset") or {}).get("tuning_allowed") is not False
        ]
        experiment_count = sum(
            1 for row in (experiment_audit.get("records") or [])
            if isinstance(row, Mapping) and row.get("task") == task
        )
        decision_count = sum(
            1 for row in (promotion_audit.get("decisions") or [])
            if isinstance(row, Mapping) and row.get("task") == task
        )
        if not baseline_evaluated:
            status = "requires_live_dataset"
        elif bad_candidates:
            status = "needs_review"
        else:
            status = "verified"
        tasks[task] = {
            "status": status,
            "baseline_report": baseline.get("path") if baseline else None,
            "baseline_holdout_evaluated": baseline_evaluated,
            "candidate_holdout_report_count": len(candidate_reports),
            "invalid_candidate_holdout_count": len(bad_candidates),
            "experiment_record_count": experiment_count,
            "promotion_decision_count": decision_count,
        }
    return {
        "schema_version": "materials-agent/stage10-task-coverage/v1",
        "generated_at": _now(),
        "tasks": tasks,
        "verified_task_count": sum(item["status"] == "verified" for item in tasks.values()),
        "pending_task_count": sum(item["status"] != "verified" for item in tasks.values()),
        "boundary": "A missing task report is a live-data gap, not a zero score.",
    }


def run_stage10_acceptance(
    project_root: str | Path,
    *,
    verify_model_hashes: bool = True,
    protocol_path: str | Path | None = None,
    baseline_config_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    protocol = Path(protocol_path).expanduser().resolve() if protocol_path else (
        root / "configs" / "evaluation" / "protocol.v1.json"
    )
    baseline_config = Path(baseline_config_path).expanduser().resolve() if baseline_config_path else (
        root / "configs" / "evaluation" / "baselines" / "matcurvs_hold90_v1.json"
    )
    evaluation_audit = audit_evaluation_reports(root, protocol_path=protocol)
    experiment_audit = audit_experiment_records(root)
    promotion_audit = audit_promotion_decisions(
        root,
        evaluation_reports=evaluation_audit.get("reports") or [],
    )
    model_baseline = _model_baseline(root, verify_hashes=verify_model_hashes)
    baseline_manifest = build_baseline_manifest(
        root,
        evaluation_audit=evaluation_audit,
        model_baseline=model_baseline,
        baseline_config_path=baseline_config,
    )
    coverage = build_task_coverage(evaluation_audit, experiment_audit, promotion_audit)

    unavailable = bool(
        model_baseline.get("status") == "unavailable"
        or experiment_audit.get("status") == "unavailable"
        or not evaluation_audit.get("ok")
    )
    integrity_ok = bool(
        not unavailable
        and promotion_audit.get("ok")
        and baseline_manifest.get("ok")
    )
    all_tasks_verified = coverage.get("pending_task_count") == 0
    if unavailable or not promotion_audit.get("ok"):
        status = "unavailable" if unavailable else "needs_review"
    elif all_tasks_verified and evaluation_audit.get("status") == "verified":
        status = "verified"
    else:
        status = "requires_live_dataset"
    requirements = [
        {
            "id": "production_baseline_frozen",
            "status": baseline_manifest.get("status"),
            "detail": baseline_manifest.get("note"),
        },
        {
            "id": "model_weight_integrity",
            "status": model_baseline.get("status"),
            "detail": model_baseline.get("reason") or f"{len(model_baseline.get('models') or [])} project models checked",
        },
        {
            "id": "evaluation_protocol_audit",
            "status": evaluation_audit.get("status"),
            "detail": f"{evaluation_audit.get('report_count', 0)} reports validated",
        },
        {
            "id": "experiment_record_audit",
            "status": experiment_audit.get("status"),
            "detail": f"{experiment_audit.get('record_count', 0)} immutable experiment records",
        },
        {
            "id": "promotion_decision_audit",
            "status": promotion_audit.get("status"),
            "detail": f"{promotion_audit.get('decision_count', 0)} decisions checked",
        },
        {
            "id": "locked_holdout_task_coverage",
            "status": "verified" if all_tasks_verified else "requires_live_dataset",
            "detail": f"{coverage.get('verified_task_count', 0)}/{len(SUPPORTED_TASKS)} tasks have complete locked Holdout coverage",
        },
    ]
    return {
        "schema_version": STAGE10_REPORT_SCHEMA,
        "generated_at": _now(),
        "project_root": str(root),
        "status": status,
        "ok": integrity_ok,
        "release_ready": bool(integrity_ok and all_tasks_verified and status == "verified"),
        "scope": "baseline_freeze_and_model_promotion_gate_audit",
        "production_weights_modified": False,
        "holdout_modified": False,
        "requirements": requirements,
        "reports": {
            "baseline_manifest": baseline_manifest,
            "evaluation_protocol_audit": evaluation_audit,
            "experiment_registry_audit": experiment_audit,
            "promotion_decision_audit": promotion_audit,
            "task_coverage": coverage,
        },
    }


def write_stage10_reports(report: Mapping[str, Any], output_dir: str | Path) -> dict[str, str]:
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    combined = destination / "stage10_acceptance.json"
    write_json(combined, report)
    written["stage10_acceptance"] = str(combined)
    reports = report.get("reports") if isinstance(report.get("reports"), Mapping) else {}
    for name, filename in REPORT_FILENAMES.items():
        payload = reports.get(name)
        if isinstance(payload, Mapping):
            path = destination / filename
            write_json(path, payload)
            written[name] = str(path)
    return written


__all__ = [
    "BASELINE_MANIFEST_SCHEMA",
    "BASELINE_REPORT_FILENAMES",
    "REPORT_FILENAMES",
    "STAGE10_REPORT_SCHEMA",
    "audit_evaluation_reports",
    "audit_experiment_records",
    "audit_promotion_decisions",
    "build_baseline_manifest",
    "build_task_coverage",
    "run_stage10_acceptance",
    "write_stage10_reports",
]
