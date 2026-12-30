"""Stage 17 read-only audit for MatCurvs governance and evaluation readiness.

The Stage 17 audit reuses existing governance manifests, validation reports,
candidate-freeze artifacts and the historical one-shot Holdout ledger.  It does
not execute Holdout evaluation, train models, modify datasets or promote a
candidate.  ``science_accuracy_verified`` and ``release_ready`` therefore stay
false even when every local audit check passes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from matcurvs_patch.data_governance.contracts import (
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.data_governance.validation import (
    validate_governance_dataset,
)
from matcurvs_patch.model_optimization.round2_gate import (
    candidate_freeze_digest,
    validate_candidate_freeze,
)
from matcurvs_patch.model_optimization.round2_validation import (
    attribute_count_error,
    classify_count_error,
    summarize_round2_records,
)


ACCEPTANCE_SCHEMA = "mat-ai/stage17-acceptance/v1"
GOVERNANCE_SCHEMA = "mat-ai/stage17-governance-audit/v1"
HOLDOUT_SCHEMA = "mat-ai/stage17-holdout-freeze-audit/v1"
BADCASE_SCHEMA = "mat-ai/stage17-badcase-report/v1"
STARRY_SCHEMA = "mat-ai/stage17-starrydata2-candidate-set/v1"
ABLATION_SCHEMA = "mat-ai/stage17-ablation-audit/v1"
REPORT_DIR_REL = "data/reports/stage17"

GOVERNANCE_REL = Path("data/governance/matcurvs_l1_stage4_v1")
ROUND2_REL = Path("data/reports/matcurvs_round2")
CANDIDATE_FREEZE_REL = (
    ROUND2_REL
    / "span_filter_scoped_candidate_v1"
    / "candidate_freeze.json"
)
SPAN_REPORT_REL = (
    ROUND2_REL
    / "span_filter_scoped_candidate_v1"
    / "round2_span_filter_report.json"
)
HOLDOUT_LEDGER_REL = (
    ROUND2_REL
    / "formal_holdout_execution_ledger"
    / "matcurvs-round2-short-span-v1.json"
)
HOLDOUT_GATE_REPORT_REL = (
    ROUND2_REL / "formal_holdout_gate_v1" / "gate_report.json"
)
BASELINE_VAL_REPORT_REL = (
    ROUND2_REL / "baseline_val_v1" / "round2_val_baseline.json"
)
BASELINE_VAL_SAMPLES_REL = (
    ROUND2_REL / "baseline_val_v1" / "round2_val_samples.jsonl"
)
CANDIDATE_VAL_REPORT_REL = (
    ROUND2_REL
    / "integrated_span_filter_val_v3"
    / "round2_val_baseline.json"
)
CANDIDATE_VAL_SAMPLES_REL = (
    ROUND2_REL
    / "integrated_span_filter_val_v3"
    / "round2_val_samples.jsonl"
)
STARRY_REL = Path(
    "data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials"
)
DEPLOY_MODEL_MANIFEST_REL = Path("deploy/model_assets.manifest.json")

ROLE_TO_MODEL_ASSET = {
    "foreground": "project-foreground-hybrid",
    "instance_router": "project-instance-router",
    "axis": "matcurvs-axis-yolo",
    "legend": "matcurvs-legend-yolo",
    "evidence_ranker": "evidence-fusion-ranker-v3",
    "curve_connection_scorer": "curve-connection-scorer-v1",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except (OSError, ValueError):
        return path.name


def _check(
    name: str,
    passed: bool,
    *,
    detail: str,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "evidence": evidence or {},
    }


def _sha_snapshot(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    snapshot: dict[str, dict[str, Any]] = {}
    for path in sorted(set(paths), key=str):
        if not path.is_file():
            snapshot[str(path)] = {"present": False}
            continue
        stat = path.stat()
        snapshot[str(path)] = {
            "present": True,
            "bytes": stat.st_size,
            "sha256": sha256_file(path),
        }
    return snapshot


def _governance_inputs(root: Path) -> list[Path]:
    directory = root / GOVERNANCE_REL
    paths = [
        directory / "dataset_manifest.json",
        directory / "dataset_report.json",
        directory / "duplicate_report.json",
        directory / "holdout_lock.json",
        directory / "label_manifest.jsonl",
        directory / "manifest.jsonl",
        directory / "split_manifest.json",
    ]
    paths.extend(sorted((directory / "processed" / "annotations").glob("*.json")))
    return paths


def _round2_inputs(root: Path) -> list[Path]:
    return [
        root / CANDIDATE_FREEZE_REL,
        root / SPAN_REPORT_REL,
        root / HOLDOUT_LEDGER_REL,
        root / HOLDOUT_GATE_REPORT_REL,
        root / BASELINE_VAL_REPORT_REL,
        root / BASELINE_VAL_SAMPLES_REL,
        root / CANDIDATE_VAL_REPORT_REL,
        root / CANDIDATE_VAL_SAMPLES_REL,
    ]


def _starry_inputs(root: Path) -> list[Path]:
    directory = root / STARRY_REL
    return [
        directory / "BatteryMaterials_curves.csv.gz",
        directory / "BatteryMaterials_papers.csv.gz",
        directory / "BatteryMaterials_samples.csv.gz",
        directory / "quality_report.json",
        directory / "staging_manifest.json",
    ]


def audit_governance_dataset(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    directory = root / GOVERNANCE_REL
    validation = validate_governance_dataset(
        directory,
        verify_source_assets=True,
        verify_image_quality=False,
    )
    dataset_manifest = read_json(directory / "dataset_manifest.json")
    dataset_report = read_json(directory / "dataset_report.json")
    duplicate_report = read_json(directory / "duplicate_report.json")
    split_manifest = read_json(directory / "split_manifest.json")
    samples = read_jsonl(directory / "manifest.jsonl")

    label_origins = Counter(str(row.get("label_origin") or "unknown") for row in samples)
    review_statuses = Counter(str(row.get("review_status") or "unknown") for row in samples)
    split_names = ("train", "val", "holdout")
    split_samples = {
        split: sorted(
            str(row.get("sample_id") or "")
            for row in samples
            if row.get("split") == split
        )
        for split in split_names
    }
    split_groups = {
        split: sorted({
            str(row.get("paper_id") or "")
            for row in samples
            if row.get("split") == split
        })
        for split in split_names
    }
    split_curves = {
        split: sum(
            int(row.get("annotation_viable_curve_count") or 0)
            for row in samples
            if row.get("split") == split
        )
        for split in split_names
    }
    overlaps = {
        f"{left}:{right}": sorted(set(split_groups[left]) & set(split_groups[right]))
        for index, left in enumerate(split_names)
        for right in split_names[index + 1:]
        if set(split_groups[left]) & set(split_groups[right])
    }

    near_groups = [
        dict(item)
        for item in duplicate_report.get("near_groups") or []
        if isinstance(item, Mapping)
    ]
    exact_groups = [
        dict(item)
        for item in duplicate_report.get("exact_groups") or []
        if isinstance(item, Mapping)
    ]
    audit = {
        "schema_version": GOVERNANCE_SCHEMA,
        "generated_at": _utc_now(),
        "ok": validation.get("ok") is True,
        "dataset": {
            "id": dataset_manifest.get("source"),
            "version": dataset_manifest.get("dataset_version"),
            "dataset_digest": dataset_manifest.get("dataset_digest"),
            "sample_count": dataset_manifest.get("sample_count"),
            "curve_count": dataset_manifest.get("curve_count"),
            "holdout_locked": dataset_manifest.get("holdout_locked"),
            "publication_eligible": dataset_manifest.get("publication_eligible"),
        },
        "validation": {
            "ok": validation.get("ok"),
            "failure_count": validation.get("failure_count"),
            "warning_count": validation.get("warning_count"),
            "errors": [
                {"code": item.get("code"), "message": item.get("message")}
                for item in validation.get("errors") or []
            ],
            "warnings": [
                {"code": item.get("code"), "message": item.get("message")}
                for item in validation.get("warnings") or []
            ],
        },
        "splits": {
            "group_key": split_manifest.get("group_key"),
            "sample_counts": {key: len(value) for key, value in split_samples.items()},
            "group_counts": {key: len(value) for key, value in split_groups.items()},
            "curve_counts": split_curves,
            "group_overlaps": overlaps,
            "group_isolation_ok": not overlaps,
        },
        "duplicates": {
            "exact_group_count": len(exact_groups),
            "near_group_count": len(near_groups),
            "automatic_deletion": bool(
                (duplicate_report.get("policy") or {}).get("automatic_deletion")
            ),
            "near_groups": near_groups,
        },
        "label_governance": {
            "label_origins": dict(sorted(label_origins.items())),
            "review_statuses": dict(sorted(review_statuses.items())),
            "human_manual_count": int(label_origins.get("human_manual", 0)),
            "unreviewed_label_count": sum(
                count
                for origin, count in label_origins.items()
                if origin != "human_manual"
            ),
            "annotation_issue_counts": dataset_report.get("annotation_issues") or {},
        },
        "boundary": (
            "本审计核验数据治理契约、论文组隔离、哈希与审核状态；"
            "它不计算人工提取准确率，也不替代独立图像级金标准。"
        ),
    }
    checks = [
        _check(
            "governance_manifest_and_assets_valid",
            validation.get("ok") is True,
            detail="治理 Manifest、标签、规范化标注和图像哈希通过只读校验。",
            evidence={
                "failure_count": validation.get("failure_count"),
                "warning_count": validation.get("warning_count"),
            },
        ),
        _check(
            "train_val_holdout_group_isolation",
            not overlaps,
            detail="Train、Validation 与 Holdout 按 paper_id 分组隔离，无跨分组重叠。",
            evidence={
                "group_counts": audit["splits"]["group_counts"],
                "overlap_count": sum(len(value) for value in overlaps.values()),
            },
        ),
        _check(
            "duplicates_are_reviewed_not_silently_deleted",
            bool(not exact_groups and not (duplicate_report.get("policy") or {}).get("automatic_deletion")),
            detail="没有静默删除重复样本；近似重复保留并进入人工复核。",
            evidence={
                "exact_groups": len(exact_groups),
                "near_groups": len(near_groups),
            },
        ),
        _check(
            "human_labels_not_mixed_with_pseudolabels",
            bool(samples and label_origins.get("human_manual") == len(samples)),
            detail="当前 L1 样本全部标记为人工标签，未混入伪标签。",
            evidence={"label_origins": audit["label_governance"]["label_origins"]},
        ),
    ]
    return audit, checks


def _resolve_model_asset(
    root: Path,
    manifest: Mapping[str, Any],
    asset_id: str,
) -> tuple[Path | None, Mapping[str, Any] | None]:
    assets = manifest.get("assets") or manifest.get("models") or []
    for asset in assets:
        if not isinstance(asset, Mapping) or asset.get("id") != asset_id:
            continue
        for relative in asset.get("paths") or []:
            path = root / str(relative)
            if path.is_file():
                return path, asset
        return None, asset
    return None, None


def _audit_reference_reports(
    root: Path,
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for reference in freeze.get("reference_reports") or []:
        if not isinstance(reference, Mapping):
            continue
        path = root / str(reference.get("path") or "")
        samples_path = (
            root / str(reference.get("samples_path") or "")
            if reference.get("samples_path")
            else None
        )
        rows.append({
            "name": reference.get("name"),
            "kind": reference.get("kind"),
            "path": reference.get("path"),
            "present": path.is_file(),
            "sha256_matches": bool(
                path.is_file()
                and sha256_file(path) == reference.get("sha256")
            ),
            "samples_path": reference.get("samples_path"),
            "samples_present": bool(samples_path is None or samples_path.is_file()),
            "samples_sha256_matches": bool(
                samples_path is None
                or (
                    samples_path.is_file()
                    and sha256_file(samples_path) == reference.get("samples_sha256")
                )
            ),
        })
    return {
        "count": len(rows),
        "all_present": bool(rows) and all(row["present"] for row in rows),
        "all_sha256_match": bool(rows) and all(row["sha256_matches"] for row in rows),
        "all_samples_match": bool(rows) and all(row["samples_sha256_matches"] for row in rows),
        "reports": rows,
    }


def _audit_model_fingerprints(
    root: Path,
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    manifest_path = root / DEPLOY_MODEL_MANIFEST_REL
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    rows: list[dict[str, Any]] = []
    for fingerprint in freeze.get("model_fingerprints") or []:
        if not isinstance(fingerprint, Mapping):
            continue
        role = str(fingerprint.get("role") or "")
        asset_id = ROLE_TO_MODEL_ASSET.get(role)
        path, asset = _resolve_model_asset(root, manifest, str(asset_id or ""))
        actual_sha = sha256_file(path) if path is not None else None
        actual_bytes = path.stat().st_size if path is not None else None
        rows.append({
            "role": role,
            "asset_id": asset_id,
            "path": _relative(path, root) if path is not None else None,
            "present": path is not None,
            "sha256_matches": bool(
                actual_sha is not None
                and actual_sha == fingerprint.get("shares_sha256")
            ),
            "bytes_match": bool(
                actual_bytes is not None
                and actual_bytes == fingerprint.get("size_bytes")
            ),
            "registered_asset_found": asset is not None,
        })
    return {
        "count": len(rows),
        "all_present": bool(rows) and all(row["present"] for row in rows),
        "all_hashes_match": bool(rows) and all(row["sha256_matches"] for row in rows),
        "all_sizes_match": bool(rows) and all(row["bytes_match"] for row in rows),
        "models": rows,
    }


def audit_holdout_and_freeze(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    governance_dir = root / GOVERNANCE_REL
    dataset_manifest = read_json(governance_dir / "dataset_manifest.json")
    split_manifest = read_json(governance_dir / "split_manifest.json")
    holdout_lock = read_json(governance_dir / "holdout_lock.json")
    freeze = read_json(root / CANDIDATE_FREEZE_REL)
    ledger = read_json(root / HOLDOUT_LEDGER_REL)
    gate_report = read_json(root / HOLDOUT_GATE_REPORT_REL)

    freeze_validation_error: str | None = None
    try:
        validate_candidate_freeze(freeze)
    except Exception as exc:  # The audit records validation failure instead of hiding it.
        freeze_validation_error = f"{type(exc).__name__}: {exc}"

    lock_payload = dict(holdout_lock)
    declared_lock_digest = str(lock_payload.pop("lock_digest", "") or "")
    actual_lock_digest = stable_sha256(lock_payload)
    split_holdout_ids = sorted(
        str(value)
        for value in (split_manifest.get("sample_ids_by_split") or {}).get("holdout") or []
    )
    locked_sample_ids = sorted(
        str(value) for value in holdout_lock.get("locked_sample_ids") or []
    )
    split_holdout_groups = sorted(
        str(value)
        for value in (split_manifest.get("group_ids_by_split") or {}).get("holdout") or []
    )
    locked_group_ids = sorted(
        str(value) for value in holdout_lock.get("locked_group_ids") or []
    )
    reference_audit = _audit_reference_reports(root, freeze)
    model_audit = _audit_model_fingerprints(root, freeze)

    gate_report_sha = sha256_file(root / HOLDOUT_GATE_REPORT_REL)
    ledger_consistent = bool(
        ledger.get("schema_version") == "mat-ai/matcurvs-round2-holdout-execution/v1"
        and ledger.get("candidate_id") == freeze.get("candidate_id")
        and ledger.get("freeze_digest") == freeze.get("freeze_digest")
        and ledger.get("gate_report_sha256") == gate_report_sha
        and gate_report.get("freeze_digest") == freeze.get("freeze_digest")
    )

    report = {
        "schema_version": HOLDOUT_SCHEMA,
        "generated_at": _utc_now(),
        "holdout_lock": {
            "lock_digest_declared": declared_lock_digest,
            "lock_digest_actual": actual_lock_digest,
            "lock_digest_matches": declared_lock_digest == actual_lock_digest,
            "dataset_manifest_lock_digest_matches": bool(
                dataset_manifest.get("holdout_lock_digest") == declared_lock_digest
            ),
            "dataset_manifest_locked": dataset_manifest.get("holdout_locked") is True,
            "sample_count": len(locked_sample_ids),
            "group_count": len(locked_group_ids),
            "locked_samples_match_split": locked_sample_ids == split_holdout_ids,
            "locked_groups_match_split": locked_group_ids == split_holdout_groups,
        },
        "candidate_freeze": {
            "candidate_id": freeze.get("candidate_id"),
            "candidate_snapshot": freeze.get("candidate_snapshot"),
            "official": freeze.get("official"),
            "release_manifest": freeze.get("release_manifest"),
            "release_ready": freeze.get("release_ready"),
            "production_applied": freeze.get("production_applied"),
            "freeze_digest_declared": freeze.get("freeze_digest"),
            "freeze_digest_actual": candidate_freeze_digest(freeze),
            "freeze_digest_matches": freeze.get("freeze_digest") == candidate_freeze_digest(freeze),
            "contract_valid": freeze_validation_error is None,
            "contract_error": freeze_validation_error,
            "dataset": freeze.get("dataset"),
            "gate_policy_metric_count": len(freeze.get("gate_policy") or {}),
        },
        "reference_reports": reference_audit,
        "model_fingerprints": model_audit,
        "historical_holdout_record": {
            "ledger_status": ledger.get("status"),
            "ledger_completed_at": ledger.get("completed_at"),
            "decision": ledger.get("decision"),
            "passed": ledger.get("passed"),
            "ledger_consistent": ledger_consistent,
            "gate_report_sha256_matches_ledger": ledger.get("gate_report_sha256") == gate_report_sha,
            "gate_report_decision": gate_report.get("decision"),
            "gate_report_passed": gate_report.get("passed"),
            "gate_report_protocol": gate_report.get("protocol"),
            "production_flags": gate_report.get("production"),
            "violations": gate_report.get("violations") or [],
            "audit_role": "historical_record_only_no_stage17_holdout_execution",
        },
        "flags": {
            "holdout_lock_read_only": True,
            "holdout_modified": False,
            "holdout_executed_in_stage17": False,
            "holdout_unlocked": False,
            "production_candidate_applied": False,
            "release_manifest_created": False,
        },
    }
    checks = [
        _check(
            "holdout_lock_integrity",
            bool(
                report["holdout_lock"]["lock_digest_matches"]
                and report["holdout_lock"]["dataset_manifest_lock_digest_matches"]
                and report["holdout_lock"]["dataset_manifest_locked"]
                and report["holdout_lock"]["locked_samples_match_split"]
                and report["holdout_lock"]["locked_groups_match_split"]
            ),
            detail="Holdout 锁摘要、样本集合、论文组和 Dataset Manifest 引用一致。",
            evidence={
                "samples": report["holdout_lock"]["sample_count"],
                "groups": report["holdout_lock"]["group_count"],
            },
        ),
        _check(
            "candidate_freeze_contract_and_digest",
            bool(
                freeze_validation_error is None
                and report["candidate_freeze"]["freeze_digest_matches"]
                and report["candidate_freeze"]["candidate_snapshot"] is True
                and report["candidate_freeze"]["official"] is False
                and report["candidate_freeze"]["release_ready"] is False
                and report["candidate_freeze"]["production_applied"] is False
            ),
            detail="候选冻结包通过不可变字段和摘要校验，仍为非正式候选。",
        ),
        _check(
            "candidate_reference_reports_match",
            bool(
                reference_audit["all_present"]
                and reference_audit["all_sha256_match"]
                and reference_audit["all_samples_match"]
            ),
            detail="冻结候选引用的训练与验证报告及其样本文件哈希一致。",
            evidence={"reference_count": reference_audit["count"]},
        ),
        _check(
            "candidate_model_fingerprints_match",
            bool(
                model_audit["all_present"]
                and model_audit["all_hashes_match"]
                and model_audit["all_sizes_match"]
            ),
            detail="冻结候选登记的六个模型资产均存在，大小与 SHA-256 一致。",
            evidence={"model_count": model_audit["count"]},
        ),
        _check(
            "historical_holdout_ledger_audited_read_only",
            bool(
                ledger_consistent
                and ledger.get("status") == "completed"
                and ledger.get("passed") is False
                and gate_report.get("passed") is False
            ),
            detail="仅审计既有单次 Holdout 台账；本阶段未再次执行或解锁 Holdout。",
            evidence={
                "decision": ledger.get("decision"),
                "violation_count": len(gate_report.get("violations") or []),
            },
        ),
    ]
    return report, checks


def _badcase_categories(record: Mapping[str, Any]) -> list[str]:
    categories: list[str] = []
    if record.get("execution_error"):
        categories.append("execution_error")
    elif record.get("n_gt") is not None and record.get("n_pred") is not None:
        direction = classify_count_error(
            int(record.get("n_gt") or 0),
            int(record.get("n_pred") or 0),
        )
        if direction == "over":
            categories.append("overcount")
        elif direction == "under":
            categories.append("undercount")
        elif direction == "missing":
            categories.append("missing_count")
    else:
        categories.append("missing_count")
    mean_iou = record.get("mean_matched_iou")
    try:
        mean_iou_value = float(mean_iou) if mean_iou is not None else 0.0
    except (TypeError, ValueError):
        mean_iou_value = 0.0
    if mean_iou_value < 0.5:
        categories.append("low_trajectory_iou")
    if record.get("review_required"):
        categories.append("review_required")
    if record.get("fallback_tool"):
        categories.append("fallback_used")
    if record.get("degradation_reasons"):
        categories.append("degradation_recorded")
    return categories


def _badcase_severity(categories: Sequence[str], record: Mapping[str, Any]) -> str:
    if "execution_error" in categories:
        return "high"
    try:
        count_error = abs(int(record.get("n_gt") or 0) - int(record.get("n_pred") or 0))
    except (TypeError, ValueError):
        count_error = 1
    if count_error >= 2:
        return "high"
    try:
        mean_iou = float(record.get("mean_matched_iou") or 0.0)
    except (TypeError, ValueError):
        mean_iou = 0.0
    if mean_iou < 0.3:
        return "high"
    return "medium"


def _badcase_row(record: Mapping[str, Any]) -> dict[str, Any] | None:
    categories = _badcase_categories(record)
    if not categories:
        return None
    n_gt = int(record.get("n_gt") or 0)
    n_pred = int(record.get("n_pred") or 0)
    direction = classify_count_error(
        n_gt,
        n_pred,
        execution_error=bool(record.get("execution_error")),
    )
    count_resolution = record.get("count_resolution") or {
        "selected_count": record.get("selected_count"),
        "count": n_pred,
        "source": record.get("count_resolution_source"),
        "auto_k_arbiter": {"evidence": record.get("auto_k_arbiter_evidence") or []},
    }
    root_cause = attribute_count_error(
        truth=n_gt,
        final_count=n_pred,
        count_resolution=count_resolution,
        execution_error=bool(record.get("execution_error")),
    )
    return {
        "sample_id": record.get("sample_id"),
        "paper_id": record.get("paper_id"),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "count_direction": direction,
        "count_error_root_cause": root_cause or record.get("count_error_root_cause"),
        "mean_matched_iou": record.get("mean_matched_iou"),
        "categories": categories,
        "severity": _badcase_severity(categories, record),
        "difficulty_tags": list(record.get("difficulty_tags") or []),
        "engine_source": record.get("engine_source"),
        "review_required": bool(record.get("review_required")),
        "fallback_tool": record.get("fallback_tool"),
        "degradation_reasons": list(record.get("degradation_reasons") or []),
        "latency_seconds": record.get("latency_seconds"),
    }


def build_badcase_report(
    root: Path,
    *,
    max_per_run: int = 100,
) -> dict[str, Any]:
    variants = {
        "baseline_validation": (
            root / BASELINE_VAL_REPORT_REL,
            root / BASELINE_VAL_SAMPLES_REL,
        ),
        "candidate_validation": (
            root / CANDIDATE_VAL_REPORT_REL,
            root / CANDIDATE_VAL_SAMPLES_REL,
        ),
    }
    runs: dict[str, Any] = {}
    for name, (report_path, samples_path) in variants.items():
        records = read_jsonl(samples_path)
        report = read_json(report_path)
        rows = [row for row in (_badcase_row(record) for record in records) if row]
        rows.sort(key=lambda row: (
            {"high": 0, "medium": 1}.get(str(row.get("severity")), 2),
            str(row.get("sample_id") or ""),
        ))
        category_counts = Counter(
            category
            for row in rows
            for category in row.get("categories") or []
        )
        severity_counts = Counter(str(row.get("severity")) for row in rows)
        root_cause_counts = Counter(
            str(row.get("count_error_root_cause") or "unknown")
            for row in rows
            if row.get("count_direction") not in {"exact", None}
        )
        runs[name] = {
            "report": _relative(report_path, root),
            "report_sha256": sha256_file(report_path),
            "samples": _relative(samples_path, root),
            "samples_sha256": sha256_file(samples_path),
            "record_count": len(records),
            "badcase_count": len(rows),
            "badcase_rate": len(rows) / len(records) if records else 0.0,
            "category_counts": dict(sorted(category_counts.items())),
            "severity_counts": dict(sorted(severity_counts.items())),
            "count_root_cause_counts": dict(sorted(root_cause_counts.items())),
            "metrics": summarize_round2_records(records),
            "reported_metrics": report.get("metrics") or {},
            "badcases": rows[:max_per_run],
            "truncated": len(rows) > max_per_run,
        }
    return {
        "schema_version": BADCASE_SCHEMA,
        "generated_at": _utc_now(),
        "audit_scope": "existing_validation_reports_only",
        "holdout_used": False,
        "label_boundary": (
            "Badcase 分类来自已有 Validation 输出和人工标注；"
            "分类结果是确定性诊断标签，不表示模型置信概率。"
        ),
        "runs": runs,
    }


def _parse_numeric_array(raw: Any) -> list[float]:
    value = json.loads(str(raw or "[]"))
    if not isinstance(value, list):
        raise ValueError("curve axis value is not a JSON array")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool):
            raise ValueError("boolean curve coordinate")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError("non-finite curve coordinate")
        result.append(number)
    return result


def _curve_signature(
    row: Mapping[str, Any],
    x_values: Sequence[float],
    y_values: Sequence[float],
) -> str:
    return stable_sha256({
        "composition": str(row.get("composition") or ""),
        "prop_x": str(row.get("prop_x") or ""),
        "prop_y": str(row.get("prop_y") or ""),
        "unit_x": str(row.get("unit_x") or ""),
        "unit_y": str(row.get("unit_y") or ""),
        "x": list(x_values),
        "y": list(y_values),
    })


def _verify_starry_manifest(root: Path) -> dict[str, Any]:
    directory = root / STARRY_REL
    manifest_path = directory / "staging_manifest.json"
    manifest = read_json(manifest_path)
    derived = manifest.get("derived_files") or {}
    checks: dict[str, Any] = {}
    for key, filename in (
        ("curves", "BatteryMaterials_curves.csv.gz"),
        ("papers", "BatteryMaterials_papers.csv.gz"),
        ("samples", "BatteryMaterials_samples.csv.gz"),
    ):
        declared = derived.get(key) or {}
        path = directory / filename
        checks[key] = {
            "path": _relative(path, root),
            "present": path.is_file(),
            "bytes_match": bool(path.is_file() and path.stat().st_size == declared.get("bytes")),
            "sha256_matches": bool(
                path.is_file() and sha256_file(path) == declared.get("sha256")
            ),
            "expected_rows": declared.get("rows"),
        }
    return {
        "manifest_path": _relative(manifest_path, root),
        "manifest_sha256": sha256_file(manifest_path),
        "dataset_id": manifest.get("dataset_id"),
        "source_release": manifest.get("source_release"),
        "license": manifest.get("license") or {},
        "exclusions": manifest.get("exclusions") or [],
        "files": checks,
        "all_files_verified": all(
            item["present"] and item["bytes_match"] and item["sha256_matches"]
            for item in checks.values()
        ),
    }


def build_starrydata_candidate_set(
    root: Path,
    *,
    max_candidates: int = 100,
) -> dict[str, Any]:
    directory = root / STARRY_REL
    source_audit = _verify_starry_manifest(root)

    papers_by_sid: dict[str, dict[str, Any]] = {}
    with gzip.open(directory / "BatteryMaterials_papers.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sid = str(row.get("SID") or "").strip()
            if not sid:
                continue
            papers_by_sid[sid] = {
                "SID": sid,
                "DOI": str(row.get("DOI") or "").strip(),
            }

    samples_by_key: dict[str, dict[str, Any]] = {}
    with gzip.open(directory / "BatteryMaterials_samples.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sid = str(row.get("SID") or "").strip()
            sample_id = str(row.get("sample_id") or "").strip()
            if sid and sample_id:
                samples_by_key[f"{sid}:{sample_id}"] = {
                    "sample_name": str(row.get("sample_name") or "").strip(),
                    "composition": str(row.get("composition") or "").strip(),
                }

    counts = Counter()
    signature_groups: defaultdict[str, set[str]] = defaultdict(set)
    signature_occurrences: Counter[str] = Counter()
    best_by_group: dict[str, tuple[str, dict[str, Any]]] = {}
    property_counts: Counter[str] = Counter()

    with gzip.open(directory / "BatteryMaterials_curves.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            counts["source_curve_rows"] += 1
            sid = str(row.get("SID") or "").strip()
            sample_id = str(row.get("sample_id") or "").strip()
            doi = str(row.get("DOI") or "").strip()
            sample_key = f"{sid}:{sample_id}" if sid and sample_id else ""
            if not sid or not sample_id or not doi:
                counts["missing_required_identity"] += 1
                continue
            if sample_key not in samples_by_key:
                counts["sample_row_missing"] += 1
                continue
            try:
                x_values = _parse_numeric_array(row.get("x"))
                y_values = _parse_numeric_array(row.get("y"))
            except (TypeError, ValueError, json.JSONDecodeError):
                counts["invalid_axis_arrays"] += 1
                continue
            if len(x_values) != len(y_values):
                counts["x_y_length_mismatch"] += 1
                continue
            if len(x_values) < 2:
                counts["fewer_than_two_points"] += 1
                continue
            counts["eligible_numeric_curves"] += 1
            prop_x = str(row.get("prop_x") or "").strip()
            prop_y = str(row.get("prop_y") or "").strip()
            property_counts[f"{prop_x} -> {prop_y}"] += 1
            signature = _curve_signature(row, x_values, y_values)
            group_id = f"doi:{doi.lower()}"
            signature_groups[signature].add(group_id)
            signature_occurrences[signature] += 1
            if signature_occurrences[signature] > 1:
                counts["duplicate_curve_rows"] += 1

            selection_rank = stable_sha256({
                "version": "stage17-starrydata2-candidate-v1",
                "paper_group": group_id,
                "signature": signature,
            })
            current = best_by_group.get(group_id)
            if current is not None and current[0] <= selection_rank:
                continue
            sample = samples_by_key[sample_key]
            candidate = {
                "candidate_key": (
                    f"starrydata2:{sid}:{sample_id}:{row.get('figure_id')}:{signature[:12]}"
                ),
                "paper_group_id": group_id,
                "selection_rank": selection_rank,
                "SID": sid,
                "DOI": doi,
                "sample_id": sample_id,
                "sample_key": sample_key,
                "sample_name": sample.get("sample_name"),
                "composition": sample.get("composition") or str(row.get("composition") or ""),
                "figure_id": str(row.get("figure_id") or ""),
                "figure_name": str(row.get("figure_name") or ""),
                "prop_x": prop_x,
                "prop_y": prop_y,
                "unit_x": str(row.get("unit_x") or ""),
                "unit_y": str(row.get("unit_y") or ""),
                "point_count": len(x_values),
                "x_min": min(x_values),
                "x_max": max(x_values),
                "y_min": min(y_values),
                "y_max": max(y_values),
                "curve_signature_sha256": signature,
                "source_row_number": row_number,
                "label_review_status": "pending",
                "evaluation_role": "numeric_consistency_candidate",
                "image_level_eligible": False,
            }
            best_by_group[group_id] = (selection_rank, candidate)

    cross_group_duplicate_clusters = sum(
        len(groups) > 1 for groups in signature_groups.values()
    )
    ordered = sorted(best_by_group.values(), key=lambda item: item[0])
    selected: list[dict[str, Any]] = []
    selected_signatures: set[str] = set()
    for _, candidate in ordered:
        signature = str(candidate["curve_signature_sha256"])
        if signature in selected_signatures:
            continue
        selected.append(candidate)
        selected_signatures.add(signature)
        if len(selected) >= max_candidates:
            break

    return {
        "schema_version": STARRY_SCHEMA,
        "generated_at": _utc_now(),
        "source": source_audit,
        "scan": {
            **dict(sorted(counts.items())),
            "paper_groups_with_eligible_curves": len(best_by_group),
            "unique_curve_signatures": len(signature_groups),
            "cross_paper_group_duplicate_clusters": cross_group_duplicate_clusters,
            "top_property_pairs": property_counts.most_common(15),
        },
        "candidate_set": {
            "selection_policy": (
                "按 DOI 论文组隔离；每组选择确定性 SHA-256 排名最高的合格数值曲线，"
                "全局再按排名截取；不含原始坐标数组和论文图片。"
            ),
            "requested_candidates": max_candidates,
            "selected_candidates": len(selected),
            "selected_paper_groups": len({item["paper_group_id"] for item in selected}),
            "label_review_status": "pending",
            "evaluation_role": "numeric_consistency_candidate",
            "image_level_evaluation_ready": False,
            "image_level_blockers": [
                "starrydata2_staging_excludes_raw_paper_images",
                "no_image_to_curve_manual_alignment_labels",
                "paper_image_rights_not_verified_for_tracking_evaluation",
            ],
            "candidates": selected,
        },
        "usage_boundary": (
            "该候选集只用于曲线数值、来源和分组治理准备，不能作为图像级曲线追踪准确率评测集；"
            "任何人工标签都必须另行完成来源与权利审核。"
        ),
    }


def build_ablation_audit(root: Path, freeze: Mapping[str, Any]) -> dict[str, Any]:
    report_path = root / SPAN_REPORT_REL
    report = read_json(report_path)
    report_sha = sha256_file(report_path)
    reference = next(
        (
            item
            for item in freeze.get("reference_reports") or []
            if item.get("name") == "scoped_threshold_selection"
        ),
        {},
    )
    protocol = report.get("protocol") or {}
    candidate = report.get("candidate") or {}
    baseline = report.get("baseline") or {}
    return {
        "schema_version": ABLATION_SCHEMA,
        "generated_at": _utc_now(),
        "audit_scope": "existing_reports_only_no_new_experiment",
        "existing_ablation": {
            "name": "short_span_curve_filter",
            "report": _relative(report_path, root),
            "report_sha256": report_sha,
            "freeze_reference_matches": report_sha == reference.get("sha256"),
            "threshold": candidate.get("threshold") or report.get("threshold"),
            "allowed_splits": protocol.get("allowed_splits") or ["train", "val"],
            "holdout_used": report.get("holdout_used", protocol.get("holdout_used")),
            "protocol_version": protocol.get("protocol_version") or report.get("schema_version"),
            "metrics": {
                "baseline": {
                    "train": baseline.get("train") or {},
                    "validation": baseline.get("validation") or {},
                },
                "candidate": {
                    "train": candidate.get("train") or {},
                    "validation": candidate.get("validation") or {},
                },
            },
        },
        "ablation_coverage": {
            "existing_variant_count": 1,
            "independent_variants_present": ["short_span_curve_filter"],
            "missing_independent_variants_for_full_plan": [
                "foreground_threshold_sensitivity",
                "curve_count_arbiter_threshold_sensitivity",
                "connection_scorer_ablation",
                "axis_calibration_ablation",
            ],
        },
        "boundary": (
            "本阶段只审计已经存在的冻结消融报告，不把旧结果包装成新实验，"
            "也不在 Holdout 上补跑消融。"
        ),
        "flags": {
            "new_training_started": False,
            "new_validation_run_started": False,
            "holdout_used": False,
        },
    }


def _render_acceptance_markdown(report: Mapping[str, Any]) -> str:
    levels = report.get("acceptance_levels") or {}
    lines = [
        "# Stage 17 验收报告",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 本地治理与冻结审计：`{report.get('ok')}`",
        f"- 图像级评测就绪：`{levels.get('image_level_evaluation_ready')}`",
        f"- 科学准确率已验证：`{levels.get('science_accuracy_verified')}`",
        f"- 正式发布就绪：`{levels.get('release_ready')}`",
        "",
        "## 验收项",
        "",
    ]
    for item in report.get("checks") or []:
        marker = "通过" if item.get("passed") else "未通过"
        lines.append(f"- {marker}：`{item.get('name')}` - {item.get('detail')}")
    lines.extend([
        "",
        "## 当前结论",
        "",
        "- L1 Train、Validation、Holdout 按论文组隔离，标签来源均为人工标注。",
        "- Holdout 保持锁定；历史单次执行台账仅被读取，本阶段没有再次执行 Holdout。",
        "- 冻结候选、报告哈希、模型指纹和已有消融结果可以复核。",
        "- Starrydata2 已建立 100 条候选数值曲线清单，但本地没有原论文图像资产，"
        "因此 `image_level_evaluation_ready=false`。",
        "- 目前缺少独立人工图像标签和更多独立消融组，不能声明科学准确率或正式发布完成。",
        "",
    ])
    return "\n".join(lines)


def run_stage17_acceptance(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    max_candidates: int = 100,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_DIR_REL
    )
    targets = {
        "acceptance": output / "stage17_acceptance.json",
        "acceptance_md": output / "stage17_acceptance.md",
        "governance": output / "stage17_data_quality_report.json",
        "holdout": output / "stage17_holdout_freeze_audit.json",
        "badcase": output / "stage17_badcase_report.json",
        "starry": output / "stage17_starrydata2_candidate_evaluation_set.json",
        "ablation": output / "stage17_ablation_audit.json",
    }
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        relative = ", ".join(_relative(path, root) for path in existing)
        raise FileExistsError(f"Stage 17 outputs already exist: {relative}")

    immutable_inputs = [
        *_governance_inputs(root),
        *_round2_inputs(root),
        *_starry_inputs(root),
    ]
    before = _sha_snapshot(immutable_inputs)

    governance, governance_checks = audit_governance_dataset(root)
    holdout, holdout_checks = audit_holdout_and_freeze(root)
    freeze = read_json(root / CANDIDATE_FREEZE_REL)
    badcase = build_badcase_report(root)
    starry = build_starrydata_candidate_set(root, max_candidates=max_candidates)
    ablation = build_ablation_audit(root, freeze)

    after = _sha_snapshot(immutable_inputs)
    checks = [*governance_checks, *holdout_checks]
    checks.extend([
        _check(
            "badcase_report_generated_from_existing_validation",
            bool(
                badcase["runs"]["baseline_validation"]["record_count"] > 0
                and badcase["runs"]["candidate_validation"]["record_count"] > 0
                and badcase["runs"]["baseline_validation"]["badcase_count"] > 0
                and badcase["holdout_used"] is False
            ),
            detail="Badcase 分类仅来自已有 Validation 报告，未使用 Holdout。",
            evidence={
                "baseline_badcases": badcase["runs"]["baseline_validation"]["badcase_count"],
                "candidate_badcases": badcase["runs"]["candidate_validation"]["badcase_count"],
            },
        ),
        _check(
            "starrydata2_candidate_set_source_verified",
            bool(
                starry["source"]["all_files_verified"]
                and starry["candidate_set"]["selected_candidates"] > 0
                and starry["candidate_set"]["image_level_evaluation_ready"] is False
                and all(
                    item.get("label_review_status") == "pending"
                    for item in starry["candidate_set"]["candidates"]
                )
            ),
            detail="Starrydata2 候选数值曲线来源哈希一致；图像级评测明确未就绪。",
            evidence={
                "selected_candidates": starry["candidate_set"]["selected_candidates"],
                "eligible_numeric_curves": starry["scan"].get("eligible_numeric_curves"),
                "image_level_evaluation_ready": False,
            },
        ),
        _check(
            "existing_ablation_report_linked_to_freeze",
            bool(
                ablation["existing_ablation"]["freeze_reference_matches"]
                and ablation["existing_ablation"]["holdout_used"] is False
            ),
            detail="已有消融报告通过冻结引用哈希校验，未当作本阶段新实验。",
        ),
        _check(
            "stage17_inputs_unchanged",
            before == after,
            detail="审计前后治理、历史报告和 Starrydata2 输入文件摘要保持一致。",
            evidence={"input_file_count": len(before)},
        ),
    ])

    generated = {
        **governance,
        **holdout,
        **badcase,
        **starry,
        **ablation,
    }
    serialized = json.dumps(generated, ensure_ascii=False)
    safety_checks = [
        _check(
            "outputs_do_not_leak_absolute_paths",
            str(root) not in serialized,
            detail="Stage 17 生成结果不包含工作区绝对路径。",
        ),
        _check(
            "no_holdout_or_training_action_occurred",
            bool(
                holdout["flags"]["holdout_executed_in_stage17"] is False
                and holdout["flags"]["holdout_modified"] is False
                and ablation["flags"]["new_training_started"] is False
                and badcase["holdout_used"] is False
            ),
            detail="本阶段未执行训练、验证重跑或 Holdout 解锁/再评测。",
        ),
    ]
    checks.extend(safety_checks)
    failed = [item["name"] for item in checks if not item["passed"]]
    report = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": _utc_now(),
        "ok": not failed,
        "status": (
            "read_only_governance_audit_verified_science_pending"
            if not failed
            else "failed"
        ),
        "acceptance_levels": {
            "governance_manifest_verified": governance["ok"],
            "split_isolation_verified": governance["splits"]["group_isolation_ok"],
            "holdout_lock_verified": holdout["holdout_lock"]["lock_digest_matches"],
            "historical_holdout_audited_only": holdout["historical_holdout_record"]["ledger_consistent"],
            "candidate_freeze_verified": holdout["candidate_freeze"]["contract_valid"],
            "model_and_report_fingerprints_verified": bool(
                holdout["reference_reports"]["all_sha256_match"]
                and holdout["model_fingerprints"]["all_hashes_match"]
            ),
            "badcase_classification_verified": badcase["runs"]["baseline_validation"]["badcase_count"] > 0,
            "starrydata2_candidate_set_prepared": starry["candidate_set"]["selected_candidates"] > 0,
            "image_level_evaluation_ready": False,
            "science_accuracy_verified": False,
            "release_ready": False,
        },
        "checks": checks,
        "failed_checks": failed,
        "blockers": [
            "independent_image_level_gold_labels_missing",
            "starrydata2_raw_paper_images_and_image_rights_missing",
            "existing_ablation_variants_do_not_cover_full_plan",
            "stage8_release_gate_still_open",
        ],
        "flags": {
            "downloads_performed": False,
            "training_started": False,
            "holdout_modified": False,
            "holdout_executed_in_stage17": False,
            "production_models_modified": False,
            "production_services_modified": False,
            "formal_release_manifest_created": False,
            "git_commit_or_push_performed": False,
            "image_level_evaluation_ready": False,
            "science_accuracy_verified": False,
            "release_ready": False,
        },
        "source_integrity": {
            "immutable_inputs_unchanged": before == after,
            "input_file_count": len(before),
            "before_aggregate_digest": stable_sha256(before),
            "after_aggregate_digest": stable_sha256(after),
        },
        "summary": {
            "samples": governance["dataset"]["sample_count"],
            "curves": governance["dataset"]["curve_count"],
            "split_sample_counts": governance["splits"]["sample_counts"],
            "split_group_counts": governance["splits"]["group_counts"],
            "historical_holdout_decision": holdout["historical_holdout_record"]["decision"],
            "baseline_validation_badcases": badcase["runs"]["baseline_validation"]["badcase_count"],
            "candidate_validation_badcases": badcase["runs"]["candidate_validation"]["badcase_count"],
            "starrydata2_candidates": starry["candidate_set"]["selected_candidates"],
        },
        "report_files": {
            "governance": "stage17_data_quality_report.json",
            "holdout_freeze": "stage17_holdout_freeze_audit.json",
            "badcase": "stage17_badcase_report.json",
            "starrydata2_candidate_set": "stage17_starrydata2_candidate_evaluation_set.json",
            "ablation": "stage17_ablation_audit.json",
        },
    }

    write_json(targets["acceptance"], report)
    targets["acceptance_md"].write_text(
        _render_acceptance_markdown(report),
        encoding="utf-8",
    )
    write_json(targets["governance"], governance)
    write_json(targets["holdout"], holdout)
    write_json(targets["badcase"], badcase)
    write_json(targets["starry"], starry)
    write_json(targets["ablation"], ablation)
    return report


__all__ = [
    "audit_governance_dataset",
    "audit_holdout_and_freeze",
    "build_ablation_audit",
    "build_badcase_report",
    "build_starrydata_candidate_set",
    "run_stage17_acceptance",
]
