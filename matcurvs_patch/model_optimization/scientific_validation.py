"""WP9 scientific-validity foundations without running a new Holdout.

This module audits historical evaluation assets, validates the annotation and
Gold Dataset contracts, and provides deterministic metric helpers for a future
authorized Gold Dataset.  It never trains, evaluates a model on data, changes a
split, starts a service, or converts model/pseudo labels into human truth.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import sha256_file, stable_sha256
from matcurvs_patch.model_optimization.metrics import curve_count_metrics


WP9_CONTRACT_DIR = Path("configs/scientific_validation")
ANNOTATION_PROTOCOL_PATH = WP9_CONTRACT_DIR / "annotation_protocol.v1.json"
METRICS_CONTRACT_PATH = WP9_CONTRACT_DIR / "metrics.v1.json"
GOLD_DATASET_SPEC_PATH = WP9_CONTRACT_DIR / "gold_dataset.v1.json"
TOOL_QUALITY_SCHEMA_PATH = WP9_CONTRACT_DIR / "tool_quality.schema.v1.json"

HISTORICAL_HOLDOUT_CONSUMED_FOR_ROUND2 = True
HOLDOUT_REUSE_ALLOWED = False

ANNOTATION_STATUSES = frozenset({
    "accepted",
    "rejected",
    "request_changes",
    "abstain",
    "needs_review",
})

CURVE_VALIDITY_CONDITIONS = (
    "instance_extracted_correctly",
    "identity_unambiguous",
    "curve_count_and_relationships_correct",
    "legend_supported_or_explicit_abstain",
    "axis_calibration_valid",
    "numeric_error_within_approved_tolerance",
    "result_traceable",
)

_SERVING_ENTRYPOINTS: dict[str, tuple[str, ...]] = {
    "matcurvs-axis-yolo": (
        "matcurvs_patch/model_optimization/axis_calibration.py",
        "matcurvs_patch/official_pipeline.py",
        "matcurvs_patch/pipeline/extraction_pipeline.py",
    ),
    "matcurvs-legend-yolo": (
        "matcurvs_patch/official_pipeline.py",
        "matcurvs_patch/pipeline/extraction_pipeline.py",
        "mcp_servers/matcurvs_tool.py",
    ),
    "project-foreground-hybrid": (
        "matcurvs_patch/model_optimization/foreground.py",
        "matcurvs_patch/pipeline/extraction_pipeline.py",
        "mcp_servers/matcurvs_tool.py",
    ),
    "project-instance-router": (
        "mcp_servers/matcurvs_tool.py",
        "matcurvs_patch/model_optimization/embedding.py",
    ),
    "evidence-fusion-ranker-v3": (
        "matcurvs_patch/evidence_ranker.py",
        "mcp_servers/matcurvs_tool.py",
    ),
    "curve-connection-scorer-v1": (
        "matcurvs_patch/model_optimization/tracking.py",
        "mcp_servers/matcurvs_tool.py",
    ),
    "band-gap-rf-model": (
        "model_services/bandgap.py",
        "mcp_servers/property.py",
    ),
    "band-gap-rf-metadata": (
        "model_services/bandgap.py",
        "mcp_servers/property.py",
    ),
    "rag-qwen3-embedding-0-6b": (
        "mcp_servers/literature.py",
        "matcurvs_patch/runtime/model_bindings.py",
    ),
    "rag-bge-reranker-v2-m3": (
        "mcp_servers/literature.py",
        "matcurvs_patch/runtime/model_bindings.py",
    ),
}

HASH_CHECK_MAX_BYTES = 512 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}:{exc}"
    if not isinstance(payload, dict):
        return None, "not_a_json_object"
    return payload, None


def _relative_to_root(root: Path, path: Path) -> str | None:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _file_ref(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    result: dict[str, Any] = {
        "path": relative,
        "exists": path.exists(),
        "kind": None,
        "bytes": None,
        "sha256": None,
    }
    if not path.exists():
        return result
    if path.is_dir():
        files = [item for item in path.rglob("*") if item.is_file()]
        result["kind"] = "directory"
        result["file_count"] = len(files)
        result["bytes"] = sum(item.stat().st_size for item in files)
        return result
    result["kind"] = "file"
    result["bytes"] = path.stat().st_size
    result["sha256"] = sha256_file(path)
    return result


def _directory_inventory_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if not item.is_file():
            continue
        digest.update(item.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(item.stat().st_size).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def load_wp9_contracts(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    loaded: dict[str, Any] = {}
    errors: list[str] = []
    for name, relative in (
        ("annotation_protocol", ANNOTATION_PROTOCOL_PATH),
        ("metrics", METRICS_CONTRACT_PATH),
        ("gold_dataset", GOLD_DATASET_SPEC_PATH),
        ("tool_quality_schema", TOOL_QUALITY_SCHEMA_PATH),
    ):
        payload, error = _read_json_object(root / relative)
        if error or payload is None:
            errors.append(f"{relative.as_posix()}:{error or 'invalid'}")
        else:
            loaded[name] = payload
    if errors:
        raise ValueError("WP9 contracts unavailable: " + "; ".join(errors))
    return loaded


def validate_annotation_record(
    record: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one annotation or adjudicated record without inventing labels."""
    errors: list[str] = []
    required = [str(item) for item in protocol.get("required_record_fields") or []]
    for field in required:
        if field not in record or record.get(field) in (None, "", {}, []):
            errors.append(f"missing_required_field:{field}")
    if record.get("label_origin") != "human_manual":
        errors.append("label_origin_must_be_human_manual")
    if record.get("status") not in ANNOTATION_STATUSES:
        errors.append("annotation_status_invalid")
    if not isinstance(record.get("objects"), Mapping):
        errors.append("objects_must_be_an_object")
    if record.get("status") == "accepted":
        annotation_ids = record.get("independent_annotation_ids")
        if not isinstance(annotation_ids, list) or len(set(annotation_ids)) < 2:
            errors.append("accepted_annotation_requires_two_independent_annotations")
        if not str(record.get("reviewer_id") or "").strip():
            errors.append("accepted_annotation_requires_reviewer_id")
    return {
        "ok": not errors,
        "errors": errors,
        "boundary": "Validation checks contract shape and human provenance only; it does not judge scientific correctness.",
    }


def validate_gold_dataset_manifest(
    manifest: Mapping[str, Any],
    *,
    historical_panel_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Fail closed on pseudo-truth, missing rights and cross-split leakage."""
    errors: list[str] = []
    if manifest.get("schema_version") != "mat-ai/wp9-gold-dataset-manifest/v1":
        errors.append("schema_version_invalid")
    if manifest.get("materialized") is not True:
        errors.append("gold_dataset_not_materialized")
    if manifest.get("label_origin") != "human_manual":
        errors.append("gold_dataset_label_origin_must_be_human_manual")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        errors.append("materialized_gold_dataset_requires_samples")
        samples = []
    required_fields = (
        "sample_id",
        "paper_group_id",
        "source_image_sha256",
        "annotation_sha256",
        "label_origin",
        "rights_evidence_id",
        "split",
    )
    group_to_split: dict[str, str] = {}
    seen_samples: set[str] = set()
    for index, raw in enumerate(samples):
        if not isinstance(raw, Mapping):
            errors.append(f"samples[{index}]_must_be_object")
            continue
        for field in required_fields:
            if not str(raw.get(field) or "").strip():
                errors.append(f"samples[{index}]_missing_{field}")
        if raw.get("label_origin") != "human_manual":
            errors.append(f"samples[{index}]_label_origin_not_human_manual")
        split = str(raw.get("split") or "")
        if split not in {"train", "val", "holdout"}:
            errors.append(f"samples[{index}]_split_invalid")
        group = str(raw.get("paper_group_id") or "")
        if group:
            previous = group_to_split.get(group)
            if previous is not None and previous != split:
                errors.append(f"samples[{index}]_paper_group_crosses_splits")
            group_to_split[group] = split
        sample_id = str(raw.get("sample_id") or "")
        if sample_id in seen_samples:
            errors.append(f"samples[{index}]_duplicate_sample_id")
        seen_samples.add(sample_id)
        panel_id = str(raw.get("panel_id") or "")
        if historical_panel_ids and panel_id in historical_panel_ids:
            errors.append(f"samples[{index}]_reuses_historical_holdout_panel")
    return {
        "ok": not errors,
        "errors": errors,
        "sample_count": len(samples),
        "group_count": len(group_to_split),
        "boundary": "The validator cannot prove image permissions or annotation correctness without the referenced evidence files.",
    }


def _document_integrity(
    root: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    file_names = manifest.get("manifest_files") or {}
    declared = manifest.get("manifest_sha256") or {}
    checks: list[dict[str, Any]] = []
    for key in sorted(declared):
        relative = str(file_names.get(key) or "")
        path = root / "data" / "governance" / "matcurvs_l1_stage4_v1" / relative
        actual = sha256_file(path) if relative and path.is_file() else None
        expected = str(declared.get(key) or "")
        checks.append({
            "name": key,
            "path": (
                f"data/governance/matcurvs_l1_stage4_v1/{relative}"
                if relative else None
            ),
            "exists": path.is_file(),
            "expected_sha256": expected or None,
            "actual_sha256": actual,
            "match": bool(actual and expected and actual == expected),
        })
    return {
        "all_match": bool(checks) and all(item["match"] for item in checks),
        "checks": checks,
    }


def _round2_boundary(root: Path) -> dict[str, Any]:
    ledger_path = (
        "data/reports/matcurvs_round2/formal_holdout_execution_ledger/"
        "matcurvs-round2-short-span-v1.json"
    )
    gate_path = "data/reports/matcurvs_round2/formal_holdout_gate_v1/gate_report.json"
    ledger, ledger_error = _read_json_object(root / ledger_path)
    gate, gate_error = _read_json_object(root / gate_path)
    ledger_gate_path = str((ledger or {}).get("gate_report") or "").replace("\\", "/")
    declared_gate_sha = str((ledger or {}).get("gate_report_sha256") or "")
    actual_gate_sha = sha256_file(root / ledger_gate_path) if ledger_gate_path and (root / ledger_gate_path).is_file() else None
    completed = bool(
        ledger
        and ledger.get("status") == "completed"
        and ledger.get("candidate_id")
        and ledger.get("decision")
    )
    return {
        "source_refs": [
            _file_ref(root, ledger_path),
            _file_ref(root, gate_path),
        ],
        "ledger_error": ledger_error,
        "gate_error": gate_error,
        "historical_holdout_consumed_for_round2": HISTORICAL_HOLDOUT_CONSUMED_FOR_ROUND2,
        "holdout_reuse_allowed": HOLDOUT_REUSE_ALLOWED,
        "historical_role": "read_only_error_analysis_and_baseline_context",
        "execution": {
            "candidate_id": (ledger or {}).get("candidate_id"),
            "status": (ledger or {}).get("status"),
            "decision": (ledger or {}).get("decision"),
            "passed": (ledger or {}).get("passed"),
            "started_at": (ledger or {}).get("started_at"),
            "completed_at": (ledger or {}).get("completed_at"),
            "gate_decision": (gate or {}).get("decision"),
            "gate_passed": (gate or {}).get("passed"),
        },
        "evidence_checks": {
            "ledger_completed": completed,
            "gate_report_hash_declared": bool(declared_gate_sha),
            "gate_report_hash_match": bool(actual_gate_sha and declared_gate_sha == actual_gate_sha),
            "gate_decision_matches_ledger": bool(
                ledger and gate and ledger.get("decision") == gate.get("decision")
            ),
        },
    }


def _runtime_bindings(root: Path) -> dict[str, Any]:
    config_path = root / "config.json"
    config, config_error = _read_json_object(config_path)
    if config is None:
        return {
            "config_path": "config.json",
            "config_present": False,
            "config_error": config_error,
            "bindings": {},
        }
    try:
        from matcurvs_patch.runtime.model_bindings import bind_rag_runtime_models

        bound = bind_rag_runtime_models(root, config)
    except Exception as exc:  # pragma: no cover - defensive integration boundary
        return {
            "config_path": "config.json",
            "config_present": True,
            "config_error": f"{type(exc).__name__}:{exc}",
            "bindings": {},
        }
    safe: dict[str, Any] = {}
    for key, binding in bound.items():
        resolved_path = Path(binding.resolved_path) if binding.resolved_path else None
        relative = _relative_to_root(root, resolved_path) if resolved_path else None
        safe[key] = {
            "asset_id": binding.asset_id,
            "status": binding.status,
            "issue": binding.issue,
            "resolution_source": binding.resolution_source,
            "resolved_inside_project": relative is not None,
            "resolved_project_path": relative,
            "resolved_directory_name": (
                resolved_path.name if resolved_path and relative is None else None
            ),
            "manifest_repository": binding.manifest_repository,
            "manifest_revision": binding.manifest_revision,
        }
    return {
        "config_path": "config.json",
        "config_present": True,
        "config_error": None,
        "bindings": safe,
    }


def _audit_model_assets(
    root: Path,
    *,
    verify_hashes: bool,
    hash_limit_bytes: int,
) -> dict[str, Any]:
    relative = Path("deploy/model_assets.manifest.json")
    manifest, error = _read_json_object(root / relative)
    if manifest is None:
        return {
            "manifest": _file_ref(root, relative.as_posix()),
            "error": error,
            "assets": [],
            "summary": {"asset_count": 0, "verified_count": 0, "mismatch_count": 0},
        }
    runtime_bindings = _runtime_bindings(root)["bindings"]
    assets: list[dict[str, Any]] = []
    for raw in manifest.get("assets") or []:
        if not isinstance(raw, Mapping):
            continue
        asset_id = str(raw.get("id") or "")
        paths = [str(item) for item in (raw.get("paths") or [])]
        selected: Path | None = None
        selected_relative: str | None = None
        for path_text in paths:
            candidate = root / path_text
            if candidate.exists():
                selected = candidate
                selected_relative = path_text
                break
        expected_sha = str(raw.get("sha256") or "") or None
        expected_bytes = raw.get("bytes")
        record: dict[str, Any] = {
            "asset_id": asset_id,
            "role": raw.get("role"),
            "runtime": raw.get("runtime"),
            "profiles": list(raw.get("profiles") or []),
            "manifest_paths": paths,
            "expected_bytes": expected_bytes,
            "expected_sha256": expected_sha,
            "license_spdx": ((raw.get("license") or {}).get("spdx") if isinstance(raw.get("license"), Mapping) else None),
            "source_repository": ((raw.get("source") or {}).get("repository") if isinstance(raw.get("source"), Mapping) else None),
            "source_revision": (
                (raw.get("source") or {}).get("revision")
                if isinstance(raw.get("source"), Mapping)
                else None
            ),
            "download_repository": (
                (raw.get("download") or {}).get("repository")
                if isinstance(raw.get("download"), Mapping)
                else None
            ),
            "download_revision": (
                (raw.get("download") or {}).get("revision")
                if isinstance(raw.get("download"), Mapping)
                else None
            ),
            "project_path": selected_relative,
            "status": "missing",
            "size_verified": None,
            "hash_status": "not_checked",
            "hash_verified": False,
            "runtime_binding": None,
        }
        if selected is not None:
            if selected.is_file():
                actual_bytes = selected.stat().st_size
                record["kind"] = "file"
                record["actual_bytes"] = actual_bytes
                record["size_verified"] = (
                    expected_bytes is None or actual_bytes == int(expected_bytes)
                )
                if not verify_hashes or not expected_sha:
                    record["hash_status"] = "available_not_verified"
                elif actual_bytes > hash_limit_bytes:
                    record["hash_status"] = "skipped_large_file"
                    record["hash_limit_bytes"] = hash_limit_bytes
                else:
                    actual_sha = sha256_file(selected)
                    record["actual_sha256"] = actual_sha
                    record["hash_status"] = "verified" if actual_sha == expected_sha else "mismatch"
                    record["hash_verified"] = actual_sha == expected_sha
                if record["size_verified"] is False or record["hash_status"] == "mismatch":
                    record["status"] = "mismatch"
                elif record["hash_verified"]:
                    record["status"] = "verified"
                else:
                    record["status"] = "present_unverified"
            elif selected.is_dir():
                record["kind"] = "directory"
                record["directory_inventory_sha256"] = _directory_inventory_sha256(selected)
                record["file_count"] = sum(1 for item in selected.rglob("*") if item.is_file())
                record["actual_bytes"] = sum(
                    item.stat().st_size for item in selected.rglob("*") if item.is_file()
                )
                record["hash_status"] = "directory_inventory_only"
                record["status"] = "present_directory_unverified"
        if asset_id == "rag-qwen3-embedding-0-6b":
            binding = runtime_bindings.get("embedding")
        elif asset_id == "rag-bge-reranker-v2-m3":
            binding = runtime_bindings.get("reranker")
        else:
            binding = None
        if binding:
            record["runtime_binding"] = dict(binding)
            if record["status"] == "missing" and binding.get("status") == "ok":
                record["status"] = "runtime_bound_outside_project"
        assets.append(record)
    summary = {
        "asset_count": len(assets),
        "verified_count": sum(item["status"] == "verified" for item in assets),
        "present_unverified_count": sum(
            item["status"] in {"present_unverified", "present_directory_unverified"}
            for item in assets
        ),
        "runtime_bound_outside_project_count": sum(
            item["status"] == "runtime_bound_outside_project" for item in assets
        ),
        "mismatch_count": sum(item["status"] == "mismatch" for item in assets),
        "missing_count": sum(item["status"] == "missing" for item in assets),
    }
    return {
        "manifest": _file_ref(root, relative.as_posix()),
        "error": error,
        "hash_verification": {
            "requested": verify_hashes,
            "max_checked_file_bytes": hash_limit_bytes,
            "large_files_are_not_hashed_to_avoid_multi_gb_reads": True,
        },
        "assets": assets,
        "summary": summary,
    }


def _scan_training_code(root: Path) -> dict[str, Any]:
    patterns = (
        "scripts/train_*.py",
        "scripts/evaluate_*.py",
        "scripts/run_matcurvs_round2_*.py",
        "scripts/freeze_matcurvs_round2_*.py",
        "scripts/register_model_experiment.py",
        "scripts/validate_evaluation_report.py",
    )
    paths: set[str] = set()
    for pattern in patterns:
        for path in root.glob(pattern):
            relative = _relative_to_root(root, path)
            if relative:
                paths.add(relative)
    refs = [_file_ref(root, relative) for relative in sorted(paths)]
    return {
        "script_count": len(refs),
        "scripts": refs,
    }


def _scan_training_configs(root: Path) -> dict[str, Any]:
    patterns = (
        "configs/model_optimization/*.json",
        "configs/evaluation/*.json",
        "configs/evaluation/baselines/*.json",
        "configs/pseudolabels/*.json",
    )
    paths: set[str] = set()
    for pattern in patterns:
        for path in root.glob(pattern):
            relative = _relative_to_root(root, path)
            if relative:
                paths.add(relative)
    refs = [_file_ref(root, relative) for relative in sorted(paths)]
    return {
        "config_count": len(refs),
        "configs": refs,
    }


def _scan_experiment_records(root: Path) -> dict[str, Any]:
    registry_relative = "data/model_optimization_pilot/model_experiments.jsonl"
    registry_path = root / registry_relative
    registry_rows: list[dict[str, Any]] = []
    if registry_path.is_file():
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if isinstance(payload, dict):
                checkpoint = payload.get("checkpoint") if isinstance(payload.get("checkpoint"), Mapping) else {}
                checkpoint_path = str(checkpoint.get("path") or "")
                resolved = Path(checkpoint_path).expanduser() if checkpoint_path else None
                registry_rows.append({
                    "experiment_id": payload.get("experiment_id"),
                    "task": payload.get("task"),
                    "model_id": payload.get("model_id"),
                    "checkpoint_project_path": (
                        _relative_to_root(root, resolved)
                        if resolved is not None and resolved.exists()
                        else None
                    ),
                    "checkpoint_sha256": checkpoint.get("sha256"),
                    "created_at": payload.get("created_at"),
                })
    runs: list[dict[str, Any]] = []
    for path in sorted((root / "data" / "model_optimization_pilot").glob("*/training_run.json")):
        payload, error = _read_json_object(path)
        relative = _relative_to_root(root, path)
        if payload is None:
            runs.append({"path": relative, "error": error})
            continue
        model_path_text = str(payload.get("model_path") or "")
        model_path = Path(model_path_text).expanduser() if model_path_text else None
        config_path_text = str(payload.get("config_path") or "")
        config_path = Path(config_path_text).expanduser() if config_path_text else None
        runs.append({
            "path": relative,
            "sha256": sha256_file(path),
            "schema_version": payload.get("schema_version"),
            "task_hint": path.parent.name,
            "model_id": payload.get("model_id"),
            "training_script": payload.get("training_script"),
            "training_command": payload.get("training_command"),
            "config_project_path": (
                _relative_to_root(root, config_path)
                if config_path is not None and config_path.exists()
                else None
            ),
            "model_project_path": (
                _relative_to_root(root, model_path)
                if model_path is not None and model_path.exists()
                else None
            ),
            "declared_model_sha256": payload.get("model_sha256"),
            "holdout_used": (
                (payload.get("dataset") or {}).get("holdout_used")
                if isinstance(payload.get("dataset"), Mapping)
                else None
            ),
            "dataset_version": (
                (payload.get("dataset") or {}).get("version")
                if isinstance(payload.get("dataset"), Mapping)
                else None
            ),
        })
    return {
        "registry": {
            **_file_ref(root, registry_relative),
            "record_count": len(registry_rows),
        },
        "registry_records": registry_rows,
        "training_run_count": len(runs),
        "training_runs": runs,
    }


def _scan_serving_paths(root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for asset_id, paths in sorted(_SERVING_ENTRYPOINTS.items()):
        rows.append({
            "asset_id": asset_id,
            "entrypoints": [_file_ref(root, path) for path in paths],
            "execution_verified_by_wp9_0": False,
            "note": "WP9.0 records code paths only; no service or model inference is started.",
        })
    return {
        "binding_count": len(rows),
        "bindings": rows,
    }


def _summarize_stage10(root: Path) -> dict[str, Any]:
    names = (
        "stage10_acceptance.json",
        "task_coverage.json",
        "evaluation_protocol_audit.json",
        "experiment_registry_audit.json",
        "promotion_decision_audit.json",
        "baseline_manifest.json",
    )
    summary: dict[str, Any] = {}
    for name in names:
        relative = f"data/reports/stage10/{name}"
        payload, error = _read_json_object(root / relative)
        if payload is None:
            summary[name] = {"path": relative, "error": error}
            continue
        summary[name] = {
            "path": relative,
            "sha256": sha256_file(root / relative),
            "status": payload.get("status"),
            "ok": payload.get("ok"),
        }
        if name == "stage10_acceptance.json":
            summary[name]["release_ready"] = payload.get("release_ready")
        if name == "task_coverage.json":
            summary[name]["tasks"] = {
                task: (value or {}).get("status")
                for task, value in (payload.get("tasks") or {}).items()
                if isinstance(value, Mapping)
            }
        if name == "evaluation_protocol_audit.json":
            summary[name]["report_count"] = payload.get("report_count")
            summary[name]["invalid_report_count"] = payload.get("invalid_report_count")
        if name == "experiment_registry_audit.json":
            summary[name]["record_count"] = payload.get("record_count")
            summary[name]["invalid_record_count"] = payload.get("invalid_record_count")
        if name == "promotion_decision_audit.json":
            summary[name]["decision_count"] = payload.get("decision_count")
    return summary


def _summarize_error_propagation(root: Path) -> dict[str, Any]:
    relative = "data/reports/stage1_matcurvs/error_propagation_baseline.json"
    payload, error = _read_json_object(root / relative)
    if payload is None:
        return {"path": relative, "error": error, "available": False}
    auto_overall = ((payload.get("auto_k") or {}).get("overall") or {})
    oracle_overall = ((payload.get("oracle_k") or {}).get("overall") or {})
    directions = (payload.get("auto_k") or {}).get("by_count_direction") or {}
    direction_summary = {
        name: {
            key: row.get(key)
            for key in (
                "panels",
                "panel_lr05",
                "curve_weighted_lr05",
                "mean_matched_iou",
                "zero_lr05_panels",
            )
        }
        for name, row in directions.items()
        if isinstance(row, Mapping)
    }
    return {
        "path": relative,
        "sha256": sha256_file(root / relative),
        "available": True,
        "source_role": "historical_consumed_holdout_read_only_analysis",
        "new_evaluation_executed_by_wp9": False,
        "auto_k_overall": {
            key: auto_overall.get(key)
            for key in (
                "panels",
                "gt_curves",
                "exact_count_panels",
                "exact_count_rate",
                "mean_abs_count_error",
                "panel_lr05",
                "curve_weighted_lr05",
                "mean_matched_iou",
                "latency_seconds_p50",
                "latency_seconds_p95",
            )
        },
        "oracle_k_overall": {
            key: oracle_overall.get(key)
            for key in (
                "panels",
                "gt_curves",
                "panel_lr05",
                "curve_weighted_lr05",
                "mean_matched_iou",
                "latency_seconds_p50",
                "latency_seconds_p95",
            )
        },
        "auto_k_by_count_direction": direction_summary,
        "error_propagation": payload.get("error_propagation"),
        "availability": payload.get("availability"),
        "boundary": payload.get("boundary"),
    }


def audit_historical_results(
    project_root: str | Path,
    *,
    generated_at: str | None = None,
    verify_hashes: bool = True,
    hash_limit_bytes: int = HASH_CHECK_MAX_BYTES,
) -> dict[str, Any]:
    """Reconstruct the Stage4-Stage10 evidence boundary without re-evaluation."""
    root = Path(project_root).expanduser().resolve()
    governance_dir = root / "data" / "governance" / "matcurvs_l1_stage4_v1"
    manifest, manifest_error = _read_json_object(governance_dir / "dataset_manifest.json")
    split_manifest, split_error = _read_json_object(governance_dir / "split_manifest.json")
    holdout_lock, holdout_error = _read_json_object(governance_dir / "holdout_lock.json")
    dataset_report, report_error = _read_json_object(governance_dir / "dataset_report.json")
    integrity = _document_integrity(root, manifest or {}) if manifest else {"all_match": False, "checks": []}
    split_counts = dict((manifest or {}).get("split_counts") or {})
    curve_counts = dict((split_manifest or {}).get("curve_counts_by_split") or {})
    sample_total_match = bool(
        manifest
        and sum(int(value) for value in split_counts.values())
        == int(manifest.get("sample_count") or -1)
    )
    curve_total_match = bool(
        manifest
        and sum(int(value) for value in curve_counts.values())
        == int(manifest.get("curve_count") or -1)
    )
    holdout_set = set((holdout_lock or {}).get("locked_sample_ids") or [])
    expanded_holdout_set = set((split_manifest or {}).get("expanded_holdout_ids") or [])
    holdout_split_match = bool(holdout_set) and holdout_set == expanded_holdout_set
    dataset_audit = {
        "manifest": _file_ref(
            root,
            "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
        ),
        "split_manifest": _file_ref(
            root,
            "data/governance/matcurvs_l1_stage4_v1/split_manifest.json",
        ),
        "holdout_lock": _file_ref(
            root,
            "data/governance/matcurvs_l1_stage4_v1/holdout_lock.json",
        ),
        "dataset_report": _file_ref(
            root,
            "data/governance/matcurvs_l1_stage4_v1/dataset_report.json",
        ),
        "load_errors": {
            "dataset_manifest": manifest_error,
            "split_manifest": split_error,
            "holdout_lock": holdout_error,
            "dataset_report": report_error,
        },
        "identity": {
            "dataset_id": (manifest or {}).get("source"),
            "dataset_version": (manifest or {}).get("dataset_version"),
            "source_version": (manifest or {}).get("source_version"),
            "dataset_digest": (manifest or {}).get("dataset_digest"),
            "sample_count": (manifest or {}).get("sample_count"),
            "curve_count": (manifest or {}).get("curve_count"),
            "label_origin": (dataset_report or {}).get("label_origin"),
            "license_status": (dataset_report or {}).get("license_status"),
            "publication_eligible": (manifest or {}).get("publication_eligible"),
        },
        "splits": {
            "sample_counts": split_counts,
            "curve_counts": curve_counts,
            "holdout_locked": bool((manifest or {}).get("holdout_locked")),
            "holdout_group_count": (manifest or {}).get("holdout_group_count"),
            "locked_sample_count": len(holdout_set),
            "locked_group_count": len((holdout_lock or {}).get("locked_group_ids") or []),
        },
        "checks": {
            "sample_split_sum_matches_manifest": sample_total_match,
            "curve_split_sum_matches_manifest": curve_total_match,
            "holdout_lock_matches_expanded_holdout": holdout_split_match,
            "manifest_file_hashes": integrity,
        },
        "observed_files": sorted(
            _relative_to_root(root, path) or path.name
            for path in governance_dir.glob("*")
            if path.is_file()
        ) if governance_dir.is_dir() else [],
    }

    round2 = _round2_boundary(root)
    training_code = _scan_training_code(root)
    training_configs = _scan_training_configs(root)
    experiments = _scan_experiment_records(root)
    model_assets = _audit_model_assets(
        root,
        verify_hashes=verify_hashes,
        hash_limit_bytes=hash_limit_bytes,
    )
    serving_paths = _scan_serving_paths(root)
    stage10 = _summarize_stage10(root)
    error_propagation = _summarize_error_propagation(root)

    required_checks = {
        "dataset_manifest_present": manifest is not None,
        "dataset_manifest_hashes_match": bool(integrity.get("all_match")),
        "dataset_split_counts_match": sample_total_match and curve_total_match,
        "historical_holdout_locked": bool((manifest or {}).get("holdout_locked")),
        "holdout_lock_matches_split": holdout_split_match,
        "round2_execution_evidence_verified": bool(
            (round2.get("evidence_checks") or {}).get("ledger_completed")
            and (round2.get("evidence_checks") or {}).get("gate_report_hash_match")
            and (round2.get("evidence_checks") or {}).get("gate_decision_matches_ledger")
        ),
        "project_model_hash_mismatches_zero": (model_assets.get("summary") or {}).get("mismatch_count") == 0,
        "training_code_present": (training_code.get("script_count") or 0) > 0,
        "training_configs_present": (training_configs.get("config_count") or 0) > 0,
        "stage10_audit_present": all(
            not item.get("error")
            for item in stage10.values()
            if isinstance(item, Mapping)
        ),
    }
    warnings: list[str] = []
    if (model_assets.get("summary") or {}).get("runtime_bound_outside_project_count"):
        warnings.append("some optional model assets resolve through explicit external runtime bindings")
    if (model_assets.get("summary") or {}).get("missing_count"):
        warnings.append("some manifest assets are not present in project-local paths")
    if not (model_assets.get("runtime_binding") or {}):
        binding_summary = _runtime_bindings(root)
        if binding_summary.get("config_error"):
            warnings.append(f"runtime model binding audit incomplete: {binding_summary['config_error']}")

    return {
        "schema_version": "mat-ai/wp9-historical-audit/v1",
        "generated_at": generated_at or utc_now(),
        "scope": "read_only_stage4_stage10_model_data_metric_and_serving_audit",
        "status": (
            "verified_historical_audit"
            if all(required_checks.values())
            else "needs_review"
        ),
        "historical_boundary": {
            "historical_holdout_consumed_for_round2": HISTORICAL_HOLDOUT_CONSUMED_FOR_ROUND2,
            "holdout_reuse_allowed": HOLDOUT_REUSE_ALLOWED,
            "allowed_use": [
                "historical_error_analysis",
                "baseline_context",
                "regression_context",
            ],
            "forbidden_use": [
                "new_hyperparameter_or_threshold_tuning",
                "new_candidate_promotion_evidence",
                "training_data",
                "independent_gold_dataset_replacement",
            ],
        },
        "data_governance": dataset_audit,
        "round2_holdout": round2,
        "training_code": training_code,
        "training_configs": training_configs,
        "experiments": experiments,
        "model_assets": model_assets,
        "serving_paths": serving_paths,
        "evaluation_evidence": stage10,
        "historical_error_propagation": error_propagation,
        "audit_checks": required_checks,
        "warnings": warnings,
        "limitations": [
            "模型文件存在或哈希一致不等于科学准确率已验证。",
            "该审计不加载模型、不启动服务、不执行训练，也不重新运行历史 Holdout。",
            "历史 Holdout 结果只能用于错误分析和回归背景，不能作为新候选的独立证明。",
        ],
    }


def build_gold_dataset_manifest(
    project_root: str | Path,
    historical_audit: Mapping[str, Any],
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    existing = root / "datasets" / "gold" / "manifest.json"
    blocking_reasons = [
        "no authorized paper-image source registry with per-record rights evidence",
        "no completed independent double-human annotation and arbitration",
        "no sealed holdout custodian approval",
        "G7 metrics, thresholds and formal evaluation authorization have not been approved",
    ]
    return {
        "schema_version": "mat-ai/wp9-gold-dataset-manifest/v1",
        "generated_at": generated_at or utc_now(),
        "status": "blocked_not_materialized",
        "materialized": False,
        "existing_dataset_manifest_found": existing.is_file(),
        "existing_dataset_manifest_path": "datasets/gold/manifest.json" if existing.is_file() else None,
        "sample_count": 0,
        "group_count": 0,
        "image_count": 0,
        "annotation_count": 0,
        "review_count": 0,
        "label_origin": "human_manual",
        "splits": {"train": 0, "val": 0, "holdout": 0},
        "samples": [],
        "historical_holdout_consumed_for_round2": True,
        "historical_holdout_reuse_allowed": False,
        "source_rights_verified": False,
        "double_human_annotation_verified": False,
        "paper_group_isolation_verified": False,
        "holdout_locked": False,
        "blocking_reasons": blocking_reasons,
        "g7_ready": False,
        "historical_audit_status": historical_audit.get("status"),
        "boundary": (
            "这是未物化的 Gold Dataset 清单，不是空数据集，也不是可运行评测集。"
            "在每张图片的权利证据和人工双标注完成前，不得写入样本或宣称科学验证。"
        ),
    }


def panel_detection_metrics(
    ground_truth_boxes: Sequence[Any],
    predicted_boxes: Sequence[Any],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Return deterministic panel-detection metrics using Hungarian matching."""
    def box(value: Any) -> tuple[float, float, float, float]:
        if isinstance(value, Mapping):
            return (
                float(value["x1"]),
                float(value["y1"]),
                float(value["x2"]),
                float(value["y2"]),
            )
        if isinstance(value, Sequence) and len(value) == 4:
            return tuple(float(item) for item in value)  # type: ignore[return-value]
        raise ValueError("box must be {x1,y1,x2,y2} or a four-item sequence")

    def iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
        x1 = max(left[0], right[0])
        y1 = max(left[1], right[1])
        x2 = min(left[2], right[2])
        y2 = min(left[3], right[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
        right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
        union = left_area + right_area - intersection
        return float(intersection / union) if union > 0 else 0.0

    truth = [box(item) for item in ground_truth_boxes]
    predicted = [box(item) for item in predicted_boxes]
    if not truth and not predicted:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "iou": 1.0,
            "matched_iou": 1.0,
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
        }
    if not truth or not predicted:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "iou": 0.0,
            "matched_iou": None,
            "true_positive": 0,
            "false_positive": len(predicted),
            "false_negative": len(truth),
        }
    matrix = [[iou(target, candidate) for candidate in predicted] for target in truth]
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        rows, columns = linear_sum_assignment(-np.asarray(matrix, dtype=float))
        pairs = [(int(row), int(column)) for row, column in zip(rows, columns)]
    except ImportError:  # pragma: no cover - deterministic fallback
        candidates = sorted(
            (
                (matrix[row][column], row, column)
                for row in range(len(truth))
                for column in range(len(predicted))
            ),
            reverse=True,
        )
        used_rows: set[int] = set()
        used_columns: set[int] = set()
        pairs: list[tuple[int, int]] = []
        for _, row, column in candidates:
            if row in used_rows or column in used_columns:
                continue
            used_rows.add(row)
            used_columns.add(column)
            pairs.append((row, column))
    matched = [matrix[row][column] for row, column in pairs if matrix[row][column] >= iou_threshold]
    true_positive = len(matched)
    false_positive = len(predicted) - true_positive
    false_negative = len(truth) - true_positive
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(truth) if truth else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_iou = sum(matched) / len(matched) if matched else None
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(mean_iou) if mean_iou is not None else None,
        "matched_iou": float(mean_iou) if mean_iou is not None else None,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def curve_count_metrics_with_direction(
    truth: Sequence[int],
    predicted: Sequence[int | None],
) -> dict[str, Any]:
    base = curve_count_metrics(truth, predicted)
    observed = [
        (int(target), int(prediction))
        for target, prediction in zip(truth, predicted)
        if prediction is not None
    ]
    denominator = len(truth)
    return {
        "exact_k_rate": base.get("exact_k_rate"),
        "mean_abs_error": base.get("mean_abs_error"),
        "overcount_rate": (
            sum(prediction > target for target, prediction in observed) / denominator
            if denominator else None
        ),
        "undercount_rate": (
            sum(prediction < target for target, prediction in observed) / denominator
            if denominator else None
        ),
        "within_1_rate": base.get("within_1_rate"),
        "abstention_rate": base.get("abstention_rate"),
    }


def numeric_recovery_metrics(
    truth_values: Sequence[float],
    predicted_values: Sequence[float | None],
    *,
    reference_range: float | None = None,
) -> dict[str, Any]:
    if len(truth_values) != len(predicted_values):
        raise ValueError("truth and predicted lengths differ")
    errors: list[float] = []
    missing = 0
    for truth, prediction in zip(truth_values, predicted_values):
        target = float(truth)
        if not math.isfinite(target):
            raise ValueError("truth values must be finite")
        if prediction is None:
            missing += 1
            continue
        value = float(prediction)
        if not math.isfinite(value):
            missing += 1
            continue
        errors.append(abs(value - target))
    if reference_range is None and truth_values:
        finite_truth = [float(value) for value in truth_values]
        reference_range = max(finite_truth) - min(finite_truth)
    if not errors:
        return {
            "pointwise_mae": None,
            "normalized_coordinate_error": None,
            "p95_error": None,
            "missing_point_rate": missing / len(truth_values) if truth_values else None,
            "evaluated_points": 0,
        }
    ordered = sorted(errors)
    rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
    normalized = (
        sum(errors) / len(errors) / reference_range
        if reference_range is not None and reference_range > 0
        else None
    )
    return {
        "pointwise_mae": sum(errors) / len(errors),
        "normalized_coordinate_error": normalized,
        "p95_error": ordered[rank],
        "missing_point_rate": missing / len(truth_values),
        "evaluated_points": len(errors),
    }


def evaluate_curve_scientific_validity(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute the WP9 E2E rate; missing data returns null rather than zero."""
    if not records:
        return {
            "eligible_curves": 0,
            "scientifically_valid_curves": 0,
            "scientifically_valid_result_rate": None,
            "failure_counts": {},
        }
    failure_counts: dict[str, int] = {}
    valid_count = 0
    for record in records:
        failures = [
            condition for condition in CURVE_VALIDITY_CONDITIONS
            if record.get(condition) is not True
        ]
        if not failures:
            valid_count += 1
        for condition in failures:
            failure_counts[condition] = failure_counts.get(condition, 0) + 1
    return {
        "eligible_curves": len(records),
        "scientifically_valid_curves": valid_count,
        "scientifically_valid_result_rate": valid_count / len(records),
        "failure_counts": failure_counts,
        "required_conditions": list(CURVE_VALIDITY_CONDITIONS),
        "boundary": "该比例只适用于冻结、独立、人工真值 Gold Dataset；不能用模型自检分替代。",
    }


def build_pre_g7_readiness(
    root: str | Path,
    historical_audit: Mapping[str, Any],
    gold_manifest: Mapping[str, Any],
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    contracts = load_wp9_contracts(root)
    g7_requirements = [
        {
            "id": "authorized_source_registry",
            "met": False,
            "detail": "需要逐图记录来源与图片使用权的获批 Source Registry。",
        },
        {
            "id": "independent_paper_groups",
            "met": False,
            "detail": "新数据集必须与既有 MatCurvs Train/Validation/Holdout 及 Round 2 论文组隔离。",
        },
        {
            "id": "double_human_annotation",
            "met": False,
            "detail": "需要两名独立人工标注者、争议仲裁和不可变修订记录。",
        },
        {
            "id": "annotation_protocol_approved",
            "met": False,
            "detail": "人工确认 WP9.1 标注状态、字段、仲裁和 abstain 规则。",
        },
        {
            "id": "metrics_and_thresholds_approved",
            "met": False,
            "detail": "人工确认 WP9.3-9.5 指标、容差、分母和停止条件。",
        },
        {
            "id": "sealed_holdout_and_execution_authorization",
            "met": False,
            "detail": "Holdout 封存、保管人批准和正式评测执行授权。",
        },
    ]
    return {
        "schema_version": "mat-ai/wp9-pre-g7-readiness/v1",
        "generated_at": generated_at or utc_now(),
        "stage": "WP9-pre-G7",
        "wp9_started": True,
        "wp9_0_status": historical_audit.get("status"),
        "contracts_loaded": sorted(contracts),
        "historical_holdout_consumed_for_round2": HISTORICAL_HOLDOUT_CONSUMED_FOR_ROUND2,
        "holdout_reuse_allowed": HOLDOUT_REUSE_ALLOWED,
        "gold_dataset_status": gold_manifest.get("status"),
        "gold_dataset_materialized": bool(gold_manifest.get("materialized")),
        "formal_evaluation_executed": False,
        "scientifically_verified": False,
        "g7_ready": all(item["met"] for item in g7_requirements),
        "g7_requirements": g7_requirements,
        "g7_blockers": [item["id"] for item in g7_requirements if not item["met"]],
        "next_gate": "G7",
        "wp9_complete": False,
        "release_ready": False,
        "boundary": (
            "当前完成 WP9 的历史审计与评测准备，不等于完成独立科学验证。"
            "未获 G7 人工确认前不得运行正式 Gold 评测，也不得把历史 Holdout 当作新 Gold。"
        ),
    }


def package_content_digest(payload: Mapping[str, Any]) -> str:
    """Return a stable digest for generated evidence excluding a digest field."""
    core = {key: value for key, value in payload.items() if key != "content_digest"}
    return stable_sha256(core)
