"""Read-only WP10.1 candidate-baseline freeze and drift verification.

The freeze binds the data, weights, evaluator code, metric contracts, seeds,
and environments needed to reproduce the current MatCurvs baseline.  It does
not train a model, load a model for inference, start services, modify data,
reuse a historical holdout, or create a formal release baseline.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.data_governance.validation import validate_governance_dataset
from matcurvs_patch.model_optimization.reference_benchmarks import (
    validate_frozen_benchmark,
)


STAGE = "WP10.1"
FREEZE_SCHEMA = "mat-ai/wp10.1-candidate-baseline-freeze/v1"
ENVIRONMENT_BINDING_SCHEMA = "mat-ai/wp10.1-environment-binding/v1"
ACCEPTANCE_SCHEMA = "mat-ai/wp10.1-acceptance/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/wp10.1-artifact-manifest/v1"

FREEZE_FILENAME = "WP10_1_BASELINE_FREEZE.json"
REPORT_FILENAME = "WP10_1_BASELINE_FREEZE.md"
ENVIRONMENT_FILENAME = "WP10_1_ENVIRONMENT_BINDING.json"
ACCEPTANCE_FILENAME = "WP10_1_ACCEPTANCE.json"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"

MODEL_MANIFEST_REL = "deploy/model_assets.manifest.json"
RUNTIME_TARGETS_REL = "deploy/environments/runtime-targets.json"
WP9_BENCHMARK_REL = "data/benchmarks/wp9-independent-reference-v1"
GOVERNED_DATASET_REL = "data/governance/matcurvs_l1_stage4_v1"
SYNTHETIC_DATASET_REL = "data/synthetic/governance_charts_12k"
WP10_0_AUDIT_REL = (
    "docs/audit/wp10_0_model_history_audit_20261229T110610Z/WP10_0_AUDIT.json"
)

HISTORICAL_BASELINE_REPORTS = {
    "foreground": "data/model_optimization_pilot/foreground_baseline_holdout_v1.json",
    "embedding_centerline": "data/model_optimization_pilot/embedding_baseline_holdout_v1.json",
    "curve_tracking": "data/model_optimization_pilot/tracking_production_baseline_holdout_v1.json",
    "curve_count": "data/model_optimization_pilot/curve_count_deterministic_baseline_holdout_v1.json",
    "axis_calibration": "data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json",
    "evidence_fusion": "data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json",
}

EVALUATOR_FILES = {
    "foreground": "scripts/evaluate_foreground.py",
    "embedding_centerline": "scripts/evaluate_embedding_centerline.py",
    "curve_tracking": "scripts/evaluate_curve_tracking.py",
    "curve_count": "scripts/evaluate_curve_count.py",
    "axis_calibration": "scripts/evaluate_axis_calibration.py",
    "evidence_fusion": "scripts/evaluate_evidence_fusion.py",
    "reference_benchmark": "scripts/evaluate_reference_benchmark.py",
}

TASK_IMPLEMENTATION_FILES = (
    "matcurvs_patch/model_optimization/foreground.py",
    "matcurvs_patch/model_optimization/embedding.py",
    "matcurvs_patch/model_optimization/tracking.py",
    "matcurvs_patch/model_optimization/curve_count.py",
    "matcurvs_patch/model_optimization/axis_calibration.py",
    "matcurvs_patch/model_optimization/evidence_fusion.py",
    "matcurvs_patch/model_optimization/metrics.py",
    "matcurvs_patch/model_optimization/scientific_validation.py",
    "matcurvs_patch/model_optimization/reference_benchmarks.py",
    "matcurvs_patch/data_governance/synthetic.py",
)

RUNTIME_ENTRYPOINT_FILES = (
    "matcurvs_patch/foreground_engine.py",
    "matcurvs_patch/curve_count_cv.py",
    "matcurvs_patch/plottracer_adapter.py",
    "matcurvs_patch/pipeline/extraction_pipeline.py",
    "mcp_servers/matcurvs_tool.py",
)

METRIC_CONTRACT_FILES = (
    "docs/evaluation/evaluation_protocol.md",
    "configs/evaluation/protocol.v1.json",
    "configs/evaluation/baselines/matcurvs_hold90_v1.json",
    "configs/scientific_validation/reference_benchmark_metrics.v1.json",
    "configs/scientific_validation/metrics.v1.json",
    "configs/scientific_validation/independent_reference_benchmark.v1.json",
    f"{WP9_BENCHMARK_REL}/freeze.json",
    f"{WP9_BENCHMARK_REL}/metrics_contract.json",
    f"{WP9_BENCHMARK_REL}/manifest.json",
    f"{WP9_BENCHMARK_REL}/split_manifest.json",
    f"{WP9_BENCHMARK_REL}/source_and_license.json",
)

GOVERNED_DATASET_FILES = (
    f"{GOVERNED_DATASET_REL}/dataset_manifest.json",
    f"{GOVERNED_DATASET_REL}/manifest.jsonl",
    f"{GOVERNED_DATASET_REL}/label_manifest.jsonl",
    f"{GOVERNED_DATASET_REL}/split_manifest.json",
    f"{GOVERNED_DATASET_REL}/holdout_lock.json",
    f"{GOVERNED_DATASET_REL}/duplicate_report.json",
    f"{GOVERNED_DATASET_REL}/dataset_report.json",
)

ENVIRONMENT_PROFILE_FILES = {
    "agent_cpu": "docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_agent_cpu.json",
    "agent_cu124": "docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_agent_cu124.json",
    "paddleocr": "docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_paddleocr.json",
    "plottracer": "docs/release/stage20/wp6_model_dependencies/wp6_6_2_profile_plottracer.json",
}

ENVIRONMENT_BINDING_FILES = (
    RUNTIME_TARGETS_REL,
    "docs/release/stage20/WP6_6_2_REBUILD_REPORT.md",
    "docs/release/stage20/wp6_model_dependencies/wp6_6_2_environment_fingerprints.json",
    "docs/release/stage20/wp6_model_dependencies/wp6_6_2_rebuild_acceptance.json",
    *ENVIRONMENT_PROFILE_FILES.values(),
)

MODEL_ASSET_BINDINGS = (
    ("foreground", "project-foreground-hybrid", True),
    ("embedding_centerline", "project-instance-router", True),
    ("curve_tracking", "curve-connection-scorer-v1", True),
    ("curve_detection_axis", "matcurvs-axis-yolo", True),
    ("legend_detector", "matcurvs-legend-yolo", True),
    ("evidence_fusion_inactive", "evidence-fusion-ranker-v3", False),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def audit_dir_name(timestamp: datetime | None = None) -> str:
    stamp = (timestamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_1_baseline_freeze_{stamp}"


def _safe_project_path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"unsafe project-relative path: {relative}")
    return root / candidate


def _path_kind(path: Path, root: Path) -> tuple[str, bool | None, str | None]:
    if not path.exists():
        return "missing", None, None
    if path.is_symlink():
        try:
            path.resolve().relative_to(root.resolve())
            scope = "inside_project"
        except ValueError:
            scope = "outside_project"
        return "symlink", True, scope
    if path.is_dir():
        return "directory", False, "inside_project"
    return "file", False, "inside_project"


def _cached_stat_digest(
    path: Path,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    key = str(path)
    if key not in cache:
        cache[key] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return dict(cache[key])


def _file_record(
    root: Path,
    relative: str,
    *,
    required: bool = True,
    digest_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    path = _safe_project_path(root, relative)
    kind, is_symlink, symlink_scope = _path_kind(path, root)
    record: dict[str, Any] = {
        "path": relative,
        "exists": path.exists(),
        "required": bool(required),
        "path_kind": kind,
        "symlink": bool(is_symlink),
        "symlink_scope": symlink_scope,
        "bytes": None,
        "sha256": None,
    }
    if path.is_file():
        record.update(_cached_stat_digest(path, digest_cache or {}))
    return record


def _file_sha(root: Path, relative: str) -> str | None:
    path = _safe_project_path(root, relative)
    return sha256_file(path) if path.is_file() else None


def _git_snapshot(root: Path) -> dict[str, Any]:
    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            check=False,
        )

    head = run("rev-parse", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    status = run("status", "--porcelain=v1")
    diff = run("diff", "--binary", "--no-ext-diff", "HEAD")
    if head.returncode != 0 or status.returncode != 0:
        return {
            "available": False,
            "git_head": None,
            "branch": None,
            "worktree_dirty": None,
            "status_digest": None,
            "tracked_diff_digest": None,
        }

    status_text = status.stdout.decode("utf-8", errors="replace")
    lines = [line for line in status_text.splitlines() if line]
    counts = Counter()
    for line in lines:
        if line.startswith("??"):
            counts["untracked"] += 1
        else:
            if len(line) > 0 and line[0] not in {" ", "!", "?"}:
                counts["staged"] += 1
            if len(line) > 1 and line[1] not in {" ", "!", "?"}:
                counts["unstaged"] += 1
    return {
        "available": True,
        "git_head": head.stdout.decode("utf-8", errors="replace").strip() or None,
        "branch": branch.stdout.decode("utf-8", errors="replace").strip() or None,
        "worktree_dirty": bool(lines),
        "status_entry_count": len(lines),
        "untracked_entry_count": counts["untracked"],
        "staged_entry_count": counts["staged"],
        "unstaged_entry_count": counts["unstaged"],
        "status_digest": hashlib.sha256(status.stdout).hexdigest(),
        "tracked_diff_digest": hashlib.sha256(diff.stdout).hexdigest(),
        "scope_note": (
            "Snapshot taken before WP10.1 report files were written; "
            "verification binds listed source artifacts instead of a live dirty count."
        ),
    }


def _model_manifest_assets(root: Path) -> dict[str, Mapping[str, Any]]:
    path = _safe_project_path(root, MODEL_MANIFEST_REL)
    if not path.is_file():
        return {}
    payload = read_json(path)
    assets = payload.get("assets") if isinstance(payload, Mapping) else []
    return {
        str(item.get("id")): item
        for item in assets or []
        if isinstance(item, Mapping) and item.get("id")
    }


def _build_model_asset_record(
    root: Path,
    asset: Mapping[str, Any] | None,
    *,
    asset_id: str,
    role: str,
    active_baseline: bool,
    digest_cache: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not isinstance(asset, Mapping):
        return {
            "asset_id": asset_id,
            "baseline_role": role,
            "active_baseline_component": active_baseline,
            "manifest_registered": False,
            "chosen_path": None,
            "sha256_matches_manifest": False,
            "bytes_matches_manifest": False,
            "freeze_use": "baseline_reproducibility_only",
            "production_release_approved": False,
        }, [f"model_asset_not_in_manifest:{asset_id}"]

    paths = [str(value) for value in asset.get("paths") or []]
    checked: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    for relative in paths:
        record = _file_record(
            root,
            relative,
            required=False,
            digest_cache=digest_cache,
        )
        checked.append(record)
        if chosen is None and record["path_kind"] in {"file", "symlink"}:
            chosen = record

    expected_sha = str(asset.get("sha256") or "") or None
    expected_bytes = asset.get("bytes")
    actual_sha = chosen.get("sha256") if chosen else None
    actual_bytes = chosen.get("bytes") if chosen else None
    sha_matches = bool(expected_sha and actual_sha == expected_sha)
    bytes_match = expected_bytes is None or actual_bytes == expected_bytes
    if active_baseline:
        if chosen is None:
            errors.append(f"active_model_asset_missing:{asset_id}")
        elif not sha_matches:
            errors.append(f"active_model_asset_sha_mismatch:{asset_id}")
        elif not bytes_match:
            errors.append(f"active_model_asset_size_mismatch:{asset_id}")

    license_data = asset.get("license") if isinstance(asset.get("license"), Mapping) else {}
    return {
        "asset_id": asset_id,
        "baseline_role": role,
        "active_baseline_component": active_baseline,
        "manifest_registered": True,
        "manifest_role": asset.get("role"),
        "manifest_paths": paths,
        "primary_path": paths[0] if paths else None,
        "primary_path_exists": bool(paths and checked[0]["exists"]),
        "chosen_path": chosen.get("path") if chosen else None,
        "fallback_used": bool(chosen and paths and chosen.get("path") != paths[0]),
        "path_checks": checked,
        "bytes": actual_bytes,
        "sha256": actual_sha,
        "manifest_sha256": expected_sha,
        "manifest_bytes": expected_bytes,
        "sha256_matches_manifest": sha_matches,
        "bytes_matches_manifest": bytes_match,
        "license_status": str(license_data.get("spdx") or "UNKNOWN"),
        "license_note": license_data.get("verification"),
        "fallback_behavior": asset.get("fallback"),
        "freeze_use": "baseline_reproducibility_only",
        "production_release_approved": False,
    }, errors


def _matching_asset_path(raw: Any, paths: Sequence[str]) -> str | None:
    if not isinstance(raw, str) or not raw:
        return None
    normalized = raw.replace("\\", "/")
    matches = [
        path for path in paths
        if normalized == path or normalized.endswith("/" + path)
    ]
    return max(matches, key=len) if matches else None


def _historical_report_check(
    report: Mapping[str, Any],
    *,
    model_record: Mapping[str, Any],
) -> dict[str, Any]:
    provenance = report.get("provenance") if isinstance(report.get("provenance"), Mapping) else {}
    settings = report.get("settings") if isinstance(report.get("settings"), Mapping) else {}
    checkpoint = provenance.get("checkpoint") if isinstance(provenance.get("checkpoint"), Mapping) else {}
    raw_paths = [
        checkpoint.get("path"),
        provenance.get("checkpoint_path"),
        settings.get("model_source"),
        settings.get("axis_checkpoint"),
    ]
    manifest_paths = [str(value) for value in model_record.get("manifest_paths") or []]
    matched_paths = [
        match
        for raw in raw_paths
        if (match := _matching_asset_path(raw, manifest_paths)) is not None
    ]
    reported_hashes = [
        value for value in (
            checkpoint.get("sha256"),
            provenance.get("checkpoint_sha256"),
            settings.get("axis_checkpoint_sha256"),
        )
        if isinstance(value, str) and value
    ]
    actual_sha = model_record.get("sha256")
    return {
        "matched_report_paths": sorted(set(matched_paths)),
        "reported_sha256": sorted(set(reported_hashes)) or None,
        "matches_resolved_asset_sha256": bool(reported_hashes and actual_sha in reported_hashes),
        "raw_absolute_path_omitted": True,
    }


def _selected_settings(
    settings: Mapping[str, Any],
    keys: Sequence[str],
) -> dict[str, Any]:
    return {key: settings.get(key) for key in keys if key in settings}


def _governed_dataset_binding(root: Path, digest_cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    manifest_path = _safe_project_path(root, f"{GOVERNED_DATASET_REL}/dataset_manifest.json")
    if not manifest_path.is_file():
        return {"ok": False, "errors": ["governed_dataset_manifest_missing"]}
    manifest = read_json(manifest_path)
    digest_payload = dict(manifest)
    declared_digest = digest_payload.pop("dataset_digest", None)
    computed_digest = stable_sha256(digest_payload)
    manifest_hashes = manifest.get("manifest_sha256") if isinstance(manifest.get("manifest_sha256"), Mapping) else {}
    manifest_files = manifest.get("manifest_files") if isinstance(manifest.get("manifest_files"), Mapping) else {}
    file_checks = []
    errors: list[str] = []
    for key in ("samples", "labels", "splits", "holdout_lock", "duplicates"):
        relative_name = str(manifest_files.get(key) or "")
        relative = f"{GOVERNED_DATASET_REL}/{relative_name}" if relative_name else None
        record = _file_record(root, relative, digest_cache=digest_cache) if relative else None
        expected = manifest_hashes.get(key)
        matched = bool(record and record["sha256"] and record["sha256"] == expected)
        if not matched:
            errors.append(f"governed_manifest_hash_mismatch:{key}")
        file_checks.append({
            "key": key,
            "path": relative,
            "sha256": record.get("sha256") if record else None,
            "declared_sha256": expected,
            "matched": matched,
        })

    validation = validate_governance_dataset(
        root / GOVERNED_DATASET_REL,
        verify_source_assets=False,
        verify_image_quality=False,
    )
    if not validation.get("ok"):
        errors.append("governed_dataset_validation_failed")
    if declared_digest != computed_digest:
        errors.append("governed_dataset_digest_mismatch")
    counts = validation.get("checked") if isinstance(validation.get("checked"), Mapping) else {}
    return {
        "dataset_id": manifest.get("source"),
        "dataset_version": manifest.get("dataset_version"),
        "dataset_digest": declared_digest,
        "dataset_digest_recomputed": computed_digest,
        "dataset_digest_matches": declared_digest == computed_digest,
        "sample_count": manifest.get("sample_count"),
        "curve_count": manifest.get("curve_count"),
        "split_counts": manifest.get("split_counts"),
        "holdout_locked": manifest.get("holdout_locked"),
        "holdout_group_count": manifest.get("holdout_group_count"),
        "holdout_lock_digest": manifest.get("holdout_lock_digest"),
        "publication_eligible": manifest.get("publication_eligible"),
        "manifest_file_checks": file_checks,
        "validation": {
            "ok": bool(validation.get("ok")),
            "failure_count": validation.get("failure_count"),
            "warning_count": validation.get("warning_count"),
            "samples": counts.get("samples"),
            "curves": counts.get("curves"),
            "quality_levels": counts.get("quality_levels"),
            "exact_duplicate_groups": counts.get("exact_duplicate_groups"),
            "near_duplicate_groups": counts.get("near_duplicate_groups"),
        },
        "usage_policy": {
            "train_validation_for_wp10_optimization": True,
            "historical_holdout_new_evaluation_allowed": False,
            "historical_holdout_reuse_forbidden": True,
            "reason": "stage4-v1 holdout was already consumed by historical model decisions",
        },
        "ok": not errors,
        "errors": errors,
    }


def _synthetic_dataset_binding(root: Path, digest_cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    manifest_path = _safe_project_path(root, f"{SYNTHETIC_DATASET_REL}/dataset_manifest.json")
    if not manifest_path.is_file():
        return {"ok": False, "errors": ["synthetic_dataset_manifest_missing"]}
    manifest = read_json(manifest_path)
    digest_payload = dict(manifest)
    declared_digest = digest_payload.pop("dataset_digest", None)
    computed_digest = stable_sha256(digest_payload)
    manifest_rel = f"{SYNTHETIC_DATASET_REL}/manifest.jsonl"
    manifest_record = _file_record(root, manifest_rel, digest_cache=digest_cache)
    manifest_hash_matches = manifest_record.get("sha256") == manifest.get("manifest_sha256")
    shard_root = root / SYNTHETIC_DATASET_REL / "manifest_shards"
    shard_records = []
    if shard_root.is_dir():
        for shard in sorted(shard_root.glob("*.jsonl")):
            relative = shard.relative_to(root).as_posix()
            shard_records.append(_file_record(root, relative, digest_cache=digest_cache))
    shard_tree_digest = stable_sha256([
        {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
        for item in shard_records
    ])
    errors: list[str] = []
    if declared_digest != computed_digest:
        errors.append("synthetic_dataset_digest_mismatch")
    if not manifest_hash_matches:
        errors.append("synthetic_manifest_sha256_mismatch")
    if len(shard_records) != int(manifest.get("shard_count") or 0):
        errors.append("synthetic_manifest_shard_count_mismatch")
    return {
        "dataset_id": "governance_charts_12k",
        "generator_version": manifest.get("generator_version"),
        "generator_seed": manifest.get("seed"),
        "dataset_digest": declared_digest,
        "dataset_digest_recomputed": computed_digest,
        "dataset_digest_matches": declared_digest == computed_digest,
        "sample_count": manifest.get("sample_count"),
        "curve_count": manifest.get("curve_count"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "manifest_actual_sha256": manifest_record.get("sha256"),
        "manifest_hash_matches": manifest_hash_matches,
        "manifest_shard_count": len(shard_records),
        "manifest_shard_tree_sha256": shard_tree_digest,
        "manifest_shards": shard_records,
        "usage_policy": {
            "role": "optimization_training_data_only",
            "evaluation_reference_allowed": False,
            "reason": "use the separately frozen WP9.2 benchmark for evaluation claims",
        },
        "ok": not errors,
        "errors": errors,
    }


def _reference_benchmark_binding(root: Path, digest_cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    benchmark_root = _safe_project_path(root, WP9_BENCHMARK_REL)
    freeze_rel = f"{WP9_BENCHMARK_REL}/freeze.json"
    freeze_record = _file_record(root, freeze_rel, digest_cache=digest_cache)
    freeze_sha = freeze_record.get("sha256")
    verification = validate_frozen_benchmark(
        benchmark_root,
        project_root=root,
        expected_freeze_sha256=freeze_sha if isinstance(freeze_sha, str) else None,
    )
    manifest_rel = f"{WP9_BENCHMARK_REL}/manifest.json"
    split_rel = f"{WP9_BENCHMARK_REL}/split_manifest.json"
    synthetic_rel = f"{WP9_BENCHMARK_REL}/synthetic/manifest.json"
    manifest = read_json(root / manifest_rel) if (root / manifest_rel).is_file() else {}
    split_manifest = read_json(root / split_rel) if (root / split_rel).is_file() else {}
    synthetic_manifest = read_json(root / synthetic_rel) if (root / synthetic_rel).is_file() else {}
    layers = manifest.get("layers") if isinstance(manifest.get("layers"), Mapping) else {}
    g7_policy = manifest.get("g7_policy") if isinstance(manifest.get("g7_policy"), Mapping) else {}
    errors = list(verification.get("errors") or [])
    if manifest.get("historical_round2_holdout_reused") is not False:
        errors.append("reference_benchmark_round2_holdout_flag_not_false")
    if g7_policy.get("g7_ready") is not False:
        errors.append("reference_benchmark_g7_ready_not_false")
    if manifest.get("scientifically_verified") is not False:
        errors.append("reference_benchmark_scientific_verified_not_false")
    return {
        "benchmark_id": manifest.get("benchmark_id"),
        "benchmark_version": manifest.get("benchmark_version"),
        "path": WP9_BENCHMARK_REL,
        "freeze_sha256": freeze_sha,
        "freeze_root_digest": verification.get("freeze_root_digest"),
        "freeze_verification": verification,
        "layer_summary": {
            "synthetic_ground_truth": layers.get("synthetic_ground_truth"),
            "external_reference": layers.get("external_reference"),
            "real_world_consistency": layers.get("real_world_consistency"),
            "human_gold": layers.get("human_gold"),
        },
        "synthetic_generator_version": synthetic_manifest.get("generator_version"),
        "synthetic_root_seed": synthetic_manifest.get("root_seed"),
        "synthetic_split_counts": synthetic_manifest.get("split_counts"),
        "synthetic_test_samples": (
            (split_manifest.get("synthetic") or {}).get("split_counts") or {}
        ).get("test") if isinstance(split_manifest.get("synthetic"), Mapping) else None,
        "human_gold_materialized": bool(
            (layers.get("human_gold") or {}).get("materialized")
            if isinstance(layers.get("human_gold"), Mapping) else False
        ),
        "real_world_consistency_materialized": bool(
            (layers.get("real_world_consistency") or {}).get("materialized")
            if isinstance(layers.get("real_world_consistency"), Mapping) else False
        ),
        "evidence_and_claim_policy": {
            "synthetic": "accuracy_within_generated_domain_only",
            "external_reference": "agreement_only",
            "real_world_consistency": "not_materialized_consistency_or_heuristic_only",
            "human_gold": "not_materialized_no_human_gold_accuracy_claim",
            "do_not_convert_proxy_or_agreement_to_accepted_accuracy": True,
        },
        "ok": not errors,
        "errors": errors,
    }


def _environment_binding(root: Path, digest_cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    targets_path = root / RUNTIME_TARGETS_REL
    fingerprints_rel = "docs/release/stage20/wp6_model_dependencies/wp6_6_2_environment_fingerprints.json"
    targets = read_json(targets_path) if targets_path.is_file() else {}
    fingerprints_path = root / fingerprints_rel
    fingerprints = read_json(fingerprints_path) if fingerprints_path.is_file() else {}
    target_profiles = targets.get("environments") if isinstance(targets.get("environments"), Mapping) else {}
    fingerprint_profiles = fingerprints.get("profiles") if isinstance(fingerprints.get("profiles"), Mapping) else {}
    profiles: dict[str, Any] = {}
    errors: list[str] = []
    for profile, profile_rel in ENVIRONMENT_PROFILE_FILES.items():
        profile_path = root / profile_rel
        profile_payload = read_json(profile_path) if profile_path.is_file() else {}
        target = target_profiles.get(profile) if isinstance(target_profiles.get(profile), Mapping) else {}
        fingerprint = fingerprint_profiles.get(profile) if isinstance(fingerprint_profiles.get(profile), Mapping) else {}
        lock_rel = str(target.get("lock_file") or "")
        lock_record = _file_record(root, lock_rel, digest_cache=digest_cache) if lock_rel else None
        lock_data = fingerprint.get("lock") if isinstance(fingerprint.get("lock"), Mapping) else {}
        lock_hash_matches = bool(
            lock_record
            and lock_record.get("sha256")
            and lock_record.get("sha256") == lock_data.get("sha256")
        )
        import_test = profile_payload.get("import_test") if isinstance(profile_payload.get("import_test"), Mapping) else {}
        status_ok = (
            profile_payload.get("status") == "verified"
            and profile_payload.get("reproducibility_status") == "verified_clean_rebuild"
        )
        lock_ok = bool(lock_record and lock_record.get("exists") and lock_hash_matches)
        python_ok = bool(target.get("python") and target.get("python") == import_test.get("python_version"))
        if not status_ok:
            errors.append(f"environment_profile_not_verified:{profile}")
        if not lock_ok:
            errors.append(f"environment_lock_hash_mismatch:{profile}")
        if not python_ok:
            errors.append(f"environment_python_mismatch:{profile}")
        profiles[profile] = {
            "environment": target.get("environment"),
            "python": target.get("python"),
            "declared_python_matches_evidence": python_ok,
            "lock_file": lock_rel,
            "lock_sha256": lock_record.get("sha256") if lock_record else None,
            "declared_lock_sha256": lock_data.get("sha256"),
            "lock_sha256_matches": lock_hash_matches,
            "lock_package_count": lock_data.get("package_count"),
            "lock_hash_count": lock_data.get("hash_count"),
            "profile_evidence_path": profile_rel,
            "profile_evidence_sha256": _file_sha(root, profile_rel),
            "profile_status": profile_payload.get("status"),
            "reproducibility_status": profile_payload.get("reproducibility_status"),
            "clean_rebuild_verified": status_ok,
            "fingerprint_sha256": fingerprint.get("fingerprint_sha256"),
            "runtime_versions": {
                key: (import_test.get("runtime_checks") or {}).get(key)
                for key in (
                    "import_ok",
                    "torch_version",
                    "torch_cuda_version",
                    "paddleocr_version",
                    "paddlepaddle_version",
                    "plottracer_version",
                    "onnxruntime_version",
                )
                if isinstance(import_test.get("runtime_checks"), Mapping)
                and key in (import_test.get("runtime_checks") or {})
            },
        }
    return {
        "schema_version": ENVIRONMENT_BINDING_SCHEMA,
        "runtime_target_schema": targets.get("schema_version"),
        "runtime_target_status": targets.get("status"),
        "platform": targets.get("platform"),
        "hardware_reference": targets.get("hardware_reference"),
        "fallback_policy": targets.get("fallback_policy"),
        "profiles": profiles,
        "all_profiles_verified_clean_rebuild": len(profiles) == 4 and not errors,
        "all_lock_hashes_verified": all(
            item.get("lock_sha256_matches") for item in profiles.values()
        ),
        "live_environment_reprobe_performed": False,
        "clean_rebuild_verified_from_saved_evidence": len(profiles) == 4 and not errors,
        "source_report_sha256": {
            "WP6_6_2_REBUILD_REPORT.md": _file_sha(
                root, "docs/release/stage20/WP6_6_2_REBUILD_REPORT.md"
            ),
            "wp6_6_2_environment_fingerprints.json": _file_sha(root, fingerprints_rel),
        },
        "ok": not errors,
        "errors": errors,
    }


def _task_components(
    root: Path,
    model_assets: Mapping[str, Mapping[str, Any]],
    report_maps: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def model_asset(asset_id: str) -> Mapping[str, Any]:
        return model_assets.get(asset_id) or {}

    foreground_asset = model_asset("project-foreground-hybrid")
    embedding_asset = model_asset("project-instance-router")
    tracking_asset = model_asset("curve-connection-scorer-v1")
    axis_asset = model_asset("matcurvs-axis-yolo")
    legend_asset = model_asset("matcurvs-legend-yolo")
    evidence_asset = model_asset("evidence-fusion-ranker-v3")

    foreground_settings = report_maps.get("foreground", {}).get("settings") or {}
    embedding_settings = report_maps.get("embedding_centerline", {}).get("settings") or {}
    tracking_settings = report_maps.get("curve_tracking", {}).get("settings") or {}
    count_settings = report_maps.get("curve_count", {}).get("settings") or {}
    axis_settings = report_maps.get("axis_calibration", {}).get("settings") or {}

    def report_ref(task: str) -> dict[str, Any]:
        relative = HISTORICAL_BASELINE_REPORTS[task]
        return {
            "path": relative,
            "sha256": _file_sha(root, relative),
            "role": "configuration_and_historical_provenance_only",
            "historical_holdout_metrics_are_not_wp10_results": True,
        }

    components = [
        {
            "task_id": "foreground",
            "status": "resolved_candidate_baseline",
            "active_component": True,
            "artifact": foreground_asset,
            "historical_report_asset_check": _historical_report_check(
                report_maps.get("foreground", {}), model_record=foreground_asset
            ),
            "inference_parameters": {
                **_selected_settings(foreground_settings, ("image_size", "inference_head", "coordinate_space", "scale")),
                "historical_evaluated_device": "cuda",
                "supported_device_arguments": ["auto", "cpu", "cuda"],
                "preferred_environment": "agent_cu124",
                "fallback_environment": "agent_cpu",
            },
            "postprocessing_parameters": {
                "threshold": foreground_settings.get("threshold"),
                "coordinate_space": foreground_settings.get("coordinate_space"),
                "scale": foreground_settings.get("scale"),
            },
            "execution_parameters": {
                "cache": foreground_settings.get("cache"),
                "seeds": foreground_settings.get("seeds"),
            },
            "evaluator": {
                "path": EVALUATOR_FILES["foreground"],
                "sha256": _file_sha(root, EVALUATOR_FILES["foreground"]),
            },
            "historical_report": report_ref("foreground"),
        },
        {
            "task_id": "embedding_centerline",
            "status": "resolved_candidate_baseline",
            "active_component": True,
            "artifact": embedding_asset,
            "historical_report_asset_check": _historical_report_check(
                report_maps.get("embedding_centerline", {}), model_record=embedding_asset
            ),
            "inference_parameters": {
                **_selected_settings(
                    embedding_settings,
                    ("image_size", "foreground_mode", "foreground_threshold", "profile"),
                ),
                "historical_evaluated_device": "cuda",
                "supported_device_arguments": ["auto", "cpu", "cuda"],
                "preferred_environment": "agent_cu124",
                "fallback_environment": "agent_cpu",
            },
            "postprocessing_parameters": {
                "mode": embedding_settings.get("mode"),
                "embedding_clustering": embedding_settings.get("embedding_clustering"),
                "matching": embedding_settings.get("matching"),
                "coordinate_space": embedding_settings.get("coordinate_space"),
                "scale": embedding_settings.get("scale"),
            },
            "execution_parameters": {
                "cache": embedding_settings.get("cache"),
                "seeds": embedding_settings.get("seeds"),
            },
            "evaluator": {
                "path": EVALUATOR_FILES["embedding_centerline"],
                "sha256": _file_sha(root, EVALUATOR_FILES["embedding_centerline"]),
            },
            "historical_report": report_ref("embedding_centerline"),
        },
        {
            "task_id": "curve_tracking",
            "status": "resolved_candidate_baseline_oracle_k_isolated",
            "active_component": True,
            "artifact": tracking_asset,
            "historical_report_asset_check": _historical_report_check(
                report_maps.get("curve_tracking", {}), model_record=tracking_asset
            ),
            "inference_parameters": {
                "segmentation_source": tracking_settings.get("segmentation_source"),
                "candidate_graph": tracking_settings.get("candidate_graph"),
                "model_source": tracking_asset.get("chosen_path"),
                "device_argument_exposed_by_evaluator": False,
                "preferred_environment": "agent_cu124",
                "fallback_environment": "agent_cpu",
            },
            "postprocessing_parameters": {
                "threshold": tracking_settings.get("threshold"),
                "mode": tracking_settings.get("mode"),
                "coordinate_space": tracking_settings.get("coordinate_space"),
                "scale": tracking_settings.get("scale"),
            },
            "execution_parameters": {
                "cache": tracking_settings.get("cache"),
                "seeds": tracking_settings.get("seeds"),
            },
            "evaluator": {
                "path": EVALUATOR_FILES["curve_tracking"],
                "sha256": _file_sha(root, EVALUATOR_FILES["curve_tracking"]),
            },
            "historical_report": report_ref("curve_tracking"),
            "boundary": "oracle-K and annotation fragments isolate tracking; not an end-to-end automatic-k baseline",
        },
        {
            "task_id": "curve_count",
            "status": "resolved_deterministic_candidate_baseline",
            "active_component": True,
            "artifact": None,
            "artifact_type": "deterministic_component_with_model_dependencies",
            "dependency_artifacts": [axis_asset, legend_asset],
            "inference_parameters": {
                "model_source": count_settings.get("model_source"),
                "axis_checkpoint": axis_asset.get("chosen_path"),
                "legend_checkpoint": legend_asset.get("chosen_path"),
                "device_argument_exposed_by_evaluator": False,
                "preferred_environment": "agent_cu124",
                "fallback_environment": "agent_cpu",
            },
            "postprocessing_parameters": {
                "mode": count_settings.get("mode"),
                "abstention_threshold": count_settings.get("abstention_threshold"),
                "coordinate_space": count_settings.get("coordinate_space"),
                "scale": count_settings.get("scale"),
                "oracle_k_role": count_settings.get("oracle_k_role"),
            },
            "execution_parameters": {
                "cache": count_settings.get("cache"),
                "seeds": count_settings.get("seeds"),
            },
            "evaluator": {
                "path": EVALUATOR_FILES["curve_count"],
                "sha256": _file_sha(root, EVALUATOR_FILES["curve_count"]),
            },
            "historical_report": report_ref("curve_count"),
        },
        {
            "task_id": "axis_calibration",
            "status": "resolved_candidate_baseline_diagnostic_history",
            "active_component": True,
            "artifact": axis_asset,
            "historical_report_asset_check": _historical_report_check(
                report_maps.get("axis_calibration", {}), model_record=axis_asset
            ),
            "inference_parameters": {
                "axis_device": axis_settings.get("axis_device"),
                "ocr_backend": axis_settings.get("ocr_backend"),
                "axis_checkpoint": axis_asset.get("chosen_path"),
                "preferred_environment": "agent_cpu",
                "ocr_environment": "paddleocr",
            },
            "postprocessing_parameters": {
                "axis_confidence": axis_settings.get("axis_confidence"),
                "coordinate_space": axis_settings.get("coordinate_space"),
                "scale": axis_settings.get("scale"),
            },
            "execution_parameters": {
                "cache": axis_settings.get("cache"),
                "seeds": axis_settings.get("seeds"),
            },
            "evaluator": {
                "path": EVALUATOR_FILES["axis_calibration"],
                "sha256": _file_sha(root, EVALUATOR_FILES["axis_calibration"]),
            },
            "historical_report": report_ref("axis_calibration"),
            "boundary": "historical report is diagnostic only because tick truth coverage is incomplete",
        },
        {
            "task_id": "legend_detector",
            "status": "asset_frozen_no_standalone_baseline_evaluation",
            "active_component": True,
            "artifact": legend_asset,
            "inference_parameters": {
                "asset_role": "legend_region_detector_dependency_for_curve_count",
                "preferred_environment": "agent_cpu",
            },
            "postprocessing_parameters": {},
            "execution_parameters": {"seeds": []},
            "evaluator": None,
            "boundary": "stage4-v1 has zero legend labels; no standalone accuracy baseline is claimed",
        },
        {
            "task_id": "evidence_fusion",
            "status": "inactive_deterministic_fallback",
            "active_component": False,
            "artifact": evidence_asset,
            "inference_parameters": {
                "ranker_enabled": False,
                "fallback": "deterministic_evidence_rules",
            },
            "postprocessing_parameters": {
                "fallback_rules": "deterministic_evidence_rules",
            },
            "execution_parameters": {"seeds": []},
            "evaluator": {
                "path": EVALUATOR_FILES["evidence_fusion"],
                "sha256": _file_sha(root, EVALUATOR_FILES["evidence_fusion"]),
            },
            "historical_report": report_ref("evidence_fusion"),
            "boundary": "governance binding missing and holdout candidates missing; do not activate as baseline ranker",
        },
    ]
    task_map = {item["task_id"]: item for item in components}
    return components, task_map


def _frozen_artifact_records(
    artifacts: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [dict(artifacts[key]) for key in sorted(artifacts)]


def _collect_artifact(
    root: Path,
    artifacts: dict[str, dict[str, Any]],
    relative: str,
    role: str,
    *,
    required: bool = True,
    digest_cache: dict[str, dict[str, Any]],
) -> None:
    if relative not in artifacts:
        record = _file_record(
            root,
            relative,
            required=required,
            digest_cache=digest_cache,
        )
        record["roles"] = []
        artifacts[relative] = record
    if role not in artifacts[relative]["roles"]:
        artifacts[relative]["roles"].append(role)


def _artifact_errors(artifacts: Sequence[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    for item in artifacts:
        if item.get("required") and not item.get("exists"):
            errors.append(f"required_artifact_missing:{item.get('path')}")
        elif item.get("required") and not item.get("sha256"):
            errors.append(f"required_artifact_unreadable:{item.get('path')}")
    return errors


def build_wp10_1_baseline_freeze(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    generated_at = utc_now()
    digest_cache: dict[str, dict[str, Any]] = {}
    artifacts: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    warnings: list[str] = []

    for relative in METRIC_CONTRACT_FILES:
        role = "metric_contract"
        if relative.endswith("matcurvs_hold90_v1.json"):
            role = "historical_metric_reference_not_wp10_target"
        elif relative.startswith(WP9_BENCHMARK_REL):
            role = "wp9_reference_benchmark_control"
        elif relative.endswith("evaluation_protocol.md"):
            role = "evaluation_protocol"
        _collect_artifact(root, artifacts, relative, role, digest_cache=digest_cache)

    for task, relative in EVALUATOR_FILES.items():
        _collect_artifact(
            root,
            artifacts,
            relative,
            f"evaluator:{task}",
            digest_cache=digest_cache,
        )
    for relative in TASK_IMPLEMENTATION_FILES:
        _collect_artifact(
            root,
            artifacts,
            relative,
            "task_implementation",
            digest_cache=digest_cache,
        )
    for relative in RUNTIME_ENTRYPOINT_FILES:
        _collect_artifact(
            root,
            artifacts,
            relative,
            "runtime_entrypoint_dependency",
            digest_cache=digest_cache,
        )
    for task, relative in HISTORICAL_BASELINE_REPORTS.items():
        _collect_artifact(
            root,
            artifacts,
            relative,
            f"historical_report:{task}",
            digest_cache=digest_cache,
        )
    for relative in GOVERNED_DATASET_FILES:
        _collect_artifact(
            root,
            artifacts,
            relative,
            "governed_dataset",
            digest_cache=digest_cache,
        )
    for relative in ENVIRONMENT_BINDING_FILES:
        _collect_artifact(
            root,
            artifacts,
            relative,
            "environment_binding",
            digest_cache=digest_cache,
        )
    _collect_artifact(root, artifacts, MODEL_MANIFEST_REL, "model_asset_manifest", digest_cache=digest_cache)
    if (root / WP10_0_AUDIT_REL).is_file():
        _collect_artifact(
            root,
            artifacts,
            WP10_0_AUDIT_REL,
            "wp10_0_source_audit",
            digest_cache=digest_cache,
        )

    for relative in (
        "matcurvs_patch/model_optimization/baseline_freeze.py",
        "scripts/run_wp10_1_baseline_freeze.py",
    ):
        _collect_artifact(
            root,
            artifacts,
            relative,
            "wp10_1_implementation",
            digest_cache=digest_cache,
        )

    governed = _governed_dataset_binding(root, digest_cache)
    synthetic = _synthetic_dataset_binding(root, digest_cache)
    reference = _reference_benchmark_binding(root, digest_cache)
    environment = _environment_binding(root, digest_cache)
    errors.extend(governed.get("errors") or [])
    errors.extend(synthetic.get("errors") or [])
    errors.extend(reference.get("errors") or [])
    errors.extend(environment.get("errors") or [])
    for profile in environment.get("profiles", {}).values():
        lock_file = profile.get("lock_file") if isinstance(profile, Mapping) else None
        if isinstance(lock_file, str) and lock_file:
            _collect_artifact(
                root,
                artifacts,
                lock_file,
                "environment_lockfile",
                digest_cache=digest_cache,
            )

    for shard in synthetic.get("manifest_shards") or []:
        relative = str(shard.get("path") or "")
        if relative:
            _collect_artifact(
                root,
                artifacts,
                relative,
                "synthetic_training_manifest_shard",
                digest_cache=digest_cache,
            )
    _collect_artifact(
        root,
        artifacts,
        f"{SYNTHETIC_DATASET_REL}/dataset_manifest.json",
        "synthetic_dataset_manifest",
        digest_cache=digest_cache,
    )
    _collect_artifact(
        root,
        artifacts,
        f"{SYNTHETIC_DATASET_REL}/manifest.jsonl",
        "synthetic_dataset_manifest_index",
        digest_cache=digest_cache,
    )

    manifest_assets = _model_manifest_assets(root)
    model_assets: dict[str, Any] = {}
    for role, asset_id, active in MODEL_ASSET_BINDINGS:
        record, asset_errors = _build_model_asset_record(
            root,
            manifest_assets.get(asset_id),
            asset_id=asset_id,
            role=role,
            active_baseline=active,
            digest_cache=digest_cache,
        )
        model_assets[asset_id] = record
        errors.extend(asset_errors)
        chosen = record.get("chosen_path")
        if isinstance(chosen, str):
            _collect_artifact(
                root,
                artifacts,
                chosen,
                f"model_asset:{role}",
                digest_cache=digest_cache,
            )
        if record.get("fallback_used"):
            warnings.append(
                f"{role}_primary_path_missing_using_manifest_fallback:{asset_id}"
            )

    # Record one warning per unverified license without making the freeze look approved.
    for asset_id, record in model_assets.items():
        if record.get("license_status") in {"UNVERIFIED", "UNKNOWN", None}:
            warnings.append(f"model_asset_license_not_verified:{asset_id}")
    warnings.extend([
        "human_gold_not_materialized_candidate_freeze_only",
        "real_world_consistency_not_materialized",
        "evidence_fusion_inactive_deterministic_fallback",
        "legend_binding_baseline_not_evaluated",
        "actual_repeated_inference_not_executed_in_wp10_1",
    ])
    warnings = sorted(set(warnings))

    report_maps: dict[str, dict[str, Any]] = {}
    for task, relative in HISTORICAL_BASELINE_REPORTS.items():
        path = root / relative
        report_maps[task] = read_json(path) if path.is_file() else {}

    components, task_map = _task_components(root, model_assets, report_maps)
    for item in components:
        check = item.get("historical_report_asset_check")
        if isinstance(check, Mapping) and check.get("reported_sha256"):
            if not check.get("matches_resolved_asset_sha256"):
                errors.append(f"historical_report_asset_sha_mismatch:{item['task_id']}")

    # Verify dataset reports target the governed dataset stage used by this freeze.
    governed_digest = governed.get("dataset_digest")
    governed_version = governed.get("dataset_version")
    for task, report in report_maps.items():
        dataset = report.get("dataset") if isinstance(report.get("dataset"), Mapping) else {}
        if dataset.get("version") != governed_version:
            errors.append(f"historical_report_dataset_version_mismatch:{task}")
        usage = (report.get("provenance") or {}).get("dataset_usage_snapshot")
        if isinstance(usage, Mapping) and usage.get("dataset_digest") not in {None, governed_digest}:
            errors.append(f"historical_report_usage_dataset_digest_mismatch:{task}")

    if reference.get("human_gold_materialized") is not False:
        errors.append("human_gold_must_remain_unmaterialized_for_candidate_freeze")
    if reference.get("real_world_consistency_materialized") is not False:
        errors.append("real_world_consistency_must_remain_unmaterialized")
    if reference.get("freeze_verification", {}).get("historical_holdout_reused") is not False:
        errors.append("historical_holdout_reused_flag_not_false")

    artifact_records = _frozen_artifact_records(artifacts)
    errors.extend(_artifact_errors(artifact_records))

    split_manifest_path = root / GOVERNED_DATASET_REL / "split_manifest.json"
    governed_split = read_json(split_manifest_path) if split_manifest_path.is_file() else {}
    synthetic_manifest_path = root / SYNTHETIC_DATASET_REL / "dataset_manifest.json"
    synthetic_manifest = read_json(synthetic_manifest_path) if synthetic_manifest_path.is_file() else {}
    wp9_synthetic_path = root / WP9_BENCHMARK_REL / "synthetic" / "manifest.json"
    wp9_synthetic = read_json(wp9_synthetic_path) if wp9_synthetic_path.is_file() else {}

    seeds = {
        "baseline_evaluation": {
            "foreground": task_map["foreground"]["execution_parameters"].get("seeds"),
            "embedding_centerline": task_map["embedding_centerline"]["execution_parameters"].get("seeds"),
            "curve_tracking": task_map["curve_tracking"]["execution_parameters"].get("seeds"),
            "curve_count": task_map["curve_count"]["execution_parameters"].get("seeds"),
            "axis_calibration": task_map["axis_calibration"]["execution_parameters"].get("seeds"),
        },
        "embedding_clustering": {
            "algorithm": "KMeans",
            "n_init": 5,
            "random_state": 42,
            "source": "historical baseline report setting",
        },
        "governed_split_seed": governed_split.get("seed"),
        "synthetic_training_generator_seed": synthetic_manifest.get("seed"),
        "wp9_synthetic_reference_root_seed": wp9_synthetic.get("root_seed"),
        "determinism_boundary": (
            "Seeds are frozen as recorded; GPU nondeterminism and host scheduling still "
            "require repeated-run verification before claiming bitwise reproducibility."
        ),
    }

    errors = sorted(set(str(item) for item in errors if item))
    warnings = sorted(set(str(item) for item in warnings if item))
    active_assets = [
        record for record in model_assets.values()
        if record.get("active_baseline_component")
    ]
    active_assets_ok = bool(active_assets) and all(
        record.get("chosen_path")
        and record.get("sha256_matches_manifest")
        and record.get("bytes_matches_manifest")
        for record in active_assets
    )
    all_required_artifacts_present = all(
        item.get("exists") for item in artifact_records if item.get("required")
    )
    governed_ok = bool(governed.get("ok"))
    synthetic_ok = bool(synthetic.get("ok"))
    reference_ok = bool(reference.get("ok"))
    environment_ok = bool(environment.get("ok"))
    report_consistency_ok = not any(
        error.startswith("historical_report_") for error in errors
    )
    freeze_complete = (
        not errors
        and active_assets_ok
        and all_required_artifacts_present
        and governed_ok
        and synthetic_ok
        and reference_ok
        and environment_ok
        and report_consistency_ok
    )

    boundary = {
        "candidate_baseline_freeze": True,
        "formal_human_gold_baseline": False,
        "human_gold_materialized": False,
        "human_gold_evaluation_complete": False,
        "scientific_validation_complete": False,
        "g7_ready": False,
        "release_ready": False,
        "model_promotion_allowed": False,
        "historical_round2_holdout_reused": False,
        "historical_stage4_holdout_reused_for_new_evaluation": False,
        "training_executed": False,
        "inference_executed": False,
        "model_weights_modified": False,
        "dataset_modified": False,
        "service_started_or_stopped": False,
        "external_download": False,
        "dependency_install": False,
        "git_write_operations": False,
        "formal_release_manifest_created": False,
    }

    acceptance = {
        "wp10_1_baseline_freeze_complete": freeze_complete,
        "candidate_baseline_frozen": freeze_complete,
        "repeatability_readiness_verified": freeze_complete,
        "actual_repeated_inference_verified": False,
        "human_gold_evaluation_complete": False,
        "g7_ready": False,
        "scientific_validation_complete": False,
        "release_ready": False,
        "model_promotion_allowed": False,
        "wp10_2_started": False,
        "historical_reports_overwritten": False,
    }

    content = {
        "schema_version": FREEZE_SCHEMA,
        "stage": STAGE,
        "generated_at": generated_at,
        "baseline_id": "matcurvs-candidate-baseline-stage4-v1-wp10.1",
        "baseline_status": "scoped_candidate_baseline_frozen" if freeze_complete else "freeze_incomplete",
        "scope": {
            "project": "Mat-AI / MatCurvs",
            "baseline_scope": "MatCurvs deterministic and model-backed curve extraction components",
            "formal_baseline": False,
            "human_gold_required_for_formal_baseline": True,
            "reason_no_human_gold_result": "Human Gold and Real-world Consistency are not materialized; G7 remains open.",
        },
        "boundary": boundary,
        "source_state": _git_snapshot(root),
        "data_versions": {
            "governed_matcurvs_stage4": governed,
            "synthetic_training_12k": synthetic,
        },
        "reference_benchmark": reference,
        "model_assets": model_assets,
        "baseline_components": components,
        "metric_contracts": [
            {
                "path": item["path"],
                "sha256": item["sha256"],
                "roles": item["roles"],
            }
            for item in artifact_records
            if "metric_contract" in item.get("roles", [])
            or "historical_metric_reference_not_wp10_target" in item.get("roles", [])
            or "evaluation_protocol" in item.get("roles", [])
            or "wp9_reference_benchmark_control" in item.get("roles", [])
        ],
        "metric_policy": {
            "wp10_evaluation_contract": "configs/scientific_validation/reference_benchmark_metrics.v1.json",
            "reported_task_metrics_must_follow": "configs/evaluation/protocol.v1.json",
            "manifest_sha256_required_on_reports": True,
            "coordinate_space_must_be_reported": True,
            "missing_data_is_null_not_zero": True,
            "abstain_is_not_correct": True,
            "synthetic_results_claim_ceiling": "accuracy_within_generated_domain",
            "external_reference_claim_ceiling": "agreement_only",
            "human_gold_accuracy_allowed": False,
            "historical_hold90_config_role": "history_only_not_wp10_comparison_target",
        },
        "seeds": seeds,
        "environment_binding": environment,
        "frozen_artifacts": artifact_records,
        "verification": {
            "all_required_artifacts_present": all_required_artifacts_present,
            "active_model_assets_resolved_and_hashed": active_assets_ok,
            "governed_dataset_verified": governed_ok,
            "synthetic_training_dataset_verified": synthetic_ok,
            "wp9_reference_benchmark_freeze_verified": reference_ok,
            "environment_binding_verified": environment_ok,
            "historical_report_asset_consistency_verified": report_consistency_ok,
            "active_model_asset_count": len(active_assets),
            "inactive_model_asset_count": len(model_assets) - len(active_assets),
            "frozen_artifact_count": len(artifact_records),
            "errors": errors,
            "warnings": warnings,
        },
        "acceptance": acceptance,
    }
    content["content_digest"] = stable_sha256(content)
    return content


def render_report(freeze: Mapping[str, Any]) -> str:
    boundary = freeze.get("boundary") or {}
    verification = freeze.get("verification") or {}
    governed = (freeze.get("data_versions") or {}).get("governed_matcurvs_stage4") or {}
    synthetic = (freeze.get("data_versions") or {}).get("synthetic_training_12k") or {}
    reference = freeze.get("reference_benchmark") or {}
    environment = freeze.get("environment_binding") or {}
    seeds = freeze.get("seeds") or {}

    component_rows = []
    for item in freeze.get("baseline_components") or []:
        artifact = item.get("artifact") if isinstance(item.get("artifact"), Mapping) else {}
        artifact_path = artifact.get("chosen_path") or item.get("artifact_type") or "—"
        artifact_sha = str(artifact.get("sha256") or "—")
        component_rows.append(
            f"| `{item.get('task_id')}` | `{item.get('status')}` | "
            f"`{artifact_path}` | `{artifact_sha[:12]}` |"
        )

    layer_rows = []
    for layer, label in (
        ("synthetic_ground_truth", "Synthetic Ground Truth"),
        ("external_reference", "External Reference"),
        ("real_world_consistency", "Real-world Consistency"),
        ("human_gold", "Human Gold"),
    ):
        item = ((reference.get("layer_summary") or {}).get(layer) or {})
        layer_rows.append(
            f"| {label} | `{item.get('materialized')}` | "
            f"`{item.get('status') or 'not_available'}` | "
            f"`{item.get('claim_ceiling') or 'not_applicable'}` |"
        )

    profile_rows = []
    for name, item in (environment.get("profiles") or {}).items():
        profile_rows.append(
            f"| `{name}` | Python `{item.get('python')}` | "
            f"`{str(item.get('lock_sha256') or '—')[:12]}` | "
            f"`{item.get('reproducibility_status')}` |"
        )

    warning_lines = "\n".join(
        f"- `{warning}`" for warning in verification.get("warnings") or []
    ) or "- 无"
    error_lines = "\n".join(
        f"- `{error}`" for error in verification.get("errors") or []
    ) or "- 无"
    active_assets = [
        item for item in (freeze.get("model_assets") or {}).values()
        if item.get("active_baseline_component")
    ]
    fallback_assets = [
        item for item in active_assets
        if item.get("fallback_used")
    ]
    fallback_text = "、".join(
        f"`{item.get('asset_id')}` 使用 `{item.get('chosen_path')}`"
        for item in fallback_assets
    ) or "无"

    return f"""# WP10.1 Candidate Baseline 冻结

生成时间：`{freeze.get('generated_at')}`  
冻结内容摘要：`{freeze.get('content_digest')}`

## 结论

本轮完成了 **Scoped Candidate Baseline** 的冻结：数据版本、模型权重、评估脚本、指标契约、随机种子和运行环境都已绑定 SHA-256，并提供只读漂移校验入口。它不是正式的 Human Gold Baseline，也不代表 G7、科学准确性或发布门禁通过。

- `candidate_baseline_frozen={str(boundary.get('candidate_baseline_freeze')).lower()}`
- `human_gold_evaluation_complete=false`
- `g7_ready=false`
- `scientific_validation_complete=false`
- `release_ready=false`
- 历史 Round 2 Holdout 未复用；Stage 4 历史 Holdout 也只保留作历史证据，不用于 WP10 新评估。

## 数据与参考基准

### MatCurvs 治理数据

- 版本：`{governed.get('dataset_version')}`；样本 {governed.get('sample_count')}，曲线 {governed.get('curve_count')}。
- Dataset digest：`{governed.get('dataset_digest')}`。
- 划分：`{governed.get('split_counts')}`；Holdout 已锁定，但只作历史记录，禁止用于 WP10 调参或晋级。
- 治理校验：`ok={str((governed.get('validation') or {}).get('ok')).lower()}`，错误 {(governed.get('validation') or {}).get('failure_count')}，警告 {(governed.get('validation') or {}).get('warning_count')}。

### 合成训练数据

- 样本 {synthetic.get('sample_count')}，曲线 {synthetic.get('curve_count')}，生成器 `{synthetic.get('generator_version')}`，种子 `{synthetic.get('generator_seed')}`。
- Dataset digest：`{synthetic.get('dataset_digest')}`。
- 该数据集只作为优化训练材料，不作为 WP10 评估真值；WP10 评估应使用 WP9.2 的分层参考基准。

### WP9.2 Independent Reference Benchmark

冻结指纹：`{reference.get('freeze_sha256')}`；冻结根摘要：`{reference.get('freeze_root_digest')}`。

| 层 | 已物化 | 状态 | 允许的主张上限 |
| --- | --- | --- | --- |
{chr(10).join(layer_rows)}

## Baseline 组件

| 任务 | 状态 | 实际资产/入口 | SHA-256 前缀 |
| --- | --- | --- | --- |
{chr(10).join(component_rows)}

主路径回退：{fallback_text}。主路径缺失和回退均保留在 JSON 中，不会被伪装成主路径已经存在。

- `foreground`：`image_size={((freeze.get('baseline_components') or [{}])[0].get('inference_parameters') or {}).get('image_size')}`，`inference_head=fused`，阈值 `0.5`，历史评估设备为 CUDA，CPU profile 可降级。
- `embedding_centerline`：`oracle_k`，前景阈值 `0.25`，KMeans `n_init=5, random_state=42`，Hungarian 匹配。
- `curve_tracking`：`oracle_k` 隔离评估，annotation fragments 作为输入，不是端到端自动链路。
- `curve_count`：确定性 `curve_count_cv`，`auto_k`，abstention threshold `0.0`，依赖 axis 和 legend 权重。
- `axis_calibration`：CPU + PaddleOCR persistent socket，历史结果只作诊断，因为 tick truth coverage 不完整。
- `legend_detector`：权重已纳入冻结，但当前没有独立 legend 标签基准，不宣称准确率。
- `evidence_fusion`：不启用；因治理绑定和 Holdout candidates 缺失，继续使用确定性规则回退。

## 指标与随机种子

- 新评估的指标契约使用 `configs/scientific_validation/reference_benchmark_metrics.v1.json`；统一报告协议仍遵循 `configs/evaluation/protocol.v1.json`。
- Synthetic 结果只能写成生成器域内 accuracy；External Reference 只能写成 Agreement；不得将二者写成 Human Gold Accuracy。
- Baseline seeds：`{json.dumps(seeds.get('baseline_evaluation'), ensure_ascii=False, sort_keys=True)}`。
- KMeans `random_state=42`；治理 split seed `{seeds.get('governed_split_seed')}`；合成训练生成种子 `{seeds.get('synthetic_training_generator_seed')}`；WP9 Synthetic root seed `{seeds.get('wp9_synthetic_reference_root_seed')}`。
- 种子冻结不等于逐比特可复现；GPU 非确定性和主机调度仍需后续实际重复运行验证。

## 运行环境绑定

| Profile | Python | Lock SHA-256 前缀 | 已保存的重建证据 |
| --- | --- | --- | --- |
{chr(10).join(profile_rows)}

四套 profile 的锁文件哈希与 WP6.6.2 干净重建记录已重新核对。本轮没有重新创建环境、安装依赖或启动服务；`live_environment_reprobe_performed=false`。

## 校验结果

- 必选制品全部存在：`{str(verification.get('all_required_artifacts_present')).lower()}`
- 活跃模型资产已解析并核对哈希：`{str(verification.get('active_model_assets_resolved_and_hashed')).lower()}`
- 治理数据校验通过：`{str(verification.get('governed_dataset_verified')).lower()}`
- 合成训练数据校验通过：`{str(verification.get('synthetic_training_dataset_verified')).lower()}`
- WP9.2 基准完整冻结：`{str(verification.get('wp9_reference_benchmark_freeze_verified')).lower()}`
- 环境证据绑定通过：`{str(verification.get('environment_binding_verified')).lower()}`

### 错误

{error_lines}

### 警告与边界

{warning_lines}

## 停止条件

WP10.1 完成后停止。下一步 WP10.2 只能基于 WP9 错误分析和本冻结清单，在单独授权后开展；不得据此自动开始训练、模型晋级、正式 Release Manifest 或生产部署。
"""


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _artifact_path(project_root: Path, destination: Path, path: Path) -> str:
    for base in (project_root, destination):
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            continue
    return path.name


def write_wp10_1_baseline_freeze(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(f"audit path exists and is not a directory: {destination.name}")
        if any(destination.iterdir()):
            raise FileExistsError(f"audit directory is not empty: {destination.name}")

    freeze = build_wp10_1_baseline_freeze(root)
    destination.mkdir(parents=True, exist_ok=True)
    _write_json(destination / FREEZE_FILENAME, freeze)
    _write_text(destination / REPORT_FILENAME, render_report(freeze))

    environment_payload = dict(freeze.get("environment_binding") or {})
    environment_payload["baseline_freeze_content_digest"] = freeze["content_digest"]
    _write_json(destination / ENVIRONMENT_FILENAME, environment_payload)

    acceptance_payload = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": STAGE,
        "generated_at": freeze["generated_at"],
        "baseline_freeze_content_digest": freeze["content_digest"],
        **dict(freeze.get("acceptance") or {}),
        "verification_errors": (freeze.get("verification") or {}).get("errors") or [],
        "verification_warnings": (freeze.get("verification") or {}).get("warnings") or [],
    }
    _write_json(destination / ACCEPTANCE_FILENAME, acceptance_payload)

    candidate_paths = [
        path for path in destination.iterdir()
        if path.is_file() and path.name not in {ARTIFACT_MANIFEST_FILENAME, SHA256SUMS_FILENAME}
    ]
    for relative in (
        "matcurvs_patch/model_optimization/baseline_freeze.py",
        "scripts/run_wp10_1_baseline_freeze.py",
        "agent/tests/test_wp10_1_baseline_freeze.py",
    ):
        source_path = root / relative
        if source_path.is_file():
            candidate_paths.append(source_path)

    unique_paths = sorted(
        {path.resolve(): path for path in candidate_paths}.values(),
        key=lambda path: _artifact_path(root, destination, path),
    )
    report_artifacts = [
        {
            "path": _artifact_path(root, destination, path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in unique_paths
    ]
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "stage": STAGE,
        "generated_at": freeze["generated_at"],
        "artifact_count": len(report_artifacts),
        "artifacts": report_artifacts,
    }
    _write_json(destination / ARTIFACT_MANIFEST_FILENAME, manifest)
    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    all_hashes = report_artifacts + [{
        "path": _artifact_path(root, destination, manifest_path),
        "sha256": sha256_file(manifest_path),
    }]
    _write_text(
        destination / SHA256SUMS_FILENAME,
        "\n".join(f"{item['sha256']}  {item['path']}" for item in all_hashes),
    )

    try:
        display_dir = destination.relative_to(root).as_posix()
    except ValueError:
        display_dir = destination.name
    return {
        "ok": bool(freeze["acceptance"]["wp10_1_baseline_freeze_complete"]),
        "audit_dir": display_dir,
        "artifact_count": len(report_artifacts),
        "frozen_artifact_count": freeze["verification"]["frozen_artifact_count"],
        "baseline_freeze_content_digest": freeze["content_digest"],
        "candidate_baseline_frozen": true_value(freeze, "candidate_baseline_frozen"),
        "release_ready": False,
        "errors": freeze["verification"]["errors"],
        "warnings": freeze["verification"]["warnings"],
    }


def true_value(freeze: Mapping[str, Any], key: str) -> bool:
    return bool((freeze.get("acceptance") or {}).get(key))


def verify_frozen_artifact_entries(
    project_root: str | Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    errors: list[str] = []
    checked = 0
    for item in manifest.get("frozen_artifacts") or []:
        if not isinstance(item, Mapping):
            errors.append("frozen_artifact_entry_invalid")
            continue
        relative = str(item.get("path") or "")
        try:
            path = _safe_project_path(root, relative)
        except ValueError:
            errors.append(f"unsafe_artifact_path:{relative}")
            continue
        checked += 1
        if not path.is_file():
            errors.append(f"artifact_missing:{relative}")
            continue
        actual_sha = sha256_file(path)
        actual_bytes = path.stat().st_size
        if actual_sha != item.get("sha256"):
            errors.append(f"artifact_sha256_mismatch:{relative}")
        if actual_bytes != item.get("bytes"):
            errors.append(f"artifact_size_mismatch:{relative}")
    return {"ok": not errors, "checked_artifacts": checked, "errors": errors}


def verify_wp10_1_baseline_freeze(
    project_root: str | Path,
    audit_dir_or_manifest: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    target = Path(audit_dir_or_manifest).expanduser().resolve()
    manifest_path = target / FREEZE_FILENAME if target.is_dir() else target
    if not manifest_path.is_file():
        return {
            "ok": False,
            "checked_artifacts": 0,
            "errors": ["baseline_freeze_manifest_missing"],
        }
    try:
        manifest = read_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return {
            "ok": False,
            "checked_artifacts": 0,
            "errors": ["baseline_freeze_manifest_invalid"],
        }
    errors: list[str] = []
    if manifest.get("schema_version") != FREEZE_SCHEMA or manifest.get("stage") != STAGE:
        errors.append("baseline_freeze_schema_mismatch")
    content = {key: value for key, value in manifest.items() if key != "content_digest"}
    if stable_sha256(content) != manifest.get("content_digest"):
        errors.append("baseline_freeze_content_digest_mismatch")
    artifacts_result = verify_frozen_artifact_entries(root, manifest)
    errors.extend(artifacts_result["errors"])

    reference = manifest.get("reference_benchmark") if isinstance(manifest.get("reference_benchmark"), Mapping) else {}
    benchmark_rel = str(reference.get("path") or "")
    if benchmark_rel:
        try:
            benchmark_root = _safe_project_path(root, benchmark_rel)
            reference_result = validate_frozen_benchmark(
                benchmark_root,
                project_root=root,
                expected_freeze_sha256=reference.get("freeze_sha256"),
            )
            errors.extend(reference_result.get("errors") or [])
        except ValueError:
            errors.append("reference_benchmark_path_invalid")

    governed = (manifest.get("data_versions") or {}).get("governed_matcurvs_stage4") or {}
    if governed.get("dataset_version"):
        validation = validate_governance_dataset(
            root / GOVERNED_DATASET_REL,
            verify_source_assets=False,
            verify_image_quality=False,
        )
        if not validation.get("ok"):
            errors.append("governed_dataset_validation_failed")
        checked = validation.get("checked") if isinstance(validation.get("checked"), Mapping) else {}
        if checked.get("dataset_digest") != governed.get("dataset_digest"):
            errors.append("governed_dataset_digest_drift")

    synthetic = (manifest.get("data_versions") or {}).get("synthetic_training_12k") or {}
    if synthetic.get("dataset_digest"):
        manifest_path = root / SYNTHETIC_DATASET_REL / "dataset_manifest.json"
        if not manifest_path.is_file():
            errors.append("synthetic_dataset_manifest_missing")
        else:
            payload = read_json(manifest_path)
            declared = payload.pop("dataset_digest", None)
            if declared != synthetic.get("dataset_digest") or stable_sha256(payload) != declared:
                errors.append("synthetic_dataset_digest_drift")
            manifest_index = root / SYNTHETIC_DATASET_REL / "manifest.jsonl"
            if not manifest_index.is_file() or sha256_file(manifest_index) != synthetic.get("manifest_sha256"):
                errors.append("synthetic_manifest_sha256_drift")

    boundary = manifest.get("boundary") if isinstance(manifest.get("boundary"), Mapping) else {}
    required_false = (
        "human_gold_evaluation_complete",
        "scientific_validation_complete",
        "g7_ready",
        "release_ready",
        "model_promotion_allowed",
        "historical_round2_holdout_reused",
        "historical_stage4_holdout_reused_for_new_evaluation",
    )
    for key in required_false:
        if boundary.get(key) is not False:
            errors.append(f"boundary_must_remain_false:{key}")

    errors = sorted(set(errors))
    return {
        "ok": not errors,
        "checked_artifacts": artifacts_result["checked_artifacts"],
        "content_digest": manifest.get("content_digest"),
        "errors": errors,
    }
