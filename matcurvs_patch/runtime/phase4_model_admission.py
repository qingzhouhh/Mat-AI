"""Read-only ROADMAP Phase 4 model admission view.

Phase 4 projects the existing model registry and the established admission
contract into four independent model families: RAG, MatCurvs, BandGap and
MLIP.  It never creates a second model registry, changes the asset manifest,
loads a model, installs a dependency, or turns one admission layer into
another.  Missing evidence is always fail-closed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.runtime.model_admission import build_model_admission_table
from matcurvs_patch.runtime.model_contracts import ModelResolution
from matcurvs_patch.runtime.model_registry import (
    DEFAULT_MANIFEST,
    ModelRegistry,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE4_VIEW_SCHEMA = "mat-ai/roadmap-phase4-model-admission-view/v1"
DEFAULT_MANIFEST_REL = Path("deploy/model_assets.manifest.json")
MLIP_ASSET_ID = "mlip-mace-mp-0b3-medium"
MLIP_WEIGHT_REL = Path("models/mlip/mace-mp-0b3-medium.model")

RAG_QWEN_ID = "rag-qwen3-embedding-0-6b"
RAG_BGE_ID = "rag-bge-reranker-v2-m3"
RAG_PRIMARY_WEIGHTS: dict[str, dict[str, str]] = {
    RAG_QWEN_ID: {
        "filename": "model.safetensors",
        "evidence_key": "embedding",
    },
    RAG_BGE_ID: {
        "filename": "model.safetensors",
        "evidence_key": "reranker",
    },
}

MATCURVS_MODEL_IDS = (
    "matcurvs-axis-yolo",
    "matcurvs-legend-yolo",
    "project-foreground-hybrid",
    "project-instance-router",
    "evidence-fusion-ranker-v3",
    "curve-connection-scorer-v1",
)
BANDGAP_MODEL_IDS = ("band-gap-rf-model", "band-gap-rf-metadata")

FAMILY_DEFINITIONS: dict[str, dict[str, Any]] = {
    "rag": {
        "label": "RAG",
        "model_ids": (RAG_QWEN_ID, RAG_BGE_ID),
    },
    "matcurvs": {
        "label": "MatCurvs",
        "model_ids": MATCURVS_MODEL_IDS,
    },
    "bandgap": {
        "label": "BandGap",
        "model_ids": BANDGAP_MODEL_IDS,
    },
    "mlip": {
        "label": "MLIP",
        "model_ids": (MLIP_ASSET_ID,),
    },
}

WP6_CAPABILITY_EVIDENCE = (
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_6_3_capability_matrix.json"
)
WP8_RAG_EVIDENCE = (
    "docs/audit/wp8_batch_acceptance_20261229T094341Z/"
    "wp8_2_rag_acceptance.json"
)
WP10_7_1_RAG_INDEX_EVIDENCE = (
    "docs/audit/wp10_7_1_5_rag_20261229T183643Z/"
    "WP10_7_1_INDEX_BUILD_ACCEPTANCE.json"
)
WP10_7_2_RAG_RELEVANCE_EVIDENCE = (
    "docs/audit/wp10_7_1_5_rag_20261229T183643Z/"
    "WP10_7_2_RELEVANCE_BENCHMARK_SPEC.json"
)
WP10_7_5_RAG_CANDIDATE_EVIDENCE = (
    "docs/audit/wp10_7_1_5_rag_20261229T183643Z/"
    "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json"
)
WP10_1_MATCURVS_BASELINE_EVIDENCE = (
    "docs/audit/wp10_1_baseline_freeze_20261229T114328Z/"
    "WP10_1_BASELINE_FREEZE.json"
)
MATCURVS_CANDIDATE_FREEZE_EVIDENCE = (
    "data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/"
    "candidate_freeze.json"
)
MATCURVS_FORMAL_HOLDOUT_EVIDENCE = (
    "data/reports/matcurvs_round2/formal_holdout_gate_v1/gate_report.json"
)
WP10_8_BANDGAP_EVIDENCE = (
    "docs/audit/wp10_8_bandgap_optimization_20261229T180701Z/"
    "WP10_8_ACCEPTANCE.json"
)
WP10_9_BANDGAP_READINESS_EVIDENCE = (
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/"
    "WP10_9_5_TRAINING_READINESS.json"
)
WP10_9_BANDGAP_BLOCKERS_EVIDENCE = (
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/"
    "WP10_9_5_BLOCKER_REGISTER.json"
)
WP10_10_BANDGAP_ACCEPTANCE_EVIDENCE = (
    "docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z/"
    "WP10_10_ACCEPTANCE.json"
)
WP10_10_BANDGAP_GUARD_EVIDENCE = (
    "docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z/"
    "WP10_10_1_INPUT_GUARD_AUDIT.json"
)
WP10_10_BANDGAP_ADMISSION_EVIDENCE = (
    "docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z/"
    "WP10_10_2_RF_ADMISSION_AUDIT.json"
)
WP10_10_BANDGAP_DATASET_EVIDENCE = (
    "docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z/"
    "WP10_10_9_CANDIDATE_DATASET_MANIFEST.json"
)
WP10_11_BANDGAP_EVIDENCE = (
    "docs/audit/wp10_11_bandgap_ablation_generalization_20261230T003649Z/"
    "WP10_11_ACCEPTANCE.json"
)
WP10_12_BANDGAP_CANDIDATE_EVIDENCE = (
    "docs/audit/wp10_12_candidate_acceptance_20261230T004432Z/"
    "WP10_CANDIDATE_ACCEPTANCE.json"
)
WP8_MLIP_EVIDENCE = (
    "docs/audit/wp8_batch_acceptance_20261229T094341Z/"
    "wp8_4_mlip_acceptance.json"
)

PHASE4_INPUT_FILES: tuple[tuple[str, str], ...] = (
    (DEFAULT_MANIFEST_REL.as_posix(), "model_asset_manifest"),
    (
        "docs/roadmap/phase0/MAT_AI_MODEL_REGISTRY_AUDIT.json",
        "historical_registry_audit",
    ),
    (
        "docs/roadmap/phase1/MAT_AI_MODEL_ADMISSION.json",
        "historical_model_admission",
    ),
    (WP6_CAPABILITY_EVIDENCE, "runtime_capability_evidence"),
    (WP8_RAG_EVIDENCE, "rag_runtime_and_weight_evidence"),
    (WP10_7_1_RAG_INDEX_EVIDENCE, "rag_index_integrity_evidence"),
    (WP10_7_2_RAG_RELEVANCE_EVIDENCE, "rag_relevance_gap_evidence"),
    (WP10_7_5_RAG_CANDIDATE_EVIDENCE, "rag_candidate_acceptance_evidence"),
    (WP10_1_MATCURVS_BASELINE_EVIDENCE, "matcurvs_baseline_evidence"),
    (MATCURVS_CANDIDATE_FREEZE_EVIDENCE, "matcurvs_candidate_freeze_evidence"),
    (MATCURVS_FORMAL_HOLDOUT_EVIDENCE, "matcurvs_one_shot_holdout_evidence"),
    (WP10_8_BANDGAP_EVIDENCE, "bandgap_historical_audit_evidence"),
    (WP10_9_BANDGAP_READINESS_EVIDENCE, "bandgap_training_readiness_evidence"),
    (WP10_9_BANDGAP_BLOCKERS_EVIDENCE, "bandgap_blocker_register"),
    (WP10_10_BANDGAP_ACCEPTANCE_EVIDENCE, "bandgap_dual_route_evidence"),
    (WP10_10_BANDGAP_GUARD_EVIDENCE, "bandgap_input_guard_evidence"),
    (WP10_10_BANDGAP_ADMISSION_EVIDENCE, "bandgap_runtime_admission_evidence"),
    (WP10_10_BANDGAP_DATASET_EVIDENCE, "bandgap_dataset_preparation_evidence"),
    (WP10_11_BANDGAP_EVIDENCE, "bandgap_generalization_evidence"),
    (WP10_12_BANDGAP_CANDIDATE_EVIDENCE, "bandgap_candidate_acceptance_evidence"),
    (WP8_MLIP_EVIDENCE, "mlip_weight_and_runtime_evidence"),
)


def _now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _deduplicate(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(item for item in values if item))


def _text(value: Any) -> str:
    return str(value or "").strip()


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return [str(item) for item in value if isinstance(item, str) and item.strip()]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"missing:{path.name}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"invalid_json:{path.name}:{type(exc).__name__}"
    if not isinstance(payload, Mapping):
        return None, f"not_object:{path.name}"
    return dict(payload), None


def input_fingerprints(
    project_root: str | Path = PROJECT_ROOT,
    entries: Sequence[tuple[str, str]] = PHASE4_INPUT_FILES,
) -> list[dict[str, Any]]:
    """Return SHA-256 fingerprints for Phase 4 evidence inputs."""
    root = Path(project_root).expanduser().resolve()
    result: list[dict[str, Any]] = []
    for relative, role in entries:
        path = root / relative
        exists = path.is_file()
        result.append({
            "path": relative,
            "role": role,
            "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "sha256": _file_digest(path) if exists else None,
        })
    return result


def _discover_external_models_dir(project_root: Path) -> Path | None:
    """Find the local model root already referenced by the project symlinks."""
    models_path = project_root / "models"
    candidates: list[Path] = []
    try:
        resolved = models_path.resolve()
        if resolved.is_dir():
            candidates.append(resolved)
            for child in resolved.iterdir():
                if not child.is_symlink():
                    continue
                target = child.resolve()
                if target.parent.is_dir():
                    candidates.append(target.parent)
    except OSError:
        return None
    for candidate in _deduplicate([str(item) for item in candidates]):
        root = Path(candidate)
        if (root / "Qwen3-Embedding-0.6B").is_dir() or (
            root / "BAAI-bge-reranker-v2-m3"
        ).is_dir():
            return root
    return Path(candidates[0]) if candidates else None


def _relative_display_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.name


def verify_weight_file(
    path: str | Path,
    expected_sha256: str | None,
    *,
    expected_bytes: int | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Verify one weight file without mutating it.

    ``verify=False`` deliberately does not claim integrity; it only records
    the expected digest and whether the file exists.
    """
    target = Path(path)
    exists = target.is_file()
    size_bytes = target.stat().st_size if exists else None
    observed_sha256: str | None = None
    reasons: list[str] = []
    if not exists:
        reasons.append("weight_file_missing")
    if expected_bytes is not None and size_bytes is not None and size_bytes != expected_bytes:
        reasons.append("weight_size_mismatch")
    if not expected_sha256 or len(str(expected_sha256)) != 64:
        reasons.append("expected_sha256_missing_or_invalid")
    if exists and verify and expected_sha256 and len(str(expected_sha256)) == 64:
        observed_sha256 = sha256_file(target)
        if observed_sha256 != expected_sha256:
            reasons.append("weight_sha256_mismatch")
    elif exists and not verify:
        reasons.append("weight_hash_not_verified_in_this_run")
    verified = (
        exists
        and verify
        and not reasons
        and observed_sha256 == expected_sha256
    )
    return {
        "verified": verified,
        "status": "verified" if verified else "blocked",
        "observed_sha256": observed_sha256,
        "expected_sha256": expected_sha256,
        "size_bytes": size_bytes,
        "expected_bytes": expected_bytes,
        "blocking_reasons": _deduplicate(reasons),
    }


def make_gate(
    passed: bool,
    *,
    blocking_reasons: Sequence[str] = (),
    evidence_refs: Sequence[str] = (),
    details: Mapping[str, Any] | None = None,
    false_status: str = "blocked",
) -> dict[str, Any]:
    reasons = _deduplicate(blocking_reasons)
    if not passed and not reasons:
        reasons = ["evidence_not_satisfied"]
    return {
        "passed": bool(passed),
        "status": "passed" if passed else false_status,
        "blocking_reasons": reasons,
        "evidence_refs": _deduplicate(evidence_refs),
        "details": dict(details or {}),
    }


def evaluate_admission_state(gates: Mapping[str, Mapping[str, Any]]) -> str:
    """Derive only the layered admission state, never a skipped promotion."""
    def passed(name: str) -> bool:
        value = gates.get(name)
        return isinstance(value, Mapping) and value.get("passed") is True

    runtime = passed("runtime")
    scientific = passed("scientific")
    candidate = passed("candidate")
    production = passed("production")
    if production and candidate and scientific and runtime:
        return "production_approved"
    if candidate and scientific and runtime:
        return "candidate_accepted"
    if scientific and runtime:
        return "scientifically_evaluated"
    if runtime:
        return "runtime_binding_verified"
    return "blocked"


def _asset_by_id(payload: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("assets"), list):
        return {}
    return {
        str(item.get("id")): dict(item)
        for item in payload["assets"]
        if isinstance(item, Mapping) and item.get("id")
    }


def _asset_check(
    *,
    asset_id: str,
    specification: Mapping[str, Any],
    base_admission: Mapping[str, Any] | None,
    registry: ModelRegistry,
    project_root: Path,
    manifest_assets: Mapping[str, Mapping[str, Any]],
    verify_weights: bool,
    evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    base = dict(base_admission or {})
    manifest_asset = dict(manifest_assets.get(asset_id) or {})
    registered = bool(base.get("registered"))
    expected_sha256 = manifest_asset.get("sha256")
    expected_bytes = manifest_asset.get("bytes")
    declared_paths = [
        str(item) for item in manifest_asset.get("paths", []) if isinstance(item, str)
    ]
    role = _text(manifest_asset.get("role") or base.get("role"))
    license_info = dict(base.get("license") or {})
    runtime_binding = dict(base.get("runtime_binding") or {})
    result: dict[str, Any] = {
        "asset_id": asset_id,
        "role": role,
        "registered": registered,
        "declared_paths": declared_paths,
        "manifest_license_spdx": _text(license_info.get("spdx") or "UNVERIFIED"),
        "release_license_approved": bool(license_info.get("release_approved")),
        "runtime_binding": runtime_binding,
        "weight_integrity": {},
    }

    if registered:
        spec_record = next(
            (spec for spec in registry.specs() if spec.model_id == asset_id),
            None,
        )
        if spec_record is None:
            result["weight_integrity"] = {
                "status": "blocked",
                "verified": False,
                "blocking_reasons": ["registry_spec_missing"],
                "scope": "not_available",
            }
            return result
        resolution: ModelResolution = registry.resolve(
            asset_id,
            verify_hash=bool(verify_weights and expected_sha256),
            verify_size=True,
        )
        if asset_id in RAG_PRIMARY_WEIGHTS:
            primary = RAG_PRIMARY_WEIGHTS[asset_id]
            weight_root = Path(resolution.path) if resolution.ok and resolution.path else None
            primary_path = weight_root / primary["filename"] if weight_root else None
            rag_evidence = evidence.get(WP8_RAG_EVIDENCE, {})
            raw_hash_record = rag_evidence.get("model_hashes", {})
            expected_record = (
                raw_hash_record.get(primary["evidence_key"], {})
                if isinstance(raw_hash_record, Mapping)
                else {}
            )
            expected_primary_sha = _text(expected_record.get("sha256")) or None
            expected_primary_bytes = expected_record.get("size_bytes")
            check = verify_weight_file(
                primary_path if primary_path is not None else project_root / "__missing__",
                expected_primary_sha,
                expected_bytes=expected_primary_bytes if isinstance(expected_primary_bytes, int) else None,
                verify=verify_weights,
            )
            check["scope"] = "primary_tensor_file_only"
            check["display_path"] = (
                f"{resolution.relative_path}/{primary['filename']}"
                if resolution.ok and resolution.relative_path
                else f"{manifest_asset.get('paths', [''])[0]}/{primary['filename']}"
            )
            if not resolution.ok:
                check["blocking_reasons"] = _deduplicate([
                    *check["blocking_reasons"],
                    f"model_resolution_{resolution.status}",
                ])
                check["verified"] = False
                check["status"] = "blocked"
            result["weight_integrity"] = check
            return result

        actual = resolution.actual_sha256
        reasons: list[str] = []
        if not resolution.ok:
            reasons.append(f"model_resolution_{resolution.status}")
        if not expected_sha256:
            reasons.append("manifest_sha256_missing")
        if not verify_weights:
            reasons.append("weight_hash_not_verified_in_this_run")
        elif resolution.ok and expected_sha256 and not resolution.verified:
            reasons.append("weight_sha256_not_verified")
        verified = bool(verify_weights and resolution.ok and resolution.verified)
        result["weight_integrity"] = {
            "verified": verified,
            "status": "verified" if verified else "blocked",
            "scope": "manifest_declared_file_sha256",
            "display_path": resolution.relative_path or (declared_paths[0] if declared_paths else ""),
            "observed_sha256": actual,
            "expected_sha256": expected_sha256,
            "size_bytes": resolution.actual_bytes,
            "expected_bytes": expected_bytes,
            "blocking_reasons": _deduplicate(reasons),
        }
        return result

    # Unregistered observed assets are never added to the registry here.
    if asset_id == MLIP_ASSET_ID:
        mlip_record = evidence.get(WP8_MLIP_EVIDENCE, {})
        mlip_weight = (
            mlip_record.get("weight", {})
            if isinstance(mlip_record.get("weight"), Mapping)
            else {}
        )
        expected_mlip_sha = _text(mlip_weight.get("sha256")) or None
        expected_mlip_bytes = mlip_weight.get("size_bytes")
        weight_path = project_root / MLIP_WEIGHT_REL
        check = verify_weight_file(
            weight_path,
            expected_mlip_sha,
            expected_bytes=expected_mlip_bytes if isinstance(expected_mlip_bytes, int) else None,
            verify=verify_weights,
        )
        check["scope"] = "unregistered_file_digest_against_prior_audit_only"
        check["display_path"] = MLIP_WEIGHT_REL.as_posix()
        check["file_digest_matches_prior_audit"] = bool(
            check["verified"]
        )
        check["blocking_reasons"] = _deduplicate([
            *check["blocking_reasons"],
            "manifest_not_registered",
            "upstream_source_and_revision_not_verified",
        ])
        check["verified"] = False
        check["status"] = "blocked"
        result["weight_integrity"] = check
        return result

    result["weight_integrity"] = {
        "verified": False,
        "status": "blocked",
        "scope": "unavailable",
        "blocking_reasons": ["manifest_not_registered"],
    }
    return result


def _build_asset_checks(
    *,
    registry: ModelRegistry,
    unified_admission: Mapping[str, Any],
    project_root: Path,
    manifest_assets: Mapping[str, Mapping[str, Any]],
    verify_weights: bool,
    evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    base_by_id = {
        str(record.get("model_id")): record
        for record in unified_admission.get("models", [])
        if isinstance(record, Mapping) and record.get("model_id")
    }
    checks: dict[str, dict[str, Any]] = {}
    for family in FAMILY_DEFINITIONS.values():
        for asset_id in family["model_ids"]:
            checks[asset_id] = _asset_check(
                asset_id=asset_id,
                specification=manifest_assets.get(asset_id, {}),
                base_admission=base_by_id.get(asset_id),
                registry=registry,
                project_root=project_root,
                manifest_assets=manifest_assets,
                verify_weights=verify_weights,
                evidence=evidence,
            )
    return checks


def _family_asset_summary(
    model_ids: Sequence[str],
    asset_checks: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    rows = [dict(asset_checks[model_id]) for model_id in model_ids]
    return {
        "asset_count": len(rows),
        "registered_asset_count": sum(1 for row in rows if row.get("registered") is True),
        "runtime_binding_verified_count": sum(
            1
            for row in rows
            if isinstance(row.get("runtime_binding"), Mapping)
            and row["runtime_binding"].get("verified") is True
        ),
        "weight_integrity_verified_count": sum(
            1
            for row in rows
            if isinstance(row.get("weight_integrity"), Mapping)
            and row["weight_integrity"].get("verified") is True
        ),
        "assets": rows,
    }


def _base_runtime_ok(model_ids: Sequence[str], asset_checks: Mapping[str, Mapping[str, Any]]) -> bool:
    return all(
        isinstance(asset_checks.get(model_id, {}).get("runtime_binding"), Mapping)
        and asset_checks[model_id]["runtime_binding"].get("verified") is True
        for model_id in model_ids
    )


def _build_rag_family(
    *,
    evidence: Mapping[str, Mapping[str, Any]],
    asset_checks: Mapping[str, Mapping[str, Any]],
    family_assets: dict[str, Any],
) -> dict[str, Any]:
    model_ids = FAMILY_DEFINITIONS["rag"]["model_ids"]
    wp8 = evidence[WP8_RAG_EVIDENCE]
    wp10_index = evidence[WP10_7_1_RAG_INDEX_EVIDENCE]
    wp10_relevance = evidence[WP10_7_2_RAG_RELEVANCE_EVIDENCE]
    wp10_candidate = evidence[WP10_7_5_RAG_CANDIDATE_EVIDENCE]
    bindings = wp8.get("model_bindings", {})
    hybrid = wp8.get("hybrid_search", {})
    meta = hybrid.get("meta", {}) if isinstance(hybrid, Mapping) else {}

    binding_ok = all(
        isinstance(bindings.get(name), Mapping)
        and bindings[name].get("status") == "ok"
        and bindings[name].get("ok") is True
        for name in ("embedding", "reranker")
    )
    inference_ok = (
        hybrid.get("status") == "ok"
        and meta.get("dense_loaded") is True
        and meta.get("reranker_loaded") is True
        and meta.get("dense_executed") is True
        and meta.get("reranker_executed") is True
        and meta.get("degraded") is False
    )
    runtime_passed = _base_runtime_ok(model_ids, asset_checks) and binding_ok and inference_ok
    dependency_passed = runtime_passed and wp8.get("degradation_verified") is True
    weight_passed = all(
        asset_checks[model_id]["weight_integrity"].get("verified") is True
        for model_id in model_ids
    )
    index_passed = (
        wp10_index.get("passed") is True
        and wp10_candidate.get("checks", {}).get("index_gate_passed") is True
    )
    human_gold = wp10_candidate.get("human_relevance_gold_available") is True
    relevance_status = _text(wp10_candidate.get("relevance_status"))
    data_passed = bool(index_passed and human_gold and relevance_status == "accepted")
    scientific_passed = bool(
        wp10_candidate.get("scientific_validation_complete") is True
        and human_gold
        and wp10_relevance.get("human_gold_available") is True
    )
    candidate_gate_passed = bool(
        wp10_candidate.get("checks", {}).get("candidate_retrieval_gate_passed") is True
        and wp10_candidate.get("offline_candidate_accepted") is True
    )
    production_passed = False
    license_passed = all(
        asset_checks[model_id].get("release_license_approved") is True
        for model_id in model_ids
    )
    gates = {
        "weight_integrity": make_gate(
            weight_passed,
            blocking_reasons=[] if weight_passed else [
                reason
                for model_id in model_ids
                for reason in asset_checks[model_id]["weight_integrity"].get(
                    "blocking_reasons", []
                )
            ],
            evidence_refs=[DEFAULT_MANIFEST_REL.as_posix(), WP8_RAG_EVIDENCE],
            details={"primary_weight_files": list(RAG_PRIMARY_WEIGHTS)},
        ),
        "runtime": make_gate(
            runtime_passed,
            blocking_reasons=[] if runtime_passed else [
                "rag_runtime_binding_or_inference_not_verified"
            ],
            evidence_refs=[WP8_RAG_EVIDENCE, WP6_CAPABILITY_EVIDENCE],
            details={
                "binding_verified": binding_ok,
                "dense_and_reranker_executed": inference_ok,
                "scope": "recorded_wp8_runtime",
            },
        ),
        "dependency": make_gate(
            dependency_passed,
            blocking_reasons=[] if dependency_passed else ["rag_dependency_runtime_not_verified"],
            evidence_refs=[WP8_RAG_EVIDENCE],
            details={"recorded_loaded_models": ["dense_embedding", "bge_reranker"]},
        ),
        "data": make_gate(
            data_passed,
            blocking_reasons=[
                *([] if index_passed else ["isolated_index_gate_failed"]),
                *([] if human_gold else ["human_relevance_gold_missing"]),
                f"relevance_status:{relevance_status or 'unknown'}",
            ],
            evidence_refs=[WP10_7_1_RAG_INDEX_EVIDENCE, WP10_7_2_RAG_RELEVANCE_EVIDENCE, WP10_7_5_RAG_CANDIDATE_EVIDENCE],
            false_status="requires_human_review",
            details={
                "isolated_index_gate_passed": index_passed,
                "human_relevance_gold_available": human_gold,
                "human_reviewed_count": wp10_relevance.get("human_reviewed_count"),
                "relevance_status": relevance_status,
            },
        ),
        "scientific": make_gate(
            scientific_passed,
            blocking_reasons=[
                "scientific_validation_not_complete",
                *([] if human_gold else ["human_relevance_gold_missing"]),
                "controlled_reference_is_not_human_gold_accuracy",
            ],
            evidence_refs=[WP10_7_5_RAG_CANDIDATE_EVIDENCE, WP10_7_2_RAG_RELEVANCE_EVIDENCE],
            false_status="requires_human_review",
            details={
                "scientific_validation_complete": bool(
                    wp10_candidate.get("scientific_validation_complete")
                )
            },
        ),
        "license": make_gate(
            license_passed,
            blocking_reasons=[
                "explicit_release_license_approval_missing",
            ],
            evidence_refs=[DEFAULT_MANIFEST_REL.as_posix(), WP6_CAPABILITY_EVIDENCE],
            false_status="requires_authorization",
            details={
                "declared_spdx": sorted({
                    asset_checks[model_id].get("manifest_license_spdx")
                    for model_id in model_ids
                }),
            },
        ),
        "candidate": make_gate(
            candidate_gate_passed,
            blocking_reasons=[
                "candidate_retrieval_gate_failed",
                "offline_candidate_not_accepted",
                "baseline_retained",
            ],
            evidence_refs=[WP10_7_5_RAG_CANDIDATE_EVIDENCE],
            details={
                "acceptance_status": wp10_candidate.get("acceptance_status"),
                "selected_retrieval_config_id": wp10_candidate.get("selected_retrieval_config_id"),
            },
        ),
        "production": make_gate(
            production_passed,
            blocking_reasons=[
                "production_promotion_not_allowed",
                "production_approval_missing",
            ],
            evidence_refs=[WP10_7_5_RAG_CANDIDATE_EVIDENCE],
            false_status="requires_authorization",
            details={
                "production_assets_unchanged": wp10_candidate.get("checks", {}).get(
                    "production_assets_unchanged"
                ),
                "production_switch_not_executed": wp10_candidate.get("checks", {}).get(
                    "production_switch_not_executed"
                ),
            },
        ),
    }
    return _family_result("rag", "RAG", model_ids, family_assets, gates, [
        WP8_RAG_EVIDENCE,
        WP10_7_1_RAG_INDEX_EVIDENCE,
        WP10_7_2_RAG_RELEVANCE_EVIDENCE,
        WP10_7_5_RAG_CANDIDATE_EVIDENCE,
    ], [
        "Controlled-reference retrieval metrics are not human-gold accuracy.",
        "The production Dense index was not repaired by this admission audit.",
    ], details={
        "index_gate_passed": index_passed,
        "embedding_model_hash": wp10_candidate.get("embedding_model_hash"),
        "index_version": wp10_candidate.get("index_version"),
    })


def _capability_map(evidence: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    capabilities = evidence.get("capabilities", [])
    if not isinstance(capabilities, list):
        return {}
    return {
        str(item.get("asset_id")): dict(item)
        for item in capabilities
        if isinstance(item, Mapping) and item.get("asset_id")
    }


def _build_matcurvs_family(
    *,
    evidence: Mapping[str, Mapping[str, Any]],
    asset_checks: Mapping[str, Mapping[str, Any]],
    family_assets: dict[str, Any],
) -> dict[str, Any]:
    model_ids = FAMILY_DEFINITIONS["matcurvs"]["model_ids"]
    capability_by_asset = _capability_map(evidence[WP6_CAPABILITY_EVIDENCE])
    baseline = evidence[WP10_1_MATCURVS_BASELINE_EVIDENCE]
    freeze = evidence[MATCURVS_CANDIDATE_FREEZE_EVIDENCE]
    holdout = evidence[MATCURVS_FORMAL_HOLDOUT_EVIDENCE]
    baseline_acceptance = baseline.get("acceptance", {})
    baseline_boundary = baseline.get("boundary", {})
    capability_rows = [capability_by_asset.get(model_id, {}) for model_id in model_ids]
    inference_ok = all(
        row.get("available") is True and row.get("status") == "real_inference_verified"
        for row in capability_rows
    )
    runtime_passed = _base_runtime_ok(model_ids, asset_checks) and inference_ok
    dependency_passed = bool(
        runtime_passed
        and baseline.get("verification", {}).get(
            "active_model_assets_resolved_and_hashed"
        ) is True
    )
    weight_passed = all(
        asset_checks[model_id]["weight_integrity"].get("verified") is True
        for model_id in model_ids
    )
    human_gold = baseline_acceptance.get("human_gold_evaluation_complete") is True
    formal_human_gold = baseline_boundary.get("formal_human_gold_baseline") is True
    data_passed = bool(human_gold and formal_human_gold)
    scientific_passed = bool(
        baseline_acceptance.get("scientific_validation_complete") is True
        and baseline_acceptance.get("g7_ready") is True
        and human_gold
    )
    candidate_passed = holdout.get("decision") != "retain_baseline" and holdout.get("passed") is True
    production_passed = False
    license_passed = all(
        asset_checks[model_id].get("release_license_approved") is True
        for model_id in model_ids
    )
    checks = holdout.get("checks", {}) if isinstance(holdout.get("checks"), Mapping) else {}
    failed_checks = [
        name
        for name, value in checks.items()
        if isinstance(value, Mapping) and value.get("passed") is False
    ]
    gates = {
        "weight_integrity": make_gate(
            weight_passed,
            blocking_reasons=[] if weight_passed else [
                reason
                for model_id in model_ids
                for reason in asset_checks[model_id]["weight_integrity"].get(
                    "blocking_reasons", []
                )
            ],
            evidence_refs=[DEFAULT_MANIFEST_REL.as_posix(), WP10_1_MATCURVS_BASELINE_EVIDENCE],
        ),
        "runtime": make_gate(
            runtime_passed,
            blocking_reasons=[] if runtime_passed else ["matcurvs_runtime_inference_not_verified"],
            evidence_refs=[WP6_CAPABILITY_EVIDENCE, WP10_1_MATCURVS_BASELINE_EVIDENCE],
            details={
                "real_inference_verified_asset_count": sum(
                    1
                    for row in capability_rows
                    if row.get("status") == "real_inference_verified"
                ),
                "scope": "recorded_wp6_6_3_runtime_and_wp10_1_baseline",
            },
        ),
        "dependency": make_gate(
            dependency_passed,
            blocking_reasons=[] if dependency_passed else ["matcurvs_dependency_runtime_not_verified"],
            evidence_refs=[WP6_CAPABILITY_EVIDENCE, WP10_1_MATCURVS_BASELINE_EVIDENCE],
        ),
        "data": make_gate(
            data_passed,
            blocking_reasons=[
                "formal_human_gold_not_materialized",
                "independent_real_world_image_truth_missing",
                "one_shot_round2_holdout_already_consumed",
                "new_independent_holdout_missing",
            ],
            evidence_refs=[WP10_1_MATCURVS_BASELINE_EVIDENCE, MATCURVS_CANDIDATE_FREEZE_EVIDENCE, MATCURVS_FORMAL_HOLDOUT_EVIDENCE],
            false_status="requires_human_review",
            details={
                "human_gold_evaluation_complete": human_gold,
                "formal_human_gold_baseline": formal_human_gold,
                "holdout_execution_one_shot": holdout.get("execution", {}).get("one_shot"),
            },
        ),
        "scientific": make_gate(
            scientific_passed,
            blocking_reasons=[
                "scientific_validation_not_complete",
                "g7_not_ready",
                "formal_human_gold_missing",
            ],
            evidence_refs=[WP10_1_MATCURVS_BASELINE_EVIDENCE, MATCURVS_FORMAL_HOLDOUT_EVIDENCE],
            false_status="requires_human_review",
            details={
                "scientific_validation_complete": bool(
                    baseline_acceptance.get("scientific_validation_complete")
                ),
                "g7_ready": bool(baseline_acceptance.get("g7_ready")),
            },
        ),
        "license": make_gate(
            license_passed,
            blocking_reasons=["model_weight_license_not_approved"],
            evidence_refs=[DEFAULT_MANIFEST_REL.as_posix(), WP10_1_MATCURVS_BASELINE_EVIDENCE],
            false_status="requires_human_review",
            details={
                "declared_spdx": sorted({
                    asset_checks[model_id].get("manifest_license_spdx")
                    for model_id in model_ids
                }),
            },
        ),
        "candidate": make_gate(
            candidate_passed,
            blocking_reasons=[
                "formal_holdout_gate_failed",
                "mean_abs_error_reduction_below_0.02",
                "baseline_retained",
            ],
            evidence_refs=[MATCURVS_FORMAL_HOLDOUT_EVIDENCE, MATCURVS_CANDIDATE_FREEZE_EVIDENCE],
            details={
                "decision": holdout.get("decision"),
                "failed_checks": failed_checks,
                "violations": holdout.get("violations", []),
            },
        ),
        "production": make_gate(
            production_passed,
            blocking_reasons=[
                "candidate_not_accepted",
                "production_approval_missing",
                "production_default_unchanged",
            ],
            evidence_refs=[MATCURVS_FORMAL_HOLDOUT_EVIDENCE],
            false_status="requires_authorization",
            details={"production": holdout.get("production", {})},
        ),
    }
    return _family_result("matcurvs", "MatCurvs", model_ids, family_assets, gates, [
        WP10_1_MATCURVS_BASELINE_EVIDENCE,
        MATCURVS_CANDIDATE_FREEZE_EVIDENCE,
        MATCURVS_FORMAL_HOLDOUT_EVIDENCE,
        WP6_CAPABILITY_EVIDENCE,
    ], [
        "Runtime inference evidence does not establish image-level scientific accuracy.",
        "The historical Round 2 one-shot Holdout was not rerun or modified.",
    ], details={
        "baseline_status": baseline.get("baseline_status"),
        "round2_decision": holdout.get("decision"),
        "formal_holdout_passed": holdout.get("passed"),
    })


def _build_bandgap_family(
    *,
    evidence: Mapping[str, Mapping[str, Any]],
    asset_checks: Mapping[str, Mapping[str, Any]],
    family_assets: dict[str, Any],
) -> dict[str, Any]:
    model_ids = FAMILY_DEFINITIONS["bandgap"]["model_ids"]
    wp10_8 = evidence[WP10_8_BANDGAP_EVIDENCE]
    readiness = evidence[WP10_9_BANDGAP_READINESS_EVIDENCE]
    wp10_10 = evidence[WP10_10_BANDGAP_ACCEPTANCE_EVIDENCE]
    guard = evidence[WP10_10_BANDGAP_GUARD_EVIDENCE]
    admission = evidence[WP10_10_BANDGAP_ADMISSION_EVIDENCE]
    dataset = evidence[WP10_10_BANDGAP_DATASET_EVIDENCE]
    wp10_11 = evidence[WP10_11_BANDGAP_EVIDENCE]
    wp10_12 = evidence[WP10_12_BANDGAP_CANDIDATE_EVIDENCE]
    normal_case = admission.get("normal_case", {})
    model_record = admission.get("model", {})
    inference_ok = bool(
        admission.get("all_checks_passed") is True
        and guard.get("all_checks_passed") is True
        and normal_case.get("model_invoked") is True
        and normal_case.get("status") == "prediction_available"
        and model_record.get("hash_verified") is True
    )
    runtime_passed = _base_runtime_ok(model_ids, asset_checks) and inference_ok
    dependency_passed = runtime_passed
    weight_passed = all(
        asset_checks[model_id]["weight_integrity"].get("verified") is True
        for model_id in model_ids
    )
    data_passed = bool(
        readiness.get("training_readiness_state") == "training_ready"
        and readiness.get("data_license_explicitly_approved") is True
        and readiness.get("independent_test_ready") is True
    )
    scientific_passed = bool(
        wp10_8.get("scientific_validation_complete") is True
        and wp10_11.get("generalization_verified") is True
        and readiness.get("historical_rf_status")
        == "independent_scientific_validation_verified"
    )
    candidate_passed = bool(
        wp10_12.get("accepted_candidate_count", 0) > 0
        and wp10_12.get("candidate_promoted") is True
        and wp10_12.get("decision") != "retain_baseline"
    )
    training_authorized = bool(readiness.get("training_authorized") is True)
    production_passed = False
    license_passed = bool(
        readiness.get("data_license_explicitly_approved") is True
        and all(
            asset_checks[model_id].get("release_license_approved") is True
            for model_id in model_ids
        )
    )
    blocked_reasons = _string_list(wp10_12.get("blocked_reasons"))
    if not blocked_reasons and isinstance(wp10_12.get("summary"), Mapping):
        blocked_reasons = _string_list(wp10_12["summary"].get("blocked_reasons"))
    gates = {
        "weight_integrity": make_gate(
            weight_passed,
            blocking_reasons=[] if weight_passed else [
                reason
                for model_id in model_ids
                for reason in asset_checks[model_id]["weight_integrity"].get(
                    "blocking_reasons", []
                )
            ],
            evidence_refs=[DEFAULT_MANIFEST_REL.as_posix(), WP10_10_BANDGAP_ADMISSION_EVIDENCE],
        ),
        "runtime": make_gate(
            runtime_passed,
            blocking_reasons=[] if runtime_passed else ["bandgap_runtime_admission_not_verified"],
            evidence_refs=[WP10_10_BANDGAP_ADMISSION_EVIDENCE, WP10_10_BANDGAP_GUARD_EVIDENCE],
            details={
                "normal_prediction_available": normal_case.get("status") == "prediction_available",
                "guard_checks_passed": guard.get("all_checks_passed"),
                "scope": "wp10.10_admission_guard_and_historical_rf_call",
            },
        ),
        "dependency": make_gate(
            dependency_passed,
            blocking_reasons=[] if dependency_passed else ["bandgap_dependency_runtime_not_verified"],
            evidence_refs=[WP10_10_BANDGAP_ADMISSION_EVIDENCE, WP10_10_BANDGAP_GUARD_EVIDENCE],
        ),
        "data": make_gate(
            data_passed,
            blocking_reasons=blocked_reasons or ["bandgap_training_readiness_blocked"],
            evidence_refs=[WP10_9_BANDGAP_READINESS_EVIDENCE, WP10_9_BANDGAP_BLOCKERS_EVIDENCE, WP10_10_BANDGAP_DATASET_EVIDENCE],
            false_status="requires_human_review",
            details={
                "training_readiness_state": readiness.get("training_readiness_state"),
                "independent_test_ready": readiness.get("independent_test_ready"),
                "data_license_explicitly_approved": readiness.get(
                    "data_license_explicitly_approved"
                ),
                "verified_structure_pairing_count": readiness.get(
                    "summary", {}
                ).get("verified_structure_pairings"),
                "structure_model_state": dataset.get("structure_model_state"),
            },
        ),
        "scientific": make_gate(
            scientific_passed,
            blocking_reasons=[
                "historical_rf_metrics_are_not_independent_generalization",
                "independent_evaluation_split_missing",
                "generalization_not_verified",
                "scientific_validation_complete_false",
            ],
            evidence_refs=[WP10_8_BANDGAP_EVIDENCE, WP10_11_BANDGAP_EVIDENCE, WP10_9_BANDGAP_READINESS_EVIDENCE],
            false_status="blocked",
            details={
                "historical_rf_status": readiness.get("historical_rf_status"),
                "generalization_verified": wp10_11.get("generalization_verified"),
                "scientific_validation_complete": wp10_8.get(
                    "scientific_validation_complete"
                ),
            },
        ),
        "license": make_gate(
            license_passed,
            blocking_reasons=[
                "training_license_not_approved",
                "model_asset_license_unverified",
            ],
            evidence_refs=[WP10_9_BANDGAP_READINESS_EVIDENCE, DEFAULT_MANIFEST_REL.as_posix()],
            false_status="requires_human_review",
            details={
                "declared_spdx": sorted({
                    asset_checks[model_id].get("manifest_license_spdx")
                    for model_id in model_ids
                }),
            },
        ),
        "training_authorization": make_gate(
            training_authorized,
            blocking_reasons=[
                "explicit_training_authorization_missing",
            ],
            evidence_refs=[WP10_9_BANDGAP_BLOCKERS_EVIDENCE, WP10_12_BANDGAP_CANDIDATE_EVIDENCE],
            false_status="requires_authorization",
            details={
                "training_authorized": readiness.get("training_authorized"),
                "model_training_executed": wp10_10.get("model_training_executed"),
            },
        ),
        "candidate": make_gate(
            candidate_passed,
            blocking_reasons=[
                "accepted_candidate_count_zero",
                "decision_retain_baseline",
                "candidate_promoted_false",
            ],
            evidence_refs=[WP10_11_BANDGAP_EVIDENCE, WP10_12_BANDGAP_CANDIDATE_EVIDENCE],
            false_status="requires_authorization",
            details={
                "decision": wp10_12.get("decision"),
                "accepted_candidate_count": wp10_12.get("accepted_candidate_count"),
                "candidate_count": wp10_12.get("candidate_count"),
            },
        ),
        "production": make_gate(
            production_passed,
            blocking_reasons=[
                "candidate_not_accepted",
                "production_approval_missing",
            ],
            evidence_refs=[WP10_12_BANDGAP_CANDIDATE_EVIDENCE, WP10_10_BANDGAP_ACCEPTANCE_EVIDENCE],
            false_status="requires_authorization",
            details={"release_ready": wp10_10.get("release_ready")},
        ),
    }
    return _family_result("bandgap", "BandGap", model_ids, family_assets, gates, [
        WP10_8_BANDGAP_EVIDENCE,
        WP10_9_BANDGAP_READINESS_EVIDENCE,
        WP10_9_BANDGAP_BLOCKERS_EVIDENCE,
        WP10_10_BANDGAP_ACCEPTANCE_EVIDENCE,
        WP10_10_BANDGAP_GUARD_EVIDENCE,
        WP10_10_BANDGAP_ADMISSION_EVIDENCE,
        WP10_10_BANDGAP_DATASET_EVIDENCE,
        WP10_11_BANDGAP_EVIDENCE,
        WP10_12_BANDGAP_CANDIDATE_EVIDENCE,
    ], [
        "RF inference success is not independent scientific validation.",
        "Historical R2/MAE/RMSE remain a non-independent diagnostic baseline.",
        "JARVIS OptB88vdW data were not merged into existing BandGap labels.",
    ], details={
        "training_readiness_state": readiness.get("training_readiness_state"),
        "training_authorized": readiness.get("training_authorized"),
        "structure_model_state": readiness.get("structure_model_state"),
        "accepted_candidate_count": wp10_12.get("accepted_candidate_count"),
        "verified_structure_pairing_count": readiness.get("summary", {}).get(
            "verified_structure_pairings"
        ),
    })


def _build_mlip_family(
    *,
    evidence: Mapping[str, Mapping[str, Any]],
    asset_checks: Mapping[str, Mapping[str, Any]],
    family_assets: dict[str, Any],
    verify_weights: bool,
) -> dict[str, Any]:
    model_ids = FAMILY_DEFINITIONS["mlip"]["model_ids"]
    mlip = evidence[WP8_MLIP_EVIDENCE]
    runtime = mlip.get("runtime", {})
    blocked_reasons = _string_list(mlip.get("blocked_reasons"))
    weight_check = asset_checks[MLIP_ASSET_ID]["weight_integrity"]
    gates = {
        "registration": make_gate(
            False,
            blocking_reasons=["manifest_not_registered"],
            evidence_refs=[DEFAULT_MANIFEST_REL.as_posix(), WP8_MLIP_EVIDENCE],
            details={"registered": False, "manifest_asset_count": mlip.get("manifest", {}).get("asset_count")},
        ),
        "weight_integrity": make_gate(
            False,
            blocking_reasons=[
                *weight_check.get("blocking_reasons", []),
                "file_digest_does_not_establish_registered_model_integrity",
            ],
            evidence_refs=[WP8_MLIP_EVIDENCE, DEFAULT_MANIFEST_REL.as_posix()],
            false_status="requires_authorization",
            details={
                "hash_verification_requested": verify_weights,
                "file_digest_matches_prior_audit": weight_check.get(
                    "file_digest_matches_prior_audit"
                ),
                "observed_sha256": weight_check.get("observed_sha256"),
                "expected_sha256": weight_check.get("expected_sha256"),
            },
        ),
        "runtime": make_gate(
            False,
            blocking_reasons=[
                "manifest_not_registered",
                "model_not_loaded",
                "inference_not_executed",
            ],
            evidence_refs=[WP8_MLIP_EVIDENCE],
            false_status="requires_authorization",
            details={
                "model_loaded": runtime.get("model_loaded"),
                "inference_executed": runtime.get("inference_executed"),
            },
        ),
        "dependency": make_gate(
            bool(runtime.get("mace_module_available") is True),
            blocking_reasons=[
                "mace_torch_dependency_missing",
                "isolated_runtime_authorization_pending",
            ],
            evidence_refs=[WP8_MLIP_EVIDENCE],
            false_status="blocked",
            details={
                "mace_module_available": runtime.get("mace_module_available"),
                "ase_module_available": runtime.get("ase_module_available"),
                "torch_module_available": runtime.get("torch_module_available"),
            },
        ),
        "data": make_gate(
            False,
            blocking_reasons=[
                "scientific_verification_not_completed",
                "energy_forces_stress_and_finite_difference_reference_missing",
            ],
            evidence_refs=[WP8_MLIP_EVIDENCE, "docs/audit/wp8_batch_acceptance_20261229T094341Z/WP8_4_MLIP_REPORT.md"],
            false_status="blocked",
        ),
        "scientific": make_gate(
            bool(mlip.get("scientific_verified") is True),
            blocking_reasons=[
                "scientific_verified_false",
                "energy_forces_stress_and_finite_difference_not_verified",
                "upstream_source_and_revision_pending",
            ],
            evidence_refs=[WP8_MLIP_EVIDENCE],
            false_status="blocked",
        ),
        "license": make_gate(
            False,
            blocking_reasons=["license_evidence_pending"],
            evidence_refs=[WP8_MLIP_EVIDENCE],
            false_status="requires_human_review",
        ),
        "candidate": make_gate(
            False,
            blocking_reasons=blocked_reasons or ["mlip_not_candidate_ready"],
            evidence_refs=[WP8_MLIP_EVIDENCE],
            false_status="blocked",
        ),
        "production": make_gate(
            bool(mlip.get("production_enabled") is True),
            blocking_reasons=["production_not_enabled", "production_approval_missing"],
            evidence_refs=[WP8_MLIP_EVIDENCE],
            false_status="requires_authorization",
        ),
    }
    return _family_result("mlip", "MLIP", model_ids, family_assets, gates, [
        WP8_MLIP_EVIDENCE,
        "docs/audit/wp8_batch_acceptance_20261229T094341Z/WP8_4_MLIP_REPORT.md",
    ], [
        "File existence and SHA-256 consistency do not prove model loading, inference, or scientific correctness.",
        "The unregistered weight was not added to the model manifest.",
    ], details={
        "status": mlip.get("status"),
        "capability_state": mlip.get("capability_state"),
        "blocked_reasons": blocked_reasons,
    }, overall_state="not_registered")


def _family_result(
    family_id: str,
    label: str,
    model_ids: Sequence[str],
    family_assets: dict[str, Any],
    gates: dict[str, dict[str, Any]],
    evidence_refs: Sequence[str],
    epistemic_boundaries: Sequence[str],
    *,
    details: Mapping[str, Any] | None = None,
    overall_state: str | None = None,
) -> dict[str, Any]:
    blocking: list[str] = []
    for gate_name, gate in gates.items():
        if gate.get("passed") is not True:
            blocking.extend(
                f"{gate_name}:{reason}"
                for reason in gate.get("blocking_reasons", [])
            )
    state = overall_state or evaluate_admission_state(gates)
    if state == "not_registered":
        blocking.insert(0, "registration:manifest_not_registered")
    return {
        "family_id": family_id,
        "label": label,
        "model_ids": list(model_ids),
        "model_asset_summary": family_assets,
        "gates": gates,
        "admission_state": state,
        "production_approved": gates.get("production", {}).get("passed") is True,
        "candidate_accepted": gates.get("candidate", {}).get("passed") is True,
        "scientifically_evaluated": gates.get("scientific", {}).get("passed") is True,
        "promotion_allowed": gates.get("production", {}).get("passed") is True,
        "blocking_reasons": _deduplicate(blocking),
        "evidence_refs": _deduplicate([*evidence_refs, DEFAULT_MANIFEST_REL.as_posix()]),
        "epistemic_boundaries": list(epistemic_boundaries),
        "details": dict(details or {}),
    }


def _gate_summary(families: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    gate_names = sorted({
        name
        for family in families.values()
        for name in family.get("gates", {})
    })
    return {
        name: {
            "passed_family_count": sum(
                1
                for family in families.values()
                if family.get("gates", {}).get(name, {}).get("passed") is True
            ),
            "blocked_family_count": sum(
                1
                for family in families.values()
                if family.get("gates", {}).get(name, {}).get("passed") is not True
            ),
        }
        for name in gate_names
    }


def _unresolved_items(families: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for family_id, family in families.items():
        for gate_name, gate in family.get("gates", {}).items():
            if gate.get("passed") is True:
                continue
            items.append({
                "item_id": f"phase4:{family_id}:{gate_name}",
                "family": family_id,
                "gate": gate_name,
                "status": gate.get("status"),
                "blocking_reasons": list(gate.get("blocking_reasons", [])),
                "evidence_refs": list(gate.get("evidence_refs", [])),
            })
    return items


def build_phase4_model_admission_view(
    project_root: str | Path = PROJECT_ROOT,
    *,
    generated_at: str | None = None,
    verify_weights: bool = False,
) -> dict[str, Any]:
    """Build the Phase 4 admission matrix without mutating model assets."""
    root = Path(project_root).expanduser().resolve()
    manifest_path = root / DEFAULT_MANIFEST_REL
    manifest_payload, manifest_error = _load_json(manifest_path)
    manifest_assets = _asset_by_id(manifest_payload)
    evidence: dict[str, dict[str, Any]] = {}
    input_errors: list[str] = []
    fingerprints = input_fingerprints(root)
    for item in fingerprints:
        if item.get("exists") is not True:
            input_errors.append(f"missing:{item.get('path')}")
            continue
        loaded, error = _load_json(root / str(item["path"]))
        if error:
            input_errors.append(error)
        elif loaded is not None:
            evidence[str(item["path"])] = loaded
    if manifest_error:
        input_errors.append(manifest_error)

    external_models_dir = _discover_external_models_dir(root)
    try:
        registry = ModelRegistry.from_manifest(
            manifest_path,
            root=root,
            external_models_dir=external_models_dir,
        )
    except (OSError, ValueError):
        registry = ModelRegistry(root=root, external_models_dir=external_models_dir)

    mlip_record = evidence.get(WP8_MLIP_EVIDENCE, {})
    observed_mlip = {
        "asset_id": MLIP_ASSET_ID,
        "role": "Unregistered MACE-MP-0b3 Medium potential",
        "path": MLIP_WEIGHT_REL.as_posix(),
        "sha256": mlip_record.get("weight", {}).get("sha256"),
        "bytes": mlip_record.get("weight", {}).get("size_bytes"),
    }
    unified_admission = build_model_admission_table(
        registry,
        manifest_path=manifest_path,
        observed_assets=[observed_mlip],
        verify_hashes=False,
    )
    asset_checks = _build_asset_checks(
        registry=registry,
        unified_admission=unified_admission,
        project_root=root,
        manifest_assets=manifest_assets,
        verify_weights=verify_weights,
        evidence=evidence,
    )

    families: dict[str, dict[str, Any]] = {}
    for family_id, definition in FAMILY_DEFINITIONS.items():
        family_assets = _family_asset_summary(definition["model_ids"], asset_checks)
        if family_id == "rag":
            families[family_id] = _build_rag_family(
                evidence=evidence,
                asset_checks=asset_checks,
                family_assets=family_assets,
            )
        elif family_id == "matcurvs":
            families[family_id] = _build_matcurvs_family(
                evidence=evidence,
                asset_checks=asset_checks,
                family_assets=family_assets,
            )
        elif family_id == "bandgap":
            families[family_id] = _build_bandgap_family(
                evidence=evidence,
                asset_checks=asset_checks,
                family_assets=family_assets,
            )
        else:
            families[family_id] = _build_mlip_family(
                evidence=evidence,
                asset_checks=asset_checks,
                family_assets=family_assets,
                verify_weights=verify_weights,
            )

    phase4_model_ids = [
        model_id
        for definition in FAMILY_DEFINITIONS.values()
        for model_id in definition["model_ids"]
    ]
    registered_phase4_ids = [
        model_id for model_id in phase4_model_ids if model_id in manifest_assets
    ]
    summary = {
        "family_count": len(families),
        "manifest_registered_asset_count": len(manifest_assets),
        "phase4_model_asset_count": len(phase4_model_ids),
        "phase4_registered_asset_count": len(registered_phase4_ids),
        "phase4_unregistered_observed_asset_count": len(
            [item for item in phase4_model_ids if item not in manifest_assets]
        ),
        "runtime_verified_family_count": sum(
            1
            for family in families.values()
            if family["gates"]["runtime"]["passed"] is True
        ),
        "dependency_verified_family_count": sum(
            1
            for family in families.values()
            if family["gates"]["dependency"]["passed"] is True
        ),
        "data_ready_family_count": sum(
            1
            for family in families.values()
            if family["gates"]["data"]["passed"] is True
        ),
        "scientifically_evaluated_family_count": sum(
            1
            for family in families.values()
            if family["gates"]["scientific"]["passed"] is True
        ),
        "candidate_accepted_family_count": sum(
            1
            for family in families.values()
            if family["gates"]["candidate"]["passed"] is True
        ),
        "production_approved_family_count": sum(
            1
            for family in families.values()
            if family["gates"]["production"]["passed"] is True
        ),
        "weight_hash_verification_executed": verify_weights,
        "weight_integrity_verified_asset_count": sum(
            1
            for item in asset_checks.values()
            if item.get("weight_integrity", {}).get("verified") is True
        ),
        "blocked_family_count": sum(
            1
            for family in families.values()
            if family.get("promotion_allowed") is not True
        ),
    }
    return {
        "schema_version": PHASE4_VIEW_SCHEMA,
        "generated_at": generated_at or _now(),
        "roadmap_version": "1.0",
        "phase": "Phase 4",
        "read_only": True,
        "policy": {
            "source_registry": "matcurvs_patch.runtime.model_registry.ModelRegistry",
            "source_admission_contract": "matcurvs_patch.runtime.model_admission",
            "second_model_registry_created": False,
            "second_admission_contract_created": False,
            "runtime_binding_is_not_scientific_validation": True,
            "dependency_or_hash_success_is_not_scientific_validation": True,
            "scientific_evaluation_is_not_candidate_acceptance": True,
            "candidate_acceptance_is_not_production_approval": True,
            "missing_or_incomplete_approval_is_fail_closed": True,
            "model_manifest_modified": False,
            "model_weights_modified": False,
            "model_registered_by_phase4": False,
            "model_loaded_or_inferred_by_phase4": False,
            "dependencies_installed_or_upgraded": False,
            "services_started_stopped_or_restarted": False,
            "training_or_tuning_executed": False,
            "production_switch_executed": False,
        },
        "input_fingerprints": fingerprints,
        "input_load_errors": _deduplicate(input_errors),
        "source_registry_summary": unified_admission.get("summary", {}),
        "asset_checks": asset_checks,
        "families": families,
        "gate_summary": _gate_summary(families),
        "summary": summary,
        "decision": {
            "model_admission_matrix_defined": True,
            "four_families_evaluated_independently": True,
            "runtime_is_separate_from_scientific_validation": True,
            "unregistered_mlip_not_added_to_manifest": MLIP_ASSET_ID not in manifest_assets,
            "scientifically_verified": False,
            "candidate_accepted": False,
            "production_approved": False,
            "production_promotion_allowed": False,
            "training_authorized": False,
            "release_ready": False,
            "next_phase_authorized": False,
            "next_recommended_action": (
                "Close family-specific evidence and authorization blockers; "
                "do not enter Phase 5 or production promotion without separate approval"
            ),
        },
        "unresolved_items": _unresolved_items(families),
        "view_digest_without_timestamp": _sha256_text(
            json.dumps(
                {
                    "families": {
                        key: {
                            "admission_state": value.get("admission_state"),
                            "gates": {
                                name: {
                                    "passed": gate.get("passed"),
                                    "blocking_reasons": gate.get("blocking_reasons"),
                                }
                                for name, gate in value.get("gates", {}).items()
                            },
                        }
                        for key, value in families.items()
                    },
                    "summary": {
                        key: value
                        for key, value in summary.items()
                        if key != "weight_hash_verification_executed"
                        and key != "weight_integrity_verified_asset_count"
                    },
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        ),
    }


__all__ = [
    "FAMILY_DEFINITIONS",
    "MLIP_ASSET_ID",
    "PHASE4_INPUT_FILES",
    "PHASE4_VIEW_SCHEMA",
    "build_phase4_model_admission_view",
    "evaluate_admission_state",
    "input_fingerprints",
    "make_gate",
    "verify_weight_file",
]
