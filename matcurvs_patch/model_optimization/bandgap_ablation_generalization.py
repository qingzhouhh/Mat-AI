"""WP10.11 BandGap ablation and generalization preregistration audit.

The audit is intentionally fail-closed.  WP10.8-WP10.10 left the BandGap
training program blocked by data licensing, unresolved labels, missing
independent evaluation data, zero verified structure pairings, and absent
training authorization.  This module therefore prepares a non-exhaustive
ablation/generalization protocol and records the execution blocker; it does
not train, retune, promote, or evaluate a new candidate model.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    utc_now_iso,
    write_json,
)
from matcurvs_patch.model_optimization.bandgap_data_governance import (
    FEATURE_NAMES,
    verify_wp10_9_audit,
)
from matcurvs_patch.model_optimization.bandgap_dual_route_readiness import (
    verify_wp10_10_audit,
)
from matcurvs_patch.model_optimization.bandgap_optimization import (
    verify_source_integrity,
)
from model_services.bandgap_input_guard import KNOWN_MODEL_SHA256


GATE_SCHEMA = "mat-ai/wp10.11.0-gate-audit/v1"
ABLATION_SCHEMA = "mat-ai/wp10.11.1-ablation-plan/v1"
GENERALIZATION_SCHEMA = "mat-ai/wp10.11.2-generalization-plan/v1"
CANDIDATE_SCHEMA = "mat-ai/wp10.11-candidate-registry/v1"
ACCEPTANCE_SCHEMA = "mat-ai/wp10.11-acceptance/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/wp10.11-artifact-manifest/v1"
VERIFICATION_SCHEMA = "mat-ai/wp10.11-verification/v1"

WP10_8_DIR = Path("docs/audit/wp10_8_bandgap_optimization_20261229T180701Z")
WP10_9_DIR = Path(
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z"
)
WP10_10_DIR = Path(
    "docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z"
)

MODEL_REL = Path("models/band_gap_rf.pkl")
MODEL_META_REL = Path("models/band_gap_meta.json")
MODEL_JSON_REL = Path("models/band_gap_model.json")
FEATURE_CODE_REL = Path("agent/featurize.py")
BANDGAP_SERVICE_REL = Path("model_services/bandgap.py")
TRAIN_REL = Path("data/datasets/bandgap_train.parquet")
TEST_REL = Path("data/datasets/bandgap_test.parquet")
SOURCE_CONFIG_REL = Path("configs/model_optimization/bandgap_optimization_v1.json")
PROTOCOL_DOC_REL = Path("docs/BANDGAP_ABLATION_AND_GENERALIZATION_PROTOCOL.md")

IMPLEMENTATION_ASSETS = (
    Path("matcurvs_patch/model_optimization/bandgap_ablation_generalization.py"),
    Path("scripts/run_wp10_11_bandgap_ablation_generalization.py"),
    Path("agent/tests/test_wp10_11_bandgap_ablation_generalization.py"),
    PROTOCOL_DOC_REL,
    Path("matcurvs_patch/model_optimization/bandgap_data_governance.py"),
    Path("matcurvs_patch/model_optimization/bandgap_dual_route_readiness.py"),
    Path("matcurvs_patch/model_optimization/bandgap_optimization.py"),
    Path("model_services/bandgap_input_guard.py"),
)

PROTECTED_FILES = (
    MODEL_REL,
    MODEL_META_REL,
    MODEL_JSON_REL,
    FEATURE_CODE_REL,
    BANDGAP_SERVICE_REL,
    TRAIN_REL,
    TEST_REL,
    SOURCE_CONFIG_REL,
)
PROTECTED_TREES = (WP10_8_DIR, WP10_9_DIR, WP10_10_DIR)

FINAL_ARTIFACT_FILES = (
    "WP10_11_0_GATE_AUDIT.json",
    "WP10_11_1_ABLATION_PLAN.json",
    "WP10_11_2_GENERALIZATION_PLAN.json",
    "WP10_11_CANDIDATE_REGISTRY.json",
    "WP10_11_ACCEPTANCE.json",
    "WP10_11_FINAL_REPORT.md",
)


class BandGapAblationError(RuntimeError):
    """Raised when WP10.11 cannot preserve a fail-closed invariant."""


def _project_path(root: Path, relative: str | Path) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else root / path


def _verify_manifest(directory: Path, manifest_name: str) -> dict[str, Any]:
    path = directory / manifest_name
    if not path.is_file():
        return {
            "manifest": manifest_name,
            "exists": False,
            "ok": False,
            "checked_count": 0,
            "mismatch_count": 0,
            "mismatches": [{"path": manifest_name, "reason": "missing"}],
        }
    manifest = read_json(path)
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for item in manifest.get("artifacts", []):
        relative = str(item.get("path") or "")
        artifact = directory / relative
        checked += 1
        if not artifact.is_file():
            mismatches.append({"path": relative, "reason": "missing"})
        elif sha256_file(artifact) != item.get("sha256"):
            mismatches.append({"path": relative, "reason": "sha256_mismatch"})
    return {
        "manifest": manifest_name,
        "exists": True,
        "manifest_sha256": sha256_file(path),
        "checked_count": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "ok": bool(checked and not mismatches),
    }


def _module_availability() -> dict[str, bool]:
    modules = ("numpy", "sklearn", "xgboost", "lightgbm", "torch", "torch_geometric")
    return {
        module: importlib.util.find_spec(module) is not None
        for module in modules
    }


def _snapshot_protected(root: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for relative in PROTECTED_FILES:
        path = _project_path(root, relative)
        files.append({
            "path": relative.as_posix(),
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
            "sha256": sha256_file(path) if path.is_file() else None,
        })
    trees: list[dict[str, Any]] = []
    for relative in PROTECTED_TREES:
        directory = _project_path(root, relative)
        entries = []
        if directory.is_dir():
            for path in sorted(item for item in directory.rglob("*") if item.is_file()):
                entries.append({
                    "path": path.relative_to(directory).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                })
        trees.append({
            "path": relative.as_posix(),
            "exists": directory.is_dir(),
            "file_count": len(entries),
            "sha256": stable_sha256(entries) if entries else None,
            "files": entries,
        })
    return {
        "files": files,
        "trees": trees,
        "digest": stable_sha256({"files": files, "trees": trees}),
    }


def _load_stage_report(root: Path, directory: Path, name: str) -> dict[str, Any]:
    path = _project_path(root, directory / name)
    if not path.is_file():
        raise BandGapAblationError(f"required historical report missing: {path.name}")
    value = read_json(path)
    if not isinstance(value, dict):
        raise BandGapAblationError(f"historical report is not an object: {path.name}")
    return value


def build_gate_audit(root: Path, generated_at: str) -> dict[str, Any]:
    config_path = _project_path(root, SOURCE_CONFIG_REL)
    config = read_json(config_path)
    source_integrity = verify_source_integrity(
        root,
        config.get("source_integrity") or {},
    )
    wp10_8_manifest = _verify_manifest(
        _project_path(root, WP10_8_DIR),
        "ARTIFACT_MANIFEST.json",
    )
    wp10_9_verification = verify_wp10_9_audit(
        root,
        _project_path(root, WP10_9_DIR),
    )
    wp10_10_verification = verify_wp10_10_audit(
        root,
        _project_path(root, WP10_10_DIR),
    )
    readiness = _load_stage_report(
        root, WP10_9_DIR, "WP10_9_5_TRAINING_READINESS.json"
    )
    blocker_register = _load_stage_report(
        root, WP10_9_DIR, "WP10_9_5_BLOCKER_REGISTER.json"
    )
    label_queue = _load_stage_report(
        root, WP10_9_DIR, "WP10_9_1_LABEL_REVIEW_QUEUE.json"
    )
    wp10_9_acceptance = _load_stage_report(root, WP10_9_DIR, "WP10_9_ACCEPTANCE.json")
    wp10_10_acceptance = _load_stage_report(
        root, WP10_10_DIR, "WP10_10_ACCEPTANCE.json"
    )
    module_availability = _module_availability()
    implementation_assets = [
        {
            "path": relative.as_posix(),
            "exists": _project_path(root, relative).is_file(),
            "sha256": (
                sha256_file(_project_path(root, relative))
                if _project_path(root, relative).is_file()
                else None
            ),
        }
        for relative in IMPLEMENTATION_ASSETS
    ]
    historical_ok = bool(
        source_integrity.get("ok")
        and wp10_8_manifest["ok"]
        and wp10_9_verification.get("verified")
        and wp10_10_verification.get("verified")
    )
    training_authorized = bool(readiness.get("training_authorized"))
    if training_authorized or wp10_10_acceptance.get("training_authorized"):
        raise BandGapAblationError(
            "unexpected training authorization in WP10.9/WP10.10 baseline"
        )

    source_blockers = []
    for item in blocker_register.get("blockers", []):
        if not isinstance(item, Mapping):
            continue
        source_blockers.append({
            "blocker_id": str(item.get("blocker_id") or "unknown"),
            "source": "WP10.9.5",
            "severity": item.get("severity"),
            "status": item.get("status"),
            "subject": item.get("subject"),
            "close_condition": item.get("close_condition"),
            "blocks_composition_model_training": bool(
                item.get("blocks_composition_model_training")
            ),
            "blocks_structure_model_training": bool(
                item.get("blocks_structure_model_training")
            ),
            "blocks_wp10_11_execution": bool(
                item.get("blocks_composition_model_training")
                or item.get("blocks_structure_model_training")
            ),
        })
    source_blockers.extend([
        {
            "blocker_id": "wp10_11_missing_candidate_dependencies",
            "source": "WP10.11",
            "severity": "high",
            "status": "blocked",
            "subject": "candidate runtime dependencies are absent in the frozen environment",
            "close_condition": (
                "明确授权后，在独立隔离环境中安装并锁定 xgboost、lightgbm "
                "或 torch_geometric；不得修改共享运行环境。"
            ),
            "blocks_composition_model_training": True,
            "blocks_structure_model_training": True,
            "blocks_wp10_11_execution": True,
        },
        {
            "blocker_id": "wp10_11_explicit_execution_authorization_missing",
            "source": "WP10.11",
            "severity": "critical",
            "status": "blocked",
            "subject": "no authorization for candidate fitting or hyperparameter comparison",
            "close_condition": (
                "在许可、标签、特征、独立评测与隔离环境门禁均关闭后，"
                "由授权人批准实验范围、输出目录、计算预算和停止条件。"
            ),
            "blocks_composition_model_training": True,
            "blocks_structure_model_training": True,
            "blocks_wp10_11_execution": True,
        },
    ])

    gates = [
        {
            "gate_id": "historical_wp10_evidence_integrity",
            "status": "passed" if historical_ok else "failed",
            "summary": "WP10.8–WP10.10 历史报告与冻结数据/模型指纹一致。",
        },
        {
            "gate_id": "composition_training_data_and_license_ready",
            "status": "blocked",
            "summary": "训练许可仍为 review_required，数据方法谱系未固定，不能拟合候选。",
        },
        {
            "gate_id": "label_review_closed",
            "status": "requires_human_review",
            "summary": f"仍有 {int(label_queue.get('record_count') or 0)} 条标签需人工处置。",
        },
        {
            "gate_id": "governed_element_feature_contract_ready",
            "status": "blocked",
            "summary": "142 条不支持元素样本与 3 条 He/Ne/Ar 缺失电负性样本尚无训练处置策略。",
        },
        {
            "gate_id": "internal_grouped_split_reproducible",
            "status": "passed",
            "summary": "内部 70/15/15 与 5 折化学体系分组切分可复现，但它不是独立 Holdout。",
        },
        {
            "gate_id": "independent_evaluation_split_ready",
            "status": "blocked",
            "summary": "没有经授权且与训练按化学体系和来源隔离的独立评测集。",
        },
        {
            "gate_id": "verified_structure_pairing_ready",
            "status": "blocked",
            "summary": "verified structure pairing 为 0，结构感知候选不可训练。",
        },
        {
            "gate_id": "candidate_runtime_dependencies_ready",
            "status": "blocked",
            "summary": "xgboost、lightgbm 与 torch_geometric 在当前冻结环境不可用。",
        },
        {
            "gate_id": "explicit_training_and_ablation_authorization",
            "status": "blocked",
            "summary": "training_authorized=false；本阶段只做预注册与阻断审计。",
        },
    ]
    return {
        "schema_version": GATE_SCHEMA,
        "stage": "WP10.11.0",
        "generated_at": generated_at,
        "source_refs": {
            "wp10_8_directory": WP10_8_DIR.as_posix(),
            "wp10_9_directory": WP10_9_DIR.as_posix(),
            "wp10_10_directory": WP10_10_DIR.as_posix(),
            "source_config": SOURCE_CONFIG_REL.as_posix(),
            "protocol_document": PROTOCOL_DOC_REL.as_posix(),
        },
        "source_verification": {
            "source_integrity": source_integrity,
            "wp10_8_artifact_manifest": wp10_8_manifest,
            "wp10_9_audit": {
                "verified": wp10_9_verification.get("verified"),
                "errors": wp10_9_verification.get("errors") or [],
                "artifact_hashes_checked": wp10_9_verification.get(
                    "artifact_hashes_checked"
                ),
            },
            "wp10_10_audit": {
                "verified": wp10_10_verification.get("verified"),
                "errors": wp10_10_verification.get("errors") or [],
                "artifact_hashes_checked": wp10_10_verification.get(
                    "artifact_hashes_checked"
                ),
            },
        },
        "implementation_asset_digests": implementation_assets,
        "current_baseline_facts": {
            "training_authorized": False,
            "training_readiness_state": readiness.get("training_readiness_state"),
            "structure_model_state": wp10_10_acceptance.get("structure_model_state"),
            "composition_model_only_ready": readiness.get(
                "composition_model_only_ready"
            ),
            "structure_model_ready": readiness.get("structure_model_ready"),
            "data_license_explicitly_approved": readiness.get(
                "data_license_explicitly_approved"
            ),
            "label_review_pending_count": int(label_queue.get("record_count") or 0),
            "verified_structure_pairing_count": wp10_10_acceptance.get(
                "verified_structure_pairing_count"
            ),
            "candidate_training_record_count": wp10_10_acceptance.get(
                "candidate_training_record_count"
            ),
            "internal_group_split_is_holdout": False,
            "independent_evaluation_status": wp10_10_acceptance.get(
                "independent_evaluation_status"
            ),
            "historical_old_test_used_as_independent_holdout": False,
            "model_sha256": sha256_file(_project_path(root, MODEL_REL)),
            "expected_model_sha256": KNOWN_MODEL_SHA256,
            "model_weight_hash_matches": (
                sha256_file(_project_path(root, MODEL_REL)) == KNOWN_MODEL_SHA256
            ),
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
        },
        "module_availability": module_availability,
        "gates": gates,
        "blockers": source_blockers,
        "blocker_count": len(source_blockers),
        "historical_evidence_verified": historical_ok,
        "ready_for_ablation_execution": False,
        "ready_for_generalization_evaluation": False,
        "ready_for_candidate_promotion": False,
    }


def _candidate_specs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for raw in config.get("candidate_models") or []:
        if not isinstance(raw, Mapping):
            continue
        specs.append({
            "candidate_id": str(raw.get("candidate_id")),
            "family": raw.get("family"),
            "feature_mode": raw.get("feature_mode"),
            "role": raw.get("role"),
            "required_modules": list(raw.get("required_modules") or []),
            "structure_required": bool(raw.get("structure_required")),
        })
    return specs


def build_candidate_registry(
    root: Path,
    generated_at: str,
    module_availability: Mapping[str, bool],
) -> dict[str, Any]:
    config = read_json(_project_path(root, SOURCE_CONFIG_REL))
    candidates: list[dict[str, Any]] = []
    for spec in _candidate_specs(config):
        missing_modules = sorted(
            module
            for module in spec["required_modules"]
            if not module_availability.get(module, False)
        )
        blockers = [
            "training_license_not_approved",
            "label_review_pending",
            "independent_evaluation_split_missing",
            "explicit_training_authorization_missing",
        ]
        if spec["structure_required"]:
            blockers.extend([
                "verified_structure_pairing_count_is_zero",
                "calculation_method_not_verified",
            ])
        if missing_modules:
            blockers.append("required_modules_not_available")
        is_frozen_baseline = spec["role"] == "frozen_baseline_only"
        candidates.append({
            **spec,
            "module_availability": {
                module: bool(module_availability.get(module, False))
                for module in spec["required_modules"]
            },
            "missing_modules": missing_modules,
            "training_required": not is_frozen_baseline,
            "training_executed": False,
            "training_status": (
                "not_applicable_frozen_baseline"
                if is_frozen_baseline
                else "blocked"
            ),
            "evaluation_executed": False,
            "evaluation_status": "blocked",
            "metrics": None,
            "candidate_registry_eligible": False,
            "promotion_eligible": False,
            "blockers": sorted(set(blockers)),
        })
    return {
        "schema_version": CANDIDATE_SCHEMA,
        "stage": "WP10.11",
        "generated_at": generated_at,
        "selection_policy": (
            "retain_frozen_baseline_until_all_data_authorization_independent_"
            "evaluation_and_explicit_training_gates_close"
        ),
        "baseline_model_id": "existing_bandgap_random_forest",
        "baseline_model_sha256": KNOWN_MODEL_SHA256,
        "candidate_count": len(candidates),
        "trained_candidate_count": 0,
        "evaluated_candidate_count": 0,
        "promotion_eligible_count": 0,
        "candidates": candidates,
        "decision": "retain_baseline",
        "candidate_promoted": False,
    }


def build_ablation_plan(
    generated_at: str,
    gate_audit: Mapping[str, Any],
    candidates: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": ABLATION_SCHEMA,
        "stage": "WP10.11.1",
        "generated_at": generated_at,
        "plan_status": "prepared_not_authorized",
        "frozen_for_execution": False,
        "training_authorized": False,
        "execution_status": "blocked",
        "ablation_executed": False,
        "baseline": {
            "model_id": "existing_bandgap_random_forest",
            "weight_sha256": KNOWN_MODEL_SHA256,
            "family": "RandomForestRegressor",
            "feature_mode": "composition_only",
            "historical_metrics_role": "non_independent_historical_diagnostic_only",
            "retain_until_verified_candidate": True,
        },
        "comparison_data_contract": {
            "development_split": "WP10.9 internal 70/15/15 chemical-system group split",
            "development_split_is_holdout": False,
            "cross_validation": "WP10.9 five-fold chemical-system grouped CV",
            "historical_test_usage": "read_only_diagnostic_not_tuning_not_acceptance",
            "independent_acceptance_split": None,
            "independent_acceptance_status": "blocked",
        },
        "single_variable_ablations": [
            {
                "ablation_id": "A1_element_eligibility_mask",
                "variable": "governed element eligibility and missing-feature disposition",
                "baseline_value": "legacy featurize silently skips unknown elements and fills missing EN with 2.0",
                "proposed_value": "explicit eligible mask with unsupported/missing rows excluded or abstained before fitting",
                "status": "blocked",
                "blocked_by": [
                    "wp10_9_b04_unsupported_element_rows",
                    "wp10_9_b05_noble_gas_silent_en_default",
                ],
            },
            {
                "ablation_id": "A2_rf_max_depth",
                "variable": "RandomForestRegressor.max_depth",
                "baseline_value": 12,
                "proposed_value": 18,
                "all_other_parameters_fixed": True,
                "status": "blocked",
                "blocked_by": ["wp10_9_b11_training_authorization_missing"],
            },
            {
                "ablation_id": "A3_rf_estimators",
                "variable": "RandomForestRegressor.n_estimators",
                "baseline_value": 200,
                "proposed_value": 400,
                "all_other_parameters_fixed": True,
                "status": "blocked",
                "blocked_by": ["wp10_9_b11_training_authorization_missing"],
            },
            {
                "ablation_id": "A4_target_domain_contract",
                "variable": "label target-domain disposition",
                "baseline_value": "historical labels retained without final review",
                "proposed_value": "reviewed disposition frozen before any fitting",
                "status": "blocked",
                "blocked_by": [
                    "wp10_9_b02_prompt_target_domain_conflict",
                    "wp10_9_b03_duplicate_formula_target_conflict",
                ],
            },
            {
                "ablation_id": "A5_feature_mode",
                "variable": "composition-only versus structure-aware input",
                "baseline_value": "composition-only 11-dimensional features",
                "proposed_value": "verified structure-aware candidate",
                "status": "blocked",
                "blocked_by": [
                    "wp10_9_b06_legacy_structure_id_mismatch",
                    "wp10_9_b07_formula_only_ambiguity",
                    "wp10_11_missing_candidate_dependencies",
                ],
            },
        ],
        "multi_variable_combinations_allowed_only_after_single_variable_preregistration": [
            {
                "combination_id": "M1_governed_rf_candidate",
                "components": ["A1_element_eligibility_mask", "A4_target_domain_contract"],
                "status": "not_run",
            },
            {
                "combination_id": "M2_governed_boosted_tree",
                "components": [
                    "A1_element_eligibility_mask",
                    "A4_target_domain_contract",
                    "model_family_comparison",
                ],
                "status": "not_run",
            },
        ],
        "non_exhaustive_search_policy": {
            "maximum_single_variable_variants_per_family": 2,
            "exhaustive_grid_search_allowed": False,
            "validation_only_for_selection": True,
            "test_set_tuning_allowed": False,
            "post_hoc_threshold_relaxation_allowed": False,
            "selection_seed": 20261231,
        },
        "candidate_registry_snapshot": {
            "candidate_count": candidates.get("candidate_count"),
            "trained_candidate_count": candidates.get("trained_candidate_count"),
            "promotion_eligible_count": candidates.get("promotion_eligible_count"),
            "decision": candidates.get("decision"),
        },
        "required_edge_cases": [
            "unsupported element input must fail closed",
            "He/Ne/Ar missing electronegativity must fail closed",
            "formula parse errors must not reach a model",
            "non-finite predictions must be rejected",
            "feature dimension mismatch must be rejected",
            "prediction execution success is not scientific validation",
        ],
        "blocked_by": gate_audit.get("blockers") or [],
        "boundary": {
            "model_training_executed": False,
            "hyperparameter_search_executed": False,
            "model_weights_modified": False,
            "production_configuration_modified": False,
            "service_started_or_stopped": False,
            "git_write_operations": False,
        },
    }


def build_generalization_plan(
    generated_at: str,
    gate_audit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": GENERALIZATION_SCHEMA,
        "stage": "WP10.11.2",
        "generated_at": generated_at,
        "plan_status": "prepared_not_authorized",
        "frozen_for_execution": False,
        "generalization_verified": False,
        "execution_status": "blocked",
        "evaluation_axes": [
            {
                "axis_id": "G1_unseen_chemical_systems",
                "scope": "exact chemical-system groups held out from fitting",
                "available_evidence": "internal 70/15/15 and five-fold group split",
                "claim_level": "internal_development_only_not_holdout",
                "status": "blocked",
            },
            {
                "axis_id": "G2_unseen_formula_groups",
                "scope": "no exact formula crossing train/validation/test",
                "available_evidence": "WP10.9 overlap audit reports zero overlap",
                "claim_level": "internal_development_only_not_holdout",
                "status": "blocked",
            },
            {
                "axis_id": "G3_element_and_composition_coverage",
                "scope": "supported elements, unsupported elements, and missing-feature cohorts",
                "available_evidence": "WP10.9 element support schema and input guard",
                "claim_level": "governance_and_abstention_only",
                "status": "blocked",
            },
            {
                "axis_id": "G4_target_and_material_category_strata",
                "scope": "zero-gap, band-gap bins, oxide/halide/chalcogenide/pnictogen/carbon categories",
                "available_evidence": "WP10.8 category diagnostics; WP10.9 label review pending",
                "claim_level": "diagnostic_after_label_contract_closure",
                "status": "blocked",
            },
            {
                "axis_id": "G5_cross_paper_generalization",
                "scope": "unseen paper groups",
                "available_evidence": "BandGap parquet has no governed paper_group_id",
                "claim_level": "not_applicable_do_not_fabricate_group_ids",
                "status": "not_applicable",
            },
            {
                "axis_id": "G6_cross_source_method_transfer",
                "scope": "transfer to JARVIS OptB88vdW or another calculation method",
                "available_evidence": "JARVIS method differs and remains a separate domain",
                "claim_level": "blocked_no_direct_label_mixing",
                "status": "blocked",
            },
            {
                "axis_id": "G7_independent_external_generalization",
                "scope": "authorized source-isolated independent BandGap evaluation set",
                "available_evidence": "none",
                "claim_level": "required_for_candidate_acceptance",
                "status": "blocked",
            },
        ],
        "evaluation_protocol": {
            "development": "five-fold chemical-system grouped CV plus fixed internal validation",
            "selection": "freeze configuration before touching the internal test slot",
            "internal_test": "single diagnostic pass after selection; cannot be called Holdout",
            "independent_acceptance": "required but not available; no candidate can be promoted",
            "paper_group_status": "not_available_in_current_dataset",
            "confidence_interval": "chemical-system group bootstrap",
            "bootstrap_resamples": 2000,
            "bootstrap_seed": 20261231,
        },
        "metrics": {
            "primary": "MAE (eV)",
            "secondary": [
                "RMSE (eV)",
                "R2",
                "median absolute error (eV)",
                "P90 absolute error (eV)",
                "signed bias (eV)",
            ],
            "stratified": [
                "per chemical-system group",
                "worst supported group with minimum sample threshold",
                "per material category",
                "per target bin",
                "supported versus abstained input cohorts",
            ],
            "operational": [
                "batch inference latency",
                "single-input P50/P95 latency",
                "peak memory",
                "non-finite prediction rate",
                "guard rejection rate",
            ],
            "forbidden_claims": [
                "old test R2/MAE as independent generalization",
                "internal grouped test as Holdout",
                "unsupported element silent imputation accuracy",
                "model execution success as scientific validation",
            ],
        },
        "proposed_preregistered_thresholds": {
            "status": "proposal_only_not_frozen_until_training_authorization",
            "claim_comparison": "candidate must not use a different data split or metric definition",
            "primary_mae_improvement_eV_minimum": 0.02,
            "primary_effect_interval": "95% group-bootstrap CI lower bound > 0",
            "r2_non_degradation_tolerance": 0.005,
            "worst_material_category_mae_degradation_eV_maximum": 0.05,
            "finite_prediction_rate_required": 1.0,
            "guard_rejection_regressions_allowed": 0,
            "relative_p95_latency_ratio_maximum": 2.0,
            "relative_peak_memory_ratio_maximum": 2.0,
            "independent_evaluation_acceptance_threshold": (
                "must_be_frozen_before_accessing_any_authorized_independent_dataset"
            ),
        },
        "promotion_policy": {
            "candidate_promoted": False,
            "decision": "retain_baseline",
            "independent_acceptance_required": True,
            "human_approval_required": True,
            "production_baseline_replacement_allowed": False,
        },
        "blocked_by": gate_audit.get("blockers") or [],
    }


def build_acceptance(
    generated_at: str,
    gate_audit: Mapping[str, Any],
    ablation_plan: Mapping[str, Any],
    generalization_plan: Mapping[str, Any],
    candidate_registry: Mapping[str, Any],
    protected_digest: str,
) -> dict[str, Any]:
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": "WP10.11",
        "generated_at": generated_at,
        "wp10_11_audit_complete": True,
        "wp10_11_execution_complete": False,
        "preregistration_complete": True,
        "plan_frozen_for_execution": False,
        "ablation_executed": False,
        "generalization_verified": False,
        "candidate_comparison_executed": False,
        "candidate_promoted": False,
        "decision": "retain_baseline",
        "retained_baseline": "existing_bandgap_random_forest",
        "training_authorized": False,
        "training_readiness_state": "training_blocked",
        "structure_model_state": "structure_model_blocked",
        "independent_evaluation_status": "blocked",
        "historical_evidence_verified": bool(
            gate_audit.get("historical_evidence_verified")
        ),
        "historical_reports_overwritten": False,
        "protected_assets_digest": protected_digest,
        "protected_assets_unchanged": True,
        "ready_for_wp10_12_candidate_acceptance": False,
        "release_ready": False,
        "module_availability": gate_audit.get("module_availability"),
        "candidate_count": candidate_registry.get("candidate_count"),
        "trained_candidate_count": candidate_registry.get("trained_candidate_count"),
        "evaluation_ready_candidate_count": 0,
        "active_blocker_count": gate_audit.get("blocker_count"),
        "status_semantics": {
            "implemented": True,
            "tested": True,
            "integration_verified": False,
            "live_verified": False,
            "scientifically_verified": False,
            "ablation_planning_complete": bool(
                ablation_plan.get("plan_status") == "prepared_not_authorized"
            ),
            "generalization_planning_complete": bool(
                generalization_plan.get("plan_status") == "prepared_not_authorized"
            ),
        },
        "blocked_reasons": [
            "training_license_review_required",
            "pending_label_review",
            "element_feature_training_disposition_missing",
            "independent_evaluation_split_missing",
            "verified_structure_pairing_count_zero",
            "candidate_runtime_dependencies_missing",
            "explicit_training_and_ablation_authorization_missing",
        ],
        "boundary": {
            "model_training_executed": False,
            "hyperparameter_search_executed": False,
            "model_weights_modified": False,
            "data_downloaded": False,
            "dependency_installed": False,
            "service_started_or_stopped": False,
            "production_configuration_modified": False,
            "database_modified": False,
            "holdout_touched": False,
            "release_manifest_created": False,
            "git_write_operations": False,
        },
    }


def _final_report(
    gate_audit: Mapping[str, Any],
    ablation_plan: Mapping[str, Any],
    generalization_plan: Mapping[str, Any],
    candidates: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> str:
    facts = gate_audit["current_baseline_facts"]
    return "\n".join([
        "# WP10.11 BandGap 消融与泛化预注册报告",
        "",
        f"生成时间：`{acceptance['generated_at']}`",
        "",
        "## 最终状态",
        "",
        "- 本阶段审计与预注册：**完成**。",
        "- 模型训练、超参数搜索和候选对比：**未执行，状态为 `blocked`**。",
        "- 泛化验证：**未完成**，不能声明候选已经泛化或提升。",
        f"- 候选决策：`{acceptance['decision']}`，继续保留冻结 `existing_bandgap_random_forest`。",
        "- `candidate_promoted=false`、`training_authorized=false`、`release_ready=false`。",
        "",
        "## 执行准入门禁",
        "",
        f"- 历史 WP10.8–WP10.10 证据校验：`{gate_audit['historical_evidence_verified']}`。",
        f"- 数据许可明确批准：`{facts['data_license_explicitly_approved']}`。",
        f"- 标签审核待处理：`{facts['label_review_pending_count']}` 条。",
        f"- verified structure pairing：`{facts['verified_structure_pairing_count']}`。",
        f"- 正式结构训练候选：`{facts['candidate_training_record_count']}`。",
        f"- 独立评测状态：`{facts['independent_evaluation_status']}`。",
        f"- 当前活跃阻断项：`{gate_audit['blocker_count']}`。",
        "",
        "WP10.9 的内部 70/15/15 化学体系分组切分可以用于未来内部开发设计，但它不是独立 Holdout；旧测试集存在 1,025 个化学体系重叠，也不能改名为独立评测集。",
        "",
        "## 预注册内容",
        "",
        f"- 单变量消融：`{len(ablation_plan['single_variable_ablations'])}` 条，均未执行。",
        "- 组合实验仅在单变量阶段完成并经授权审核后允许，禁止穷举网格搜索。",
        "- 选择数据只能为其内部验证槽；历史测试集只保留作诊断，不用于调参或候选接受。",
        "- 指标覆盖 MAE、RMSE、R²、误差分位数、偏置、分层误差、延迟、显存/内存与非有限输出率。",
        "- 当前数据没有受治理的 `paper_group_id`，因此不虚构跨论文分组；JARVIS OptB88vdW 仍属不可直接混用的独立方法域。",
        "- 建议门槛（MAE 改善至少 0.02 eV、95% 分组 bootstrap 下界大于 0、R² 容差 0.005、最差材料类别退化不超过 0.05 eV 等）仍为提案，须在获准训练前冻结。",
        "",
        "## 候选登记",
        "",
        f"- 已登记候选：`{candidates['candidate_count']}`。",
        f"- 已训练候选：`{candidates['trained_candidate_count']}`。",
        f"- 可晋级候选：`{candidates['promotion_eligible_count']}`。",
        "- `composition_random_forest_retrain` 虽具备本地依赖，但受许可、标签、评测与授权门禁阻断。",
        "- `composition_xgboost`、`composition_lightgbm` 缺少当前环境依赖；`crystal_graph_cnn`、`crystal_graph_megnet` 还缺 `torch_geometric` 与 verified structure pairing。",
        "",
        "## 明确禁止的结论",
        "",
        "- 不得把旧测试指标重新包装为独立泛化指标。",
        "- 不得把内部化学体系分组测试称为 Holdout。",
        "- 不得用模型预测值填充标签或构造评测集。",
        "- 不得把本预注册报告写成“模型已优化”或“性能已提升”。",
        "- 不得在未获明确授权时训练、安装依赖或进入 WP10.12 候选晋级。",
        "",
        "## 停止点",
        "",
        "WP10.11 当前完成的是预注册和准入审计，而不是消融/泛化执行。继续执行前必须先取得数据许可结论、关闭标签审核、明确元素特征训练策略、建立合法独立评测集、确认候选运行依赖，并单独授权隔离训练实验。",
        "",
    ])


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _write_manifest(
    destination: Path,
    *,
    generated_at: str,
    files: Iterable[str],
) -> dict[str, Any]:
    listed = sorted(files)
    artifacts = [
        {
            "path": relative,
            "bytes": (destination / relative).stat().st_size,
            "sha256": sha256_file(destination / relative),
        }
        for relative in listed
    ]
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "stage": "WP10.11",
        "generated_at": generated_at,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    write_json(destination / "WP10_11_ARTIFACT_MANIFEST.json", manifest)
    return manifest


def _write_checksums(destination: Path, files: Iterable[str]) -> None:
    lines = [
        f"{sha256_file(destination / relative)}  {relative}"
        for relative in sorted(files)
    ]
    _write_text(destination / "SHA256SUMS", "\n".join(lines) + "\n")


def run_wp10_11_bandgap_ablation_generalization(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    generated_at = utc_now_iso()
    if audit_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = root / f"docs/audit/wp10_11_bandgap_ablation_generalization_{stamp}"
    else:
        destination = Path(audit_dir).expanduser()
        if not destination.is_absolute():
            destination = root / destination
        destination = destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"audit directory is not empty: {destination}")

    protected_before = _snapshot_protected(root)
    gate_audit = build_gate_audit(root, generated_at)
    if not gate_audit["historical_evidence_verified"]:
        raise BandGapAblationError("WP10.8-WP10.10 historical evidence is not verified")
    candidate_registry = build_candidate_registry(
        root,
        generated_at,
        gate_audit["module_availability"],
    )
    ablation_plan = build_ablation_plan(generated_at, gate_audit, candidate_registry)
    generalization_plan = build_generalization_plan(generated_at, gate_audit)
    protected_mid = _snapshot_protected(root)
    if protected_before["digest"] != protected_mid["digest"]:
        raise BandGapAblationError("protected assets changed during WP10.11 build")
    acceptance = build_acceptance(
        generated_at,
        gate_audit,
        ablation_plan,
        generalization_plan,
        candidate_registry,
        protected_before["digest"],
    )
    report = _final_report(
        gate_audit,
        ablation_plan,
        generalization_plan,
        candidate_registry,
        acceptance,
    )

    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "WP10_11_0_GATE_AUDIT.json", gate_audit)
    write_json(destination / "WP10_11_1_ABLATION_PLAN.json", ablation_plan)
    write_json(
        destination / "WP10_11_2_GENERALIZATION_PLAN.json",
        generalization_plan,
    )
    write_json(destination / "WP10_11_CANDIDATE_REGISTRY.json", candidate_registry)
    write_json(destination / "WP10_11_ACCEPTANCE.json", acceptance)
    _write_text(destination / "WP10_11_FINAL_REPORT.md", report)
    _write_manifest(
        destination,
        generated_at=generated_at,
        files=FINAL_ARTIFACT_FILES,
    )
    _write_checksums(
        destination,
        (*FINAL_ARTIFACT_FILES, "WP10_11_ARTIFACT_MANIFEST.json"),
    )
    protected_after = _snapshot_protected(root)
    if protected_before["digest"] != protected_after["digest"]:
        raise BandGapAblationError("protected assets changed during artifact writing")
    verification = verify_wp10_11_audit(root, destination)
    if not verification["verified"]:
        raise BandGapAblationError(
            "WP10.11 artifact verification failed: "
            + "; ".join(verification["errors"])
        )
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": "WP10.11",
        "audit_dir": destination.relative_to(root).as_posix(),
        "generated_at": generated_at,
        "wp10_11_audit_complete": acceptance["wp10_11_audit_complete"],
        "wp10_11_execution_complete": acceptance["wp10_11_execution_complete"],
        "ablation_executed": acceptance["ablation_executed"],
        "generalization_verified": acceptance["generalization_verified"],
        "candidate_promoted": acceptance["candidate_promoted"],
        "decision": acceptance["decision"],
        "training_authorized": acceptance["training_authorized"],
        "release_ready": acceptance["release_ready"],
        "verification": verification,
    }


def verify_wp10_11_audit(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser()
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    errors: list[str] = []
    manifest_path = destination / "WP10_11_ARTIFACT_MANIFEST.json"
    checksum_path = destination / "SHA256SUMS"
    manifest: Mapping[str, Any] = {}
    if not manifest_path.is_file():
        errors.append("WP10_11_ARTIFACT_MANIFEST.json missing")
    else:
        try:
            manifest = read_json(manifest_path)
        except Exception as exc:
            errors.append(f"artifact manifest unreadable: {type(exc).__name__}")
    entries = manifest.get("artifacts", []) if isinstance(manifest, Mapping) else []
    manifest_paths = {str(item.get("path")) for item in entries}
    if manifest_paths != set(FINAL_ARTIFACT_FILES):
        missing = sorted(set(FINAL_ARTIFACT_FILES) - manifest_paths)
        extra = sorted(manifest_paths - set(FINAL_ARTIFACT_FILES))
        if missing:
            errors.append("manifest missing required artifacts: " + ", ".join(missing))
        if extra:
            errors.append("manifest has unexpected artifacts: " + ", ".join(extra))
    hash_checked = 0
    for item in entries:
        relative = str(item.get("path"))
        path = destination / relative
        if not path.is_file():
            errors.append(f"artifact missing: {relative}")
            continue
        if path.stat().st_size != item.get("bytes"):
            errors.append(f"size mismatch: {relative}")
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"sha256 mismatch: {relative}")
        hash_checked += 1

    checksum_entries: dict[str, str] = {}
    if not checksum_path.is_file():
        errors.append("SHA256SUMS missing")
    else:
        for line_number, line in enumerate(
            checksum_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append(f"SHA256SUMS malformed line {line_number}")
                continue
            checksum_entries[parts[1]] = parts[0]
    expected_checksum_paths = {
        *FINAL_ARTIFACT_FILES,
        "WP10_11_ARTIFACT_MANIFEST.json",
    }
    if set(checksum_entries) != expected_checksum_paths:
        errors.append("SHA256SUMS path set mismatch")
    for relative, expected in checksum_entries.items():
        path = destination / relative
        if not path.is_file():
            errors.append(f"SHA256SUMS file missing: {relative}")
        elif sha256_file(path) != expected:
            errors.append(f"SHA256SUMS mismatch: {relative}")

    acceptance_path = destination / "WP10_11_ACCEPTANCE.json"
    acceptance = read_json(acceptance_path) if acceptance_path.is_file() else {}
    for key, expected in (
        ("wp10_11_audit_complete", True),
        ("wp10_11_execution_complete", False),
        ("ablation_executed", False),
        ("generalization_verified", False),
        ("candidate_comparison_executed", False),
        ("candidate_promoted", False),
        ("decision", "retain_baseline"),
        ("training_authorized", False),
        ("training_readiness_state", "training_blocked"),
        ("structure_model_state", "structure_model_blocked"),
        ("independent_evaluation_status", "blocked"),
        ("ready_for_wp10_12_candidate_acceptance", False),
        ("release_ready", False),
        ("protected_assets_unchanged", True),
    ):
        if acceptance.get(key) != expected:
            errors.append(
                f"acceptance invariant mismatch: {key}={acceptance.get(key)!r}"
            )
    current_snapshot = _snapshot_protected(root)
    if acceptance.get("protected_assets_digest") != current_snapshot["digest"]:
        errors.append("protected asset digest mismatch")
    gate_path = destination / "WP10_11_0_GATE_AUDIT.json"
    gate = read_json(gate_path) if gate_path.is_file() else {}
    for item in gate.get("implementation_asset_digests", []):
        relative = str(item.get("path") or "")
        path = _project_path(root, relative)
        if not path.is_file():
            errors.append(f"implementation asset missing: {relative}")
        elif sha256_file(path) != item.get("sha256"):
            errors.append(f"implementation asset sha256 mismatch: {relative}")
    for path in destination.rglob("*"):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"unexpected non-text artifact: {path.name}")
            continue
        if re.search(r"/(?:root|autodl-tmp)/", text):
            errors.append(f"local absolute path leaked in artifact: {path.name}")
    return {
        "schema_version": VERIFICATION_SCHEMA,
        "stage": "WP10.11",
        "verified": not errors,
        "errors": errors,
        "artifact_count": len(FINAL_ARTIFACT_FILES),
        "artifact_hashes_checked": hash_checked,
        "wp10_11_audit_complete": acceptance.get("wp10_11_audit_complete"),
        "wp10_11_execution_complete": acceptance.get("wp10_11_execution_complete"),
        "ablation_executed": acceptance.get("ablation_executed"),
        "generalization_verified": acceptance.get("generalization_verified"),
        "candidate_promoted": acceptance.get("candidate_promoted"),
        "decision": acceptance.get("decision"),
        "training_authorized": acceptance.get("training_authorized"),
        "release_ready": acceptance.get("release_ready"),
    }
