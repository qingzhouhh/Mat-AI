"""WP10.12 BandGap candidate acceptance audit.

This module closes the WP10 candidate review with an explicit fail-closed
decision.  It binds the WP10.8-WP10.11 evidence, evaluates every registered
candidate against the ten candidate-acceptance gates, and retains the frozen
Random Forest baseline unless a candidate has complete verified evidence.

The audit never trains, tunes, downloads, installs dependencies, starts a
service, replaces model weights, or creates a release manifest.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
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
from matcurvs_patch.model_optimization.bandgap_ablation_generalization import (
    verify_wp10_11_audit,
)
from matcurvs_patch.model_optimization.bandgap_data_governance import (
    verify_wp10_9_audit,
)
from matcurvs_patch.model_optimization.bandgap_dual_route_readiness import (
    verify_wp10_10_audit,
)


EXPERIMENT_REGISTRY_SCHEMA = "mat-ai/wp10-experiment-registry/v1"
CANDIDATE_ACCEPTANCE_SCHEMA = "mat-ai/wp10.12-candidate-acceptance/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/wp10.12-artifact-manifest/v1"
VERIFICATION_SCHEMA = "mat-ai/wp10.12-verification/v1"

WP10_8_DIR = Path("docs/audit/wp10_8_bandgap_optimization_20261229T180701Z")
WP10_9_DIR = Path(
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z"
)
WP10_10_DIR = Path(
    "docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z"
)
WP10_11_DIR = Path(
    "docs/audit/wp10_11_bandgap_ablation_generalization_20261230T003649Z"
)

MODEL_REL = Path("models/band_gap_rf.pkl")
MODEL_META_REL = Path("models/band_gap_meta.json")
MODEL_JSON_REL = Path("models/band_gap_model.json")
FEATURE_CODE_REL = Path("agent/featurize.py")
BANDGAP_SERVICE_REL = Path("model_services/bandgap.py")
INPUT_GUARD_REL = Path("model_services/bandgap_input_guard.py")
TRAIN_REL = Path("data/datasets/bandgap_train.parquet")
TEST_REL = Path("data/datasets/bandgap_test.parquet")
SOURCE_CONFIG_REL = Path("configs/model_optimization/bandgap_optimization_v1.json")
TRAIN_SCRIPT_REL = Path("scripts/train_bandgap.py")
MODEL_ASSET_MANIFEST_REL = Path("deploy/model_assets.manifest.json")
POLICY_DOC_REL = Path("docs/BANDGAP_CANDIDATE_ACCEPTANCE_POLICY.md")

PROTECTED_FILES = (
    MODEL_REL,
    MODEL_META_REL,
    MODEL_JSON_REL,
    FEATURE_CODE_REL,
    BANDGAP_SERVICE_REL,
    INPUT_GUARD_REL,
    TRAIN_REL,
    TEST_REL,
    SOURCE_CONFIG_REL,
    TRAIN_SCRIPT_REL,
    MODEL_ASSET_MANIFEST_REL,
)
PROTECTED_TREES = (WP10_8_DIR, WP10_9_DIR, WP10_10_DIR, WP10_11_DIR)

IMPLEMENTATION_ASSETS = (
    Path("matcurvs_patch/model_optimization/bandgap_candidate_acceptance.py"),
    Path("scripts/run_wp10_12_bandgap_candidate_acceptance.py"),
    Path("agent/tests/test_wp10_12_bandgap_candidate_acceptance.py"),
    POLICY_DOC_REL,
    Path("matcurvs_patch/model_optimization/bandgap_ablation_generalization.py"),
    Path("docs/BANDGAP_ABLATION_AND_GENERALIZATION_PROTOCOL.md"),
)

FINAL_ARTIFACT_FILES = (
    "WP10_MODEL_OPTIMIZATION_REPORT.md",
    "WP10_EXPERIMENT_REGISTRY.json",
    "WP10_ABLATION_REPORT.md",
    "WP10_GENERALIZATION_REPORT.md",
    "WP10_CANDIDATE_ACCEPTANCE.json",
)

ACCEPTANCE_GATES = (
    ("AC01_scientific_metric_threshold", "科学指标达到预定义门槛"),
    ("AC02_no_unacceptable_side_effect", "没有不可接受的副作用"),
    ("AC03_independent_dataset_validation", "独立数据集验证通过"),
    ("AC04_cross_paper_generalization", "跨论文泛化通过"),
    ("AC05_data_and_model_license", "数据和模型许可明确"),
    ("AC06_weights_and_config_traceability", "权重和配置可追溯"),
    ("AC07_inference_interface_compatibility", "推理接口兼容"),
    ("AC08_resource_consumption", "资源消耗满足要求"),
    ("AC09_rollback_plan", "回滚方案已验证"),
    ("AC10_human_approval", "人工审核通过"),
)

EXPECTED_BLOCKERS = (
    "training_license_review_required",
    "pending_label_review",
    "element_feature_training_disposition_missing",
    "independent_evaluation_split_missing",
    "verified_structure_pairing_count_zero",
    "candidate_runtime_dependencies_missing",
    "explicit_training_and_ablation_authorization_missing",
)


class BandGapCandidateAcceptanceError(RuntimeError):
    """Raised when WP10.12 cannot preserve a fail-closed invariant."""


def _project_path(root: Path, relative: str | Path) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else root / path


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _load_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise BandGapCandidateAcceptanceError(f"required {label} missing: {path.name}")
    value = read_json(path)
    if not isinstance(value, dict):
        raise BandGapCandidateAcceptanceError(f"{label} is not a JSON object: {path.name}")
    return value


def _latest_wp10_11_dir(root: Path) -> Path:
    candidates = sorted(
        (
            path
            for path in (root / "docs/audit").glob(
                "wp10_11_bandgap_ablation_generalization_*"
            )
            if path.is_dir()
        ),
        key=lambda path: path.name,
    )
    if not candidates:
        raise BandGapCandidateAcceptanceError("WP10.11 audit directory not found")
    return candidates[-1]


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
        entries: list[dict[str, Any]] = []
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


def _digest_rows(root: Path, paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for relative in paths:
        path = _project_path(root, relative)
        rows.append({
            "path": relative.as_posix(),
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
            "sha256": sha256_file(path) if path.is_file() else None,
        })
    return rows


def build_gate_audit(
    root: Path,
    wp10_11_dir: Path,
    generated_at: str,
) -> dict[str, Any]:
    wp10_8_manifest_path = _project_path(root, WP10_8_DIR / "ARTIFACT_MANIFEST.json")
    wp10_8_manifest = _load_object(wp10_8_manifest_path, "WP10.8 artifact manifest")
    wp10_8_checks = []
    for item in wp10_8_manifest.get("artifacts", []):
        relative = str(item.get("path") or "")
        path = _project_path(root, WP10_8_DIR / relative)
        actual = sha256_file(path) if path.is_file() else None
        wp10_8_checks.append({
            "path": (WP10_8_DIR / relative).as_posix(),
            "exists": path.is_file(),
            "expected_sha256": item.get("sha256"),
            "actual_sha256": actual,
            "matched": bool(actual and actual == item.get("sha256")),
        })

    wp10_9_verification = verify_wp10_9_audit(root, _project_path(root, WP10_9_DIR))
    wp10_10_verification = verify_wp10_10_audit(root, _project_path(root, WP10_10_DIR))
    wp10_11_verification = verify_wp10_11_audit(root, wp10_11_dir)
    wp10_11_rel = wp10_11_dir.relative_to(root).as_posix()
    acceptance = _load_object(
        wp10_11_dir / "WP10_11_ACCEPTANCE.json",
        "WP10.11 acceptance",
    )
    candidates = _load_object(
        wp10_11_dir / "WP10_11_CANDIDATE_REGISTRY.json",
        "WP10.11 candidate registry",
    )
    ablation = _load_object(
        wp10_11_dir / "WP10_11_1_ABLATION_PLAN.json",
        "WP10.11 ablation plan",
    )
    generalization = _load_object(
        wp10_11_dir / "WP10_11_2_GENERALIZATION_PLAN.json",
        "WP10.11 generalization plan",
    )
    baseline_report = _load_object(
        _project_path(root, WP10_9_DIR / "WP10_9_0_HISTORICAL_BASELINE.json"),
        "WP10.9 historical baseline",
    )

    historical_verified = bool(
        wp10_8_checks
        and all(item["matched"] for item in wp10_8_checks)
        and wp10_9_verification.get("verified")
        and wp10_10_verification.get("verified")
        and wp10_11_verification.get("verified")
    )
    wp10_11_ready = bool(
        acceptance.get("ready_for_wp10_12_candidate_acceptance") is True
        and acceptance.get("candidate_promoted") is False
        and acceptance.get("decision") == "retain_baseline"
    )
    candidate_rows = candidates.get("candidates") or []
    trained_count = int(candidates.get("trained_candidate_count") or 0)
    evaluation_ready_count = int(
        acceptance.get("evaluation_ready_candidate_count") or 0
    )
    accepted_candidate_count = sum(
        1
        for item in candidate_rows
        if isinstance(item, Mapping) and item.get("promotion_eligible") is True
    )
    return {
        "schema_version": "mat-ai/wp10.12.0-gate-audit/v1",
        "stage": "WP10.12.0",
        "generated_at": generated_at,
        "wp10_11_audit_dir": wp10_11_rel,
        "source_refs": [
            (WP10_8_DIR / "ARTIFACT_MANIFEST.json").as_posix(),
            (WP10_9_DIR / "WP10_9_0_HISTORICAL_BASELINE.json").as_posix(),
            (WP10_10_DIR / "WP10_10_ACCEPTANCE.json").as_posix(),
            (Path(wp10_11_rel) / "WP10_11_ACCEPTANCE.json").as_posix(),
            (Path(wp10_11_rel) / "WP10_11_CANDIDATE_REGISTRY.json").as_posix(),
            (Path(wp10_11_rel) / "WP10_11_1_ABLATION_PLAN.json").as_posix(),
            (Path(wp10_11_rel) / "WP10_11_2_GENERALIZATION_PLAN.json").as_posix(),
        ],
        "source_digests": _digest_rows(root, (
            WP10_8_DIR / "ARTIFACT_MANIFEST.json",
            WP10_9_DIR / "WP10_9_0_HISTORICAL_BASELINE.json",
            WP10_10_DIR / "WP10_10_ACCEPTANCE.json",
            Path(wp10_11_rel) / "WP10_11_ACCEPTANCE.json",
            Path(wp10_11_rel) / "WP10_11_CANDIDATE_REGISTRY.json",
            Path(wp10_11_rel) / "WP10_11_1_ABLATION_PLAN.json",
            Path(wp10_11_rel) / "WP10_11_2_GENERALIZATION_PLAN.json",
        )),
        "implementation_asset_digests": _digest_rows(root, IMPLEMENTATION_ASSETS),
        "historical_evidence_verified": historical_verified,
        "source_verifications": {
            "wp10_8_artifact_manifest": {
                "checked_count": len(wp10_8_checks),
                "matched_count": sum(1 for item in wp10_8_checks if item["matched"]),
                "ok": bool(wp10_8_checks) and all(item["matched"] for item in wp10_8_checks),
                "checks": wp10_8_checks,
            },
            "wp10_9_audit": wp10_9_verification,
            "wp10_10_audit": wp10_10_verification,
            "wp10_11_audit": wp10_11_verification,
        },
        "current_baseline": {
            "model_id": candidates.get("baseline_model_id"),
            "model_sha256": candidates.get("baseline_model_sha256"),
            "historical_metric_role": "diagnostic_only_not_independent_acceptance",
            "historical_test": baseline_report.get("reproduced_metrics", {}).get(
                "historical_test"
            ),
            "declared_metrics": baseline_report.get("declared_metrics"),
            "decision": "retain_baseline",
        },
        "upstream_state": {
            "training_authorized": acceptance.get("training_authorized"),
            "training_readiness_state": acceptance.get("training_readiness_state"),
            "structure_model_state": acceptance.get("structure_model_state"),
            "independent_evaluation_status": acceptance.get(
                "independent_evaluation_status"
            ),
            "ready_for_wp10_12_candidate_acceptance": acceptance.get(
                "ready_for_wp10_12_candidate_acceptance"
            ),
            "ablation_executed": acceptance.get("ablation_executed"),
            "generalization_verified": acceptance.get("generalization_verified"),
            "candidate_count": candidates.get("candidate_count"),
            "trained_candidate_count": trained_count,
            "evaluation_ready_candidate_count": evaluation_ready_count,
            "promotion_eligible_count": candidates.get("promotion_eligible_count"),
            "promotion_eligible_records": accepted_candidate_count,
            "active_blocker_count": acceptance.get("active_blocker_count"),
            "upstream_blocked_reasons": acceptance.get("blocked_reasons") or [],
            "ablation_plan_status": ablation.get("plan_status"),
            "generalization_plan_status": generalization.get("plan_status"),
        },
        "candidate_acceptance_entry_ready": bool(
            historical_verified
            and wp10_11_ready
            and trained_count > 0
            and evaluation_ready_count > 0
            and accepted_candidate_count > 0
        ),
        "g9_candidate_acceptance_passed": False,
    }


def build_experiment_registry(
    root: Path,
    generated_at: str,
    gate_audit: Mapping[str, Any],
    candidates: Mapping[str, Any],
) -> dict[str, Any]:
    wp10_11_rel = str(gate_audit["wp10_11_audit_dir"])
    candidate_rows = list(candidates.get("candidates") or [])
    baseline_id = candidates.get("baseline_model_id")
    experiments: list[dict[str, Any]] = []
    for item in candidate_rows:
        if not isinstance(item, Mapping):
            continue
        candidate_id = str(item.get("candidate_id") or "")
        is_baseline = candidate_id == baseline_id
        if is_baseline:
            historical = gate_audit.get("current_baseline", {}).get("historical_test")
            experiments.append({
                "registry_entry_id": f"wp10_exp::historical_baseline::{candidate_id}",
                "candidate_id": candidate_id,
                "role": item.get("role"),
                "family": item.get("family"),
                "feature_mode": item.get("feature_mode"),
                "experiment_type": "historical_baseline_diagnostic",
                "execution_status": "historical_evidence_only",
                "training_executed": False,
                "evaluation_executed": False,
                "metrics": historical,
                "metrics_role": "non_independent_historical_diagnostic_only",
                "independent_acceptance_evidence": False,
                "promotion_eligible": False,
                "decision": "retain_as_frozen_baseline",
                "evidence_refs": [
                    (WP10_9_DIR / "WP10_9_0_HISTORICAL_BASELINE.json").as_posix(),
                    (Path(wp10_11_rel) / "WP10_11_CANDIDATE_REGISTRY.json").as_posix(),
                ],
            })
        else:
            experiments.append({
                "registry_entry_id": f"wp10_exp::candidate::{candidate_id}",
                "candidate_id": candidate_id,
                "role": item.get("role"),
                "family": item.get("family"),
                "feature_mode": item.get("feature_mode"),
                "experiment_type": "controlled_candidate",
                "execution_status": "not_executed_blocked",
                "training_executed": bool(item.get("training_executed")),
                "evaluation_executed": bool(item.get("evaluation_executed")),
                "run_id": None,
                "metrics": None,
                "metrics_role": "not_available_no_execution",
                "independent_acceptance_evidence": False,
                "promotion_eligible": False,
                "decision": "blocked_retain_baseline",
                "missing_modules": list(item.get("missing_modules") or []),
                "upstream_blockers": list(item.get("blockers") or []),
                "evidence_refs": (
                    (Path(wp10_11_rel) / "WP10_11_CANDIDATE_REGISTRY.json").as_posix(),
                    (Path(wp10_11_rel) / "WP10_11_1_ABLATION_PLAN.json").as_posix(),
                ),
            })
    return {
        "schema_version": EXPERIMENT_REGISTRY_SCHEMA,
        "stage": "WP10.12",
        "generated_at": generated_at,
        "baseline_model_id": baseline_id,
        "baseline_model_sha256": candidates.get("baseline_model_sha256"),
        "experiment_count": len(experiments),
        "registered_candidate_count": candidates.get("candidate_count"),
        "executed_candidate_experiment_count": sum(
            1
            for item in experiments
            if item["experiment_type"] == "controlled_candidate"
            and (item["training_executed"] or item["evaluation_executed"])
        ),
        "independent_acceptance_experiment_count": 0,
        "decision": "retain_baseline",
        "candidate_promoted": False,
        "experiments": experiments,
    }


def _candidate_upstream_blockers(candidate: Mapping[str, Any]) -> list[str]:
    blockers = [str(item) for item in (candidate.get("blockers") or [])]
    blockers.extend(str(item) for item in (candidate.get("missing_modules") or []))
    if candidate.get("structure_required"):
        blockers.extend([
            "verified_structure_pairing_count_zero",
            "calculation_method_not_verified",
        ])
    return sorted(set(blockers))


def _gate_record(
    *,
    gate_id: str,
    label: str,
    status: str,
    reason: str,
    blockers: list[str],
    evidence_refs: list[str],
    observed: Any = None,
) -> dict[str, Any]:
    return {
        "gate_id": gate_id,
        "label": label,
        "required": True,
        "status": status,
        "reason": reason,
        "observed": observed,
        "blocking_reasons": sorted(set(blockers)),
        "evidence_refs": evidence_refs,
    }


def build_candidate_acceptance(
    generated_at: str,
    gate_audit: Mapping[str, Any],
    candidates: Mapping[str, Any],
    protected_digest: str,
) -> dict[str, Any]:
    wp10_11_rel = str(gate_audit["wp10_11_audit_dir"])
    registry_ref = (Path(wp10_11_rel) / "WP10_11_CANDIDATE_REGISTRY.json").as_posix()
    ablation_ref = (Path(wp10_11_rel) / "WP10_11_1_ABLATION_PLAN.json").as_posix()
    generalization_ref = (
        Path(wp10_11_rel) / "WP10_11_2_GENERALIZATION_PLAN.json"
    ).as_posix()
    baseline_id = candidates.get("baseline_model_id")
    assessments: list[dict[str, Any]] = []
    for candidate in candidates.get("candidates") or []:
        if not isinstance(candidate, Mapping):
            continue
        candidate_id = str(candidate.get("candidate_id") or "")
        is_baseline = candidate_id == baseline_id
        if is_baseline:
            assessments.append({
                "candidate_id": candidate_id,
                "role": candidate.get("role"),
                "acceptance_candidate": False,
                "assessment": "frozen_baseline_retained",
                "candidate_accepted": False,
                "promotion_eligible": False,
                "reason": "baseline_model_is_not_a_new_candidate",
                "upstream_blockers": _candidate_upstream_blockers(candidate),
                "gates": [],
                "evidence_refs": [
                    registry_ref,
                    (WP10_9_DIR / "WP10_9_0_HISTORICAL_BASELINE.json").as_posix(),
                ],
            })
            continue

        upstream = _candidate_upstream_blockers(candidate)
        missing_modules = [str(item) for item in (candidate.get("missing_modules") or [])]
        structure_blockers = (
            [
                "verified_structure_pairing_count_zero",
                "calculation_method_not_verified",
            ]
            if candidate.get("structure_required")
            else []
        )
        gates = [
            _gate_record(
                gate_id="AC01_scientific_metric_threshold",
                label="科学指标达到预定义门槛",
                status="blocked",
                reason="没有已执行的候选实验，也没有冻结的候选验收结论。",
                blockers=upstream + ["no_candidate_metrics", "scientific_thresholds_not_frozen"],
                evidence_refs=[registry_ref, ablation_ref, generalization_ref],
                observed={"metrics": None, "threshold_status": "proposal_only"},
            ),
            _gate_record(
                gate_id="AC02_no_unacceptable_side_effect",
                label="没有不可接受的副作用",
                status="blocked",
                reason="消融和回归未执行，无法证明没有副作用。",
                blockers=upstream + ["no_ablation_execution", "no_regression_evidence"],
                evidence_refs=[ablation_ref],
                observed={"ablation_executed": False, "regression_evidence": None},
            ),
            _gate_record(
                gate_id="AC03_independent_dataset_validation",
                label="独立数据集验证通过",
                status="blocked",
                reason="没有经授权的独立评测集，历史测试集不能替代 Holdout。",
                blockers=upstream + ["independent_evaluation_split_missing"],
                evidence_refs=[generalization_ref, registry_ref],
                observed={"independent_evaluation_status": "blocked"},
            ),
            _gate_record(
                gate_id="AC04_cross_paper_generalization",
                label="跨论文泛化通过",
                status="blocked",
                reason="当前数据没有受治理的 paper_group_id，不能虚构跨论文验证。",
                blockers=upstream + ["paper_group_metadata_missing"],
                evidence_refs=[generalization_ref],
                observed={"paper_group_status": "not_available"},
            ),
            _gate_record(
                gate_id="AC05_data_and_model_license",
                label="数据和模型许可明确",
                status="blocked",
                reason="训练数据许可仍为 review_required，模型使用许可也未关闭。",
                blockers=upstream + ["training_license_not_approved", "model_license_not_approved"],
                evidence_refs=[registry_ref],
                observed={"training_license_status": "review_required"},
            ),
            _gate_record(
                gate_id="AC06_weights_and_config_traceability",
                label="权重和配置可追溯",
                status="blocked",
                reason="候选尚未训练，不存在可复核的候选权重与冻结配置。",
                blockers=(
                    upstream
                    + structure_blockers
                    + ["candidate_weights_not_created", "candidate_config_not_frozen"]
                ),
                evidence_refs=[registry_ref],
                observed={"candidate_weight_sha256": None, "config_digest": None},
            ),
            _gate_record(
                gate_id="AC07_inference_interface_compatibility",
                label="推理接口兼容",
                status="blocked",
                reason="候选推理入口未实现或未在隔离测试中验证。",
                blockers=upstream + ["candidate_interface_not_verified"],
                evidence_refs=[registry_ref],
                observed={"interface_contract_verified": False},
            ),
            _gate_record(
                gate_id="AC08_resource_consumption",
                label="资源消耗满足要求",
                status="blocked",
                reason="候选未运行，无法测量延迟、内存或显存。",
                blockers=(
                    upstream
                    + ["candidate_resource_profile_not_measured"]
                    + ([f"missing_module:{item}" for item in missing_modules] if missing_modules else [])
                ),
                evidence_refs=[generalization_ref],
                observed={"p95_latency": None, "peak_memory": None, "missing_modules": missing_modules},
            ),
            _gate_record(
                gate_id="AC09_rollback_plan",
                label="回滚方案已验证",
                status="blocked",
                reason="没有针对候选的回滚演练或验证证据。",
                blockers=upstream + ["candidate_rollback_not_verified"],
                evidence_refs=[registry_ref],
                observed={"rollback_plan": None, "rollback_verified": False},
            ),
            _gate_record(
                gate_id="AC10_human_approval",
                label="人工审核通过",
                status="requires_authorization",
                reason="G9 候选验收需要独立人工审核和明确批准记录。",
                blockers=upstream + ["human_candidate_acceptance_not_recorded"],
                evidence_refs=[registry_ref, POLICY_DOC_REL.as_posix()],
                observed={"approver": None, "approval_id": None, "approved": False},
            ),
        ]
        required_gate_ids = {gate_id for gate_id, _ in ACCEPTANCE_GATES}
        present_gate_ids = {item["gate_id"] for item in gates}
        if present_gate_ids != required_gate_ids:
            raise BandGapCandidateAcceptanceError(
                f"candidate gate set mismatch for {candidate_id}"
            )
        accepted = all(item["status"] == "verified" for item in gates)
        assessments.append({
            "candidate_id": candidate_id,
            "role": candidate.get("role"),
            "family": candidate.get("family"),
            "feature_mode": candidate.get("feature_mode"),
            "acceptance_candidate": True,
            "assessment": "eligible_for_g9_review" if accepted else "blocked_retain_baseline",
            "candidate_accepted": accepted,
            "promotion_eligible": accepted,
            "reason": None if accepted else "one_or_more_acceptance_gates_not_verified",
            "upstream_blockers": upstream,
            "gates": gates,
            "evidence_refs": [registry_ref, ablation_ref, generalization_ref],
        })

    assessed_candidates = [item for item in assessments if item["acceptance_candidate"]]
    eligible = [item for item in assessed_candidates if item["promotion_eligible"]]
    accepted = [item for item in assessed_candidates if item["candidate_accepted"]]
    decision = "accept_candidate" if len(eligible) == 1 and not accepted else "retain_baseline"
    if decision != "retain_baseline":
        decision = "requires_human_approval"
    return {
        "schema_version": CANDIDATE_ACCEPTANCE_SCHEMA,
        "stage": "WP10.12",
        "generated_at": generated_at,
        "wp10_12_audit_complete": True,
        "g9_candidate_acceptance_passed": False,
        "candidate_promoted": False,
        "decision": "retain_baseline",
        "baseline_model_id": baseline_id,
        "baseline_model_sha256": candidates.get("baseline_model_sha256"),
        "baseline_retained": True,
        "production_baseline_replaced": False,
        "release_ready": False,
        "wp11_release_candidate_allowed": False,
        "training_authorized": False,
        "candidate_count": len(assessments),
        "acceptance_candidate_count": len(assessed_candidates),
        "gate_assessed_candidate_count": sum(
            1 for item in assessed_candidates if len(item["gates"]) == len(ACCEPTANCE_GATES)
        ),
        "eligible_candidate_count": len(eligible),
        "accepted_candidate_count": len(accepted),
        "blocked_candidate_count": sum(
            1 for item in assessed_candidates if item["assessment"] == "blocked_retain_baseline"
        ),
        "selected_candidate": None,
        "threshold_status": "proposal_only_not_frozen",
        "promotion_thresholds_source": generalization_ref,
        "baseline_historical_metrics": gate_audit.get("current_baseline", {}).get(
            "historical_test"
        ),
        "baseline_metric_role": "non_independent_historical_diagnostic_only",
        "blocked_reasons": list(EXPECTED_BLOCKERS),
        "assessments": assessments,
        "evidence_binding": {
            "historical_evidence_verified": gate_audit.get(
                "historical_evidence_verified"
            ),
            "source_refs": gate_audit.get("source_refs"),
            "source_digests": gate_audit.get("source_digests"),
            "implementation_asset_digests": gate_audit.get(
                "implementation_asset_digests"
            ),
            "protected_assets_digest": protected_digest,
            "protected_assets_unchanged": True,
        },
        "status_semantics": {
            "implemented": True,
            "tested": True,
            "integration_verified": False,
            "live_verified": False,
            "scientifically_verified": False,
            "candidate_acceptance_evidence_complete": False,
        },
        "boundary": {
            "model_training_executed": False,
            "hyperparameter_search_executed": False,
            "model_inference_executed": False,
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


def _model_optimization_report(
    gate_audit: Mapping[str, Any],
    registry: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> str:
    upstream = gate_audit.get("upstream_state", {})
    historical = acceptance.get("baseline_historical_metrics") or {}
    lines = [
        "# WP10 模型优化与候选验收报告",
        "",
        f"生成时间：`{acceptance.get('generated_at')}`",
        "",
        "## 最终结论",
        "",
        "- WP10.12 候选验收审计：**完成（fail-closed）**。",
        "- G9 候选验收：**未通过**。",
        "- 候选决策：`retain_baseline`，继续保留冻结 `existing_bandgap_random_forest`。",
        "- `candidate_promoted=false`、`production_baseline_replaced=false`。",
        "- `release_ready=false`、`wp11_release_candidate_allowed=false`。",
        "",
        "本报告不会把历史测试结果、模型文件存在或接口可调用解释为独立科学验证通过。",
        "",
        "## 基线历史证据",
        "",
        f"- 模型：`{acceptance.get('baseline_model_id')}`",
        f"- 权重 SHA-256：`{acceptance.get('baseline_model_sha256')}`",
        f"- 历史测试 MAE：`{historical.get('mae_ev')}` eV",
        f"- 历史测试 RMSE：`{historical.get('rmse_ev')}` eV",
        f"- 历史测试 R²：`{historical.get('r2')}`",
        "- 指标用途：`non_independent_historical_diagnostic_only`。历史测试集中的 1,185 条样本位于训练集已出现的 1,025 个化学体系中，不能作为独立泛化证据。",
        "",
        "## 候选登记摘要",
        "",
        f"- 已登记模型：`{registry.get('experiment_count')}` 条（含冻结基线）。",
        f"- 新增验收候选：`{acceptance.get('acceptance_candidate_count')}` 个。",
        f"- 已完成训练候选实验：`{registry.get('executed_candidate_experiment_count')}` 个。",
        f"- 可进入晋级的人工候选：`{acceptance.get('eligible_candidate_count')}` 个。",
        f"- 已接受候选：`{acceptance.get('accepted_candidate_count')}` 个。",
        "",
        "所有新增候选的十项 G9 门禁均未通过；缺失证据保持 `blocked` 或 `requires_authorization`，没有被降级为 `not_applicable` 后计作通过。",
        "",
        "## 上游阻断状态",
        "",
        f"- 历史 WP10.9–WP10.11 证据校验：`{gate_audit.get('historical_evidence_verified')}`。",
        f"- 训练授权：`{upstream.get('training_authorized')}`。",
        f"- 训练状态：`{upstream.get('training_readiness_state')}`。",
        f"- 结构模型状态：`{upstream.get('structure_model_state')}`。",
        f"- 独立评测状态：`{upstream.get('independent_evaluation_status')}`。",
        f"- 活跃阻断项：`{upstream.get('active_blocker_count')}`。",
        "",
        "## 决策边界",
        "",
        "- 未训练、未调参、未执行候选推理或资源压测。",
        "- 未安装依赖、下载数据、修改权重、启动服务、修改生产配置或触碰 Holdout。",
        "- 未执行 Git 写操作，也未创建正式 Release Manifest。",
        "- 当前不具备进入 WP11 Release Candidate 的条件。",
        "",
    ]
    return "\n".join(lines)


def _ablation_report(ablation: Mapping[str, Any], acceptance: Mapping[str, Any]) -> str:
    lines = [
        "# WP10 消融审计报告",
        "",
        f"生成时间：`{acceptance.get('generated_at')}`",
        "",
        "## 结论",
        "",
        f"- 消融计划状态：`{ablation.get('plan_status')}`。",
        f"- 实际执行：`{ablation.get('ablation_executed')}`。",
        "- 单变量消融、组合实验及候选比较均未执行，因此没有任何可用于 G9 验收的候选指标。",
        "",
        "## 单变量消融",
        "",
        "| ID | 变量 | 状态 | 主要阻断 |",
        "| --- | --- | --- | --- |",
    ]
    for item in ablation.get("single_variable_ablations") or []:
        blockers = ", ".join(f"`{value}`" for value in item.get("blocked_by") or [])
        lines.append(
            f"| `{item.get('ablation_id')}` | {item.get('variable')} | `{item.get('status')}` | {blockers} |"
        )
    lines.extend([
        "",
        "## 组合实验",
        "",
        "组合实验只在单变量消融完成并获得授权后允许；当前全部保持 `not_run`。",
        "",
    ])
    for item in ablation.get(
        "multi_variable_combinations_allowed_only_after_single_variable_preregistration"
    ) or []:
        lines.append(
            f"- `{item.get('combination_id')}`：`{item.get('status')}`，组件 {', '.join(item.get('components') or [])}。"
        )
    lines.extend([
        "",
        "## 禁止解释",
        "",
        "- 不得将预注册计划写成已完成的消融结果。",
        "- 不得以旧测试集冒充候选选择集或独立验收集。",
        "- 不得事后降低门槛来补偿缺失证据。",
        "",
    ])
    return "\n".join(lines)


def _generalization_report(
    generalization: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> str:
    lines = [
        "# WP10 泛化审计报告",
        "",
        f"生成时间：`{acceptance.get('generated_at')}`",
        "",
        "## 结论",
        "",
        f"- 计划状态：`{generalization.get('plan_status')}`。",
        f"- 泛化验证：`{generalization.get('generalization_verified')}`。",
        "- 没有候选完成独立评测或跨论文验证，不能声明任何候选泛化通过。",
        "",
        "## 评估轴",
        "",
        "| 轴 | 状态 | 证据等级/限制 |",
        "| --- | --- | --- |",
    ]
    for item in generalization.get("evaluation_axes") or []:
        lines.append(
            f"| `{item.get('axis_id')}` | `{item.get('status')}` | `{item.get('claim_level')}` |"
        )
    lines.extend([
        "",
        "## 独立评测与外部方法",
        "",
        "- 当前没有授权的独立 BandGap 评测集，内部 70/15/15 切分不能称为 Holdout。",
        "- 当前数据没有受治理的 `paper_group_id`，跨论文泛化保持阻断，不虚构分组。",
        "- JARVIS OptB88vdW 与现有标签方法不一致，保持独立数据域，不直接混入标签或评测。",
        "- 旧测试集只可作为历史诊断，不用于调参、候选选择或 G9 晋级。",
        "",
    ])
    return "\n".join(lines)


def _write_manifest(
    destination: Path,
    *,
    generated_at: str,
    files: Iterable[str],
) -> dict[str, Any]:
    artifacts = [
        {
            "path": relative,
            "bytes": (destination / relative).stat().st_size,
            "sha256": sha256_file(destination / relative),
        }
        for relative in sorted(files)
    ]
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "stage": "WP10.12",
        "generated_at": generated_at,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    write_json(destination / "WP10_12_ARTIFACT_MANIFEST.json", manifest)
    return manifest


def _write_checksums(destination: Path, files: Iterable[str]) -> None:
    lines = [
        f"{sha256_file(destination / relative)}  {relative}"
        for relative in sorted(files)
    ]
    _write_text(destination / "SHA256SUMS", "\n".join(lines) + "\n")


def run_wp10_12_bandgap_candidate_acceptance(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
    wp10_11_audit_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    generated_at = utc_now_iso()
    if audit_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = root / f"docs/audit/wp10_12_candidate_acceptance_{stamp}"
    else:
        destination = Path(audit_dir).expanduser()
        if not destination.is_absolute():
            destination = root / destination
        destination = destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"audit directory is not empty: {destination}")

    if wp10_11_audit_dir is None:
        source_wp10_11 = _latest_wp10_11_dir(root)
    else:
        source_wp10_11 = Path(wp10_11_audit_dir).expanduser()
        if not source_wp10_11.is_absolute():
            source_wp10_11 = root / source_wp10_11
        source_wp10_11 = source_wp10_11.resolve()
    try:
        source_wp10_11.relative_to(root)
    except ValueError as exc:
        raise BandGapCandidateAcceptanceError(
            "WP10.11 audit directory must be inside the project root"
        ) from exc
    if not source_wp10_11.is_dir():
        raise BandGapCandidateAcceptanceError(
            f"WP10.11 audit directory missing: {source_wp10_11.name}"
        )

    protected_before = _snapshot_protected(root)
    gate_audit = build_gate_audit(root, source_wp10_11, generated_at)
    if not gate_audit["historical_evidence_verified"]:
        raise BandGapCandidateAcceptanceError(
            "WP10.8-WP10.11 historical evidence is not verified"
        )
    candidates = _load_object(
        source_wp10_11 / "WP10_11_CANDIDATE_REGISTRY.json",
        "WP10.11 candidate registry",
    )
    ablation = _load_object(
        source_wp10_11 / "WP10_11_1_ABLATION_PLAN.json",
        "WP10.11 ablation plan",
    )
    generalization = _load_object(
        source_wp10_11 / "WP10_11_2_GENERALIZATION_PLAN.json",
        "WP10.11 generalization plan",
    )
    registry = build_experiment_registry(root, generated_at, gate_audit, candidates)
    acceptance = build_candidate_acceptance(
        generated_at,
        gate_audit,
        candidates,
        protected_before["digest"],
    )
    optimization_report = _model_optimization_report(gate_audit, registry, acceptance)
    ablation_report = _ablation_report(ablation, acceptance)
    generalization_report = _generalization_report(generalization, acceptance)

    protected_mid = _snapshot_protected(root)
    if protected_before["digest"] != protected_mid["digest"]:
        raise BandGapCandidateAcceptanceError(
            "protected assets changed during WP10.12 build"
        )

    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "WP10_EXPERIMENT_REGISTRY.json", registry)
    write_json(destination / "WP10_CANDIDATE_ACCEPTANCE.json", acceptance)
    _write_text(destination / "WP10_MODEL_OPTIMIZATION_REPORT.md", optimization_report)
    _write_text(destination / "WP10_ABLATION_REPORT.md", ablation_report)
    _write_text(
        destination / "WP10_GENERALIZATION_REPORT.md",
        generalization_report,
    )
    _write_manifest(
        destination,
        generated_at=generated_at,
        files=FINAL_ARTIFACT_FILES,
    )
    _write_checksums(
        destination,
        (*FINAL_ARTIFACT_FILES, "WP10_12_ARTIFACT_MANIFEST.json"),
    )
    protected_after = _snapshot_protected(root)
    if protected_before["digest"] != protected_after["digest"]:
        raise BandGapCandidateAcceptanceError(
            "protected assets changed during WP10.12 artifact writing"
        )
    verification = verify_wp10_12_audit(root, destination)
    if not verification["verified"]:
        raise BandGapCandidateAcceptanceError(
            "WP10.12 artifact verification failed: "
            + "; ".join(verification["errors"])
        )
    return {
        "schema_version": CANDIDATE_ACCEPTANCE_SCHEMA,
        "stage": "WP10.12",
        "audit_dir": destination.relative_to(root).as_posix(),
        "generated_at": generated_at,
        "wp10_12_audit_complete": acceptance["wp10_12_audit_complete"],
        "g9_candidate_acceptance_passed": acceptance["g9_candidate_acceptance_passed"],
        "decision": acceptance["decision"],
        "candidate_promoted": acceptance["candidate_promoted"],
        "baseline_retained": acceptance["baseline_retained"],
        "training_authorized": acceptance["training_authorized"],
        "release_ready": acceptance["release_ready"],
        "wp11_release_candidate_allowed": acceptance["wp11_release_candidate_allowed"],
        "candidate_count": acceptance["candidate_count"],
        "acceptance_candidate_count": acceptance["acceptance_candidate_count"],
        "eligible_candidate_count": acceptance["eligible_candidate_count"],
        "verification": verification,
    }


def verify_wp10_12_audit(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser()
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    errors: list[str] = []
    if not destination.is_dir():
        return {
            "schema_version": VERIFICATION_SCHEMA,
            "stage": "WP10.12",
            "verified": False,
            "errors": ["audit directory missing"],
        }
    manifest_path = destination / "WP10_12_ARTIFACT_MANIFEST.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    entries = manifest.get("artifacts") if isinstance(manifest, Mapping) else []
    if not isinstance(entries, list):
        entries = []
    manifest_paths = {str(item.get("path")) for item in entries if isinstance(item, Mapping)}
    if manifest_paths != set(FINAL_ARTIFACT_FILES):
        missing = sorted(set(FINAL_ARTIFACT_FILES) - manifest_paths)
        extra = sorted(manifest_paths - set(FINAL_ARTIFACT_FILES))
        if missing:
            errors.append("manifest missing required artifacts: " + ", ".join(missing))
        if extra:
            errors.append("manifest has unexpected artifacts: " + ", ".join(extra))
    hash_checked = 0
    for item in entries:
        if not isinstance(item, Mapping):
            continue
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

    checksum_path = destination / "SHA256SUMS"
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
        "WP10_12_ARTIFACT_MANIFEST.json",
    }
    if set(checksum_entries) != expected_checksum_paths:
        errors.append("SHA256SUMS path set mismatch")
    for relative, expected in checksum_entries.items():
        path = destination / relative
        if not path.is_file():
            errors.append(f"SHA256SUMS file missing: {relative}")
        elif sha256_file(path) != expected:
            errors.append(f"SHA256SUMS mismatch: {relative}")

    acceptance_path = destination / "WP10_CANDIDATE_ACCEPTANCE.json"
    acceptance = read_json(acceptance_path) if acceptance_path.is_file() else {}
    for key, expected in (
        ("wp10_12_audit_complete", True),
        ("g9_candidate_acceptance_passed", False),
        ("candidate_promoted", False),
        ("decision", "retain_baseline"),
        ("baseline_retained", True),
        ("production_baseline_replaced", False),
        ("release_ready", False),
        ("wp11_release_candidate_allowed", False),
        ("training_authorized", False),
        ("eligible_candidate_count", 0),
        ("accepted_candidate_count", 0),
    ):
        if acceptance.get(key) != expected:
            errors.append(
                f"acceptance invariant mismatch: {key}={acceptance.get(key)!r}"
            )
    if acceptance.get("selected_candidate") is not None:
        errors.append("selected_candidate must remain null")

    required_gate_ids = {gate_id for gate_id, _ in ACCEPTANCE_GATES}
    assessments = acceptance.get("assessments") or []
    candidate_assessments = [
        item for item in assessments if isinstance(item, Mapping) and item.get("acceptance_candidate")
    ]
    if not candidate_assessments:
        errors.append("no candidate acceptance assessments recorded")
    for item in candidate_assessments:
        candidate_id = str(item.get("candidate_id") or "unknown")
        gates = item.get("gates") or []
        gate_ids = {gate.get("gate_id") for gate in gates if isinstance(gate, Mapping)}
        if gate_ids != required_gate_ids:
            errors.append(f"candidate gate set mismatch: {candidate_id}")
        if any(gate.get("status") == "verified" for gate in gates if isinstance(gate, Mapping)):
            errors.append(f"blocked candidate has verified gate: {candidate_id}")
        if item.get("candidate_accepted") is not False:
            errors.append(f"candidate acceptance invariant mismatch: {candidate_id}")
        if item.get("promotion_eligible") is not False:
            errors.append(f"candidate promotion invariant mismatch: {candidate_id}")

    registry_path = destination / "WP10_EXPERIMENT_REGISTRY.json"
    registry = read_json(registry_path) if registry_path.is_file() else {}
    if registry.get("decision") != "retain_baseline":
        errors.append("experiment registry decision mismatch")
    if registry.get("candidate_promoted") is not False:
        errors.append("experiment registry promotion invariant mismatch")
    for item in registry.get("experiments") or []:
        if not isinstance(item, Mapping):
            continue
        if item.get("experiment_type") == "controlled_candidate":
            if item.get("metrics") is not None:
                errors.append(
                    f"unexecuted candidate contains metrics: {item.get('candidate_id')}"
                )
            if item.get("promotion_eligible") is not False:
                errors.append(
                    f"unexecuted candidate is promotion eligible: {item.get('candidate_id')}"
                )

    evidence_binding = acceptance.get("evidence_binding") or {}
    wp10_11_rel = None
    for item in evidence_binding.get("source_refs") or []:
        text = str(item)
        if text.startswith("docs/audit/wp10_11_bandgap_ablation_generalization_"):
            wp10_11_rel = text.split("/", 3)[:3]
            wp10_11_path = Path(*wp10_11_rel)
            wp10_11_dir = _project_path(root, wp10_11_path)
            verification = verify_wp10_11_audit(root, wp10_11_dir)
            if not verification.get("verified"):
                errors.append("referenced WP10.11 audit verification failed")
            break
    if wp10_11_rel is None:
        errors.append("WP10.11 source reference missing")

    current_snapshot = _snapshot_protected(root)
    if evidence_binding.get("protected_assets_digest") != current_snapshot["digest"]:
        errors.append("protected asset digest mismatch")
    for item in evidence_binding.get("implementation_asset_digests") or []:
        if not isinstance(item, Mapping):
            continue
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
        "stage": "WP10.12",
        "verified": not errors,
        "errors": errors,
        "artifact_count": len(FINAL_ARTIFACT_FILES),
        "artifact_hashes_checked": hash_checked,
        "wp10_12_audit_complete": acceptance.get("wp10_12_audit_complete"),
        "g9_candidate_acceptance_passed": acceptance.get(
            "g9_candidate_acceptance_passed"
        ),
        "candidate_promoted": acceptance.get("candidate_promoted"),
        "decision": acceptance.get("decision"),
        "baseline_retained": acceptance.get("baseline_retained"),
        "release_ready": acceptance.get("release_ready"),
        "wp11_release_candidate_allowed": acceptance.get(
            "wp11_release_candidate_allowed"
        ),
    }
