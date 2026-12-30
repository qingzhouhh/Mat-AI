"""Stage 20 WP6.6.0 blocker decomposition and execution baseline.

The baseline is read-only with respect to the project.  It extracts the 18
release blockers from the WP6.5 blocker matrix, reconciles their counts with
the other WP6.5 evidence files, maps every blocker to a responsible work
package, and writes the WP6.6.0 baseline and mapping artifacts.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/WP6_6_BASELINE_REPORT.md")

BASELINE_NAME = "wp6_6_baseline.json"
MAPPING_NAME = "wp6_6_blocker_mapping.json"
REPORT_NAME = "WP6_6_BASELINE_REPORT.md"

BASELINE_SCHEMA = "mat-ai/stage20-wp6.6.0-baseline/v1"
MAPPING_SCHEMA = "mat-ai/stage20-wp6.6.0-blocker-mapping/v1"

WP6_5_REPORT_REL = Path(
    "docs/release/stage20/WP6_5_ASSET_GOVERNANCE_AUDIT.md"
)
WP6_5_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json"
)
WP6_5_BLOCKER_MATRIX_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_5_release_blocker_matrix.json"
)
WP6_5_INVENTORY_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_5_unified_asset_inventory.json"
)
WP6_5_PROFILE_DELTA_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_5_profile_admission_delta.json"
)
WP6_5_ASSET_BINDING_PREFLIGHT_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_5_asset_binding_preflight.json"
)
WP6_5_RELEASE_CANDIDATE_AUDIT_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_5_release_candidate_audit.json"
)
WP6_4_5_REPORT_REL = Path(
    "docs/release/stage20/WP6_4_5_ENVIRONMENT_AUDIT.md"
)
WP6_4_5_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json"
)
WP6_3_GOVERNANCE_REL = Path(
    "docs/release/stage20/MODEL_ASSET_GOVERNANCE.md"
)
WP6_3_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_3_acceptance.json"
)
WP5_SOURCE_RIGHTS_REL = Path(
    "docs/release/stage20/wp5_data_access/wp5_1_source_rights_audit.json"
)

HISTORICAL_CLOSEOUT_ROLES: dict[str, str] = {
    "docs/release/stage20/WP6_6_FINAL_CLOSEOUT.md": (
        "historical_wp6_1_to_wp6_5_closeout_report"
    ),
    "docs/release/stage20/wp6_model_dependencies/wp6_6_final_closeout.json": (
        "historical_wp6_1_to_wp6_5_closeout_evidence"
    ),
    "docs/release/stage20/wp6_model_dependencies/wp6_6_acceptance.json": (
        "historical_wp6_1_to_wp6_5_closeout_acceptance"
    ),
    "docs/release/stage20/wp6_model_dependencies/wp6_6_artifact_manifest.json": (
        "historical_wp6_1_to_wp6_5_closeout_artifact_manifest"
    ),
}

PRIMARY_SOURCE_RELS: tuple[Path, ...] = (
    WP6_5_REPORT_REL,
    WP6_5_ACCEPTANCE_REL,
    WP6_5_BLOCKER_MATRIX_REL,
    WP6_5_INVENTORY_REL,
    WP6_5_PROFILE_DELTA_REL,
    WP6_5_ASSET_BINDING_PREFLIGHT_REL,
    WP6_5_RELEASE_CANDIDATE_AUDIT_REL,
    WP6_4_5_REPORT_REL,
    WP6_4_5_ACCEPTANCE_REL,
    WP6_3_GOVERNANCE_REL,
    WP6_3_ACCEPTANCE_REL,
    WP5_SOURCE_RIGHTS_REL,
    *[Path(path) for path in HISTORICAL_CLOSEOUT_ROLES],
)

COUNT_SOURCE_RELS: tuple[Path, ...] = (
    WP6_5_ACCEPTANCE_REL,
    WP6_5_BLOCKER_MATRIX_REL,
    WP6_5_ASSET_BINDING_PREFLIGHT_REL,
    WP6_5_RELEASE_CANDIDATE_AUDIT_REL,
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_acceptance.json"),
)

EXPECTED_BLOCKER_COUNT = 18
EXPECTED_FORMAL_RELEASE_BLOCKER_COUNT = 16
EXPECTED_CORE_AGENT_BLOCKER_COUNT = 2
EXPECTED_MANDATORY_BLOCKER_COUNT = 7

EXPECTED_MANDATORY_IDS = frozenset(
    {
        "sse_starlette_version_mismatch",
        "clean_rebuild_not_verified",
        "gpu_integrity_not_verified",
        "independent_human_holdout_missing",
        "formal_release_manifest_missing",
        "verified_rollback_missing",
        "data_production_authorization_incomplete",
    }
)

ALLOWED_NORMALIZED_STATUSES = frozenset(
    {
        "open",
        "in_progress",
        "resolved_pending_verification",
        "verified_resolved",
        "external_dependency",
        "permanently_blocked",
        "deferred",
    }
)

READ_ONLY_BOUNDARIES = {
    "environment_modified": False,
    "dependencies_installed_or_removed": False,
    "virtual_environment_created": False,
    "models_or_data_downloaded": False,
    "model_training_started": False,
    "gpu_inference_or_stress_test_executed": False,
    "production_configuration_modified": False,
    "production_service_modified": False,
    "data_access_level_changed": False,
    "matcurvs_holdout_modified_or_executed": False,
    "formal_release_manifest_created": False,
    "git_mutation_performed": False,
    "wp6_6_1_or_later_started": False,
    "wp7_started": False,
}

WORK_PACKAGE_CATALOG: dict[str, dict[str, Any]] = {
    "WP6.6.1": {
        "name": "Agent CUDA 环境偏差治理",
        "scope": "核查 sse-starlette 和 Agent CUDA 环境的实际依赖来源、兼容性、隔离验证与受控修复方案。",
        "authorization_boundary": "默认只读；修改共享环境或创建隔离验证环境前必须获得明确授权。",
        "exit_criteria": [
            "依赖来源、版本偏差和闭包差异有可复核证据",
            "隔离环境中的 API 与 Agent 回归通过",
            "修复与回滚方案可重复执行，且未未经授权修改原环境",
        ],
    },
    "WP6.6.2": {
        "name": "干净环境重建验收",
        "scope": "对 Agent CPU、Agent CUDA、PaddleOCR、Plottracer 四个 profile 做独立空环境重建和隔离验证。",
        "authorization_boundary": "不得覆盖现有环境；创建临时环境或下载锁文件依赖前必须获得明确授权。",
        "exit_criteria": [
            "四个 profile 均有独立锁、哈希、安装、导入和运行冒烟结果",
            "只有真实空环境重建全部通过时才允许 clean_rebuild_verified=true",
        ],
    },
    "WP6.6.3": {
        "name": "GPU 完整性与模型推理验收",
        "scope": "验证当前 GPU/CUDA 状态、数值计算、模型加载、固定输入推理、重复推理和显存稳定性。",
        "authorization_boundary": "GPU 完整性复验和实际模型推理必须获得单独授权，不得影响现有服务。",
        "exit_criteria": [
            "GPU、CUDA、PyTorch、模型加载和推理证据齐全",
            "重复推理与显存稳定性通过，异常时显式降级",
            "只有全部强制检查通过时才允许 gpu_integrity_verified=true",
        ],
    },
    "WP6.6.4": {
        "name": "数据授权与科学验证阻断治理",
        "scope": "核查 Materials Project、JARVIS、Starrydata2 的权利边界，并制定独立人工真值 Holdout 建设方案。",
        "authorization_boundary": "不得提高数据访问级别，不得运行或修改现有 MatCurvs Holdout，审计报告不能代替正式授权。",
        "exit_criteria": [
            "数据来源、许可证、组件权利和使用范围可追溯",
            "生产授权字段完整，缺失授权保持 fail-closed",
            "独立人工真值 Holdout 方案明确来源、标注、隔离、去重和锁定机制",
        ],
    },
    "WP6.6.5": {
        "name": "阶段汇总与发布阻断复核",
        "scope": "汇总 WP6.6.1-WP6.6.4 证据并重新计算阻断和 profile 准入；不得为完成阶段而关闭阻断。",
        "authorization_boundary": "不得创建正式 Release Manifest，不得进入 WP7。",
        "exit_criteria": [
            "18 项原始阻断均有当前状态和证据绑定",
            "已解除阻断必须有独立复验，未满足门禁的阻断保持打开",
            "发布 Profile 准入重新计算且 release_ready 保持 fail-closed",
        ],
    },
    "release_governance_special": {
        "name": "发布治理专项",
        "scope": "处理模型存储根、规范路径、目录摘要、模型许可、第三方声明和真实回滚等发布治理事项。",
        "authorization_boundary": "涉及部署路径、模型清单、第三方分发或回滚的变更均需获得相应授权。",
        "exit_criteria": [
            "相关资产路径或清单可重复核验",
            "许可、NOTICE 与再分发条件有批准证据",
            "真实回滚有可复核的切换和恢复记录",
        ],
    },
    "subsequent_release_stage": {
        "name": "后续发布阶段",
        "scope": "在全部强制门禁满足后，由正式发布阶段创建 Release Manifest 并执行发布流程。",
        "authorization_boundary": "WP6.6 不创建正式 Release Manifest，不进入 WP7。",
        "exit_criteria": [
            "正式发布阶段获得明确授权",
            "全部强制阻断关闭或获得正式例外批准",
            "Release Manifest 绑定实际资产、环境和验证证据并通过完整性校验",
        ],
    },
}


def _auth(
    required: bool,
    types: Sequence[str],
    approver_role: str,
    scope: str,
    evidence_required: Sequence[str],
    *,
    conditional: bool = False,
) -> dict[str, Any]:
    return {
        "required": required,
        "conditional": conditional,
        "types": list(types),
        "approver_role": approver_role,
        "scope": scope,
        "evidence_required": list(evidence_required),
    }


MAPPING_SPECS: dict[str, dict[str, Any]] = {
    "WP6_5-BLK-001": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.2", "WP6.6.3", "WP6.6.5"],
        "blocker_category": "asset_path_management",
        "affected_profile": ["chat", "full_demo", "project_models"],
        "root_cause": (
            "7 个模型资产仍通过仓库级符号链接指向未受管外部目录，"
            "缺少批准的部署模型根和唯一规范路径。"
        ),
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "在批准的模型存储根部署资产，移除发布声明对仓库级外部符号链接的依赖，"
            "更新 Manifest、配置和定位器并重新计算摘要。"
        ),
        "required_authorization": _auth(
            True,
            ["model_storage_root_approval", "deployment_path_change_authorization"],
            "release_owner",
            "批准模型存储根并允许迁移受影响模型资产的路径声明。",
            ["approved_model_root_record", "path_migration_review"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部授权依赖；需要项目内部发布治理批准。",
        "acceptance_criteria": [
            "7 个受影响模型全部位于批准的部署模型根，发布声明不依赖仓库级外部符号链接。",
            "Manifest、配置和运行时定位器解析到同一个唯一规范路径。",
            "迁移后重新计算的大小和 SHA-256 与登记的批准摘要一致。",
            "路径解析探针和发布预检通过，且不触发回退路径。",
        ],
        "evidence_required": [
            "approved_model_root_record",
            "path_resolution_probe",
            "manifest_config_locator_comparison",
            "recomputed_model_digests",
        ],
        "next_action": "在发布治理专项提交模型存储根、路径迁移和摘要重绑定方案；WP6.6.0 不修改路径。",
        "cannot_resolve_reason": "WP6.6.0 只读，禁止修改模型路径、配置或 Manifest。",
    },
    "WP6_5-BLK-002": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.2", "WP6.6.3", "WP6.6.5"],
        "blocker_category": "asset_path_management",
        "affected_profile": ["full_demo", "project_models"],
        "root_cause": "两个项目 checkpoint 依赖回退路径，首个路径和实际运行时路径尚未统一。",
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "为两个 checkpoint 确定唯一规范路径，更新 Manifest 与运行时定位器，"
            "并记录首路径与实际加载路径一致性的证据。"
        ),
        "required_authorization": _auth(
            True,
            ["runtime_path_change_authorization"],
            "release_owner",
            "允许修改项目 checkpoint 的 Manifest 与运行时路径定位。",
            ["path_change_review"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部授权依赖；需要项目内部发布治理批准。",
        "acceptance_criteria": [
            "两个 checkpoint 均只有一个规范路径，运行时不再触发回退路径。",
            "路径解析日志证明首路径和实际加载路径一致。",
            "Manifest 登记的大小与 SHA-256 和实际文件一致。",
        ],
        "evidence_required": [
            "canonical_path_record",
            "runtime_path_resolution_log",
            "manifest_digest_recheck",
        ],
        "next_action": "在发布治理专项统一两个 checkpoint 的规范路径并移除回退依赖。",
        "cannot_resolve_reason": "WP6.6.0 只读，禁止修改运行时定位器或模型 Manifest。",
    },
    "WP6_5-BLK-003": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.3", "WP6.6.5"],
        "blocker_category": "asset_manifest_governance",
        "affected_profile": ["full_demo"],
        "root_cause": "两个目录型视觉模型缺少经审核的目录遍历规则及 Manifest 中的批准目录树摘要。",
        "root_cause_status": "confirmed_missing_evidence",
        "normalized_status": "open",
        "resolution_method": (
            "固定目录遍历包含/排除规则，为两个视觉模型计算可复算 tree_sha256，"
            "绑定到固定 revision 并写入 Manifest。"
        ),
        "required_authorization": _auth(
            True,
            ["directory_digest_rule_approval", "manifest_update_approval"],
            "release_owner",
            "批准目录摘要规则并允许将目录树摘要登记到模型 Manifest。",
            ["digest_rule_review", "manifest_change_record"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部授权依赖；依赖项目内部目录摘要规则审批。",
        "acceptance_criteria": [
            "目录遍历规则明确文件包含、排除和符号链接处理方式，并有人工审核记录。",
            "两个视觉模型在固定 revision 上生成唯一的目录树 SHA-256。",
            "Manifest 记录目录树摘要、摘要规则版本和固定 revision。",
            "独立重新计算目录树摘要得到相同结果。",
        ],
        "evidence_required": [
            "approved_tree_traversal_rule",
            "directory_tree_sha256",
            "manifest_binding_entry",
            "independent_recompute_result",
        ],
        "next_action": "提交目录遍历规则审批，并生成可复算的视觉模型目录树摘要。",
        "cannot_resolve_reason": "目录摘要规则尚未审批，且 WP6.6.0 禁止修改 Manifest。",
    },
    "WP6_5-BLK-004": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.4", "WP6.6.5"],
        "blocker_category": "model_license_authorization",
        "affected_profile": ["chat", "full_demo", "rag"],
        "root_cause": "5 个公开上游模型的固定 revision 许可、商业使用、再分发和署名条件未形成批准记录。",
        "root_cause_status": "confirmed_missing_evidence",
        "normalized_status": "external_dependency",
        "resolution_method": (
            "保存固定 revision 的许可证快照，记录商业使用、再分发和署名决定；"
            "若上游条款禁止，则保持相关模型或 profile 为阻断状态。"
        ),
        "required_authorization": _auth(
            True,
            ["license_compliance_review", "model_redistribution_approval"],
            "legal_or_license_owner",
            "确认上游模型固定 revision 的许可条款和再分发条件。",
            ["fixed_revision_license_snapshot", "license_decision_record"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "依赖上游模型许可文本和项目侧法务/许可批准。",
        "acceptance_criteria": [
            "5 个公开上游模型均有固定 revision 的许可证据和来源 URL。",
            "商业使用、再分发、训练、署名和 NOTICE 要求逐项记录批准结论。",
            "批准结论绑定到模型 revision 和资产 SHA-256；条款不允许时保持 fail-closed。",
        ],
        "evidence_required": [
            "fixed_revision_model_license_snapshots",
            "commercial_and_redistribution_decision",
            "attribution_and_notice_requirements",
            "license_to_asset_digest_binding",
        ],
        "next_action": "收集 5 个上游模型固定 revision 的许可证据，提交许可与再分发审批。",
        "cannot_resolve_reason": "需要上游许可证据和正式法务/许可批准，工程基线不能替代授权。",
    },
    "WP6_5-BLK-005": {
        "owner_work_package": "WP6.6.4",
        "related_work_packages": ["release_governance_special", "WP6.6.5"],
        "blocker_category": "training_data_and_model_license",
        "affected_profile": ["full_demo", "project_models"],
        "root_cause": "项目模型、checkpoint 和训练/合成数据谱系缺少 backbone、权重和再分发授权证据。",
        "root_cause_status": "confirmed_missing_evidence",
        "normalized_status": "external_dependency",
        "resolution_method": (
            "补齐 backbone、训练/合成数据与项目权重许可链，形成逐资产谱系和再分发决定；"
            "缺失任一环节时保持模型不可发布。"
        ),
        "required_authorization": _auth(
            True,
            ["training_data_rights_approval", "model_redistribution_approval"],
            "rights_owner_or_legal_owner",
            "确认训练/合成数据、backbone 和项目 checkpoint 的再分发权利。",
            ["training_data_lineage_evidence", "backbone_license_evidence", "redistribution_decision"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "依赖数据权利方、backbone 许可和项目侧再分发审批。",
        "acceptance_criteria": [
            "8 个受影响模型和 checkpoint 均有 backbone、训练/合成数据及权重许可谱系。",
            "训练数据来源、生成方式和授权边界可追溯到具体版本或记录。",
            "再分发决定明确；权利链不完整或未获批的资产不得标为可发布。",
        ],
        "evidence_required": [
            "asset_level_training_lineage",
            "backbone_and_weight_license_chain",
            "redistribution_approval_record",
        ],
        "next_action": "整理 8 个资产的数据谱系、backbone 许可和再分发条款，提交权利审批。",
        "cannot_resolve_reason": "需要训练数据与模型权利链的外部证据和正式授权。",
    },
    "WP6_5-BLK-006": {
        "owner_work_package": "WP6.6.5",
        "related_work_packages": ["subsequent_release_stage"],
        "blocker_category": "optional_model_availability",
        "affected_profile": ["rag"],
        "root_cause": "两个可选 RAG 模型文件未安装，rag profile 无法声明可用。",
        "root_cause_status": "confirmed",
        "normalized_status": "deferred",
        "resolution_method": (
            "保持 rag 明确排除并写入 profile 准入结果；如后续启用，必须获得下载与许可授权，"
            "完成固定 revision 下载、摘要和运行时探针后再重评。"
        ),
        "required_authorization": _auth(
            False,
            ["model_download_and_license_authorization"],
            "release_owner",
            "维持 rag 排除不需要新授权；启用 rag 时需要额外授权。",
            ["rag_exclusion_decision_or_download_approval"],
            conditional=True,
        ),
        "external_dependency": True,
        "external_dependency_detail": "模型文件缺失；启用时需要上游模型下载和许可审批。",
        "acceptance_criteria": [
            "若维持排除，profile 准入结果必须明确记录 rag 为 excluded_unavailable，且不宣称可用。",
            "若后续启用，两个模型均有固定 revision、SHA-256、许可证据和真实加载探针。",
        ],
        "evidence_required": [
            "rag_profile_exclusion_or_admission_record",
            "optional_model_digest_and_license_if_enabled",
        ],
        "next_action": "在 WP6.6.5 中确认 rag 继续保持排除；不下载模型。",
        "cannot_resolve_reason": "模型文件缺失且本阶段禁止下载；该能力为可选项，可维持排除。",
    },
    "WP6_5-BLK-007": {
        "owner_work_package": "WP6.6.5",
        "related_work_packages": ["WP6.6.4", "subsequent_release_stage"],
        "blocker_category": "official_model_availability",
        "affected_profile": ["official_matcurvs_reproduction"],
        "root_cause": "官方 MatCurvs foreground 与 subfigure 权重未提供，官方复现 profile 已排除。",
        "root_cause_status": "confirmed",
        "normalized_status": "deferred",
        "resolution_method": (
            "维持 official_matcurvs_reproduction 排除；如取得匹配摘要的授权官方权重，"
            "再完成许可、摘要与运行验证。"
        ),
        "required_authorization": _auth(
            False,
            ["official_weight_acquisition_and_license_authorization"],
            "release_owner",
            "维持官方复现排除不需要新授权；取得官方权重时需要授权。",
            ["official_profile_exclusion_or_weight_authorization"],
            conditional=True,
        ),
        "external_dependency": True,
        "external_dependency_detail": "缺少官方权重及对应许可与摘要证据。",
        "acceptance_criteria": [
            "若维持排除，official_matcurvs_reproduction 不得被声明为可用。",
            "若取得官方权重，必须提供授权、固定摘要和真实加载验证结果。",
        ],
        "evidence_required": [
            "official_profile_exclusion_or_weight_authorization",
            "official_weight_digest_if_available",
        ],
        "next_action": "保持官方复现 profile 排除，不将缺失权重视为已验证。",
        "cannot_resolve_reason": "官方权重不可得且当前禁止下载或获取外部资产。",
    },
    "WP6_5-BLK-008": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.5"],
        "blocker_category": "runtime_model_registration",
        "affected_profile": ["full_demo"],
        "root_cause": "3 个 PaddleOCR 运行缓存权重尚未登记到统一模型 Manifest，也缺少批准路径规则。",
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "将 3 个权重和对应配置写入统一模型清单，固定运行缓存路径规则、大小和 SHA-256。"
        ),
        "required_authorization": _auth(
            False,
            [],
            "release_governance_owner",
            "内部清单登记，不需要外部授权；执行时仍需遵守发布变更流程。",
            ["manifest_change_review_record"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部授权依赖；需要内部发布治理变更记录。",
        "acceptance_criteria": [
            "3 个 PaddleOCR 权重在统一 Manifest 中均有唯一 asset_id、路径、版本和 SHA-256。",
            "配置中的运行缓存路径与 Manifest 批准路径一致。",
            "独立重算 3 个权重和配置摘要均一致。",
        ],
        "evidence_required": [
            "unified_manifest_entries",
            "approved_runtime_cache_path_rule",
            "recomputed_paddleocr_digests",
        ],
        "next_action": "在发布治理专项把 3 个 PaddleOCR 运行缓存权重纳入统一模型清单。",
        "cannot_resolve_reason": "WP6.6.0 只读，禁止修改统一模型 Manifest。",
    },
    "WP6_5-BLK-009": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.4", "WP6.6.5"],
        "blocker_category": "runtime_model_license",
        "affected_profile": ["full_demo"],
        "root_cause": "3 个 PaddleOCR 运行缓存权重缺少独立许可、商业/再分发结论和署名证据。",
        "root_cause_status": "confirmed_missing_evidence",
        "normalized_status": "external_dependency",
        "resolution_method": (
            "确认 3 个权重及配置适用的许可证和再分发条件，绑定到权重摘要并补充第三方声明。"
        ),
        "required_authorization": _auth(
            True,
            ["paddleocr_weight_license_approval"],
            "legal_or_license_owner",
            "确认 PaddleOCR 缓存权重的许可、商业使用和再分发条件。",
            ["paddleocr_license_evidence", "redistribution_decision"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "依赖 PaddleOCR 上游许可和项目侧许可审批。",
        "acceptance_criteria": [
            "3 个权重和配置都有适用的许可证原文或固定版本证据。",
            "商业使用、再分发、署名和 NOTICE 要求形成明确批准结论。",
            "许可证据与权重 SHA-256 绑定；未批准的权重保持不可发布。",
        ],
        "evidence_required": [
            "fixed_version_paddleocr_license_evidence",
            "commercial_and_redistribution_decision",
            "attribution_notice_record",
        ],
        "next_action": "核对 PaddleOCR 固定版本权重许可并提交再分发审批。",
        "cannot_resolve_reason": "需要上游许可证据和正式再分发授权。",
    },
    "WP6_5-BLK-010": {
        "owner_work_package": "WP6.6.3",
        "related_work_packages": ["WP6.6.1", "WP6.6.2", "WP6.6.5"],
        "blocker_category": "model_runtime_evidence_binding",
        "affected_profile": [
            "chat",
            "full_demo",
            "project_models",
            "rag",
            "official_matcurvs_reproduction",
        ],
        "root_cause": "模型 Manifest 与历史推理证据尚未绑定到当前资产摘要、固定环境锁和 Trace。",
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "在批准的受控环境中重算实际使用模型摘要，执行固定输入探针，"
            "保存命令、Trace ID、输出摘要、环境锁摘要，并回写发布绑定证据。"
        ),
        "required_authorization": _auth(
            True,
            ["controlled_model_inference_authorization", "environment_use_authorization"],
            "release_owner",
            "允许在批准环境中执行模型加载与受控推理探针。",
            ["model_probe_authorization", "trace_and_output_records"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部授权依赖；受控推理需项目内部明确授权。",
        "acceptance_criteria": [
            "发布候选实际使用的每个现有模型都有与当前文件一致的 SHA-256 和配置摘要。",
            "每项受控推理记录命令、输入、输出结构、输出摘要、Trace ID、模型摘要和环境锁摘要。",
            "缺失或明确排除的模型单独记录，不伪造推理通过。",
            "推理失败时输出显式降级原因，不把历史推理结果当作当前发布绑定证据。",
        ],
        "evidence_required": [
            "model_and_config_digests",
            "controlled_probe_commands",
            "trace_bundle_and_output_digests",
            "environment_lock_digest",
        ],
        "next_action": "在获得授权后由 WP6.6.3 对当前发布候选模型执行摘要重算和受控探针。",
        "cannot_resolve_reason": "需要批准的 GPU/推理环境和实际模型探针，WP6.6.0 不执行推理。",
    },
    "WP6_5-BLK-011": {
        "owner_work_package": "WP6.6.1",
        "related_work_packages": ["WP6.6.2", "WP6.6.5"],
        "blocker_category": "runtime_dependency_reproducibility",
        "affected_profile": ["chat", "full_demo", "project_models"],
        "root_cause": (
            "Agent CUDA 环境启用 system-site-packages，实际解析到 sse-starlette 3.7.1，"
            "与锁文件要求的 3.0.2 不一致，运行时依赖闭包无法确认。"
        ),
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "在隔离环境中按 Agent CUDA 锁文件以 --require-hashes 安装并验证 sse-starlette==3.0.2，"
            "核对 FastAPI/Starlette/AnyIO 兼容性和 API/Agent 回归；"
            "对共享环境的任何修复必须先获得授权并保留回滚方案。"
        ),
        "required_authorization": _auth(
            True,
            ["environment_change_authorization", "isolated_environment_creation_authorization"],
            "runtime_owner",
            "允许创建隔离验证环境；修改共享 Agent CUDA 环境需另行明确授权。",
            ["pre_change_environment_snapshot", "dependency_diff", "rollback_plan"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部授权依赖；问题在项目运行环境内部。",
        "acceptance_criteria": [
            "pip show、发行版路径和 sys.path 证明 sse-starlette 来自预期环境，而非 system-site-packages 遮蔽。",
            "隔离环境中 sse-starlette 精确为 3.0.2，依赖闭包与 Agent CUDA 锁文件一致。",
            "FastAPI、Starlette、AnyIO 兼容性探针和 SSE 接口契约测试通过。",
            "API 与 Agent 回归测试通过；修复方案可重复执行并包含回滚步骤。",
            "未获授权时原 Agent CUDA 环境保持不变，且不得宣称偏差已修复。",
        ],
        "evidence_required": [
            "environment_snapshot_before",
            "sys_path_and_pip_show",
            "lockfile_dependency_diff",
            "framework_compatibility_tests",
            "api_and_agent_regression_results",
            "rollback_plan",
        ],
        "next_action": "等待授权后进入 WP6.6.1，先输出环境快照、修复前后依赖差异、中断风险和回滚方案。",
        "cannot_resolve_reason": "WP6.6.0 禁止修改环境或安装/卸载依赖，且需要 WP6.6.1 独立授权。",
    },
    "WP6_5-BLK-012": {
        "owner_work_package": "WP6.6.2",
        "related_work_packages": ["WP6.6.1", "WP6.6.3", "WP6.6.5"],
        "blocker_category": "environment_reproducibility",
        "affected_profile": [
            "chat",
            "full_demo",
            "project_models",
            "rag",
            "official_matcurvs_reproduction",
        ],
        "root_cause": "尚未从空环境对 Agent CPU、Agent CUDA、PaddleOCR、Plottracer 四个 profile 完成可审计重建。",
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "在获得授权的独立临时目录和隔离环境中，按四份锁文件分别重建，"
            "验证哈希、依赖解析、导入、运行冒烟和环境隔离；不得覆盖现有环境。"
        ),
        "required_authorization": _auth(
            True,
            ["isolated_environment_creation_authorization", "dependency_download_authorization"],
            "runtime_owner",
            "允许创建临时隔离环境并下载锁定依赖；不得修改或覆盖现有环境。",
            ["environment_plan", "temporary_environment_scope", "existing_environment_snapshot"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "需要锁定依赖的可用来源和获授权的临时隔离环境资源。",
        "acceptance_criteria": [
            "四个 profile 分别记录 lock_integrity、dependency_resolution、hash_verification、clean_install、import_test、runtime_smoke_test、environment_isolation。",
            "在空隔离环境中按锁文件安装并使用 --require-hashes，且不依赖现有系统的项目包。",
            "Agent API/MCP/工具、PaddleOCR 和 Plottracer 的关键入口通过运行冒烟。",
            "未覆盖现有环境；只有四个 profile 均真实重建通过时，才允许 clean_rebuild_verified=true。",
        ],
        "evidence_required": [
            "four_profile_lock_and_hash_audit",
            "clean_install_logs",
            "import_and_runtime_smoke_results",
            "environment_fingerprint_comparison",
        ],
        "next_action": "等待授权后进入 WP6.6.2，先提交隔离重建计划，再逐个 profile 执行。",
        "cannot_resolve_reason": "WP6.6.0 禁止创建虚拟环境、安装依赖或下载锁文件依赖；需 WP6.6.2 单独授权。",
    },
    "WP6_5-BLK-013": {
        "owner_work_package": "WP6.6.3",
        "related_work_packages": ["WP6.6.1", "WP6.6.5"],
        "blocker_category": "gpu_runtime_integrity",
        "affected_profile": ["full_demo"],
        "root_cause": "未在当前实际硬件和驱动状态下重新完成 CUDA 计算、模型推理和显存稳定性验收。",
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "获得单独授权后重新采集 GPU/CUDA 状态，执行 CUDA 计算一致性、模型加载、"
            "固定输入推理和有界重复推理，保存日志与资源快照。"
        ),
        "required_authorization": _auth(
            True,
            ["gpu_integrity_authorization", "controlled_gpu_inference_authorization"],
            "runtime_owner",
            "允许在非生产影响范围内执行 GPU 完整性检查和受控模型推理。",
            ["gpu_scope_authorization", "no_production_impact_plan"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部授权依赖；GPU 检查需要项目内部单独授权。",
        "acceptance_criteria": [
            "重新记录当前 GPU 型号/数量、驱动、CUDA Runtime、PyTorch CUDA 版本、可用性、显存和占用进程。",
            "CUDA tensor 创建、CPU/GPU 传输、矩阵运算、同步、CPU/GPU 误差比较和多轮一致性通过。",
            "至少一个允许运行的模型完成权重哈希、配置、实际加载、固定输入推理、输出结构和 Trace ID 验证。",
            "有界重复推理记录成功率、延迟、显存变化和 CUDA 错误，未发现持续显存增长或服务影响。",
            "全部强制检查通过后才允许 gpu_integrity_verified=true；异常时保留显式降级。",
        ],
        "evidence_required": [
            "current_gpu_resource_snapshot",
            "cuda_compute_and_error_logs",
            "model_load_and_inference_record",
            "repeated_inference_and_memory_logs",
        ],
        "next_action": "等待 GPU 完整性授权后进入 WP6.6.3，先确认资源快照，再执行有界验收。",
        "cannot_resolve_reason": "WP6.6.0 禁止 GPU 推理或压力测试；GPU 完整性复验必须另行获得明确授权。",
    },
    "WP6_5-BLK-014": {
        "owner_work_package": "WP6.6.4",
        "related_work_packages": ["release_governance_special", "WP6.6.5"],
        "blocker_category": "scientific_validation_holdout",
        "affected_profile": ["full_demo", "project_models"],
        "root_cause": "缺少独立数据来源、已授权人工标注、Paper-group 隔离和锁定访问控制的人工真值 Holdout。",
        "root_cause_status": "confirmed_missing_evidence",
        "normalized_status": "external_dependency",
        "resolution_method": (
            "先制定独立人工真值 Holdout 方案，明确合法数据源、PDF/Figure/Panel 映射、标注规范、"
            "多人一致性、仲裁、去重、Paper-group 隔离、划分和锁定机制；不得把数值曲线、伪标签或模型预测当作人工真值。"
        ),
        "required_authorization": _auth(
            True,
            ["dataset_rights_authorization", "human_annotation_authorization"],
            "data_owner_and_scientific_owner",
            "允许使用授论文图像/曲线并组织独立人工标注；实际构建和运行 Holdout 需单独授权。",
            ["dataset_rights_evidence", "annotation_team_scope", "holdout_lock_plan"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "依赖授权数据、独立标注人员和科学评审资源。",
        "acceptance_criteria": [
            "WP6.6.4 方案覆盖数据来源与合法使用范围、PDF/Figure/Panel 映射、标注规范和坐标轴/单位/校准。",
            "方案明确多标注一致性、冲突仲裁、去重、Paper-group 隔离、Train/Val/Holdout 划分和锁定访问控制。",
            "明确 Starrydata2 数值曲线不能直接替代图像级人工真值，伪标签和模型预测不能标为人工真值。",
            "现有 MatCurvs Holdout 保持锁定且未被修改或重跑；实际 Holdout 构建/评估需独立授权。",
        ],
        "evidence_required": [
            "human_gt_holdout_plan",
            "data_and_paper_group_isolation_design",
            "annotation_and_consistency_protocol",
            "holdout_lock_and_access_control_plan",
        ],
        "next_action": "在 WP6.6.4 制定独立人工真值 Holdout 建设方案，不生成或运行新 Holdout。",
        "cannot_resolve_reason": "需要外部授权数据、独立人工标注和科学验证流程，WP6.6.0 无法建立或执行。",
    },
    "WP6_5-BLK-015": {
        "owner_work_package": "subsequent_release_stage",
        "related_work_packages": ["WP6.6.5", "release_governance_special"],
        "blocker_category": "release_manifest_governance",
        "affected_profile": [
            "chat",
            "full_demo",
            "project_models",
            "rag",
            "official_matcurvs_reproduction",
        ],
        "root_cause": "尚未在全部发布门禁满足后创建正式 Release Manifest。",
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "由后续正式发布阶段在强制门禁满足并获授权后生成 Release Manifest，"
            "绑定代码、模型、锁文件、数据和运行资产的真实摘要并做完整性校验；不得创建空壳清单。"
        ),
        "required_authorization": _auth(
            True,
            ["formal_release_manifest_authorization", "wp7_entry_authorization"],
            "release_owner",
            "允许进入正式发布流程并创建正式 Release Manifest。",
            ["pre_manifest_gate_evidence", "release_owner_approval"],
        ),
        "external_dependency": False,
        "external_dependency_detail": "无外部依赖；依赖全部强制门禁关闭和发布阶段授权。",
        "acceptance_criteria": [
            "全部强制阻断均已 verified_resolved 或获得正式例外批准。",
            "正式 Release Manifest 绑定实际资产、版本、SHA-256 和环境证据并通过完整性校验。",
            "未满足门禁时不得创建正式 Manifest 或用空壳文件绕过门禁。",
        ],
        "evidence_required": [
            "mandatory_gate_closure_evidence",
            "formal_release_manifest",
            "manifest_integrity_verification",
        ],
        "next_action": "保持 formal_release_manifest_created=false；待 WP6.6.5 复盘后由后续阶段决定。",
        "cannot_resolve_reason": "WP6.6 禁止创建正式 Release Manifest，且尚未授权进入 WP7。",
    },
    "WP6_5-BLK-016": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.5", "subsequent_release_stage"],
        "blocker_category": "release_rollback_governance",
        "affected_profile": [
            "chat",
            "full_demo",
            "project_models",
            "rag",
            "official_matcurvs_reproduction",
        ],
        "root_cause": "缺少真实上一版本及受控切换、回滚、恢复和最终指纹验证记录。",
        "root_cause_status": "confirmed",
        "normalized_status": "open",
        "resolution_method": (
            "在隔离环境中使用真实发布制品执行部署、回滚和恢复，记录命令、日志、版本与文件摘要；"
            "回滚方案本身不等于回滚验证。"
        ),
        "required_authorization": _auth(
            True,
            ["rollback_verification_authorization", "release_artifact_use_authorization"],
            "release_owner",
            "允许使用真实发布制品执行隔离回滚验证；生产回滚需另行授权。",
            ["real_previous_release_artifact", "rollback_scope_approval", "rollback_logs"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "依赖可用的真实上一版本发布制品。",
        "acceptance_criteria": [
            "存在真实上一版本发布制品，并验证其资产指纹。",
            "在隔离环境中完成部署、回滚、恢复和服务冒烟，记录命令、日志和最终指纹。",
            "只有真实回滚执行记录通过时才允许 verified_rollback=true；方案不能代替验证。",
        ],
        "evidence_required": [
            "real_previous_release_artifact_fingerprint",
            "controlled_rollback_transcript",
            "post_rollback_asset_and_service_verification",
        ],
        "next_action": "在发布治理专项准备真实上一版本制品和隔离回滚验证方案，不执行生产回滚。",
        "cannot_resolve_reason": "当前缺少真实上一版本发布制品，且本阶段禁止执行真实生产回滚。",
    },
    "WP6_5-BLK-017": {
        "owner_work_package": "WP6.6.4",
        "related_work_packages": ["WP6.6.5", "release_governance_special"],
        "blocker_category": "data_authorization",
        "affected_profile": ["chat", "full_demo", "project_models"],
        "root_cause": "Materials Project、JARVIS 和 Starrydata2 的生产访问批准、服务暴露审查和署名条件尚未完成。",
        "root_cause_status": "confirmed_missing_evidence",
        "normalized_status": "external_dependency",
        "resolution_method": (
            "逐源核对许可证、版本和组件权利，保持缺失项 pending_review；"
            "生产使用必须取得包含 approver、timestamp、scope、evidence_id 的正式 service_exposure_approval。"
        ),
        "required_authorization": _auth(
            True,
            ["data_production_use_approval", "service_exposure_approval"],
            "data_owner_and_release_approver",
            "批准三个数据源的内部生产使用及对外服务暴露范围。",
            ["license_or_terms_evidence", "service_exposure_approval_record"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "依赖三个数据源的正式条款证据和项目侧生产授权。",
        "acceptance_criteria": [
            "Materials Project、JARVIS、Starrydata2 均有官方来源、版本和许可证/使用条款证据。",
            "JARVIS 子资源和 Starrydata2 图片/标注权利分开记录，不把单一许可自动扩展到所有组件。",
            "生产权限与训练、评估、再分发、外部暴露权限分开判断；证据不足保持 pending_review/unknown。",
            "未取得完整 service_exposure_approval 前保持 local_only，且不以配置布尔值代替授权。",
        ],
        "evidence_required": [
            "source_version_and_license_evidence",
            "component_level_rights_matrix",
            "service_exposure_approval_with_approver_timestamp_scope_evidence_id",
        ],
        "next_action": "在 WP6.6.4 继续核对三源权利边界并收集正式授权，不提高访问等级。",
        "cannot_resolve_reason": "需要外部数据许可和正式生产授权，审计报告不能替代服务暴露批准。",
    },
    "WP6_5-BLK-018": {
        "owner_work_package": "release_governance_special",
        "related_work_packages": ["WP6.6.4", "WP6.6.5", "subsequent_release_stage"],
        "blocker_category": "third_party_license_notices",
        "affected_profile": ["chat", "full_demo", "project_models"],
        "root_cause": "第三方许可证、llama-server 依赖声明、LGPL 源码/再链接说明和固定版本清单尚未形成完整发布包。",
        "root_cause_status": "confirmed_missing_evidence",
        "normalized_status": "external_dependency",
        "resolution_method": (
            "生成固定版本第三方清单，逐项保存许可证原文、版权/NOTICE、源码提供或再链接说明和摘要，"
            "随发布制品分发并完成许可审核。"
        ),
        "required_authorization": _auth(
            True,
            ["third_party_license_review_approval"],
            "legal_or_release_owner",
            "批准第三方许可证、NOTICE 和 LGPL 源码/再链接材料随发布包分发。",
            ["third_party_license_bundle", "legal_review_record"],
        ),
        "external_dependency": True,
        "external_dependency_detail": "需要上游许可证文本、依赖声明和对应源码可用性证据。",
        "acceptance_criteria": [
            "固定版本清单覆盖 MatCurvs、PaddleOCR、Plottracer、RapidOCR、llama-server 及其动态库依赖。",
            "每个组件包含许可证原文、版权/NOTICE、再分发条件和必要的源码/再链接说明。",
            "第三方声明包计算 SHA-256 并绑定到发布制品；未经审核的许可证不得标为已满足。",
        ],
        "evidence_required": [
            "fixed_version_third_party_inventory",
            "license_texts_and_notices",
            "lgpl_source_or_relink_instructions",
            "hashed_third_party_notice_bundle",
        ],
        "next_action": "在发布治理专项补齐第三方许可证与 NOTICE 包，并提交许可审核。",
        "cannot_resolve_reason": "需要上游许可证、依赖声明和法务/发布审核，WP6.6.0 只读且不制作发布包。",
    },
}


class Stage20WP6_6BaselineError(RuntimeError):
    """Raised when the WP6.6.0 baseline cannot be safely produced."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(payload: Mapping[str, Any], *, exclude: str | None = None) -> str:
    filtered = {key: value for key, value in payload.items() if key != exclude}
    encoded = json.dumps(
        filtered,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _project_relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _resolve_output_path(root: Path, value: str | Path | None, default: Path) -> Path:
    raw = Path(value) if value is not None else default
    candidate = raw.expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise Stage20WP6_6BaselineError("output_path_outside_project") from exc
    if resolved == root.resolve():
        raise Stage20WP6_6BaselineError("output_path_is_project_root")
    return resolved


def _ref_path(ref: str) -> Path:
    return Path(ref.split("#", 1)[0])


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6_6BaselineError(f"{label}_invalid:{type(exc).__name__}") from exc
    if not isinstance(payload, dict):
        raise Stage20WP6_6BaselineError(f"{label}_not_object")
    return payload


def _read_required(root: Path, relative: Path, *, label: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        raise Stage20WP6_6BaselineError(f"{label}_missing:{relative.as_posix()}")
    return _read_json(path, label=label)


def _require_file(root: Path, relative: Path, *, label: str) -> Path:
    path = root / relative
    if not path.is_file():
        raise Stage20WP6_6BaselineError(f"{label}_missing:{relative.as_posix()}")
    try:
        path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise Stage20WP6_6BaselineError(f"{label}_unreadable:{type(exc).__name__}") from exc
    return path


def _source_digest(root: Path, relative: str) -> dict[str, Any]:
    path = root / _ref_path(relative)
    if not path.is_file():
        return {
            "path": relative,
            "exists": False,
            "bytes": None,
            "sha256": None,
        }
    return {
        "path": relative,
        "exists": True,
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _as_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item.strip()]


def _source_ref_verification(root: Path, refs: Sequence[str]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for ref in refs:
        path = root / _ref_path(ref)
        results.append(
            {
                "source_ref": ref,
                "exists": path.is_file(),
                "sha256": _sha256_file(path) if path.is_file() else None,
            }
        )
    return results


def _mapping_for_blocker(
    root: Path,
    blocker: Mapping[str, Any],
) -> dict[str, Any]:
    blocker_id = str(blocker.get("blocker_id") or "")
    raw_refs = _as_string_list(blocker.get("source_refs"))
    spec = MAPPING_SPECS.get(blocker_id)
    if spec is None:
        return {
            "blocker_id": blocker_id,
            "title": blocker.get("title"),
            "original_status": blocker.get("current_status"),
            "current_status": blocker.get("current_status"),
            "normalized_status": "open",
            "priority": blocker.get("priority"),
            "risk_level": blocker.get("risk_level"),
            "estimated_risk": blocker.get("risk_level"),
            "responsibility_category": blocker.get("responsibility_category"),
            "blocks_formal_release": blocker.get("blocks_formal_release"),
            "blocks_core_agent_platform_delivery": blocker.get(
                "blocks_core_agent_platform_delivery"
            ),
            "mandatory_id": blocker.get("mandatory_id"),
            "affected_asset": _as_string_list(blocker.get("asset_or_capability")),
            "affected_profile": [],
            "source_refs": raw_refs,
            "source_ref_verification": _source_ref_verification(root, raw_refs),
            "blocker_category": "unmapped",
            "root_cause": "source_blocker_has_no_mapping_spec",
            "root_cause_status": "source_unresolved",
            "resolution_method": "",
            "required_authorization": _auth(
                False,
                [],
                "unassigned",
                "mapping_spec_missing",
                [],
            ),
            "external_dependency": False,
            "external_dependency_detail": "mapping_spec_missing",
            "acceptance_criteria": [],
            "evidence_required": [],
            "next_action": "补充该阻断的基线映射后重新生成。",
            "cannot_resolve_reason": "mapping_spec_missing",
            "owner_work_package": "unmapped",
            "related_work_packages": [],
            "source_blocker": dict(blocker),
        }

    return {
        "blocker_id": blocker_id,
        "title": blocker.get("title"),
        "original_status": blocker.get("current_status"),
        "current_status": blocker.get("current_status"),
        "normalized_status": spec["normalized_status"],
        "priority": blocker.get("priority"),
        "risk_level": blocker.get("risk_level"),
        "estimated_risk": blocker.get("risk_level"),
        "responsibility_category": blocker.get("responsibility_category"),
        "blocks_formal_release": blocker.get("blocks_formal_release"),
        "blocks_core_agent_platform_delivery": blocker.get(
            "blocks_core_agent_platform_delivery"
        ),
        "mandatory_id": blocker.get("mandatory_id"),
        "affected_asset": _as_string_list(blocker.get("asset_or_capability")),
        "affected_profile": list(spec["affected_profile"]),
        "source_refs": raw_refs,
        "source_ref_verification": _source_ref_verification(root, raw_refs),
        "blocker_category": spec["blocker_category"],
        "root_cause": spec["root_cause"],
        "root_cause_status": spec["root_cause_status"],
        "resolution_method": spec["resolution_method"],
        "required_authorization": dict(spec["required_authorization"]),
        "external_dependency": spec["external_dependency"],
        "external_dependency_detail": spec["external_dependency_detail"],
        "acceptance_criteria": list(spec["acceptance_criteria"]),
        "evidence_required": list(spec["evidence_required"]),
        "next_action": spec["next_action"],
        "cannot_resolve_reason": spec["cannot_resolve_reason"],
        "owner_work_package": spec["owner_work_package"],
        "related_work_packages": list(spec["related_work_packages"]),
        "source_blocker": dict(blocker),
    }


def _count_reconciliation(
    root: Path,
    *,
    reference_count: int,
) -> dict[str, Any]:
    observations: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    for relative in COUNT_SOURCE_RELS:
        path = root / relative
        if not path.is_file():
            observations.append(
                {
                    "path": relative.as_posix(),
                    "observed": None,
                    "status": "missing_source",
                }
            )
            differences.append(
                {
                    "path": relative.as_posix(),
                    "observed": None,
                    "reference": reference_count,
                    "resolution": "reported_not_rewritten",
                }
            )
            continue
        payload = _read_json(path, label="count_source")
        summary = payload.get("summary")
        observed = summary.get("blocker_count") if isinstance(summary, dict) else None
        if not isinstance(observed, int):
            continue
        observations.append(
            {
                "path": relative.as_posix(),
                "field": "summary.blocker_count",
                "observed": observed,
                "status": "consistent" if observed == reference_count else "different",
            }
        )
        if observed != reference_count:
            differences.append(
                {
                    "path": relative.as_posix(),
                    "field": "summary.blocker_count",
                    "observed": observed,
                    "reference": reference_count,
                    "resolution": "reported_not_rewritten",
                }
            )
    return {
        "reference_path": WP6_5_BLOCKER_MATRIX_REL.as_posix(),
        "reference_blocker_count": reference_count,
        "observations": observations,
        "differences": differences,
        "consistent": not differences,
    }


def _work_package_groups(
    mappings: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for work_package, descriptor in WORK_PACKAGE_CATALOG.items():
        owner_ids = [
            str(item["blocker_id"])
            for item in mappings
            if item.get("owner_work_package") == work_package
        ]
        related_ids = [
            str(item["blocker_id"])
            for item in mappings
            if work_package in (item.get("related_work_packages") or [])
        ]
        groups[work_package] = {
            "name": descriptor["name"],
            "scope": descriptor["scope"],
            "authorization_boundary": descriptor["authorization_boundary"],
            "exit_criteria": list(descriptor["exit_criteria"]),
            "owner_blocker_ids": owner_ids,
            "related_blocker_ids": related_ids,
        }
    return groups


def _execution_dependencies() -> list[dict[str, Any]]:
    return [
        {
            "dependency_id": "DEP-ENV-AUTH",
            "from": "user_authorization",
            "to": ["WP6.6.1", "WP6.6.2"],
            "type": "hard_gate",
            "description": "创建隔离环境、安装依赖或修改共享环境前必须获得明确授权。",
        },
        {
            "dependency_id": "DEP-GPU-AUTH",
            "from": "user_authorization",
            "to": ["WP6.6.3"],
            "type": "hard_gate",
            "description": "GPU 完整性复验和实际模型推理必须获得单独授权，且不得影响生产服务。",
        },
        {
            "dependency_id": "DEP-MODEL-PATH",
            "from": "release_governance_special",
            "to": ["WP6.6.3", "WP6.6.5"],
            "type": "evidence_dependency",
            "description": "模型规范路径和目录摘要是发布绑定和受控推理的可靠性输入。",
        },
        {
            "dependency_id": "DEP-REBUILD-BEFORE-GPU",
            "from": "WP6.6.2",
            "to": ["WP6.6.3"],
            "type": "evidence_dependency",
            "description": "GPU/模型推理验收应引用已验证的环境闭包和隔离重建结果。",
        },
        {
            "dependency_id": "DEP-DATA-AUTH",
            "from": "external_license_and_service_exposure_approval",
            "to": ["WP6.6.4", "WP6.6.5"],
            "type": "external_authorization",
            "description": "MP、JARVIS、Starrydata2 的生产使用必须取得正式授权；未获批保持 local_only。",
        },
        {
            "dependency_id": "DEP-HUMAN-HOLDOUT",
            "from": "external_authorized_data_and_annotators",
            "to": ["WP6.6.4", "WP6.6.5"],
            "type": "external_dependency",
            "description": "独立人工真值 Holdout 需要授权数据和独立标注人员；本轮只允许制定方案。",
        },
        {
            "dependency_id": "DEP-FORMAL-RELEASE",
            "from": "WP6.6.5",
            "to": ["subsequent_release_stage"],
            "type": "release_gate",
            "description": "只有 WP6.6 证据复核完成、全部强制门禁满足并获授权后，后续阶段才能创建正式 Release Manifest。",
        },
    ]


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise Stage20WP6_6BaselineError(f"write_failed:{path.name}") from exc


def _render_markdown(
    baseline: Mapping[str, Any],
    mapping_payload: Mapping[str, Any],
) -> str:
    summary = baseline["baseline_summary"]
    mappings = mapping_payload["mappings"]
    validation = baseline["validation_results"]
    lines: list[str] = [
        "# Stage 20 WP6.6.0：阻断项分解与执行基线",
        "",
        f"- 生成时间：`{baseline['generated_at']}`",
        f"- 状态：`{baseline['status']}`；`ok={str(baseline['ok']).lower()}`；`wp6_6_0_baseline_complete={str(baseline['wp6_6_0_baseline_complete']).lower()}`。",
        "- 发布状态：`release_ready=false`；`formal_release_manifest_created=false`；未进入 WP6.6.1 或 WP7。",
        "- 审计范围：只读提取 WP6.5 的 18 项阻断，核对数量与来源，映射责任工作包、授权要求和验收条件。",
        "- 历史 `WP6_6_FINAL_CLOSEOUT` 系列文件仅作为历史记录保留，不作为本轮 WP6.6.0–WP6.6.5 的完成证据。",
        "",
        "## 1. 基线统计",
        "",
        f"- 阻断总数：`{summary['blocker_count']}`，ID 唯一：`{str(summary['blocker_ids_unique']).lower()}`。",
        f"- 正式发布阻断：`{summary['formal_release_blocking_count']}`。",
        f"- 核心 Agent 阻断：`{summary['core_agent_blocking_count']}`。",
        f"- 强制保留阻断：`{summary['mandatory_blocker_count']}`。",
        f"- 原始状态分布：`{json.dumps(summary['original_status_counts'], ensure_ascii=False, sort_keys=True)}`。",
        f"- 规范化执行状态：`{json.dumps(summary['normalized_status_counts'], ensure_ascii=False, sort_keys=True)}`。",
        f"- 来源文件：`{summary['source_file_count']}`；来源缺失阻断：`{summary['source_unresolved_count']}`。",
        "",
        "## 2. 来源一致性",
        "",
        f"- 计数观测一致：`{str(baseline['source_count_reconciliation']['consistent']).lower()}`。",
        f"- 差异数：`{len(baseline['source_count_reconciliation']['differences'])}`。",
        f"- 原始阻断记录保留：`true`；每条映射保留完整 `source_blocker`。",
        "",
        "| 来源 | `summary.blocker_count` | 状态 |",
        "| --- | ---: | --- |",
    ]
    for item in baseline["source_count_reconciliation"]["observations"]:
        observed = item.get("observed")
        lines.append(
            f"| `{item['path']}` | {observed if observed is not None else '—'} | `{item['status']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. 18 项阻断映射",
            "",
            "| 阻断 ID | 原始状态 | 规范化状态 | 风险 | 责任工作包 | 强制 | 摘要 |",
            "| --- | --- | --- | --- | --- | :---: | --- |",
        ]
    )
    for item in mappings:
        mandatory = "是" if item.get("mandatory_id") else "否"
        title = str(item["title"]).replace("|", "\\|")
        lines.append(
            f"| `{item['blocker_id']}` | `{item['current_status']}` | "
            f"`{item['normalized_status']}` | `{item['estimated_risk']}` | "
            f"`{item['owner_work_package']}` | {mandatory} | {title} |"
        )

    lines.extend(
        [
            "",
            "## 4. 七项强制保留阻断",
            "",
            "| 强制 ID | 对应阻断 | 状态 | 责任工作包 | 来源 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for item in baseline["mandatory_blockers"]:
        lines.append(
            f"| `{item['mandatory_id']}` | `{item['mapped_blocker_id']}` | "
            f"`{item['current_status']}` | `{item['owner_work_package']}` | "
            f"`{item['source_ref']}` |"
        )

    lines.extend(
        [
            "",
            "## 5. 工作包责任与授权",
            "",
            "| 工作包 | 名称 | 主责阻断数 | 关联阻断数 | 授权边界 |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for package, group in baseline["work_package_mapping"].items():
        lines.append(
            f"| `{package}` | {group['name']} | {len(group['owner_blocker_ids'])} | "
            f"{len(group['related_blocker_ids'])} | {group['authorization_boundary']} |"
        )

    lines.extend(
        [
            "",
            "## 6. 验收与授权要点",
            "",
        ]
    )
    for item in mappings:
        auth = item["required_authorization"]
        auth_text = "需要授权" if auth.get("required") else (
            "启用前需要授权" if auth.get("conditional") else "不需要外部授权"
        )
        criteria = item["acceptance_criteria"]
        lines.append(
            f"### {item['blocker_id']}：{item['title']}"
        )
        lines.append("")
        lines.append(f"- 责任工作包：`{item['owner_work_package']}`；授权：{auth_text}。")
        lines.append(f"- 根因状态：`{item['root_cause_status']}`；外部依赖：`{str(item['external_dependency']).lower()}`。")
        for criterion in criteria:
            lines.append(f"- 验收：{criterion}")
        lines.append("")

    lines.extend(
        [
            "## 7. 校验结果",
            "",
            f"- 校验通过：`{str(validation['ok']).lower()}`；失败项：`{len(validation['failed_checks'])}`。",
        ]
    )
    for check, passed in validation["checks"].items():
        lines.append(f"- `{check}`：`{str(passed).lower()}`")

    lines.extend(
        [
            "",
            "## 8. 未解决项与下一阶段边界",
            "",
            f"- 当前未解决阻断：`{len(baseline['unresolved_items'])}`；WP6.6.0 未关闭任何阻断。",
            "- 下一步仅等待人工确认 WP6.6.0 基线；不得自动进入 WP6.6.1。",
            "- WP6.6.1 默认只读；修改共享 Agent CUDA 环境或创建隔离环境前必须取得明确授权。",
            "- 本阶段未修改环境、模型、数据、Holdout、生产配置或服务，未创建 Release Manifest，未执行 Git 操作。",
            "",
        ]
    )
    return "\n".join(lines)


def run_stage20_wp6_6_baseline(
    project_root: Path,
    *,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = project_root.expanduser().resolve()
    detail_dir = _resolve_output_path(
        root,
        output_dir,
        DEFAULT_OUTPUT_DIR_REL,
    )
    report_path = _resolve_output_path(
        root,
        markdown_path,
        DEFAULT_MARKDOWN_REL,
    )
    baseline_path = detail_dir / BASELINE_NAME
    mapping_path = detail_dir / MAPPING_NAME
    output_paths = (baseline_path, mapping_path, report_path)

    historical_paths = [root / path for path in HISTORICAL_CLOSEOUT_ROLES]
    protected_inputs = [root / path for path in PRIMARY_SOURCE_RELS] + historical_paths
    resolved_protected = {path.resolve() for path in protected_inputs if path.exists()}
    for output_path in output_paths:
        if output_path.resolve() in resolved_protected:
            raise Stage20WP6_6BaselineError("output_path_collides_with_input")

    existing_outputs = [path for path in output_paths if path.exists()]
    if existing_outputs and not overwrite:
        raise Stage20WP6_6BaselineError("report_files_exist")

    historical_before = {
        _project_relative(root, path): _sha256_file(path)
        for path in historical_paths
        if path.is_file()
    }

    wp6_5_matrix = _read_required(
        root,
        WP6_5_BLOCKER_MATRIX_REL,
        label="wp6_5_blocker_matrix",
    )
    wp6_5_acceptance = _read_required(
        root,
        WP6_5_ACCEPTANCE_REL,
        label="wp6_5_acceptance",
    )
    _require_file(root, WP6_5_REPORT_REL, label="wp6_5_report")
    _read_required(root, WP6_5_INVENTORY_REL, label="wp6_5_inventory")
    _read_required(root, WP6_5_PROFILE_DELTA_REL, label="wp6_5_profile_delta")
    _read_required(
        root,
        WP6_5_ASSET_BINDING_PREFLIGHT_REL,
        label="wp6_5_asset_binding_preflight",
    )
    _read_required(
        root,
        WP6_5_RELEASE_CANDIDATE_AUDIT_REL,
        label="wp6_5_release_candidate_audit",
    )
    _require_file(root, WP6_4_5_REPORT_REL, label="wp6_4_5_report")
    _read_required(root, WP6_4_5_ACCEPTANCE_REL, label="wp6_4_5_acceptance")
    _require_file(root, WP6_3_GOVERNANCE_REL, label="wp6_3_governance")
    _read_required(root, WP6_3_ACCEPTANCE_REL, label="wp6_3_acceptance")
    _read_required(root, WP5_SOURCE_RIGHTS_REL, label="wp5_source_rights")
    for relative, role in HISTORICAL_CLOSEOUT_ROLES.items():
        path = root / relative
        if not path.is_file():
            raise Stage20WP6_6BaselineError(f"historical_closeout_missing:{relative}")
        if path.suffix == ".json":
            _read_json(path, label=role)
        else:
            _require_file(root, Path(relative), label=role)

    blockers_raw = wp6_5_matrix.get("blockers")
    if not isinstance(blockers_raw, list) or not all(
        isinstance(item, dict) for item in blockers_raw
    ):
        raise Stage20WP6_6BaselineError("wp6_5_blockers_invalid")
    blockers: list[dict[str, Any]] = [dict(item) for item in blockers_raw]

    blocker_ids = [str(item.get("blocker_id") or "") for item in blockers]
    actual_id_set = set(blocker_ids)
    expected_id_set = set(MAPPING_SPECS)
    mappings = [_mapping_for_blocker(root, blocker) for blocker in blockers]

    formal_count = sum(
        1 for item in blockers if item.get("blocks_formal_release") is True
    )
    core_count = sum(
        1
        for item in blockers
        if item.get("blocks_core_agent_platform_delivery") is True
    )
    status_counts = Counter(str(item.get("current_status")) for item in blockers)
    normalized_status_counts = Counter(
        str(item.get("normalized_status")) for item in mappings
    )
    owner_counts = Counter(
        str(item.get("owner_work_package")) for item in mappings
    )

    mandatory_source = wp6_5_matrix.get("mandatory_preservation")
    if not isinstance(mandatory_source, list):
        mandatory_source = []
    mandatory_ids = [
        str(item.get("mandatory_id"))
        for item in mandatory_source
        if isinstance(item, dict) and item.get("mandatory_id")
    ]
    by_mandatory = {
        str(item.get("mandatory_id")): item
        for item in mappings
        if item.get("mandatory_id")
    }
    mandatory_records: list[dict[str, Any]] = []
    for item in mandatory_source:
        if not isinstance(item, dict):
            continue
        mandatory_id = str(item.get("mandatory_id") or "")
        mapped = by_mandatory.get(mandatory_id)
        mandatory_records.append(
            {
                "mandatory_id": mandatory_id,
                "mapped_blocker_id": mapped.get("blocker_id") if mapped else None,
                "group": item.get("group"),
                "title": item.get("title"),
                "original_status": item.get("status"),
                "current_status": item.get("status"),
                "owner_work_package": (
                    mapped.get("owner_work_package") if mapped else None
                ),
                "mandatory_preserved": bool(
                    item.get("mandatory_preserved") is True and mapped is not None
                ),
                "source_ref": item.get("source_ref"),
                "source_record": dict(item),
            }
        )

    all_refs: set[str] = {path.as_posix() for path in PRIMARY_SOURCE_RELS}
    for blocker in blockers:
        for ref in _as_string_list(blocker.get("source_refs")):
            all_refs.add(ref)
    for item in mandatory_source:
        if isinstance(item, dict) and isinstance(item.get("source_ref"), str):
            all_refs.add(item["source_ref"])
    ordered_refs = sorted(all_refs)
    source_digests = {
        ref: _source_digest(root, ref) for ref in ordered_refs
    }
    missing_source_refs = [
        ref for ref, digest in source_digests.items() if not digest["exists"]
    ]

    count_reconciliation = _count_reconciliation(
        root,
        reference_count=len(blockers),
    )

    work_package_mapping = _work_package_groups(mappings)
    acceptance_criteria = {
        item["blocker_id"]: list(item["acceptance_criteria"])
        for item in mappings
    }
    authorization_requirements = {
        item["blocker_id"]: dict(item["required_authorization"])
        for item in mappings
    }
    execution_dependencies = _execution_dependencies()

    unresolved_items = [
        {
            "blocker_id": item["blocker_id"],
            "title": item["title"],
            "original_status": item["original_status"],
            "normalized_status": item["normalized_status"],
            "owner_work_package": item["owner_work_package"],
            "resolved_in_wp6_6_0": False,
            "reason": item["cannot_resolve_reason"],
            "next_action": item["next_action"],
        }
        for item in mappings
    ]

    missing_in_source = sorted(expected_id_set - actual_id_set)
    unexpected_in_source = sorted(actual_id_set - expected_id_set)
    source_unresolved_ids = [
        item["blocker_id"]
        for item in mappings
        if any(
            not ref.get("exists")
            for ref in item.get("source_ref_verification", [])
        )
    ]

    source_ref_files = {
        item["path"] for item in source_digests.values()
    }
    output_disjoint = all(
        _project_relative(root, output_path) not in source_ref_files
        and output_path.resolve() not in resolved_protected
        for output_path in output_paths
    )

    checks = {
        "blocker_count_is_18": len(blockers) == EXPECTED_BLOCKER_COUNT,
        "blocker_ids_unique": len(blocker_ids) == len(actual_id_set)
        and "" not in actual_id_set,
        "formal_release_blocking_count_is_16": (
            formal_count == EXPECTED_FORMAL_RELEASE_BLOCKER_COUNT
        ),
        "core_agent_blocking_count_is_2": (
            core_count == EXPECTED_CORE_AGENT_BLOCKER_COUNT
        ),
        "mandatory_blocker_count_is_7": (
            len(mandatory_records) == EXPECTED_MANDATORY_BLOCKER_COUNT
        ),
        "mandatory_ids_complete": set(mandatory_ids) == EXPECTED_MANDATORY_IDS,
        "mandatory_blockers_preserved": (
            len(mandatory_records) == EXPECTED_MANDATORY_BLOCKER_COUNT
            and all(item["mandatory_preserved"] for item in mandatory_records)
        ),
        "mapping_specs_exact_cover": actual_id_set == expected_id_set,
        "all_blocker_source_refs_exist": not source_unresolved_ids,
        "source_blocker_count_consistent": count_reconciliation["consistent"],
        "all_blockers_have_owner_work_package": all(
            item.get("owner_work_package")
            and item.get("owner_work_package") != "unmapped"
            for item in mappings
        ),
        "all_blockers_have_acceptance_criteria": all(
            bool(item.get("acceptance_criteria")) for item in mappings
        ),
        "original_blocker_records_preserved": all(
            item.get("source_blocker") == blocker
            for item, blocker in zip(mappings, blockers, strict=True)
        ),
        "authorization_requirements_complete": all(
            isinstance(item.get("required_authorization"), dict)
            and bool(item["required_authorization"].get("approver_role"))
            and bool(item["required_authorization"].get("scope"))
            and bool(item["required_authorization"].get("evidence_required"))
            and (
                not (
                    item["required_authorization"].get("required") is True
                    or item["required_authorization"].get("conditional") is True
                )
                or bool(item["required_authorization"].get("types"))
            )
            for item in mappings
        ),
        "normalized_status_values_valid": all(
            item.get("normalized_status") in ALLOWED_NORMALIZED_STATUSES
            for item in mappings
        ),
        "no_blockers_resolved_in_baseline": all(
            item.get("normalized_status")
            not in {"resolved_pending_verification", "verified_resolved"}
            for item in mappings
        ),
        "historical_closeout_preserved": all(
            (root / relative).is_file()
            and _sha256_file(root / relative) == digest
            for relative, digest in historical_before.items()
        ),
        "output_paths_disjoint_from_inputs": output_disjoint,
        "read_only_boundaries_preserved": all(
            value is False for value in READ_ONLY_BOUNDARIES.values()
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    ok = not failed_checks
    status = (
        "wp6_6_0_baseline_complete"
        if ok
        else "wp6_6_0_baseline_incomplete"
    )

    baseline_summary = {
        "blocker_count": len(blockers),
        "expected_blocker_count": EXPECTED_BLOCKER_COUNT,
        "blocker_ids_unique": checks["blocker_ids_unique"],
        "formal_release_blocking_count": formal_count,
        "expected_formal_release_blocking_count": (
            EXPECTED_FORMAL_RELEASE_BLOCKER_COUNT
        ),
        "core_agent_blocking_count": core_count,
        "expected_core_agent_blocking_count": EXPECTED_CORE_AGENT_BLOCKER_COUNT,
        "mandatory_blocker_count": len(mandatory_records),
        "expected_mandatory_blocker_count": EXPECTED_MANDATORY_BLOCKER_COUNT,
        "original_status_counts": dict(sorted(status_counts.items())),
        "normalized_status_counts": dict(
            sorted(normalized_status_counts.items())
        ),
        "owner_work_package_counts": dict(sorted(owner_counts.items())),
        "source_file_count": len(source_digests),
        "missing_source_ref_count": len(missing_source_refs),
        "source_unresolved_count": len(source_unresolved_ids),
        "unresolved_blocker_count": len(unresolved_items),
        "mapping_missing_in_source_count": len(missing_in_source),
        "mapping_unexpected_in_source_count": len(unexpected_in_source),
    }

    validation_results = {
        "ok": ok,
        "checks": checks,
        "failed_checks": failed_checks,
        "source_count_consistent": count_reconciliation["consistent"],
        "missing_source_refs": missing_source_refs,
        "missing_mapping_ids_in_source": missing_in_source,
        "unexpected_blocker_ids_in_source": unexpected_in_source,
    }

    mapping_payload: dict[str, Any] = {
        "schema_version": MAPPING_SCHEMA,
        "generated_at": _utc_now(),
        "status": status,
        "ok": ok,
        "release_ready": False,
        "formal_release_manifest_created": False,
        "wp6_6_1_started": False,
        "wp7_started": False,
        "source_refs": ordered_refs,
        "source_digests": source_digests,
        "source_count_reconciliation": count_reconciliation,
        "work_package_catalog": WORK_PACKAGE_CATALOG,
        "work_package_mapping": work_package_mapping,
        "mappings": mappings,
        "acceptance_criteria": acceptance_criteria,
        "authorization_requirements": authorization_requirements,
        "execution_dependencies": execution_dependencies,
        "unresolved_items": unresolved_items,
        "validation_results": validation_results,
    }
    mapping_digest = _canonical_json_sha256(mapping_payload)
    mapping_payload["mapping_digest"] = mapping_digest

    baseline_payload: dict[str, Any] = {
        "schema_version": BASELINE_SCHEMA,
        "generated_at": mapping_payload["generated_at"],
        "status": status,
        "ok": ok,
        "wp6_6_0_baseline_complete": ok,
        "release_ready": False,
        "formal_release_manifest_created": False,
        "wp6_6_1_started": False,
        "wp7_started": False,
        "source_refs": ordered_refs,
        "source_digests": source_digests,
        "source_count_reconciliation": count_reconciliation,
        "historical_closeout_records": [
            {
                "path": relative,
                "role": role,
                "exists": (root / relative).is_file(),
                "sha256": (
                    _sha256_file(root / relative)
                    if (root / relative).is_file()
                    else None
                ),
                "used_as_wp6_6_0_completion_evidence": False,
            }
            for relative, role in HISTORICAL_CLOSEOUT_ROLES.items()
        ],
        "baseline_summary": baseline_summary,
        "blockers": blockers,
        "mandatory_blockers": mandatory_records,
        "work_package_mapping": work_package_mapping,
        "acceptance_criteria": acceptance_criteria,
        "authorization_requirements": authorization_requirements,
        "execution_dependencies": execution_dependencies,
        "unresolved_items": unresolved_items,
        "validation_results": validation_results,
        "mapping_ref": {
            "path": _project_relative(root, mapping_path),
            "sha256": mapping_digest,
        },
        "read_only_boundaries": dict(READ_ONLY_BOUNDARIES),
    }
    baseline_digest = _canonical_json_sha256(baseline_payload)
    baseline_payload["baseline_digest"] = baseline_digest

    markdown = _render_markdown(baseline_payload, mapping_payload)

    _atomic_write(mapping_path, _json_text(mapping_payload))
    _atomic_write(baseline_path, _json_text(baseline_payload))
    _atomic_write(report_path, markdown)

    for relative, digest in historical_before.items():
        if _sha256_file(root / relative) != digest:
            raise Stage20WP6_6BaselineError("historical_closeout_modified")

    return {
        "status": status,
        "ok": ok,
        "wp6_6_0_baseline_complete": ok,
        "release_ready": False,
        "formal_release_manifest_created": False,
        "wp6_6_1_started": False,
        "wp7_started": False,
        "baseline_summary": baseline_summary,
        "failed_checks": failed_checks,
        "artifacts": {
            "baseline": _project_relative(root, baseline_path),
            "blocker_mapping": _project_relative(root, mapping_path),
            "markdown_report": _project_relative(root, report_path),
        },
        "baseline_digest": baseline_digest,
        "mapping_digest": mapping_digest,
    }


__all__ = [
    "Stage20WP6_6BaselineError",
    "run_stage20_wp6_6_baseline",
]
