#!/usr/bin/env python3
"""Build the read-only MAT-AI ROADMAP 1.0 Phase 0 baseline package."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/roadmap/phase0"

FILES = {
    "baseline": "MAT_AI_BASELINE_REPORT.md",
    "architecture": "MAT_AI_ARCHITECTURE.md",
    "capabilities": "MAT_AI_CAPABILITY_MATRIX.json",
    "models": "MAT_AI_MODEL_REGISTRY_AUDIT.json",
    "data": "MAT_AI_DATA_SOURCE_MATRIX.json",
    "tech_debt": "MAT_AI_TECH_DEBT.md",
    "roadmap": "MAT_AI_ROADMAP_1.0.md",
    "acceptance": "MAT_AI_ROADMAP_ACCEPTANCE.json",
}
REQUIRED = tuple(FILES.values())
CHECKSUMS = "SHA256SUMS"

SOURCES = (
    ("AGENTS.md", "agent_policy"),
    ("docs/ARCHITECTURE.md", "architecture"),
    ("deploy/model_assets.manifest.json", "model_manifest"),
    ("deploy/mcp_registry.json", "mcp_registry"),
    ("docs/release/stage20/wp6_model_dependencies/wp6_6_2_rebuild_acceptance.json", "wp6_6_2"),
    ("docs/release/stage20/wp6_model_dependencies/wp6_6_3_capability_matrix.json", "wp6_6_3_capabilities"),
    ("docs/release/stage20/wp6_model_dependencies/wp6_6_4_permission_matrix.json", "permission_matrix"),
    ("docs/release/stage20/wp6_model_dependencies/wp6_6_5_acceptance.json", "wp6_6_5"),
    ("docs/release/stage20/data_source_access_matrix.json", "data_access_matrix"),
    ("docs/audit/wp8_batch_acceptance_20261229T094341Z/WP8_FINAL_ACCEPTANCE.json", "wp8"),
    ("docs/audit/wp9_2_reference_benchmark_20261229T103059Z/WP9_2_ACCEPTANCE.json", "wp9_2"),
    ("docs/audit/wp9_2_reference_benchmark_20261229T103059Z/WP9_2_LICENSE_AUDIT.json", "wp9_2_license"),
    ("docs/audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_1_INDEX_BUILD_ACCEPTANCE.json", "wp10_7_1"),
    ("docs/audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json", "wp10_7_5"),
    ("docs/audit/wp10_7_rag_retrieval_20261229T151408Z/WP10_7_MODEL_BINDING_AUDIT.json", "wp10_7_binding"),
    ("docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_5_TRAINING_READINESS.json", "wp10_9_5"),
    ("docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_5_BLOCKER_REGISTER.json", "wp10_9_blockers"),
    ("docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z/WP10_10_ACCEPTANCE.json", "wp10_10"),
    ("docs/audit/wp10_11_bandgap_ablation_generalization_20261230T003649Z/WP10_11_ACCEPTANCE.json", "wp10_11"),
    ("docs/audit/wp10_12_candidate_acceptance_20261230T004432Z/WP10_CANDIDATE_ACCEPTANCE.json", "wp10_12"),
)


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(relative)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {relative}")
    return value


def source_records() -> list[dict[str, Any]]:
    records = []
    for relative, role in SOURCES:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required evidence missing: {relative}")
        records.append(
            {
                "path": relative,
                "role": role,
                "exists": True,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return records


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
    ).strip()


def repo_snapshot() -> dict[str, Any]:
    entries = git("status", "--short").splitlines()
    return {
        "branch": git("branch", "--show-current"),
        "head": git("rev-parse", "HEAD"),
        "head_short": git("rev-parse", "--short=8", "HEAD"),
        "worktree_dirty": bool(entries),
        "status_entry_count": len(entries),
        "modified_or_deleted_entry_count": sum(not x.startswith("??") for x in entries),
        "untracked_entry_count": sum(x.startswith("??") for x in entries),
        "git_write_operations_performed_by_phase0": False,
    }


def inventory() -> dict[str, int]:
    tests = sorted((ROOT / "agent/tests").glob("test_*.py"))
    pattern = re.compile(r"^\s*(?:async\s+)?def\s+test_", re.MULTILINE)
    return {
        "test_file_count": len(tests),
        "test_function_definition_count": sum(
            len(pattern.findall(path.read_text(encoding="utf-8", errors="ignore")))
            for path in tests
        ),
        "api_route_decorator_count": len(
            re.findall(
                r"^@app\.(?:get|post|put|patch|delete)\(",
                (ROOT / "agent/api.py").read_text(encoding="utf-8"),
                re.MULTILINE,
            )
        ),
    }


def ref_by_role(records: list[dict[str, Any]], *roles: str) -> list[str]:
    wanted = set(roles)
    return [item["path"] for item in records if item["role"] in wanted]


def write(relative: str, content: str) -> None:
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def build_capabilities(
    generated_at: str,
    repo: dict[str, Any],
    inv: dict[str, int],
    sources: list[dict[str, Any]],
    mcp: dict[str, Any],
    wp9: dict[str, Any],
    wp10_12: dict[str, Any],
) -> dict[str, Any]:
    servers = [x for x in mcp.get("servers", []) if isinstance(x, dict)]
    tool_count = sum(len(x.get("tools", [])) for x in servers)

    def capability(
        cap_id: str,
        layer: str,
        line: str,
        implementation: str,
        test: str,
        integration: str,
        live: str,
        scientific: str,
        release: str,
        paths: list[str],
        roles: tuple[str, ...],
        limits: list[str],
    ) -> dict[str, Any]:
        return {
            "capability_id": cap_id,
            "layer": layer,
            "roadmap_line": line,
            "implementation_state": implementation,
            "test_state": test,
            "integration_state": integration,
            "live_service_state": live,
            "scientific_state": scientific,
            "release_state": release,
            "code_paths": paths,
            "missing_code_paths": [x for x in paths if not (ROOT / x).exists()],
            "evidence_refs": ref_by_role(sources, *roles),
            "limitations": limits,
        }

    rows = [
        capability("agent.single_orchestrator", "agent_orchestration", "A", "implemented", "partially_verified", "local_limited", "not_verified", "not_applicable", "blocked", ["agent/core.py", "agent/agent_service.py", "agent/orchestration", "agent/planning", "agent/routing", "agent/execution", "agent/verification"], ("architecture", "wp8"), ["Core 与新增 planning/routing/execution/verification 需收敛为单一运行面。", "本轮未启动服务。"]),
        capability("agent.tool_router_mcp", "tools_and_compute", "A", "implemented", "verified_isolated_stdio", "local_limited", "not_verified_http", "not_applicable", "blocked", ["agent/tool_registry.py", "mcp_servers", "deploy/mcp_registry.json"], ("mcp_registry", "wp9_2"), [f"注册基线 {len(servers)} Server / {tool_count} Tool；HTTP MCP 仍 requires_live_service。"]),
        capability("agent.job_lifecycle", "agent_orchestration", "A", "implemented", "verified_historical_local", "local_limited", "not_verified", "not_applicable", "blocked", ["agent/job_store.py", "agent/job_runner.py", "agent/worker.py", "agent/service_queue.py"], ("architecture", "wp8"), ["12/12 故障场景为隔离验证，不代表在线栈已验收。"]),
        capability("agent.trace", "agent_orchestration", "A", "implemented", "verified_historical_local", "local_limited", "not_verified", "not_applicable", "blocked", ["agent/trace_store.py", "agent/api.py"], ("architecture", "wp8", "wp9_2"), ["独立 MCP 调用仍缺统一 trace_id。"]),
        capability("agent.artifacts_review_revision", "agent_orchestration", "A", "implemented", "verified_historical_local", "local_limited", "not_verified", "not_applicable", "blocked", ["agent/artifacts.py", "agent/review_store.py", "agent/review_revision.py"], ("architecture", "wp8"), ["不可变 Revision 已实现；缺在线人类审核输入和浏览器验证。"]),
        capability("agent.quality_contract_verifier", "governance_and_verification", "A", "implemented", "verified_historical_local", "local_limited", "not_verified", "not_applicable", "blocked", ["agent/quality_contract.py", "agent/verification"], ("architecture", "wp8"), ["质量状态不能替代科学正确性。"]),
        capability("workbench.research_workbench", "user_interaction", "A/B/E", "implemented", "verified_historical_local", "local_limited", "not_verified_browser", "not_applicable", "blocked", ["agent/api.py", "agent/workbench.py", "web/studio.html"], ("wp8",), ["只读聚合接口存在；未做 live browser E2E。"]),
        capability("workflow.d01_paper_to_knowledge", "scientific_workflows", "B", "implemented_limited_demo", "verified_historical_local", "local_real_limited", "not_verified", "not_verified", "blocked", ["agent/paper_processor.py", "agent/recipe_extractor.py", "mcp_servers/document_tool.py"], ("wp8",), ["真实 13 页 PDF 链路可用；配方草稿仍需复核。"]),
        capability("workflow.d02_graph_curve_matcurvs", "scientific_workflows", "B/D", "partial", "verified_historical_local", "local_real_limited", "not_verified", "not_verified", "blocked", ["agent/chart_analyzer.py", "matcurvs_patch", "mcp_servers/matcurvs_tool.py"], ("wp8", "wp9_2"), ["D02 为 degraded、pixel 坐标空间；无独立图像级真值，MatCurvs 保持 Partial。"]),
        capability("workflow.d03_materials_property_structure", "scientific_workflows", "B/C", "implemented_with_access_blocks", "verified_historical_local", "local_audit_only", "not_verified", "not_verified", "blocked", ["agent/materials_data_route.py", "materials_data_service", "mcp_servers/property.py"], ("wp8", "data_access_matrix"), ["外部来源仅 local_audit；没有已批准生产数据源。"]),
        capability("workflow.d04_experiment_electrochem", "scientific_workflows", "B", "implemented_limited_demo", "verified_historical_local", "local_temporary_state", "not_verified", "not_verified", "blocked", ["agent/electrochem_metrics.py", "mcp_servers/eln.py"], ("wp8",), ["使用合成输入和隔离 ELN；缺真实实验数据。"]),
        capability("rag.retrieval", "models", "D", "candidate_not_promoted", "verified_offline", "isolated_offline_only", "not_verified", "not_verified", "blocked", ["agent/semantic_retrieval.py", "agent/retriever.py", "scripts/build_semantic_index.py"], ("wp10_7_1", "wp10_7_5", "wp10_7_binding"), ["隔离修复索引通过；生产索引未变；无人工 Relevance Gold，候选未晋级。"]),
        capability("model.bandgap", "models", "D", "baseline_retained", "verified_audit", "local_guard_verified", "not_verified", "not_verified", "blocked", ["agent/featurize.py", "mcp_servers/property.py", "scripts/train_bandgap.py"], ("wp10_9_5", "wp10_10", "wp10_12"), ["历史指标仅作诊断；training_authorized=false，G9=false，candidate_promoted=false。"]),
        capability("model.mlip", "models", "D", "blocked", "contract_only", "blocked", "not_verified", "not_verified", "blocked", ["mcp_servers/materials_calc.py"], ("wp8",), ["权重存在；MACE 依赖、登记、来源、许可和隔离授权未闭合。"]),
        capability("model.registry_and_runtime_serving", "models", "D", "implemented", "verified_historical_isolated", "local_limited", "not_verified", "not_verified", "blocked", ["deploy/model_assets.manifest.json", "matcurvs_patch/runtime/model_registry.py", "matcurvs_patch/runtime/model_bindings.py", "matcurvs_patch/runtime/model_runtime.py", "matcurvs_patch/runtime/model_serving.py"], ("model_manifest", "wp6_6_3_capabilities", "wp10_7_binding"), ["已有运行注册、绑定与降级基础；准入状态仍分散，RAG 路径与配置根目录不一致，MLIP 未登记。"]),
        capability("data.governance_unified_registry", "data_and_knowledge", "C", "partial", "partially_verified", "local_audit_only", "not_verified", "not_applicable", "blocked", ["materials_data_service", "matcurvs_patch/data_governance", "agent/training_data_gate.py"], ("permission_matrix", "data_access_matrix"), ["已有组件级策略、切分与资产注册工具；缺跨项目统一 Material/Structure/Paper/Figure/Panel/Curve Registry 契约。"]),
        capability("scientific.validation_benchmark", "governance_and_verification", "D", "benchmark_built_not_evaluated", "benchmark_self_check_passed", "isolated_offline_only", "not_verified", "not_verified", "blocked", ["agent/matcurvs_eval_gate.py", "matcurvs_patch/model_optimization/reference_benchmarks.py", "matcurvs_patch/model_optimization/metrics.py"], ("wp9_2",), ["Synthetic 45、External 48、Real-world 0；G7=false；基准建设不等于科学验证完成。"]),
        capability("runtime.environment_gpu", "platform_engineering", "E", "implemented_verified_historical", "verified_isolated_rebuild", "isolated_rebuild", "not_reverified_now", "not_applicable", "blocked", ["deploy/environments", "deploy/requirements-agent-cpu.lock.txt", "deploy/requirements-agent-cu124.lock.txt", "deploy/requirements-paddle.lock.txt", "deploy/requirements-plottracer.lock.txt"], ("wp6_6_2",), ["历史四 profile 重建与 GPU 有限完整性通过；不等于 live 或科学验证。"]),
        capability("release.governance", "governance_and_verification", "E", "not_release_ready", "audited", "isolated_design_only", "not_verified", "not_verified", "blocked", ["scripts/release_security_check.py", "docs/release/stage20"], ("wp6_6_5", "wp10_12"), ["仍有正式发布阻断；无 Release Manifest 和真实生产回滚。"]),
    ]
    return {
        "schema_version": "mat-ai/roadmap-phase0-capability-matrix/v1",
        "generated_at": generated_at,
        "roadmap_version": "1.0",
        "scope": "Implementation/test/integration/live/scientific/release states kept separate",
        "repository_snapshot": repo,
        "inventory": {
            **inv,
            "mcp_server_count": len(servers),
            "mcp_tool_count": tool_count,
        },
        "capabilities": rows,
        "summary": {
            "capability_count": len(rows),
            "missing_code_paths": sum(len(x["missing_code_paths"]) for x in rows),
            "g7_ready": wp9.get("g7", {}).get("g7_ready") is True,
            "g9_candidate_acceptance_passed": wp10_12.get("g9_candidate_acceptance_passed") is True,
            "wp11_release_candidate_allowed": wp10_12.get("wp11_release_candidate_allowed") is True,
            "release_ready": False,
        },
        "source_refs": sources,
    }


def build_models(
    generated_at: str,
    sources: list[dict[str, Any]],
    manifest: dict[str, Any],
    capability_matrix: dict[str, Any],
    binding: dict[str, Any],
    wp8: dict[str, Any],
) -> dict[str, Any]:
    historical = {
        x.get("asset_id"): x for x in capability_matrix.get("capabilities", []) if isinstance(x, dict)
    }
    binding_by_id = {x.get("asset_id"): x for x in binding.get("assets", []) if isinstance(x, dict)}
    assets = []
    for raw in manifest.get("assets", []):
        asset_id = raw.get("id")
        paths = [str(x) for x in raw.get("paths", [])]
        resolved = next((x for x in paths if (ROOT / x).exists()), None)
        rag = binding_by_id.get(asset_id)
        if rag:
            runtime_status = "runtime_binding_and_offline_inference_verified"
            runtime_roles = ("wp10_7_binding", "wp10_7_5")
        elif asset_id == "band-gap-rf-metadata":
            runtime_status = "metadata_asset"
            runtime_roles = ("wp10_12",)
        else:
            runtime_status = historical.get(asset_id, {}).get("status", "not_recorded")
            runtime_roles = ("wp6_6_3_capabilities",)
        license_info = raw.get("license", {}) if isinstance(raw.get("license"), dict) else {}
        assets.append(
            {
                "asset_id": asset_id,
                "role": raw.get("role"),
                "source": raw.get("source"),
                "manifest_paths": paths,
                "resolved_manifest_path": resolved,
                "manifest_relative_path_present": resolved is not None,
                "manifest_sha256": raw.get("sha256"),
                "license_spdx": license_info.get("spdx", "UNVERIFIED"),
                "license_verification": license_info.get("verification"),
                "release_license_approved": False,
                "historical_runtime_status": historical.get(asset_id, {}).get("status", "not_recorded"),
                "latest_runtime_status": runtime_status,
                "runtime_evidence_refs": ref_by_role(sources, *runtime_roles),
                "rag_binding_verified": bool(rag and rag.get("ready") and rag.get("hash_matches")),
                "rag_weight_sha256": rag.get("weight_sha256") if rag else None,
                "scientifically_verified": False,
                "candidate_accepted": False,
                "production_approved": False,
            }
        )
    mlip_path = ROOT / "models/mlip/mace-mp-0b3-medium.model"
    mlip_sha = sha256(mlip_path) if mlip_path.is_file() else None
    wp8_4 = wp8.get("stage_results", {}).get("WP8.4", {})
    mlip = {
        "asset_id": "mlip-mace-mp-0b3-medium",
        "manifest_registered": False,
        "path": "models/mlip/mace-mp-0b3-medium.model",
        "exists": mlip_path.is_file(),
        "bytes": mlip_path.stat().st_size if mlip_path.is_file() else None,
        "sha256": mlip_sha,
        "sha256_matches_wp8_4": mlip_sha == "2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012",
        "status": wp8_4.get("status", "blocked"),
        "blocked_reasons": wp8_4.get("blocked_reasons", []),
        "scientifically_verified": False,
        "production_approved": False,
    }
    return {
        "schema_version": "mat-ai/roadmap-phase0-model-registry-audit/v1",
        "generated_at": generated_at,
        "roadmap_version": "1.0",
        "scope": "Read-only model inventory; no model execution, training or promotion",
        "policy": {
            "source_code_license_does_not_cover_weights": True,
            "unknown_license_is_fail_closed": True,
            "runtime_success_is_not_scientific_validation": True,
            "registration_is_not_production_approval": True,
        },
        "registered_asset_count": len(assets),
        "manifest_relative_path_present_count": sum(x["manifest_relative_path_present"] for x in assets),
        "rag_binding_verified_count": sum(x["rag_binding_verified"] for x in assets),
        "registered_assets": assets,
        "unregistered_observed_asset_count": 1,
        "unregistered_observed_assets": [mlip],
        "global_admission_state": {
            "scientifically_verified_model_count": 0,
            "candidate_accepted_model_count": 0,
            "production_approved_model_count": 0,
            "bandgap_decision": "retain_baseline",
            "bandgap_training_authorized": False,
            "g7_ready": False,
            "g9_candidate_acceptance_passed": False,
            "wp11_release_candidate_allowed": False,
            "release_ready": False,
        },
        "known_discrepancies": [
            {
                "topic": "RAG asset availability",
                "earlier": "WP6.6.3 and WP8.0 recorded two RAG assets as optional_missing.",
                "later": "WP10.7 bound and hash-verified both external model weights and performed local inference.",
                "resolution": "Keep both facts: manifest-relative paths do not resolve, while later external-root binding was verified. Neither grants production promotion.",
            },
            {
                "topic": "BandGap historical metrics",
                "earlier": "Historical RF metrics remain reproducible.",
                "later": "WP10.9-WP10.12 found chemical-system overlap in the old split and no independent evaluation set.",
                "resolution": "Treat metrics as historical diagnostics only; retain baseline and block training/promotion.",
            },
        ],
        "source_refs": [x for x in sources if x["role"] in {"model_manifest", "wp6_6_3_capabilities", "wp10_7_binding", "wp10_12", "wp8"}],
    }


def build_data(generated_at: str, sources: list[dict[str, Any]], permission: dict[str, Any]) -> dict[str, Any]:
    subjects = {x.get("subject_id"): x for x in permission.get("subjects", []) if isinstance(x, dict)}

    def source(sid: str, subject_id: str, components: list[dict[str, Any]]) -> dict[str, Any]:
        item = subjects.get(subject_id, {})
        return {
            "source_id": sid,
            "subject_id": subject_id,
            "assessment_status": "assessed_fail_closed" if item else "not_assessed_fail_closed",
            "access_levels": item.get("access_levels", {}),
            "permissions": item.get("permissions", {}),
            "components": components,
            "production_access_allowed": False,
            "service_exposure_approval_recorded": False,
            "fail_closed": True,
        }

    rows = [
        source("materials_project", "source:materials_project", [
            {"component": "materials_project_api_records", "license_status": "pending_review", "training": "pending_review", "evaluation": "pending_review", "redistribution": "pending_review", "admitted_to_current_benchmark": False},
            {"component": "source_paper_images", "license_status": "not_part_of_api_scope", "usage": "separate per-image evidence required; fail closed"},
        ]),
        source("jarvis", "source:jarvis", [
            {"component": "jarvis_dft_3d_json", "license_status": "verified_cc_by_4_0", "local_audit": "allowed_controlled", "internal_research": "license_conditions_met_pending_project_approval", "admitted_numeric_records": 24, "claim_ceiling": "agreement_only"},
            {"component": "jarvis_stm_images", "license_status": "pending_review", "usage": "separate dataset; fail closed"},
            {"component": "jarvis_raw_calculation_archives", "license_status": "pending_review", "usage": "separate archives; fail closed"},
            {"component": "jarvis_d3_and_cfid", "license_status": "not_reviewed_in_current_evidence", "usage": "do not inherit JARVIS-DFT 3D conclusion; fail closed"},
        ]),
        source("starrydata2", "source:starrydata2", [
            {"component": "official_csv_and_curve_data", "license": "CC BY 4.0 for reviewed official metadata/curve CSV", "license_status": "verified_cc_by_4_0", "internal_research": "license_conditions_met_pending_project_approval", "admitted_numeric_records": 24, "claim_ceiling": "agreement_only"},
            {"component": "sample_and_curve_metadata", "license_status": "covered_only_by_reviewed_official_terms", "usage": "no automatic extension to images"},
            {"component": "original_paper_images", "license_status": "pending_review", "usage": "per-image rights required; fail closed"},
            {"component": "independent_human_annotations", "license_status": "not_established", "usage": "no independent human image-level dataset exists"},
            {"component": "derived_paper_image_data", "license_status": "pending_review", "usage": "must not inherit CSV CC BY 4.0; fail closed"},
        ]),
        source("matcurvs_l1", "dataset:matcurvs_l1", [
            {"component": "governed_local_dataset", "holdout_locked": True, "broad_training_authorization": False, "publication_eligible": False, "usage": "controlled local processing only"},
        ]),
        source("matcurvs_l2", "dataset:matcurvs_l2", [{"component": "governed_local_dataset", "status": "not_built"}]),
        source("local_literature_snapshot", "source:local_literature_snapshot", [
            {"component": "local_literature_snapshot", "governance_status": "local_only_not_assessed_for_redistribution", "usage": "local retrieval; production/external fail closed"},
        ]),
        source("eln_experimental_records", "dataset:eln_experimental_records", [
            {"component": "experiment_and_approval_records", "governance_status": "isolated_local_verification_only", "usage": "no production database or exposure approval"},
        ]),
    ]
    return {
        "schema_version": "mat-ai/roadmap-phase0-data-source-matrix/v1",
        "generated_at": generated_at,
        "roadmap_version": "1.0",
        "scope": "Component-level data-rights inventory with fail-closed production boundary",
        "policy": {
            "access_levels": ["local_only", "internal_research", "internal_production", "external_exposure"],
            "missing_evidence_behavior": "fail_closed",
            "production_requires_service_exposure_approval": True,
            "approval_required_fields": ["approver", "timestamp", "scope", "evidence_id"],
            "numeric_csv_is_not_image_level_ground_truth": True,
        },
        "summary": {
            "source_count": len(rows),
            "approved_internal_production_source_count": 0,
            "external_exposure_allowed_count": 0,
            "all_permissions_fail_closed": permission.get("summary", {}).get("all_permissions_fail_closed") is True,
        },
        "sources": rows,
        "prohibited_inferences": [
            "Starrydata2 CSV values are not pixel masks, legend bindings, or human image-level truth.",
            "JARVIS-DFT-3D rights do not extend to STM images, raw archives, D3, or CFID.",
            "MatCurvs controlled local usage does not authorize broad training or publication.",
            "License review is not project production authorization.",
        ],
        "source_refs": [x for x in sources if x["role"] in {"permission_matrix", "wp9_2_license", "data_access_matrix"}],
    }


def markdown_baseline(t: str, repo: dict[str, Any], inv: dict[str, int], wp6_6_2: dict[str, Any], wp6_6_5: dict[str, Any], wp8: dict[str, Any], wp9: dict[str, Any], wp10_7: dict[str, Any], wp10_12: dict[str, Any], models: dict[str, Any]) -> str:
    summary = wp6_6_5.get("summary", {})
    final8 = wp8.get("final_status", {})
    bench = wp9.get("benchmark", {})
    return f'''# Mat-AI ROADMAP 1.0 Phase 0 基线报告

生成时间：`{t}`  
仓库：`{repo["branch"]}` @ `{repo["head_short"]}`  
工作区：已脏，共 `{repo["status_entry_count"]}` 条状态记录；未执行任何 Git 写操作。

## 结论

当前项目作为总体架构骨架基本成立，但尚未满足 MAT-AI ROADMAP 1.0 的完整验收。统一状态为：

- `architecture_alignment=substantially_aligned`
- `local_demo_ready_with_restrictions=true`
- `scientifically_verified=false`
- `release_ready=false`
- `wp11_release_candidate_allowed=false`
- `roadmap_complete=false`

## 当前基础

| 项目 | 事实 | 边界 |
| --- | --- | --- |
| Agent 平台 | Core、planning/routing/execution/verification、Job、Trace、Artifact、Review、Workbench 已实现 | 编排面需收敛，未完成 live 验收 |
| MCP | 7 Server / 44 Tool | STDIO 已审计；HTTP/Tunnel 需 live 服务 |
| API 与测试 | 库存 {inv["api_route_decorator_count"]} 个路由装饰器、{inv["test_file_count"]} 个测试文件、{inv["test_function_definition_count"]} 个测试函数定义 | 代码和测试资产存在不等于当前全量通过 |
| 环境/GPU | WP6.6.2 四 profile 干净重建通过；WP6.6.3 有限 GPU 完整性通过 | 历史隔离证据，不代表本轮 live 复验 |
| 模型 | Manifest 登记 {models["registered_asset_count"]} 项；仓库相对路径可解析 {models["manifest_relative_path_present_count"]} 项；RAG 外部绑定核验 {models["rag_binding_verified_count"]} 项 | 注册、运行、科学有效、生产批准是不同层级 |

## 科研与模型状态

WP8 D01–D04 已达到受限本地 Demo：`demo_ready={final8.get("demo_ready")}`、`live_service_verified={final8.get("live_service_verified")}`、`scientifically_verified={final8.get("scientifically_verified")}`。MatCurvs 仍是核心 Partial 能力。

WP9.2 已建设 Synthetic Ground Truth（{bench.get("synthetic", {}).get("samples")} 样本 / {bench.get("synthetic", {}).get("curves")} 曲线）和 External Reference（{bench.get("external_reference", {}).get("records", {}).get("admitted_total")} 条数值参考）；Real-world 尚未 materialize（{bench.get("real_world_consistency", {}).get("samples")} 样本）。G7 仍未通过。

WP10.7 隔离修复 Dense 索引完整性通过，但无人工 Relevance Gold，候选未入选，`offline_candidate_accepted={wp10_7.get("offline_candidate_accepted")}`、`production_promotion_allowed={wp10_7.get("production_promotion_allowed")}`。

WP10.9–WP10.12 表明 BandGap 必须保留历史基线，`training_authorized=false`、`g9_candidate_acceptance_passed={wp10_12.get("g9_candidate_acceptance_passed")}`、`wp11_release_candidate_allowed={wp10_12.get("wp11_release_candidate_allowed")}`。

## 数据与发布边界

MP、JARVIS、Starrydata2 当前仅允许受控本地审计，生产使用和对外暴露均为 fail-closed。JARVIS 子资源与 Starrydata2 图片/标注不能继承主数据集许可结论。

WP6.6.5 记录总量 {summary.get("blocker_count")} 项、当前正式发布阻断 {summary.get("formal_release_blocking_count_current")} 项、未解除 {summary.get("unresolved_blocker_count")} 项。未创建正式 Release Manifest，未执行真实生产回滚。

## 历史口径差异

1. WP6.6.3/WP8.0 曾把两个 RAG 模型记为缺失；WP10.7 后续通过配置的外部模型根目录完成权重绑定和推理。基线同时保留“manifest 相对路径不能解析”和“外部绑定已验证”，不据此批准生产晋级。
2. BandGap 历史 RF 指标可复现，但旧测试集与训练集共享 1,025 个化学体系，不能作为独立泛化证据。

## 结论

当前适合继续本地受限 Demo、注册治理和隔离验证；不能声明 ROADMAP 全量完成、科学有效、生产就绪或 WP11 可进入。
'''


def markdown_architecture(t: str, inv: dict[str, int]) -> str:
    return f'''# Mat-AI 架构基线

生成时间：`{t}`

## 六层架构

| 层 | 现有实现 | 状态 |
| --- | --- | --- |
| 用户交互 | FastAPI、SSE、Studio、Chat、Research Workbench | 本地历史验收；缺 live 浏览器 E2E |
| Agent 编排 | Core、agent_service、planning/routing/execution/verification、Job/Worker | 主体存在；需收敛唯一入口 |
| 工具与计算 | 7 MCP Server / 44 Tool、分析器、OCR/Plottracer、ELN | STDIO 基础存在；HTTP/live 未验收 |
| 模型 | ModelServingRuntime、runtime/model_registry、model_bindings、Manifest | 有运行基础；缺统一科学准入与生产批准 |
| 数据与知识 | materials_data_service、matcurvs_patch/data_governance、本地数据库 | 有访问策略和局部注册工具；缺跨项目统一语义 |
| 治理与验证 | Quality Contract、Trace、Review、审计、Blocker Matrix | G7/G9、Release Manifest、真实回滚未完成 |

库存扫描：{inv["test_file_count"]} 个测试文件、{inv["test_function_definition_count"]} 个测试函数定义、{inv["api_route_decorator_count"]} 个 API 路由装饰器。

## 主要运行路径

```text
Studio / Chat / REST
  -> FastAPI 鉴权与校验
  -> SQLite Job Store
  -> cpu / model / vision / gpu Worker
  -> Agent Core + Router + Tool Registry
  -> MCP 工具 / 模型 / 数据 / 科学计算
  -> Trace + Artifact + Review/Revision
```

外部 Codex/MCP 路径直接访问 7 个 Server / 44 个 Tool，不经过 Job、Trace、Review 或 Mat-AI Agent。需要完整科研任务链路时应通过 `/v1/chat`。

## 核心原则对齐

- 单 Agent Orchestrator：方向一致，但传统 Core 与新增编排组件仍需收敛。
- 模型/工具解耦：基本一致，需补齐统一 Trace ID 与模型准入字段。
- 确定性优先：结构、公式、单位、文件和数据库入口已存在；需持续验证 LLM 不绕过 Guard。
- 科学结果可追溯：Trace/Artifact/Review 已实现；跨工具 Trace 和数据注册中心待补。
- 工程有效不等于科学有效：已通过状态字段和审计保持分离。

## 目标架构补齐项

1. 统一 Material / Structure / Evidence / Permission Registry，复用 `matcurvs_patch/data_governance`、`materials_data_service` 和 `runtime/model_registry`，不重复造表。
2. 收敛单一 Agent 运行入口；明确 Plan → Tool → Execute → Verify → Compose。
3. 统一质量状态在工具、模型、Agent 和 Review 之间传播。
4. 所有 MCP 调用携带或生成可关联 Trace ID。
5. 模型与服务准入使用统一状态机，禁止用一个“已验证”字段覆盖多个层级。
'''


def markdown_tech_debt(t: str) -> str:
    return f'''# Mat-AI 技术债与阻断

生成时间：`{t}`

## P0

| ID | 问题 | 关闭条件 |
| --- | --- | --- |
| TD-01 | 缺跨项目统一 Material/Structure/Paper/Figure/Panel/Curve Registry 契约 | 复用 data_governance、materials_data_service 与 runtime/model_registry；补唯一标识、来源、单位、方法和权限绑定，禁止复制已有存储 |
| TD-02 | G7 未通过，无独立授权图像级真值 | 合法 Real-world 数据、逐图权利、独立验证协议；不得复用旧 Round 2 Holdout |
| TD-03 | 原生产 Dense 索引损坏且候选未晋级 | 授权范围内修复并绑定模型指纹；补独立 Relevance Gold，不拿标题派生查询冒充 Gold |
| TD-04 | BandGap 数据与训练阻断 | 处理许可、19 条待审标签、142 条不支持元素、He/Ne/Ar 缺失、独立评测集与可信结构配对 |
| TD-05 | G9 未通过，WP11 不允许 | 满足预注册独立评估、许可、泛化与候选门禁，不得事后降门槛 |
| TD-06 | MLIP 运行与科学验证阻断 | 登记 Manifest；闭合来源、revision、许可、MACE 隔离环境和物理一致性验证 |
| TD-07 | 实时服务栈未验收 | 单独授权后验证 API、Worker、MCP HTTP、Workbench、恢复、超时、降级与 Trace |
| TD-08 | 无 Release Manifest 与真实回滚 | 强制门禁关闭后创建 Manifest，执行真实隔离回滚并留证 |
| TD-09 | 外部数据无生产授权 | 取得组件级许可和项目审批；生产需完整 `service_exposure_approval` |

## P1

| ID | 问题 | 处理方向 |
| --- | --- | --- |
| TD-10 | Agent Core 与新增编排面并存 | 指定唯一入口，建立兼容迁移层和契约测试 |
| TD-11 | 独立 MCP 缺统一 trace_id | MCP 中间件传播 Trace |
| TD-12 | RAG Manifest 路径与配置根目录不一致 | 统一 Model Root 解析、优先级和指纹校验；不得改权重掩盖路径问题 |
| TD-13 | 模型准入分散在历史报告 | 建立单一模型状态表：implemented/runtime/scientific/candidate/production |
| TD-14 | 多个模型许可 UNVERIFIED | 逐模型记录来源、revision、许可和审批证据 |
| TD-15 | JARVIS/Starrydata2 子资源边界复杂 | 组件级建模，图片/标注/归档独立审查 |
| TD-16 | 历史测试可能被误报为当前验收 | 所有报告区分 implemented/tested/live/scientific/blocked/accepted |

不得通过改状态关闭 G7/G9，不得用 Synthetic、CSV agreement 或规则一致性替代 Human Gold Accuracy。
'''


def markdown_roadmap(t: str) -> str:
    return f'''# Mat-AI ROADMAP 1.0 执行版

生成时间：`{t}`  
本文件是 ROADMAP 1.0 的执行索引，不改变原始路线图定位、原则与硬门禁。

## 当前状态

- Phase 0：本基线包完成后可标记 `phase0_baseline_complete=true`；
- 平台：受限本地 Demo 可用；
- 科学验证：G7 未通过；
- 模型晋级：G9 未通过，WP11 不允许；
- 发布：`release_ready=false`。

## 执行顺序

### Phase 0：统一基线（本轮）

生成基线报告、架构、能力矩阵、模型审计、数据矩阵、技术债、执行版路线图和验收 JSON。所有结论绑定真实文件及 SHA-256。

### Phase 1：编排与治理基础

1. 收敛单一 Agent Orchestrator；
2. 统一工具质量契约和跨工具 Trace；
3. 建立 Material/Structure/Evidence/Permission Registry 契约；
4. 将模型注册表升级为独立准入表；
5. 仅做隔离测试，不改生产数据、配置和服务。

### Phase 2：科研工作流产品化

D01–D04 统一输入输出 Schema，接入 Registry、Verifier、Trace、Artifact、Review；补真实实验数据与合法论文图像。无独立真值时 MatCurvs 保持 Partial。

### Phase 3：数据与知识治理

组件级许可与权限注册、外部来源审批、Paper Group 去重切分冻结、版本与变更审计。未知权限继续保持 fail-closed。

### Phase 4：模型独立准入

按 RAG、MatCurvs、BandGap、MLIP 分别关闭数据、运行、依赖、科学和许可门禁。任何训练、下载、安装和生产晋级均需单独授权。

### Phase 5：平台与发布

经单独授权做 live API/Worker/MCP/Workbench 验收、真实隔离部署与回滚、环境重审；仅在 G7/G9 和强制发布门禁关闭后创建 Release Manifest 并考虑 G10/G11。

## 硬门禁

- G7 未通过，不得声明科学验证完成。
- G9 未通过，不得进入 WP11。
- 无独立参考数据，不得用模型推断补齐真值。
- 无组件级授权，不得生产使用或对外暴露外部数据。
- 无真实 live 证据，不得声明服务已验证。
- 无真实回滚证据，不得声明可生产回滚。
'''


def build_acceptance(
    t: str,
    repo: dict[str, Any],
    inv: dict[str, int],
    sources: list[dict[str, Any]],
    capabilities: dict[str, Any],
    models: dict[str, Any],
    data: dict[str, Any],
    wp6_6_5: dict[str, Any],
    wp8: dict[str, Any],
    wp9: dict[str, Any],
    wp10_7: dict[str, Any],
    wp10_9: dict[str, Any],
    wp10_12: dict[str, Any],
    test_status: str,
    test_command: str,
    test_summary: str,
) -> dict[str, Any]:
    deliverables = []
    for key, name in FILES.items():
        relative = f"docs/roadmap/phase0/{name}"
        if key == "acceptance":
            deliverables.append({"name": key, "path": relative, "exists": True, "self_digest_omitted": True})
        else:
            path = OUT / name
            deliverables.append({"name": key, "path": relative, "exists": path.is_file(), "sha256": sha256(path), "self_digest_omitted": False})
    s = wp6_6_5.get("summary", {})
    final8 = wp8.get("final_status", {})
    return {
        "schema_version": "mat-ai/roadmap-phase0-acceptance/v1",
        "generated_at": t,
        "roadmap_version": "1.0",
        "phase": "Phase 0",
        "phase_status": "phase0_baseline_complete",
        "phase0_complete": True,
        "roadmap_complete": False,
        "architecture_alignment": "substantially_aligned",
        "overall_project_state": "local_demo_ready_with_restrictions",
        "repository_snapshot": repo,
        "decision": {
            "architecture_direction_satisfied": True,
            "full_roadmap_acceptance_satisfied": False,
            "release_ready": False,
            "scientifically_verified": False,
            "wp11_release_candidate_allowed": wp10_12.get("wp11_release_candidate_allowed") is True,
            "next_recommended_phase": "Phase 1: orchestration convergence and unified governance",
            "requires_separate_authorization_for_live_services": True,
        },
        "source_refs": sources,
        "deliverables": deliverables,
        "integrity_manifest": "docs/roadmap/phase0/SHA256SUMS",
        "required_deliverable_count": len(REQUIRED),
        "present_deliverable_count": sum(1 for name in REQUIRED if (OUT / name).is_file()),
        "summary": {
            "architecture_layer_count": 6,
            "roadmap_line_count": 5,
            "capability_count": len(capabilities["capabilities"]),
            "registered_model_asset_count": models["registered_asset_count"],
            "manifest_relative_present_model_count": models["manifest_relative_path_present_count"],
            "rag_binding_verified_count": models["rag_binding_verified_count"],
            "unregistered_observed_asset_count": 1,
            "data_source_count": len(data["sources"]),
            "mcp_server_count": capabilities["inventory"]["mcp_server_count"],
            "mcp_tool_count": capabilities["inventory"]["mcp_tool_count"],
            "test_file_count": inv["test_file_count"],
            "test_function_definition_count": inv["test_function_definition_count"],
            "formal_release_blocker_count": s.get("formal_release_blocking_count_current"),
            "unresolved_blocker_count": s.get("unresolved_blocker_count"),
        },
        "critical_gates": {
            "demo_ready": final8.get("demo_ready"),
            "demo_ready_with_restrictions": final8.get("demo_ready_with_restrictions"),
            "live_service_verified": final8.get("live_service_verified"),
            "scientifically_verified": final8.get("scientifically_verified"),
            "g7_ready": wp9.get("g7", {}).get("g7_ready"),
            "wp9_complete": wp9.get("wp9_complete"),
            "offline_candidate_accepted": wp10_7.get("offline_candidate_accepted"),
            "production_promotion_allowed": wp10_7.get("production_promotion_allowed"),
            "bandgap_training_readiness_state": wp10_9.get("training_readiness_state"),
            "bandgap_training_authorized": wp10_9.get("training_authorized"),
            "g9_candidate_acceptance_passed": wp10_12.get("g9_candidate_acceptance_passed"),
            "wp11_release_candidate_allowed": wp10_12.get("wp11_release_candidate_allowed"),
            "release_ready": wp10_12.get("release_ready"),
        },
        "unresolved_roadmap_gaps": [
            "No unified Material/Structure/Paper/Figure/Panel/Curve Registry.",
            "No live API/Worker/MCP HTTP/Workbench end-to-end verification in this baseline run.",
            "No independent authorized image-level human ground truth; G7 remains false.",
            "Production Dense index remains inconsistent and the isolated repair is not promoted.",
            "BandGap independent evaluation, verified structure pairing, license and training authorization remain blocked.",
            "MLIP dependency, registration, provenance, license and isolated execution remain blocked.",
            "Release Manifest and verified production rollback are not complete.",
            "WP6.6.5 still reports unresolved formal release blockers.",
        ],
        "safety_boundaries": {
            "services_started_stopped_or_restarted": False,
            "dependencies_installed_or_upgraded": False,
            "models_or_data_downloaded": False,
            "model_training_executed": False,
            "model_weights_modified": False,
            "production_config_database_or_data_modified": False,
            "data_access_level_changed": False,
            "matcurvs_holdout_accessed_or_modified": False,
            "formal_release_manifest_created": False,
            "git_write_operations_performed": False,
            "wp11_started": False,
        },
        "automated_test_evidence": {
            "status": test_status,
            "command": test_command,
            "summary": test_summary,
        },
    }


def build(generated_at: str | None = None, test_status: str = "not_run_at_build", test_command: str = "", test_summary: str = "") -> dict[str, Any]:
    t = generated_at or now()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = source_records()

    manifest = read_json("deploy/model_assets.manifest.json")
    mcp = read_json("deploy/mcp_registry.json")
    wp6_6_2 = read_json("docs/release/stage20/wp6_model_dependencies/wp6_6_2_rebuild_acceptance.json")
    capability_matrix = read_json("docs/release/stage20/wp6_model_dependencies/wp6_6_3_capability_matrix.json")
    permission = read_json("docs/release/stage20/wp6_model_dependencies/wp6_6_4_permission_matrix.json")
    wp6_6_5 = read_json("docs/release/stage20/wp6_model_dependencies/wp6_6_5_acceptance.json")
    wp8 = read_json("docs/audit/wp8_batch_acceptance_20261229T094341Z/WP8_FINAL_ACCEPTANCE.json")
    wp9 = read_json("docs/audit/wp9_2_reference_benchmark_20261229T103059Z/WP9_2_ACCEPTANCE.json")
    binding = read_json("docs/audit/wp10_7_rag_retrieval_20261229T151408Z/WP10_7_MODEL_BINDING_AUDIT.json")
    wp10_7 = read_json("docs/audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json")
    wp10_9 = read_json("docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_5_TRAINING_READINESS.json")
    wp10_12 = read_json("docs/audit/wp10_12_candidate_acceptance_20261230T004432Z/WP10_CANDIDATE_ACCEPTANCE.json")

    repo = repo_snapshot()
    inv = inventory()
    capabilities = build_capabilities(t, repo, inv, sources, mcp, wp9, wp10_12)
    models = build_models(t, sources, manifest, capability_matrix, binding, wp8)
    data = build_data(t, sources, permission)

    write(FILES["baseline"], markdown_baseline(t, repo, inv, wp6_6_2, wp6_6_5, wp8, wp9, wp10_7, wp10_12, models))
    write(FILES["architecture"], markdown_architecture(t, inv))
    write(FILES["capabilities"], json_text(capabilities))
    write(FILES["models"], json_text(models))
    write(FILES["data"], json_text(data))
    write(FILES["tech_debt"], markdown_tech_debt(t))
    write(FILES["roadmap"], markdown_roadmap(t))

    acceptance = build_acceptance(t, repo, inv, sources, capabilities, models, data, wp6_6_5, wp8, wp9, wp10_7, wp10_9, wp10_12, test_status, test_command, test_summary)
    write(FILES["acceptance"], json_text(acceptance))
    checksum_text = "".join(f"{sha256(OUT / name)}  {name}\n" for name in sorted(REQUIRED))
    write(CHECKSUMS, checksum_text)
    return acceptance


def verify() -> list[str]:
    errors: list[str] = []
    for name in REQUIRED:
        if not (OUT / name).is_file():
            errors.append(f"missing deliverable: {name}")
    if errors:
        return errors
    checksum_path = OUT / CHECKSUMS
    if not checksum_path.is_file():
        return ["missing SHA256SUMS"]
    recorded: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        recorded[name] = digest
    if set(recorded) != set(REQUIRED):
        errors.append("SHA256SUMS file set mismatch")
    for name, digest in recorded.items():
        if (OUT / name).is_file() and digest != sha256(OUT / name):
            errors.append(f"deliverable digest mismatch: {name}")
    try:
        acceptance = json.loads((OUT / FILES["acceptance"]).read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"acceptance JSON invalid: {exc}"]
    for item in acceptance.get("source_refs", []):
        path = ROOT / str(item.get("path"))
        if not path.is_file():
            errors.append(f"source missing: {item.get('path')}")
        elif sha256(path) != item.get("sha256"):
            errors.append(f"source digest mismatch: {item.get('path')}")
    for item in acceptance.get("deliverables", []):
        if item.get("self_digest_omitted"):
            continue
        path = ROOT / str(item.get("path"))
        if not path.is_file() or sha256(path) != item.get("sha256"):
            errors.append(f"acceptance deliverable mismatch: {item.get('path')}")
    gates = acceptance.get("critical_gates", {})
    for key in ("g7_ready", "g9_candidate_acceptance_passed", "wp11_release_candidate_allowed", "release_ready"):
        if gates.get(key) is not False:
            errors.append(f"{key} must remain false")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--generated-at", default="")
    parser.add_argument("--test-status", default="not_run_at_build")
    parser.add_argument("--test-command", default="")
    parser.add_argument("--test-summary", default="")
    args = parser.parse_args()
    if args.check:
        errors = verify()
        if errors:
            print("ROADMAP_PHASE0_CHECK=failed")
            print("\n".join(errors))
            return 1
        print("ROADMAP_PHASE0_CHECK=passed")
        return 0
    result = build(
        args.generated_at or None,
        args.test_status,
        args.test_command,
        args.test_summary,
    )
    print(json.dumps({
        "status": result["phase_status"],
        "phase0_complete": result["phase0_complete"],
        "roadmap_complete": result["roadmap_complete"],
        "release_ready": result["decision"]["release_ready"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
