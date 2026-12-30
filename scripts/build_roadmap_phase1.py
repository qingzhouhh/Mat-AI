#!/usr/bin/env python3
"""Build the read-only MAT-AI ROADMAP 1.0 Phase 1 governance package."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.execution import ToolAttemptEvent  # noqa: E402
from agent.orchestration import OrchestrationRuntime  # noqa: E402
from agent.tool_contracts import ToolResultEnvelope  # noqa: E402
from matcurvs_patch.data_governance.unified_registry import (  # noqa: E402
    SCHEMA_VERSION as UNIFIED_REGISTRY_SCHEMA,
    build_permission_view,
    contract as unified_registry_contract,
)
from matcurvs_patch.runtime.model_admission import (  # noqa: E402
    build_model_admission_table,
)
from matcurvs_patch.runtime.model_bindings import (  # noqa: E402
    bind_rag_runtime_models,
)
from matcurvs_patch.runtime.model_registry import ModelRegistry  # noqa: E402
from materials_data_service.access import ExternalSourceAccessPolicy  # noqa: E402
from materials_data_service.contracts import (  # noqa: E402
    DEFAULT_REGISTRY_REL,
    LOCAL_AUDIT_ACCESS_MODE,
)


OUT = ROOT / "docs/roadmap/phase1"
FILES = {
    "model_admission": "MAT_AI_MODEL_ADMISSION.json",
    "registry_contract": "MAT_AI_UNIFIED_REGISTRY_CONTRACT.json",
    "orchestration_contract": "MAT_AI_ORCHESTRATION_CONTRACT.json",
    "report": "MAT_AI_PHASE1_REPORT.md",
    "acceptance": "MAT_AI_PHASE1_ACCEPTANCE.json",
}
REQUIRED = tuple(FILES.values())
CHECKSUMS = "SHA256SUMS"

SOURCES = (
    ("AGENTS.md", "agent_policy"),
    ("deploy/model_assets.manifest.json", "model_manifest"),
    (DEFAULT_REGISTRY_REL, "external_dataset_registry"),
    ("docs/roadmap/phase0/MAT_AI_MODEL_REGISTRY_AUDIT.json", "phase0_model_audit"),
    ("docs/roadmap/phase0/MAT_AI_DATA_SOURCE_MATRIX.json", "phase0_data_matrix"),
    ("docs/roadmap/phase0/MAT_AI_ROADMAP_ACCEPTANCE.json", "phase0_acceptance"),
    (
        "docs/audit/wp10_7_rag_retrieval_20261229T151408Z/WP10_7_MODEL_BINDING_AUDIT.json",
        "wp10_7_model_binding",
    ),
    (
        "docs/release/stage20/wp6_model_dependencies/wp6_6_3_capability_matrix.json",
        "wp6_6_3_capabilities",
    ),
)

CODE_REFS = (
    "agent/orchestration/runtime.py",
    "agent/execution/tool_executor.py",
    "agent/tool_contracts.py",
    "agent/workflows/executor.py",
    "agent/workflows/trace_bundle.py",
    "matcurvs_patch/runtime/model_admission.py",
    "matcurvs_patch/data_governance/unified_registry.py",
    "scripts/build_roadmap_phase1.py",
    "agent/tests/test_roadmap_phase1.py",
)


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object: {relative}")
    return payload


def source_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative, role in SOURCES:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required evidence missing: {relative}")
        records.append({
            "path": relative,
            "role": role,
            "exists": True,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    return records


def code_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative in CODE_REFS:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required implementation file missing: {relative}")
        records.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    return records


def git_snapshot() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()

    entries = run("status", "--short").splitlines()
    return {
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "worktree_dirty": bool(entries),
        "status_entry_count": len(entries),
        "git_write_operations_performed_by_phase1": False,
    }


def build_model_admission(timestamp: str) -> dict[str, Any]:
    registry = ModelRegistry.from_manifest(
        ROOT / "deploy/model_assets.manifest.json",
        root=ROOT,
    )
    runtime_bindings: dict[str, Any] = {}
    config = read_json("config.json")
    try:
        rag_bindings = bind_rag_runtime_models(ROOT, config)
        if rag_bindings.get("embedding") is not None:
            runtime_bindings["rag-qwen3-embedding-0-6b"] = rag_bindings["embedding"]
        if rag_bindings.get("reranker") is not None:
            runtime_bindings["rag-bge-reranker-v2-m3"] = rag_bindings["reranker"]
    except Exception:
        # Missing S3/model roots remain visible as unverified bindings. They do
        # not stop the read-only governance report from being produced.
        runtime_bindings = {}

    observed_assets: list[dict[str, Any]] = []
    mlip_relative = "models/mlip/mace-mp-0b3-medium.model"
    if (ROOT / mlip_relative).exists():
        observed_assets.append({
            "asset_id": "mlip-mace-mp-0b3-medium",
            "path": mlip_relative,
            "role": "Unregistered MACE-MP-0b3 Medium MLIP checkpoint",
        })
    return build_model_admission_table(
        registry,
        manifest_path=ROOT / "deploy/model_assets.manifest.json",
        runtime_bindings=runtime_bindings,
        observed_assets=observed_assets,
        generated_at=timestamp,
    )


def build_registry_view(timestamp: str) -> dict[str, Any]:
    external_registry = read_json(DEFAULT_REGISTRY_REL)
    local_policy = ExternalSourceAccessPolicy(
        registry_path=ROOT / DEFAULT_REGISTRY_REL,
        project_root=ROOT,
        access_mode=LOCAL_AUDIT_ACCESS_MODE,
    )
    permission_view = build_permission_view(
        external_registry,
        local_audit_policy=local_policy,
        generated_at=timestamp,
    )
    phase0_data = read_json("docs/roadmap/phase0/MAT_AI_DATA_SOURCE_MATRIX.json")
    source_boundaries: dict[str, Any] = {}
    for source in phase0_data.get("sources") or []:
        if not isinstance(source, Mapping):
            continue
        source_id = str(source.get("source_id") or "")
        if source_id not in {"materials_project", "jarvis", "starrydata2"}:
            continue
        source_boundaries[source_id] = {
            "components": list(source.get("components") or []),
            "production_access_allowed": source.get("production_access_allowed") is True,
            "fail_closed": source.get("fail_closed") is True,
        }
    return {
        "schema_version": UNIFIED_REGISTRY_SCHEMA,
        "generated_at": timestamp,
        "read_only": True,
        "logical_entity_contract": unified_registry_contract(),
        "permission_view": permission_view,
        "source_component_boundaries": source_boundaries,
        "summary": {
            "entity_kind_count": len(unified_registry_contract()["entity_kinds"]),
            "external_registry_source_count": permission_view["summary"]["source_count"],
            "local_audit_allowed_count": sum(
                1 for item in permission_view["sources"]
                if item["decisions"]["local_only"]["allowed"]
            ),
            "internal_research_allowed_count": permission_view["summary"][
                "internal_research_allowed_count"
            ],
            "internal_production_allowed_count": permission_view["summary"][
                "internal_production_allowed_count"
            ],
            "external_exposure_allowed_count": permission_view["summary"][
                "external_exposure_allowed_count"
            ],
        },
    }


def build_orchestration_view(timestamp: str) -> dict[str, Any]:
    runtime = OrchestrationRuntime()
    contract = runtime.component_contract()
    return {
        "schema_version": "mat-ai/orchestration-contract-view/v1",
        "generated_at": timestamp,
        **contract,
        "trace_propagation": {
            "envelope_has_trace_id": "trace_id" in ToolResultEnvelope.model_fields,
            "attempt_event_has_trace_id": "trace_id" in ToolAttemptEvent.__dataclass_fields__,
            "injection_mode": "explicit_trace_id_argument_only",
            "bundle_mismatch_mode": "preserve_and_mark_needs_review",
            "persistent_trace_store": "agent.trace_store.ToolTraceStore",
        },
    }


def markdown_report(
    timestamp: str,
    model_admission: dict[str, Any],
    registry_view: dict[str, Any],
    orchestration_view: dict[str, Any],
    acceptance: dict[str, Any],
) -> str:
    model_summary = model_admission["summary"]
    registry_summary = registry_view["summary"]
    trace = orchestration_view["trace_propagation"]
    return f'''# Mat-AI ROADMAP 1.0 Phase 1 实施报告

生成时间：`{timestamp}`  
性质：只读治理与隔离测试，不启动服务、不安装依赖、不修改模型权重、数据权限、数据库或 Git。

## 结论

Phase 1 的平台治理基础已完成一轮可复核收敛：

- `phase1_core_complete=true`
- `roadmap_complete=false`
- `live_service_verified=false`
- `scientifically_verified=false`
- `release_ready=false`

本轮没有把运行绑定、离线推理或契约测试提升为科学有效性或生产批准。

## 本轮实施

1. **统一模型准入门**：在现有 `ModelRegistry` 之上增加独立准入视图，强制拆分 `implemented`、`runtime_binding_verified`、`weight_integrity_verified`、`scientifically_evaluated`、`candidate_accepted`、`production_approved`。
2. **统一数据与权限契约**：复用现有 `data_governance`、`materials_data_service` 和外部数据 Registry，定义 Material/Structure/Paper/Figure/Panel/Curve 逻辑引用及父链约束；不复制存储，不修改访问级别。
3. **权限 fail-closed**：`internal_production` 与 `external_exposure` 必须同时具备许可证据和包含 `approver/timestamp/scope/evidence_id` 的 `service_exposure_approval`，布尔配置不能代替审批。
4. **编排边界收敛**：`MaterialsAgent` 保持兼容门面，`OrchestrationRuntime` 统一装配 Planner、Router、ToolExecutor、Verifier、WorkflowExecutor 和 Trace Bundle；WorkflowExecutor 通过装配层复用同一个 ToolExecutor。
5. **Trace 传播**：工具 Envelope 与 Attempt Event 增加可选 `trace_id`；执行器仅在工具显式声明 `trace_id` 参数时注入，避免破坏严格 MCP 输入 Schema；Trace Bundle 对缺失 ID 补齐、对冲突 ID 保留并进入 `needs_review`。

## 当前治理事实

### 模型准入

- 已登记模型：{model_summary["registered_model_count"]}
- 运行绑定通过：{model_summary["runtime_binding_verified_count"]}
- 本轮重新计算权重哈希并通过：{model_summary["weight_integrity_verified_count"]}
- 科学评估通过：{model_summary["scientifically_evaluated_count"]}
- 候选接受：{model_summary["candidate_accepted_count"]}
- 生产批准：{model_summary["production_approved_count"]}
- `promotion_allowed={model_admission["promotion_allowed"]}`

说明：本轮对文件存在性和 Registry 约束做运行绑定检查，不重复扫描数 GB 权重；权重哈希状态保持保守，不把历史或路径存在冒充本轮哈希通过。

### 数据权限

- 外部 Registry 来源数：{registry_summary["external_registry_source_count"]}
- 仅允许本地审计：{registry_summary["local_audit_allowed_count"]}
- 内部研究批准：{registry_summary["internal_research_allowed_count"]}
- 内部生产批准：{registry_summary["internal_production_allowed_count"]}
- 对外暴露批准：{registry_summary["external_exposure_allowed_count"]}

JARVIS 的 JDFT-3D 不得外推到 STM、原始归档、D3、CFID；Starrydata2 CSV 不得替代图像级人工真值。子资源边界继续保留。

### 编排与 Trace

- 唯一兼容门面：`{orchestration_view["compatibility_facade"]}`
- 唯一装配边界：`{orchestration_view["assembly_boundary"]}`
- 第二套执行状态库：`{orchestration_view["second_execution_state_store"]}`
- Envelope 含 `trace_id`：`{trace["envelope_has_trace_id"]}`
- Attempt Event 含 `trace_id`：`{trace["attempt_event_has_trace_id"]}`
- 注入策略：`{trace["injection_mode"]}`
- 冲突策略：`{trace["bundle_mismatch_mode"]}`

## 自动化测试

- 状态：`{acceptance["automated_test_evidence"]["status"]}`
- 命令：`{acceptance["automated_test_evidence"]["command"]}`
- 结果：`{acceptance["automated_test_evidence"]["summary"]}`

## 仍未解决

- 无 live API/Worker/MCP HTTP/Workbench 端到端验证；需要单独授权。
- 没有任何模型达到独立科学评估、候选接受或生产批准。
- 外部数据无内部研究、内部生产或对外暴露批准；仍 fail-closed。
- 权重完整性本轮未重新计算，不能宣称当前实时哈希验证完成。
- MatCurvs G7、BandGap G9、RAG Relevance Gold、MLIP 隔离科学验证和 Release 门禁均未关闭。

## 下一阶段边界

下一阶段可继续做科研工作流的离线 Schema、Registry 集成和测试；不得自动启动服务、下载数据/模型、安装依赖、训练、修改 Holdout、创建 Release Manifest 或进入 WP11/生产部署。
'''


def build(
    generated_at: str | None,
    test_status: str,
    test_command: str,
    test_summary: str,
) -> dict[str, Any]:
    timestamp = generated_at or now()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = source_records()
    code = code_records()
    model_admission = build_model_admission(timestamp)
    registry_view = build_registry_view(timestamp)
    orchestration_view = build_orchestration_view(timestamp)

    model_production = model_admission["summary"]["production_approved_count"]
    permission_summary = registry_view["permission_view"]["summary"]
    acceptance: dict[str, Any] = {
        "schema_version": "mat-ai/roadmap-phase1-acceptance/v1",
        "generated_at": timestamp,
        "roadmap_version": "1.0",
        "phase": "Phase 1",
        "phase_status": "phase1_governance_foundation_complete",
        "phase1_core_complete": True,
        "roadmap_complete": False,
        "repository_snapshot": git_snapshot(),
        "decision": {
            "orchestration_boundary_defined": True,
            "model_admission_view_implemented": True,
            "unified_registry_contract_implemented": True,
            "trace_propagation_implemented": True,
            "live_service_verified": False,
            "scientifically_verified": False,
            "production_promotion_allowed": False,
            "wp11_release_candidate_allowed": False,
            "release_ready": False,
            "next_recommended_phase": "Phase 2: research workflow productization",
        },
        "source_refs": sources,
        "implementation_refs": code,
        "deliverables": [
            {
                "name": key,
                "path": f"docs/roadmap/phase1/{name}",
                "sha256": sha256(OUT / name),
            }
            for key, name in FILES.items()
            if (OUT / name).is_file() and name != FILES["acceptance"]
        ],
        "summary": {
            "registered_model_count": model_admission["summary"]["registered_model_count"],
            "runtime_binding_verified_count": model_admission["summary"][
                "runtime_binding_verified_count"
            ],
            "scientifically_evaluated_model_count": model_admission["summary"][
                "scientifically_evaluated_count"
            ],
            "candidate_accepted_model_count": model_admission["summary"][
                "candidate_accepted_count"
            ],
            "production_approved_model_count": model_production,
            "external_registry_source_count": permission_summary["source_count"],
            "internal_research_allowed_source_count": permission_summary[
                "internal_research_allowed_count"
            ],
            "internal_production_allowed_source_count": permission_summary[
                "internal_production_allowed_count"
            ],
            "external_exposure_allowed_source_count": permission_summary[
                "external_exposure_allowed_count"
            ],
            "single_orchestrator": orchestration_view["single_orchestrator"],
            "second_execution_state_store": orchestration_view[
                "second_execution_state_store"
            ],
        },
        "unresolved_items": [
            "Live API/Worker/MCP HTTP/Workbench end-to-end verification requires separate authorization.",
            "No model has independent scientific evaluation, candidate acceptance or production approval.",
            "External data sources remain fail-closed for internal research, production and external exposure.",
            "Weight hashes were not recomputed in this read-only Phase 1 run.",
            "G7, G9, independent Relevance Gold, MLIP scientific verification and Release gates remain open.",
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
    report = markdown_report(
        timestamp,
        model_admission,
        registry_view,
        orchestration_view,
        acceptance,
    )

    outputs = {
        FILES["model_admission"]: json.dumps(
            model_admission, ensure_ascii=False, indent=2
        ) + "\n",
        FILES["registry_contract"]: json.dumps(
            registry_view, ensure_ascii=False, indent=2
        ) + "\n",
        FILES["orchestration_contract"]: json.dumps(
            orchestration_view, ensure_ascii=False, indent=2
        ) + "\n",
        FILES["report"]: report,
        FILES["acceptance"]: json.dumps(
            acceptance, ensure_ascii=False, indent=2
        ) + "\n",
    }
    for name, text in outputs.items():
        (OUT / name).write_text(text, encoding="utf-8")
    checksum_lines = [
        f"{sha256(OUT / name)}  {name}"
        for name in sorted(REQUIRED)
    ]
    (OUT / CHECKSUMS).write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return acceptance


def verify() -> list[str]:
    errors: list[str] = []
    checksum_path = OUT / CHECKSUMS
    if not checksum_path.is_file():
        return ["missing SHA256SUMS"]
    recorded: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if "  " not in line:
            errors.append("malformed checksum line")
            continue
        digest, name = line.split("  ", 1)
        recorded[name] = digest
    if set(recorded) != set(REQUIRED):
        errors.append("SHA256SUMS file set mismatch")
    for name, digest in recorded.items():
        path = OUT / name
        if not path.is_file() or sha256(path) != digest:
            errors.append(f"deliverable digest mismatch: {name}")

    try:
        acceptance = json.loads((OUT / FILES["acceptance"]).read_text(encoding="utf-8"))
        models = json.loads((OUT / FILES["model_admission"]).read_text(encoding="utf-8"))
        registry = json.loads((OUT / FILES["registry_contract"]).read_text(encoding="utf-8"))
        orchestration = json.loads(
            (OUT / FILES["orchestration_contract"]).read_text(encoding="utf-8")
        )
    except Exception as exc:
        return [*errors, f"deliverable JSON invalid: {exc}"]

    if acceptance.get("phase1_core_complete") is not True:
        errors.append("phase1_core_complete is not true")
    if acceptance.get("decision", {}).get("release_ready") is not False:
        errors.append("release_ready must remain false")
    if acceptance.get("decision", {}).get("scientifically_verified") is not False:
        errors.append("scientifically_verified must remain false")
    if acceptance.get("decision", {}).get("live_service_verified") is not False:
        errors.append("live_service_verified must remain false")
    if any(acceptance.get("safety_boundaries", {}).values()):
        errors.append("safety boundary was changed to true")
    if models.get("promotion_allowed") is not False:
        errors.append("model promotion must remain false")
    if models.get("summary", {}).get("scientifically_evaluated_count") != 0:
        errors.append("no model should be scientifically evaluated")
    if models.get("summary", {}).get("production_approved_count") != 0:
        errors.append("no model should be production approved")
    permission_summary = registry.get("permission_view", {}).get("summary", {})
    if permission_summary.get("internal_production_allowed_count") != 0:
        errors.append("internal production must remain fail-closed")
    if permission_summary.get("external_exposure_allowed_count") != 0:
        errors.append("external exposure must remain fail-closed")
    if orchestration.get("single_orchestrator") is not True:
        errors.append("single orchestrator contract missing")
    if orchestration.get("second_execution_state_store") is not False:
        errors.append("a second execution state store must not be declared")
    if not orchestration.get("trace_propagation", {}).get("envelope_has_trace_id"):
        errors.append("tool envelope trace_id missing")
    if not orchestration.get("trace_propagation", {}).get("attempt_event_has_trace_id"):
        errors.append("attempt event trace_id missing")

    for record in acceptance.get("source_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"source digest mismatch: {record.get('path')}")
    for name in REQUIRED:
        text = (OUT / name).read_text(encoding="utf-8")
        if "/root/" in text or "/home/" in text:
            errors.append(f"local absolute path leaked in deliverable: {name}")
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
            print("ROADMAP_PHASE1_CHECK=failed")
            print("\n".join(errors))
            return 1
        print("ROADMAP_PHASE1_CHECK=passed")
        return 0

    acceptance = build(
        args.generated_at or None,
        args.test_status,
        args.test_command,
        args.test_summary,
    )
    print(json.dumps({
        "status": acceptance["phase_status"],
        "phase1_core_complete": acceptance["phase1_core_complete"],
        "roadmap_complete": acceptance["roadmap_complete"],
        "release_ready": acceptance["decision"]["release_ready"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
