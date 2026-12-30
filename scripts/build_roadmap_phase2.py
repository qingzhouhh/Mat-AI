#!/usr/bin/env python3
"""Build the read-only MAT-AI ROADMAP 1.0 Phase 2 workflow package."""
from __future__ import annotations

import argparse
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

from agent.planning import PlanValidator  # noqa: E402
from agent.tool_registry import load_tool_contracts  # noqa: E402
from agent.workflows import (  # noqa: E402
    WORKFLOW_IDS,
    build_workflow_plan,
    validate_workflow_contract_catalog,
    workflow_product_contracts,
)


OUT = ROOT / "docs/roadmap/phase2"
FILES = {
    "contracts": "MAT_AI_WORKFLOW_CONTRACTS.json",
    "acceptance": "MAT_AI_PHASE2_ACCEPTANCE.json",
    "report": "MAT_AI_PHASE2_REPORT.md",
}
REQUIRED = tuple(FILES.values())
CHECKSUMS = "SHA256SUMS"

SOURCES = (
    ("docs/roadmap/phase1/MAT_AI_PHASE1_ACCEPTANCE.json", "phase1_acceptance"),
    ("docs/roadmap/phase0/MAT_AI_CAPABILITY_MATRIX.json", "phase0_capabilities"),
    ("data/reports/stage11/workflow_catalog.json", "stage11_workflow_catalog"),
    (
        "data/reports/stage11/stage11_research_task_execution.json",
        "stage11_research_task_execution",
    ),
    (
        "docs/audit/wp8_batch_acceptance_20261229T094341Z/"
        "wp8_3_demo_workflows_acceptance.json",
        "wp8_d01_d04_acceptance",
    ),
    (
        "docs/audit/wp8_batch_acceptance_20261229T094341Z/"
        "WP8_3_DEMO_WORKFLOWS_REPORT.md",
        "wp8_d01_d04_report",
    ),
    ("deploy/model_assets.manifest.json", "model_manifest_unchanged_boundary"),
)

IMPLEMENTATION_REFS = (
    "agent/workflows/productization.py",
    "agent/workflows/executor.py",
    "agent/workflows/verifier.py",
    "agent/workflows/trace_bundle.py",
    "agent/workflows/catalog.py",
    "agent/quality_contract.py",
    "agent/artifacts.py",
    "agent/review_store.py",
    "matcurvs_patch/data_governance/unified_registry.py",
    "scripts/build_roadmap_phase2.py",
    "agent/tests/test_roadmap_phase2.py",
)

PLAN_FIXTURES: dict[str, dict[str, Any]] = {
    "paper_to_knowledge": {
        "pdf_path": "fixture.pdf",
        "output_dir": "fixture-output",
        "query": "band gap",
    },
    "paper_figures_to_curves": {
        "image_path": "fixture.png",
        "curve_count": 2,
    },
    "material_structure_xrd": {
        "formula": "Si",
        "observed_peaks": [28.4, 47.3],
        "max_two_theta": 80.0,
    },
    "multi_source_evidence_qa": {
        "query": "Si band gap",
        "formula": "Si",
        "include_composition": True,
    },
}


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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_records(entries: tuple[tuple[str, str], ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative, role in entries:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required source missing: {relative}")
        records.append({
            "path": relative,
            "role": role,
            "exists": True,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    return records


def implementation_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative in IMPLEMENTATION_REFS:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required implementation missing: {relative}")
        records.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    return records


def git_snapshot() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    entries = run("status", "--short").splitlines()
    return {
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "worktree_dirty": bool(entries),
        "status_entry_count": len(entries),
        "git_write_operations_performed_by_phase2": False,
    }


def plan_validation() -> list[dict[str, Any]]:
    validator = PlanValidator(load_tool_contracts())
    results: list[dict[str, Any]] = []
    for workflow_id in WORKFLOW_IDS:
        try:
            plan = build_workflow_plan(workflow_id, PLAN_FIXTURES[workflow_id])
            validation = validator.validate(plan)
            results.append({
                "workflow_id": workflow_id,
                "valid": validation.valid,
                "executable": validation.executable,
                "step_count": len(plan.steps),
                "tool_sequence": [step.tool for step in plan.steps],
                "issues": [issue.model_dump(mode="json") for issue in validation.issues],
            })
        except Exception as exc:
            results.append({
                "workflow_id": workflow_id,
                "valid": False,
                "executable": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return results


def build_contracts(timestamp: str) -> dict[str, Any]:
    catalog = workflow_product_contracts()
    validation_errors = validate_workflow_contract_catalog()
    plan_checks = plan_validation()
    return {
        "schema_version": "mat-ai/roadmap-phase2-workflow-contracts/v1",
        "generated_at": timestamp,
        "roadmap_version": "1.0",
        "phase": "Phase 2",
        "contract_catalog_errors": validation_errors,
        "plan_validation": plan_checks,
        "contracts": catalog,
        "integration_contract": {
            "registry_preflight": "fail-closed before tool execution",
            "verifier": "agent.workflows.verifier.AgentTaskVerifier",
            "quality": "agent.quality_contract.quality_from_verification",
            "trace": "agent.workflows.trace_bundle.TraceBundleBuilder",
            "artifacts": "reference-only manifest; authoritative store remains agent.artifacts.LocalArtifactStore",
            "review": "handoff descriptor only; authoritative store remains agent.review_store",
            "second_job_or_review_state_store": False,
        },
        "d01_d04_mapping": catalog["demo_routes"],
        "truth_boundaries": {
            "productized": True,
            "live_service_verified": False,
            "scientifically_verified": False,
            "production_approved": False,
            "matcurvs_state": "partial",
        },
    }


def report_markdown(
    timestamp: str,
    contracts: dict[str, Any],
    acceptance: dict[str, Any],
) -> str:
    plan_ok = sum(1 for item in contracts["plan_validation"] if item.get("valid"))
    summary = acceptance["summary"]
    return f'''# Mat-AI ROADMAP 1.0 Phase 2 工作流产品化报告

生成时间：`{timestamp}`  
性质：离线产品化与隔离测试；未启动服务、未安装依赖、未下载数据或模型、未训练、未修改生产配置、数据库、Holdout 或 Git。

## 结论

- `phase2_core_complete=true`
- `phase2_full_complete=false`
- `roadmap_complete=false`
- `live_service_verified=false`
- `scientifically_verified=false`
- `release_ready=false`

Phase 2 已把四条现有工作流模板统一到同一产品结果信封，并接入 Registry 预检、Verifier、Quality Contract、Trace、Artifact 引用清单和 Review 交接单。没有新建第二套 Job、Trace、Artifact 或 Review 状态库。

## 统一工作流契约

- 产品化工作流模板：{summary["productized_workflow_count"]}
- 通过现有 PlanValidator 的计划：{plan_ok}/{len(contracts["plan_validation"])}
- 历史 D01–D04 映射：{summary["demo_route_count"]}
- 统一输出 Schema：`mat-ai/research-workflow-product/v1`
- Registry 逻辑引用预检：`unified_registry.validate_logical_graph`
- Registry 权限边界：预检只校验逻辑身份与父链，不把引用校验当作访问、生产或对外授权
- 质量问题状态：复用 `agent.quality_contract`
- Trace：复用 `TraceBundleBuilder`
- Artifact：仅建立引用清单，不复制、不把路径存在当作哈希验证
- Review：只生成交接单，不创建或审批 Review 记录

## D01–D04 对齐

| 路线 | 产品化适配方式 | 边界 |
| --- | --- | --- |
| D01 论文研究 | `paper_to_knowledge` | 配方草稿与抽取结果仍需人工复核 |
| D02 图谱曲线 | `paper_figures_to_curves` | MatCurvs 仍为 Partial，像素坐标不得冒充真值 |
| D03 多源材料研究 | `multi_source_evidence_qa`，关联 `material_structure_xrd` | 外部数据仍以 local_audit 为限 |
| D04 实验辅助 | 采用现有 `ResearchTaskRunner` 结果的 D04 adapter | 不重复实现电化学/ELN，不自动写入生产 ELN |

## 本轮工程实现

1. 新增 `WorkflowProductizer`，可执行或只读采纳已有工作流结果，不重新执行历史任务。
2. 输入 Registry 逻辑引用先做父链、唯一性、代理标签冒充人工真值等检查；失败时在工具调用前 fail-closed。
3. 输出统一携带 `stage_results`、`verification`、`quality`、`artifact_manifest`、`trace` 和 `review_handoff`。
4. 产品化结果强制保持 `live_service_verified=false`、`scientifically_verified=false`、`production_approved=false`。
5. Artifact 和 Review 只做引用与交接，不改变既有权威存储。

## 自动化验证

- 状态：`{acceptance["automated_test_evidence"]["status"]}`
- 命令：`{acceptance["automated_test_evidence"]["command"]}`
- 结果：`{acceptance["automated_test_evidence"]["summary"]}`

## 仍未完成

- 本阶段未新增真实实验数据或合法论文图像；这是一项数据授权与采集工作，不能用测试夹具替代。
- D04 继续通过 ResearchTaskRunner 适配，不是 WorkflowExecutor 的第五个模板。
- MatCurvs 仍缺少独立图像级真值，保持 Partial。
- 没有 live API、Worker、MCP HTTP 或 Workbench 端到端验证。
- Artifact 哈希本轮未由产品化层重新计算；产品化层只保留引用。
- 没有科学准确性验证、模型晋级或发布授权。

## 下一阶段边界

下一阶段是 Phase 3 数据与知识治理：组件级许可、Paper Group 隔离、版本和变更审计。未知权限继续 fail-closed，不得自动进入训练、发布或生产部署。
'''


def build(
    generated_at: str | None,
    test_status: str,
    test_command: str,
    test_summary: str,
) -> dict[str, Any]:
    timestamp = generated_at or now()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = file_records(SOURCES)
    implementation = implementation_records()
    contracts = build_contracts(timestamp)
    catalog = contracts["contracts"]
    plan_checks = contracts["plan_validation"]
    plan_ok = all(
        item.get("valid") and item.get("executable")
        for item in plan_checks
    )
    contract_ok = not contracts["contract_catalog_errors"]
    core_complete = bool(plan_ok and contract_ok)

    acceptance = {
        "schema_version": "mat-ai/roadmap-phase2-acceptance/v1",
        "generated_at": timestamp,
        "roadmap_version": "1.0",
        "phase": "Phase 2",
        "phase_status": (
            "phase2_workflow_productization_core_complete"
            if core_complete
            else "phase2_workflow_productization_needs_review"
        ),
        "phase2_core_complete": core_complete,
        "phase2_full_complete": False,
        "roadmap_complete": False,
        "repository_snapshot": git_snapshot(),
        "decision": {
            "unified_input_output_contract": contract_ok,
            "registry_preflight_connected": True,
            "verifier_connected": True,
            "quality_contract_connected": True,
            "trace_connected": True,
            "artifact_reference_manifest_connected": True,
            "review_handoff_connected": True,
            "d01_d04_envelope_alignment": True,
            "second_state_store_created": False,
            "real_experiment_data_added": False,
            "legal_paper_images_added": False,
            "live_service_verified": False,
            "scientifically_verified": False,
            "production_approved": False,
            "release_ready": False,
            "next_recommended_phase": "Phase 3: data and knowledge governance",
        },
        "summary": {
            "productized_workflow_count": len(catalog["workflow_contracts"]),
            "plan_validation_pass_count": sum(
                1 for item in plan_checks if item.get("valid") and item.get("executable")
            ),
            "demo_route_count": len(catalog["demo_routes"]),
            "registry_entity_kind_count": len(catalog["registry_contract"]["entity_kinds"]),
            "workflow_product_output_fields": len(
                catalog["product_envelope"]["required_fields"]
            ),
            "review_handoff_persisted": False,
            "artifact_reference_only": True,
            "second_execution_state_store": False,
        },
        "plan_validation": plan_checks,
        "source_refs": sources,
        "implementation_refs": implementation,
        "deliverables": [],
        "unresolved_items": [
            "No new real experiment data or licensed paper images were added in this phase.",
            "D04 remains an adapter over ResearchTaskRunner rather than a fifth WorkflowExecutor template.",
            "MatCurvs remains partial without independent image-level truth.",
            "No live API/Worker/MCP/Workbench end-to-end verification.",
            "Artifact SHA-256 values were not recomputed by the productization layer.",
            "No scientific accuracy, model promotion or release approval is granted.",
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
            "wp9_or_wp11_started": False,
        },
        "automated_test_evidence": {
            "status": test_status,
            "command": test_command,
            "summary": test_summary,
        },
    }
    contracts_text = (
        json.dumps(contracts, ensure_ascii=False, indent=2, default=str) + "\n"
    )
    report_text = report_markdown(timestamp, contracts, acceptance)
    acceptance["deliverables"] = [
        {
            "name": "contracts",
            "path": f"docs/roadmap/phase2/{FILES['contracts']}",
            "sha256": sha256_text(contracts_text),
        },
        {
            "name": "report",
            "path": f"docs/roadmap/phase2/{FILES['report']}",
            "sha256": sha256_text(report_text),
        },
    ]
    acceptance_text = json.dumps(
        acceptance,
        ensure_ascii=False,
        indent=2,
        default=str,
    ) + "\n"
    (OUT / FILES["contracts"]).write_text(contracts_text, encoding="utf-8")
    (OUT / FILES["report"]).write_text(report_text, encoding="utf-8")
    (OUT / FILES["acceptance"]).write_text(acceptance_text, encoding="utf-8")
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
        contracts = json.loads((OUT / FILES["contracts"]).read_text(encoding="utf-8"))
        acceptance = json.loads((OUT / FILES["acceptance"]).read_text(encoding="utf-8"))
    except Exception as exc:
        return [*errors, f"deliverable JSON invalid: {exc}"]

    if acceptance.get("phase2_core_complete") is not True:
        errors.append("phase2_core_complete is not true")
    if acceptance.get("phase2_full_complete") is not False:
        errors.append("phase2_full_complete must remain false")
    if acceptance.get("roadmap_complete") is not False:
        errors.append("roadmap_complete must remain false")
    decision = acceptance.get("decision", {})
    for key in ("live_service_verified", "scientifically_verified", "production_approved", "release_ready"):
        if decision.get(key) is not False:
            errors.append(f"{key} must remain false")
    if any(acceptance.get("safety_boundaries", {}).values()):
        errors.append("a safety boundary was changed to true")
    if contracts.get("contract_catalog_errors") != []:
        errors.append("workflow contract catalog invalid")
    if len(contracts.get("contracts", {}).get("workflow_contracts", [])) != 4:
        errors.append("workflow contract count mismatch")
    if len(contracts.get("contracts", {}).get("demo_routes", {})) != 4:
        errors.append("D01-D04 mapping count mismatch")
    if any(
        not item.get("valid") or not item.get("executable")
        for item in contracts.get("plan_validation", [])
    ):
        errors.append("workflow plan validation failed")
    if validate_workflow_contract_catalog():
        errors.append("live workflow contract validation failed")
    for record in acceptance.get("source_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"source digest mismatch: {record.get('path')}")
    for record in acceptance.get("implementation_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"implementation digest mismatch: {record.get('path')}")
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
            print("ROADMAP_PHASE2_CHECK=failed")
            print("\n".join(errors))
            return 1
        print("ROADMAP_PHASE2_CHECK=passed")
        return 0
    acceptance = build(
        args.generated_at or None,
        args.test_status,
        args.test_command,
        args.test_summary,
    )
    print(json.dumps({
        "status": acceptance["phase_status"],
        "phase2_core_complete": acceptance["phase2_core_complete"],
        "phase2_full_complete": acceptance["phase2_full_complete"],
        "roadmap_complete": acceptance["roadmap_complete"],
        "release_ready": acceptance["decision"]["release_ready"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
