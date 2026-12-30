#!/usr/bin/env python3
"""Build and verify the ROADMAP 1.0 Phase 5 offline release preflight package."""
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

from matcurvs_patch.runtime.phase5_release_preflight import (  # noqa: E402
    GATE_STATUSES,
    PHASE5_INPUT_FILES,
    PHASE5_VIEW_SCHEMA,
    REQUIRED_GATE_IDS,
    build_phase5_release_preflight_view,
    input_fingerprints,
    view_signature,
)


OUT = ROOT / "docs/roadmap/phase5"
FILES = {
    "matrix": "MAT_AI_RELEASE_PREFLIGHT_MATRIX.json",
    "acceptance": "MAT_AI_PHASE5_ACCEPTANCE.json",
    "report": "MAT_AI_PHASE5_REPORT.md",
}
REQUIRED = tuple(FILES.values())
CHECKSUMS = "SHA256SUMS"

IMPLEMENTATION_REFS = (
    "matcurvs_patch/runtime/phase5_release_preflight.py",
    "scripts/build_roadmap_phase5.py",
    "scripts/run_roadmap_phase5_live_probe.py",
    "agent/tests/test_roadmap_phase5.py",
)


def now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
        "git_write_operations_performed_by_phase5": False,
    }


def _core_conditions(
    view: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> dict[str, bool]:
    summary = view.get("summary", {})
    decision = view.get("decision", {})
    gates = view.get("gates", [])
    gate_ids = [gate.get("gate_id") for gate in gates if isinstance(gate, dict)]
    return {
        "input_evidence_loaded_without_errors": view.get("input_load_errors") == [],
        "input_files_unchanged_during_build": before == after,
        "required_gate_set_exact": (
            len(gate_ids) == len(REQUIRED_GATE_IDS)
            and set(gate_ids) == set(REQUIRED_GATE_IDS)
            and len(gate_ids) == len(set(gate_ids))
        ),
        "all_gate_statuses_in_contract": all(
            gate.get("status") in GATE_STATUSES
            for gate in gates
            if isinstance(gate, dict)
        ),
        "historical_offline_gates_complete": (
            summary.get("passed_offline_gate_count") == 4
            and summary.get("gate_status_counts", {}).get("offline_tested") == 3
            and summary.get("gate_status_counts", {}).get("contract_verified")
            == 1
        ),
        "live_presence_probe_is_recorded_without_overclaim": (
            summary.get("live_presence_probe_executed") is True
            and summary.get("running_service_detected") is False
            and summary.get("live_network_requests_executed") is False
            and decision.get("live_verified") is False
        ),
        "live_deployment_and_rollback_remain_unverified": (
            decision.get("live_verified") is False
            and decision.get("isolated_deployment_verified") is False
            and decision.get("rollback_verified") is False
        ),
        "release_manifest_not_created_or_allowed": (
            decision.get("release_manifest_created") is False
            and decision.get("release_manifest_creation_allowed") is False
            and summary.get("formal_release_manifest_created") is False
        ),
        "release_and_promotion_remain_blocked": (
            decision.get("release_ready") is False
            and decision.get("production_promotion_allowed") is False
            and decision.get("wp11_allowed") is False
            and decision.get("roadmap_complete") is False
        ),
        "wp6_blocker_baseline_preserved": (
            summary.get("wp6_blocker_count") == 18
            and summary.get("wp6_unresolved_blocker_count") == 15
            and summary.get("wp6_formal_release_blocking_count") == 13
            and summary.get("wp6_core_agent_blocking_count") == 1
        ),
        "seven_mandatory_gates_preserved": (
            summary.get("mandatory_gate_count") == 7
            and summary.get("mandatory_gate_unresolved_count") == 5
        ),
        "profile_admission_remains_fail_closed": (
            summary.get("profile_count") == 5
            and summary.get("profile_admitted_count") == 0
            and summary.get("profile_blocked_count") == 3
            and summary.get("profile_excluded_count") == 2
        ),
        "model_families_remain_unpromoted": (
            summary.get("model_family_count") == 4
            and summary.get("model_production_approved_family_count") == 0
        ),
        "mcp_contract_baseline_preserved": (
            summary.get("mcp_server_count") == 7
            and summary.get("mcp_tool_count") == 44
        ),
    }


def _markdown_gate_table(view: dict[str, Any]) -> str:
    rows: list[str] = []
    for gate in view.get("gates", []):
        reasons = gate.get("blocking_reasons", [])
        reason_text = ", ".join(reasons[:3]) if reasons else "—"
        rows.append(
            "| "
            + " | ".join([
                f"`{gate['gate_id']}`",
                gate["status"],
                "yes" if gate.get("passed") is True else "no",
                reason_text,
            ])
            + " |"
        )
    return "\n".join(rows)


def _markdown_action_table(view: dict[str, Any]) -> str:
    rows: list[str] = []
    for action in view.get("open_blocker_actions", []):
        rows.append(
            "| "
            + " | ".join([
                f"`{action.get('blocker_id')}`",
                str(action.get("current_status") or ""),
                str(action.get("priority") or ""),
                str(action.get("owner_work_package") or ""),
                str(action.get("title") or "").replace("|", "/"),
            ])
            + " |"
        )
    return "\n".join(rows)


def _markdown_authorization_table(view: dict[str, Any]) -> str:
    rows: list[str] = []
    for item in view.get("authorization_requirements", []):
        rows.append(
            "| "
            + " | ".join([
                f"`{item.get('authorization_id')}`",
                str(item.get("scope") or "").replace("|", "/"),
                "yes" if item.get("recorded") is True else "no",
            ])
            + " |"
        )
    return "\n".join(rows)


def report_markdown(
    timestamp: str,
    view: dict[str, Any],
    acceptance: dict[str, Any],
) -> str:
    summary = view["summary"]
    decision = view["decision"]
    inventory = view["service_inventory"]
    rollback = view["rollback"]
    tests = acceptance["automated_test_evidence"]
    boundaries = acceptance["safety_boundaries"]
    mcp_lines = [
        f"- `{item.get('name')}`：端口 `{item.get('port')}`，"
        f"`{item.get('http_path')}`，工具 {item.get('tool_count')} 个，"
        "`live_verified=false`。"
        for item in inventory.get("mcp_servers", [])
    ]
    return f'''# MAT-AI ROADMAP 1.0 Phase 5：平台与发布离线预检报告

生成时间：`{timestamp}`

## 结论

- Phase 5 离线预检完成：`{str(acceptance['phase5_preflight_complete']).lower()}`。
- Phase 5 全量完成：`false`。当前只执行了只读服务存在性探针；没有发现运行中服务，因此未执行 API/Worker/MCP/Workbench 协议验收，也未执行隔离部署或真实回滚。
- 实时服务已验证：`{str(decision['live_verified']).lower()}`；隔离部署已验证：`{str(decision['isolated_deployment_verified']).lower()}`；真实回滚已验证：`{str(decision['rollback_verified']).lower()}`。
- 只读服务存在性探针已执行：`{str(summary['live_presence_probe_executed']).lower()}`；发现运行服务：`{str(summary['running_service_detected']).lower()}`；HTTP/MCP 协议请求已执行：`{str(summary['live_network_requests_executed']).lower()}`。
- 正式 Release Manifest 已创建：`false`；发布就绪：`{str(decision['release_ready']).lower()}`；生产晋级/WP11：`{str(decision['production_promotion_allowed']).lower()}` / `{str(decision['wp11_allowed']).lower()}`。
- 整个 ROADMAP 1.0 未完成：`roadmap_complete=false`。

本报告绑定现有证据并检查离线门禁；仅执行本地进程、监听端口和内核 socket 存在性快照，不启动、停止、重启或调用服务，也不修改生产、模型、数据或环境。

## 发布前置矩阵

| 门禁 | 状态 | 通过 | 主要阻断原因 |
| --- | --- | --- | --- |
{_markdown_gate_table(view)}

通过项仅表示来源可读、MCP/Workbench 静态契约一致或历史证据可复核。`offline_tested` 和 `contract_verified` 都不会被提升为 live、部署、回滚、科学或生产验证。

## 基线核对

- WP6.6.5 发布阻断：{summary['wp6_blocker_count']} 项，未关闭 {summary['wp6_unresolved_blocker_count']} 项；其中正式发布阻断 {summary['wp6_formal_release_blocking_count']} 项，核心 Agent 阻断 {summary['wp6_core_agent_blocking_count']} 项。
- 强制保留门禁：{summary['mandatory_gate_count']} 项，未关闭 {summary['mandatory_gate_unresolved_count']} 项。
- WP8 未关闭行动：{summary['wp8_unresolved_action_count']} 项。
- 发布 profile：{summary['profile_count']} 个，准入 {summary['profile_admitted_count']}、阻断 {summary['profile_blocked_count']}、排除 {summary['profile_excluded_count']}。
- 模型族：{summary['model_family_count']} 类，生产批准 {summary['model_production_approved_family_count']} 类。
- G7、G9 和外部数据生产授权均未关闭；Stage 8 开放门禁保持 `{", ".join(view['stage8_gate_summary'].get('open_gate_ids', []))}`。

## 环境、GPU 与科学证据边界

- WP6.6.2 四个 profile 的干净重建证据为历史实测，可作为离线输入；本轮未重新创建环境，也不等于当前隔离部署通过。
- WP6.6.3 的历史 GPU 完整性与有界模型推理证据可用，但 `scientific_accuracy_independently_verified=false`，且本轮未复跑 GPU 探针。
- WP9.2 仅形成分层 Independent Reference Benchmark；`g7_ready=false`，Synthetic/Agreement/Consistency 不能替代 Human Gold Accuracy。
- WP10.12 保留 BandGap 历史 RF 基线；`g9_candidate_acceptance_passed=false`、`candidate_promoted=false`、`wp11_release_candidate_allowed=false`。

## 服务与 Workbench 静态契约

- MCP 注册表：{summary['mcp_server_count']} 个 Server、{summary['mcp_tool_count']} 个工具，与既有 7/44 基线一致。
- Compose 静态拓扑包含 {summary['compose_service_count']} 个服务；只读解析不代表服务正在运行。
- Workbench 只读路由静态契约：`{str(inventory['workbench_contract_verified']).lower()}`；真实浏览器/API 链路：`live_verified=false`。
- 只读服务存在性探针：`{str(inventory['presence_probe_executed']).lower()}`；发现运行服务：`{str(inventory['running_service_detected']).lower()}`；协议级 live 探测：`{str(inventory['protocol_level_live_acceptance_executed']).lower()}`。
- 探针状态：`{inventory['live_presence_probe_status']}`。未发现匹配服务进程、预期服务监听端口或内核注册的 OCR/Plottracer socket；残留文件或静态清单不会被当作运行服务。

### MCP Server 清单

{chr(10).join(mcp_lines)}

## 隔离部署与回滚前置条件

- 回滚执行状态：`{rollback['status']}`；`executed={str(rollback['executed']).lower()}`；`actual_rollback_verified={str(rollback['actual_rollback_verified']).lower()}`。
- 回滚前置条件满足：`{str(rollback['prerequisites_met']).lower()}`；生产状态已修改：`{str(rollback['production_state_modified']).lower()}`。
- 当前阻断包括：`{", ".join(rollback['preflight_blockers'])}`。
- 缺少正式 Release Manifest、真实上一稳定版本、隔离 V1/V2 制品和单独的真实回滚授权；回滚方案与就绪审计不能代替执行证据。

## 待授权操作

| 授权项 | 范围 | 已完成 |
| --- | --- | --- |
{_markdown_authorization_table(view)}

本轮未记录任何新授权，也未执行上表操作。如需启动或重启当前服务、在当前运行环境探测端口/进程、下载安装依赖、创建隔离部署或执行真实回滚，必须按具体范围再次申请。

## 未关闭阻断行动

| Blocker | 状态 | 优先级 | 责任工作包 | 标题 |
| --- | --- | --- | --- | --- |
{_markdown_action_table(view)}

## 自动化验证

- 状态：`{tests['status']}`。
- 命令：`{tests['command']}`。
- 结果：`{tests['summary']}`。
- 核心条件：`{json.dumps(acceptance['core_conditions'], ensure_ascii=False, sort_keys=True)}`。

## 安全边界

- 启停或重启服务：{boundaries['services_started_stopped_or_restarted']}。
- 执行只读服务存在性探针：{boundaries['live_service_presence_probe_executed']}。
- 执行API/Worker/MCP/Workbench协议级实时探测：{boundaries['live_service_protocol_probe_executed']}。
- 创建隔离部署或修改当前环境：{boundaries['isolated_deployment_or_environment_change_executed']}。
- 执行真实回滚：{boundaries['real_rollback_executed']}。
- 创建正式Release Manifest：{boundaries['formal_release_manifest_created']}。
- 安装或升级依赖：{boundaries['dependencies_installed_or_upgraded']}。
- 下载模型或数据：{boundaries['models_or_data_downloaded']}。
- 训练、微调或修改模型权重：{boundaries['model_training_or_weight_change_executed']}。
- 修改生产配置、数据库或业务数据：{boundaries['production_config_database_or_data_modified']}。
- 修改或重跑MatCurvs Holdout：{boundaries['matcurvs_holdout_modified_or_rerun']}。
- Git写操作：{boundaries['git_write_operations_performed']}。
- 进入WP9、WP10、WP11或正式部署：{boundaries['next_roadmap_stage_or_deployment_started']}。

## 下一阶段边界

Phase 5 离线预检完成后停止。任何真实 live 验收、隔离部署、环境重审、真实回滚、正式 Release Manifest 或生产晋级都必须另行授权；不得把本报告中的 `offline_tested` 或 `contract_verified` 改写成 `live_verified`、`scientifically_verified` 或 `release_ready=true`。
'''


def build(
    generated_at: str | None,
    test_status: str,
    test_command: str,
    test_summary: str,
) -> dict[str, Any]:
    timestamp = generated_at or now()
    OUT.mkdir(parents=True, exist_ok=True)
    before = input_fingerprints(ROOT)
    view = build_phase5_release_preflight_view(ROOT, generated_at=timestamp)
    after = input_fingerprints(ROOT)
    if before != after:
        raise RuntimeError("Phase 5 input files changed while building the offline view")

    conditions = _core_conditions(view, before, after)
    core_complete = all(conditions.values())
    decision = view["decision"]
    acceptance = {
        "schema_version": "mat-ai/roadmap-phase5-acceptance/v1",
        "generated_at": timestamp,
        "roadmap_version": "1.0",
        "phase": "Phase 5",
        "phase_status": (
            "phase5_offline_preflight_complete_runtime_authorization_required"
            if core_complete
            else "phase5_offline_preflight_incomplete"
        ),
        "phase5_preflight_complete": core_complete,
        "phase5_full_complete": False,
        "phase5_full_complete_reason": (
            "live service acceptance, isolated deployment and real rollback "
            "were not authorized or executed"
        ),
        "roadmap_complete": False,
        "repository_snapshot": git_snapshot(),
        "core_conditions": conditions,
        "decision": decision,
        "summary": view["summary"],
        "gate_states": {
            gate["gate_id"]: {
                "status": gate["status"],
                "passed": gate["passed"],
                "release_blocking": gate["release_blocking"],
                "blocking_reasons": gate["blocking_reasons"],
            }
            for gate in view["gates"]
        },
        "authorization_requirements": view["authorization_requirements"],
        "external_dependencies": view["external_dependencies"],
        "source_refs": before,
        "implementation_refs": implementation_records(),
        "deliverables": [],
        "epistemic_boundaries": view["epistemic_boundaries"],
        "safety_boundaries": {
            "services_started_stopped_or_restarted": False,
            "live_service_presence_probe_executed": decision.get(
                "live_presence_probe_executed", False
            ),
            "live_service_protocol_probe_executed": False,
            "isolated_deployment_or_environment_change_executed": False,
            "real_rollback_executed": False,
            "formal_release_manifest_created": False,
            "dependencies_installed_or_upgraded": False,
            "models_or_data_downloaded": False,
            "model_training_or_weight_change_executed": False,
            "production_config_database_or_data_modified": False,
            "matcurvs_holdout_modified_or_rerun": False,
            "git_write_operations_performed": False,
            "next_roadmap_stage_or_deployment_started": False,
        },
        "automated_test_evidence": {
            "status": test_status,
            "command": test_command,
            "summary": test_summary,
        },
    }

    matrix_text = json.dumps(view, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    report_text = report_markdown(timestamp, view, acceptance)
    acceptance["deliverables"] = [
        {
            "name": "matrix",
            "path": f"docs/roadmap/phase5/{FILES['matrix']}",
            "sha256": sha256_text(matrix_text),
        },
        {
            "name": "report",
            "path": f"docs/roadmap/phase5/{FILES['report']}",
            "sha256": sha256_text(report_text),
        },
    ]
    acceptance_text = (
        json.dumps(acceptance, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    (OUT / FILES["matrix"]).write_text(matrix_text, encoding="utf-8")
    (OUT / FILES["report"]).write_text(report_text, encoding="utf-8")
    (OUT / FILES["acceptance"]).write_text(acceptance_text, encoding="utf-8")
    checksum_lines = [
        f"{sha256_text(matrix_text)}  {FILES['matrix']}",
        f"{sha256_text(acceptance_text)}  {FILES['acceptance']}",
        f"{sha256_text(report_text)}  {FILES['report']}",
    ]
    (OUT / CHECKSUMS).write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return acceptance


def verify() -> list[str]:
    errors: list[str] = []
    for name in REQUIRED:
        if not (OUT / name).is_file():
            errors.append(f"missing deliverable: {name}")
    if errors:
        return errors

    matrix = json.loads((OUT / FILES["matrix"]).read_text(encoding="utf-8"))
    acceptance = json.loads((OUT / FILES["acceptance"]).read_text(encoding="utf-8"))
    if matrix.get("schema_version") != PHASE5_VIEW_SCHEMA:
        errors.append("unexpected matrix schema version")
    if acceptance.get("phase5_preflight_complete") is not True:
        errors.append("phase5_preflight_complete is not true")
    if acceptance.get("phase5_full_complete") is not False:
        errors.append("phase5_full_complete must remain false")
    if acceptance.get("roadmap_complete") is not False:
        errors.append("roadmap_complete must remain false")
    decision = acceptance.get("decision", {})
    for key in (
        "live_verified",
        "isolated_deployment_verified",
        "rollback_verified",
        "release_manifest_creation_allowed",
        "release_manifest_created",
        "release_ready",
        "production_promotion_allowed",
        "wp11_allowed",
        "roadmap_complete",
    ):
        if decision.get(key) is not False:
            errors.append(f"decision.{key} must remain false")

    if (ROOT / "data/release_manifest.json").exists():
        errors.append("formal release manifest unexpectedly exists")

    summary = matrix.get("summary", {})
    expected_summary = {
        "gate_count": 13,
        "passed_offline_gate_count": 4,
        "unresolved_gate_count": 9,
        "wp6_blocker_count": 18,
        "wp6_unresolved_blocker_count": 15,
        "wp6_formal_release_blocking_count": 13,
        "wp6_core_agent_blocking_count": 1,
        "mandatory_gate_count": 7,
        "mandatory_gate_unresolved_count": 5,
        "profile_count": 5,
        "profile_admitted_count": 0,
        "model_family_count": 4,
        "model_production_approved_family_count": 0,
        "mcp_server_count": 7,
        "mcp_tool_count": 44,
        "live_presence_probe_executed": True,
        "running_service_detected": False,
        "live_network_requests_executed": False,
        "live_verified": False,
        "isolated_deployment_verified": False,
        "real_rollback_verified": False,
        "formal_release_manifest_created": False,
        "formal_release_manifest_creation_allowed": False,
        "release_ready": False,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            errors.append(
                f"summary mismatch for {key}: {summary.get(key)!r} != {expected!r}"
            )
    expected_counts = {
        "contract_verified": 1,
        "offline_tested": 3,
        "requires_live_service": 1,
        "requires_isolated_deployment_authorization": 1,
        "requires_real_rollback_authorization": 1,
        "external_dependency": 2,
        "blocked": 4,
    }
    if summary.get("gate_status_counts") != expected_counts:
        errors.append("gate status counts changed")

    for record in acceptance.get("source_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"source digest mismatch: {record.get('path')}")
    current_inputs = input_fingerprints(ROOT)
    if current_inputs != acceptance.get("source_refs"):
        errors.append("current input fingerprints differ from acceptance")
    for record in acceptance.get("implementation_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"implementation digest mismatch: {record.get('path')}")
    for deliverable in acceptance.get("deliverables", []):
        path = ROOT / str(deliverable.get("path") or "")
        if not path.is_file() or sha256(path) != deliverable.get("sha256"):
            errors.append(f"deliverable digest mismatch: {deliverable.get('path')}")

    current_view = build_phase5_release_preflight_view(ROOT)
    if view_signature(current_view) != view_signature(matrix):
        errors.append("current offline gate decisions no longer match matrix")

    checksum_file = OUT / CHECKSUMS
    if not checksum_file.is_file():
        errors.append("missing SHA256SUMS")
    else:
        for line in checksum_file.read_text(encoding="utf-8").splitlines():
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append("invalid SHA256SUMS line")
                continue
            expected, name = parts
            path = OUT / name
            if not path.is_file() or sha256(path) != expected:
                errors.append(f"checksum mismatch: {name}")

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
            print("ROADMAP_PHASE5_CHECK=failed")
            print("\n".join(errors))
            return 1
        print("ROADMAP_PHASE5_CHECK=passed")
        return 0
    acceptance = build(
        args.generated_at or None,
        args.test_status,
        args.test_command,
        args.test_summary,
    )
    print(json.dumps({
        "status": acceptance["phase_status"],
        "phase5_preflight_complete": acceptance["phase5_preflight_complete"],
        "phase5_full_complete": acceptance["phase5_full_complete"],
        "live_verified": acceptance["decision"]["live_verified"],
        "rollback_verified": acceptance["decision"]["rollback_verified"],
        "release_ready": acceptance["decision"]["release_ready"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
