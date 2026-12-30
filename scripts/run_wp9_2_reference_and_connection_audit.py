#!/usr/bin/env python3
"""Build WP9.2 reference benchmarks and run connection/G8 read-only audits.

This command is intentionally limited to local generation and read-only checks.
It does not start shared services, download data, install packages, train models,
modify Holdout data, or perform Git write operations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import read_json, sha256_file, write_json
from matcurvs_patch.model_optimization.connection_audit import (
    audit_git_readonly,
    audit_http_mcp,
    audit_mcp_integration,
    audit_stdio_mcp,
    audit_tunnel,
)
from matcurvs_patch.model_optimization.reference_benchmarks import (
    DEFAULT_BENCHMARK_REL,
    assess_g7_readiness,
    build_reference_benchmark,
    evaluate_consistency_reports,
    evaluate_external_benchmark,
    evaluate_synthetic_benchmark,
    validate_frozen_benchmark,
)


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item).replace("|", "/") for item in row) + " |")
    return "\n".join(lines)


def _write_artifact_index(audit_dir: Path, benchmark_root: Path, root: Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for path in sorted(audit_dir.rglob("*")):
        if not path.is_file() or path.name in {"ARTIFACT_MANIFEST.json", "SHA256SUMS"}:
            continue
        entries.append({
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    for relative in (
        "deploy/mcp_registry.json",
        "configs/scientific_validation/independent_reference_benchmark.v1.json",
        "configs/scientific_validation/reference_benchmark_metrics.v1.json",
        "matcurvs_patch/model_optimization/reference_benchmarks.py",
        "matcurvs_patch/model_optimization/connection_audit.py",
        "scripts/build_wp9_reference_benchmark.py",
        "scripts/evaluate_reference_benchmark.py",
        "scripts/run_wp9_2_reference_and_connection_audit.py",
    ):
        path = root / relative
        if path.is_file():
            entries.append({
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    for relative in ("manifest.json", "freeze.json", "split_manifest.json"):
        path = benchmark_root / relative
        if path.is_file():
            entries.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    manifest = {
        "schema_version": "mat-ai/wp9.2-artifact-manifest/v1",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "artifacts": entries,
        "artifact_count": len(entries),
    }
    write_json(audit_dir / "ARTIFACT_MANIFEST.json", manifest)
    lines = [f"{item['sha256']}  {item['path']}" for item in entries]
    _write_text(audit_dir / "SHA256SUMS", "\n".join(lines))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--benchmark-root", default=str(DEFAULT_BENCHMARK_REL))
    parser.add_argument("--audit-dir", default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--stdio-timeout", type=float, default=45.0)
    args = parser.parse_args()
    root = Path(args.project_root).expanduser().resolve()
    benchmark = Path(args.benchmark_root)
    benchmark = benchmark if benchmark.is_absolute() else root / benchmark
    template = root / "docs" / "audit"
    candidate = template / f"wp9_2_reference_benchmark_{_now_stamp()}"
    audit_dir = Path(args.audit_dir).expanduser().resolve() if args.audit_dir else candidate
    if audit_dir.exists() and any(audit_dir.iterdir()):
        raise FileExistsError(f"audit directory already exists and is not empty: {audit_dir}")
    audit_dir.mkdir(parents=True, exist_ok=True)

    if args.rebuild or not (benchmark / "manifest.json").is_file():
        build_result = build_reference_benchmark(
            project_root=root,
            benchmark_root=benchmark,
            overwrite=args.rebuild,
        )
    else:
        build_result = validate_frozen_benchmark(benchmark, project_root=root)
    freeze_validation = validate_frozen_benchmark(benchmark, project_root=root)
    benchmark_manifest = read_json(benchmark / "manifest.json")
    synthetic_manifest = read_json(benchmark / "synthetic" / "manifest.json")
    external_manifest = read_json(benchmark / "external" / "manifest.json")
    external_sources = read_json(benchmark / "external" / "source_manifest.json")
    real_world_manifest = read_json(benchmark / "real_world" / "manifest.json")
    split_manifest = read_json(benchmark / "split_manifest.json")

    synthetic_eval = evaluate_synthetic_benchmark(benchmark, None)
    external_eval = evaluate_external_benchmark(benchmark, None)
    consistency_eval = evaluate_consistency_reports([])
    g7_assessment = assess_g7_readiness(benchmark, project_root=root)

    stdio = audit_stdio_mcp(root, timeout=args.stdio_timeout)
    http = audit_http_mcp(root)
    tunnel = audit_tunnel(root)
    mcp = audit_mcp_integration(
        root,
        timeout=args.stdio_timeout,
        stdio_audit=stdio,
        http_audit=http,
    )
    git_audit = audit_git_readonly(root)

    # Benchmark and metrics reports.
    write_json(audit_dir / "WP9_2_BENCHMARK_MANIFEST.json", {
        "benchmark_root": str(benchmark),
        "benchmark_manifest": benchmark_manifest,
        "synthetic_manifest": synthetic_manifest,
        "external_manifest": external_manifest,
        "real_world_manifest": real_world_manifest,
        "split_manifest": split_manifest,
        "freeze_validation": freeze_validation,
    })
    write_json(audit_dir / "WP9_2_LICENSE_AUDIT.json", {
        "sources": external_sources.get("sources") or [],
        "selection": external_sources.get("selection") or {},
        "unknown_or_pending_license_behavior": external_sources.get(
            "unknown_or_pending_license_behavior"
        ),
        "starrydata2_csv_is_image_truth": external_manifest.get(
            "starrydata2_csv_is_image_truth"
        ),
        "real_world_blocking_reasons": real_world_manifest.get("blocking_reasons") or [],
        "historical_holdout_reused": False,
    })
    write_json(audit_dir / "WP9_2_METRICS_SELF_CHECK.json", {
        "note": "No model predictions were supplied; null metrics are intentional.",
        "synthetic": synthetic_eval,
        "external": external_eval,
        "consistency": consistency_eval,
    })

    # Connection reports.
    write_json(audit_dir / "STDIO_CONNECTION_AUDIT.json", stdio)
    write_json(audit_dir / "TUNNEL_CONNECTION_AUDIT.json", tunnel)
    write_json(audit_dir / "MCP_INTEGRATION_AUDIT.json", mcp)
    write_json(audit_dir / "G8_0_GIT_READONLY_AUDIT.json", git_audit)
    write_json(audit_dir / "CONNECTION_TEST_EVIDENCE.json", {
        "schema_version": "mat-ai/wp9.2-connection-test-evidence/v1",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "stdio": {
            "status": stdio["status"],
            "server_count": stdio["stdio_server_count"],
            "expected_tool_count": stdio["expected_tool_count"],
            "observed_tool_count": stdio["observed_tool_count"],
            "negative_probes": stdio["negative_probes"],
        },
        "http_mcp": {
            "status": "requires_live_service",
            "live_shared_service_probe_performed": False,
        },
        "tunnel": {
            "configuration_status": tunnel["configuration_status"],
            "live_status": tunnel["status"],
            "public_network_probe_performed": False,
            "state_appears_stale": tunnel["runtime_checks"]["state_appears_stale"],
        },
        "mcp_integration": {
            "status": mcp["status"],
            "registered_server_count": mcp["registered_server_count"],
            "registered_tool_count": mcp["registered_tool_count"],
            "baseline_matches_registry": mcp["baseline_matches_registry"],
            "stdio_verified_servers": mcp["style_registered_stdio_verified_servers"],
            "trace_id_presence": mcp["trace_id_presence"],
        },
        "limitations": [
            "HTTP MCP live calls were not performed because shared services were not authorized to start or probe.",
            "Tunnel public reachability was not tested and a stale state file is not live proof.",
            "STDIO verification used isolated one-shot child processes.",
        ],
    })

    acceptance = {
        "schema_version": "mat-ai/wp9.2-acceptance/v1",
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "wp9_2_complete": bool(freeze_validation["ok"] and stdio["status"] == "verified"),
        "wp9_complete": False,
        "benchmark": {
            "id": benchmark_manifest.get("benchmark_id"),
            "version": benchmark_manifest.get("benchmark_version"),
            "freeze_valid": freeze_validation["ok"],
            "freeze_sha256": freeze_validation.get("freeze_sha256"),
            "synthetic": {
                "materialized": True,
                "samples": synthetic_manifest.get("sample_count"),
                "curves": synthetic_manifest.get("curve_count"),
                "scenarios": synthetic_manifest.get("scenario_count"),
                "split_counts": synthetic_manifest.get("split_counts"),
                "truth_origin": "generator_truth",
            },
            "external_reference": {
                "status": external_manifest.get("status"),
                "records": external_manifest.get("record_counts"),
                "materials_project": "blocked_license",
                "claim_ceiling": "agreement_only",
            },
            "real_world_consistency": {
                "status": real_world_manifest.get("status"),
                "materialized": False,
                "samples": 0,
                "claim_ceiling": "consistency_or_heuristic_only",
            },
        },
        "connection": {
            "stdio_status": stdio["status"],
            "stdio_servers_verified": sum(1 for item in stdio["servers"] if item.get("status") == "verified"),
            "stdio_tool_count": stdio["observed_tool_count"],
            "tunnel_configuration_status": tunnel["configuration_status"],
            "tunnel_live_status": tunnel["status"],
            "mcp_integration_status": mcp["status"],
            "registered_baseline": {
                "servers": mcp["registered_server_count"],
                "tools": mcp["registered_tool_count"],
                "matches_historical_7_44": mcp["baseline_matches_registry"],
            },
        },
        "g7": {
            "g7_ready": False,
            "requires_human_approval": True,
            "automatic_g7_pass": False,
            "note": g7_assessment.get("blocking_reasons_for_formal_g7"),
        },
        "release_and_science": {
            "scientifically_verified": False,
            "release_ready": False,
            "scientific_verification_note": "Benchmark construction is not scientific verification.",
        },
        "g8_0": {
            "read_only_audit_complete": True,
            "git_write_operations_performed": False,
            "head": git_audit.get("head"),
            "branch": git_audit.get("branch"),
        },
        "safety_boundaries": {
            "downloads_performed": False,
            "dependencies_installed": False,
            "models_trained_or_modified": False,
            "shared_services_started_stopped_or_restarted": False,
            "historical_round2_holdout_reused": False,
            "git_write_operations_performed": False,
        },
    }
    write_json(audit_dir / "WP9_2_ACCEPTANCE.json", acceptance)
    write_json(audit_dir / "WP9_2_G7_UPDATE_RECOMMENDATION.json", {
        "schema_version": "mat-ai/wp9.2-g7-update-recommendation/v1",
        "decision": "layered_benchmark_reevaluation_allowed_formal_g7_not_passed",
        "g7_ready": False,
        "automatic_g7_pass": False,
        "requires_human_approval": True,
        "assessment": g7_assessment,
        "recommended_next_step": (
            "Keep G7 open. Permit scoped synthetic regression and licensed numeric "
            "agreement evaluation after human review of this frozen benchmark. Do not "
            "claim human Gold accuracy, real-paper generalization, release readiness or WP10 promotion."
        ),
    })

    # Markdown reports.
    synthetic_rows = [
        [name, count]
        for name, count in (synthetic_manifest.get("split_counts") or {}).items()
    ]
    synthetic_table = _md_table(["split", "samples"], synthetic_rows)
    external_rows = [
        [source, details.get("admission_status"), details.get("records"), details.get("claims")]
        for source, details in (external_manifest.get("sources") or {}).items()
    ]
    external_table = _md_table(["来源", "准入状态", "记录数", "允许主张"], external_rows)
    source_rows = [
        [
            source.get("dataset_id"),
            source.get("license_status"),
            source.get("evaluation_allowed"),
            source.get("admission_status"),
        ]
        for source in external_sources.get("sources") or []
    ]
    license_table = _md_table(["来源", "许可状态", "评估权限", "Benchmark 准入"], source_rows)
    stdio_rows = [
        [
            item.get("server"),
            item.get("status"),
            item.get("expected_tool_count"),
            len(item.get("observed_tools") or []),
            item.get("minimal_call", {}).get("tool"),
            item.get("elapsed_seconds"),
        ]
        for item in stdio.get("servers") or []
    ]
    stdio_table = _md_table(["Server", "状态", "期望工具", "实际工具", "最小调用", "耗时(s)"], stdio_rows)
    mcp_rows = [
        [
            item.get("server"),
            item.get("expected_tool_count"),
            item.get("observed_tool_count"),
            item.get("stdio_status"),
            item.get("http_live_status"),
        ]
        for item in mcp.get("per_server") or []
    ]
    mcp_table = _md_table(["Server", "基线工具数", "STDIO 实际", "STDIO 状态", "HTTP 实时状态"], mcp_rows)

    implementation = f"""# WP9.2 Independent Reference Benchmark 实施报告

## 结论

WP9.2 已在本地完成基准建设和连接层只读/受控验证，**没有宣布 G7 或科学验证通过**。

- Synthetic Ground Truth 已物化：{synthetic_manifest.get('sample_count')} 个样本，{synthetic_manifest.get('curve_count')} 条曲线，覆盖 {synthetic_manifest.get('scenario_count')} 个场景。
- External Reference 仅纳入许可已确认的数值记录：Starrydata2 {external_manifest.get('record_counts', {}).get('starrydata2_numeric_curves')} 条曲线、JARVIS {external_manifest.get('record_counts', {}).get('jarvis_numeric_properties')} 条属性记录；Materials Project 保持 `blocked_license`。
- Real-world Consistency 没有逐图授权证据，保持 `blocked_not_materialized`，未物化任何论文图片。
- Human Gold 规范和历史 WP9.0 审计保留，没有被覆盖或替代。
- 历史 Round 2 Holdout 未复用，未用于调参或晋级。

## 三层 Benchmark 边界

### 1. Synthetic Ground Truth

真值全部来自确定性生成过程，不使用模型预测或伪标签。场景族与参数族按 split 隔离：

{synthetic_table}

允许主张：`synthetic_reference_accuracy`、冻结生成器上的相对回归测量。禁止映射为 `human_gold_accuracy`、真实论文泛化或生产可用准确率。

### 2. External Reference

{external_table}

外部数值只支持 Agreement。Starrydata2 CSV 不等于图像掩码、像素轨迹、Legend 绑定或人工 Gold 真值。JARVIS 的 `ehull` 因单位仍待确认而未纳入。

### 3. Real-world Consistency

当前状态为 `blocked_not_materialized`。没有逐图明确使用权时，不把论文图像放入正式 Benchmark；获得授权后也只能先做稳定性、连续性、单调性、单位和引用完整性检查。没有独立数值参考时不能报告 Accuracy，只能报告 Consistency 或 Heuristic。

## 冻结与可复现性

- Benchmark 根目录：`{benchmark}`
- 冻结校验：`ok={freeze_validation.get('ok')}`，检查文件 {freeze_validation.get('checked_files')} 个，外部绑定 {freeze_validation.get('external_bindings_checked')} 个。
- `freeze.json` SHA-256：`{freeze_validation.get('freeze_sha256')}`
- 根摘要：`{freeze_validation.get('freeze_root_digest')}`

## 连接层与 G8.0

STDIO 隔离验证结果见 `STDIO_CONNECTION_AUDIT.md`；Tunnel 配置为 `{tunnel.get('configuration_status')}`，实时状态为 `{tunnel.get('status')}`；MCP 注册基线为 {mcp.get('registered_server_count')} Servers / {mcp.get('registered_tool_count')} Tools。G8.0 只读 Git 审计已完成，未执行任何 Git 写操作。

## 不成立的结论

- `wp9_complete` 仍为 `false`。
- `g7_ready` 仍为 `false`。
- `scientifically_verified` 仍为 `false`。
- `release_ready` 仍为 `false`。
- 本阶段完成的是基准建设与受控验证，不是正式模型晋级。
"""
    _write_text(audit_dir / "WP9_2_IMPLEMENTATION_REPORT.md", implementation)

    license_md = f"""# WP9.2 许可与使用权限审计

## 来源权限矩阵

{license_table}

## 处理规则

- Materials Project 的许可和评估权限仍为 `pending_review`，因此只保留本地元数据审计，不纳入正式参考记录。
- Starrydata2 官方元数据与曲线 CSV 可按 CC BY 4.0 用于数值 Agreement；原论文图片和独立标注不在该许可自动扩展范围内。
- JARVIS-DFT 3D 数值表可按 CC BY 4.0 使用明确字段；`ehull` 单位冲突仍为 `pending_review`，本基准不采用该字段。
- 未确认来源一律 fail-closed；下载权限、训练权限、评估权限和再分发权限分开判断。
"""
    _write_text(audit_dir / "WP9_2_LICENSE_AUDIT.md", license_md)

    metrics_md = f"""# WP9.2 指标与评估脚本自检

本次没有输入模型预测，因此曲线计数、掩码 IoU、数值恢复和外部 Agreement 的指标值均按契约返回 `null`，而不是 0。缺失预测、显式 `abstain` 与 `error` 分开计数，三者都不算正确。

- Synthetic 样本数：{synthetic_eval.get('benchmark_samples')}
- External 参考记录数：{external_eval.get('reference_records')}
- Real-world 样本数：0（未物化）
- 评估入口：`scripts/evaluate_reference_benchmark.py`

## 允许的指标表达

- Synthetic：生成器域内 accuracy、回归对比和故障分类覆盖。
- External：仅 Agreement、MAE、RMSE、覆盖率、缺失率和 out-of-domain 比例。
- Real-world：仅 Consistency、Heuristic 和人工复核相关失败率。

报告中没有为 Synthetic 或 External 结果生成 `human_gold_accuracy` 字段。
"""
    _write_text(audit_dir / "WP9_2_METRICS_REPORT.md", metrics_md)

    g7_layers = g7_assessment.get("layers") or {}
    g7_md = f"""# WP9.2 G7 更新建议

## 结论

G7 改为**分层准入评估机制已经建立，但 G7 本身仍未通过**。

- `g7_ready = false`
- `automatic_g7_pass = false`
- `requires_human_approval = true`
- `scientifically_verified = false`
- `release_ready = false`

## 分层适用边界

| 层 | 当前状态 | 允许主张 | 不能推导的结论 |
| --- | --- | --- | --- |
| Synthetic Ground Truth | 可用于生成器域内评估 | 生成器域内 accuracy、相对回归 | 真实论文泛化、人工 Gold accuracy |
| External Reference | 可用于许可范围内的数值 Agreement | Agreement、MAE/RMSE | 图像掩码精度、像素真值、人工 Gold accuracy |
| Real-world Consistency | `blocked_not_materialized` | 授权后仅 Consistency / Heuristic | 无独立参考时的 Accuracy |
| Human Gold | 仍未物化 | 完成双人独立标注与仲裁后另行审查 | 当前不能报告 |

## 建议

1. 允许人工审核后，用冻结 Benchmark 做分层、限定范围的重评。
2. 继续保持 `g7_ready=false`，直到真实论文图像权利、独立 Human Gold 和批准流程补齐。
3. 不自动进入 WP10 正式模型晋级，不创建正式 Release Manifest。

完整机器可读判断见 `WP9_2_G7_UPDATE_RECOMMENDATION.json`。
"""
    _write_text(audit_dir / "WP9_2_G7_UPDATE_RECOMMENDATION.md", g7_md)

    stdio_md = f"""# STDIO MCP 连接审计

状态：`{stdio.get('status')}`。本次审计为每个 Server 启动独立的一次性子进程，不接触已有长期运行的 STDIO MCP 进程。

{stdio_table}

## 负面测试

- 不存在的 Server 模块：`{stdio.get('negative_probes', {}).get('abnormal_exit', {}).get('status')}`
- 初始化超时：`{stdio.get('negative_probes', {}).get('timeout', {}).get('status')}`，耗时 {stdio.get('negative_probes', {}).get('timeout', {}).get('elapsed_seconds')} s

## 限制

最小调用只验证协议初始化、Tool List、Schema 和只读调用路径；它不证明业务结果科学正确，也不等于 HTTP 共享服务已可用。
"""
    _write_text(audit_dir / "STDIO_CONNECTION_AUDIT.md", stdio_md)

    tunnel_md = f"""# Tunnel 连接审计

- 配置与重连逻辑：`{tunnel.get('configuration_status')}`
- 本地实时状态：`{tunnel.get('status')}`
- 公网连通性：`{tunnel.get('public_connection_status')}`（未执行公网探测）
- 记录 URL：`{tunnel.get('public_url_recorded')}`

## 本地状态检查

- Daemon PID：{tunnel.get('runtime_checks', {}).get('daemon_pid')}，存活：{tunnel.get('runtime_checks', {}).get('daemon_pid_alive')}
- Child PID：{tunnel.get('runtime_checks', {}).get('child_pid')}，存活：{tunnel.get('runtime_checks', {}).get('child_pid_alive')}
- 本地端口：{tunnel.get('runtime_checks', {}).get('loopback_port')}，开放：{tunnel.get('runtime_checks', {}).get('loopback_port_open')}
- 状态文件疑似过期：{tunnel.get('runtime_checks', {}).get('state_appears_stale')}

未启动、停止、重启或修改任何 Tunnel/SSH/网络配置。已有配置和测试文件已做 SHA-256 记录；实时公网验证需要单独授权。
"""
    _write_text(audit_dir / "TUNNEL_CONNECTION_AUDIT.md", tunnel_md)

    mcp_md = f"""# MCP 集成审计

- 注册基线：{mcp.get('registered_server_count')} Servers / {mcp.get('registered_tool_count')} Tools
- 与历史 7 / 44 基线一致：{mcp.get('baseline_matches_registry')}
- 隔离 STDIO 已验证：{mcp.get('style_registered_stdio_verified_servers')} 个 Server，{mcp.get('stdio_verified_tool_count')} 个 Tool
- HTTP 共享服务：`requires_live_service`，未启动或重启

{mcp_table}

## Trace 与错误传播

`trace_id` 是否存在于最小调用响应：{mcp.get('trace_id_presence')}。缺失时报告为 `false`，没有人工补写假 Trace ID。错误传播、异常退出和超时证据见 `CONNECTION_TEST_EVIDENCE.json`。
"""
    _write_text(audit_dir / "MCP_INTEGRATION_AUDIT.md", mcp_md)

    git_md = f"""# G8.0 Git 只读审计

- HEAD：`{git_audit.get('head')}`
- Branch：`{git_audit.get('branch')}`
- 工作区状态行数：{git_audit.get('porcelain_line_count')}
- Staged / Unstaged / Untracked：{git_audit.get('staged_count')} / {git_audit.get('unstaged_count')} / {git_audit.get('untracked_count')}

## 版本固化建议

本阶段只输出建议，未执行 `git add`、`commit`、`push`、`merge` 或 `tag`。建议在人工验收 WP9.2 报告和 Benchmark 冻结指纹后，再按明确白名单进行暂存；历史 Holdout、运行时数据库、日志、临时测试目录和未审核生成产物不应进入提交。

完整分组、关键资产指纹和建议步骤见 `G8_0_GIT_READONLY_AUDIT.json`。
"""
    _write_text(audit_dir / "G8_0_GIT_READONLY_AUDIT.md", git_md)

    artifact_manifest = _write_artifact_index(audit_dir, benchmark, root)
    print(json.dumps({
        "ok": acceptance["wp9_2_complete"],
        "audit_dir": str(audit_dir),
        "benchmark_root": str(benchmark),
        "freeze_sha256": freeze_validation.get("freeze_sha256"),
        "stdio_status": stdio.get("status"),
        "tunnel_status": tunnel.get("status"),
        "mcp_integration_status": mcp.get("status"),
        "g7_ready": False,
        "release_ready": False,
        "artifact_count": artifact_manifest.get("artifact_count"),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if acceptance["wp9_2_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
