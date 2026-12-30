#!/usr/bin/env python3
"""Generate the WP9 pre-G7 historical audit and scientific-evaluation contracts.

This script is read-only with respect to data, models, services and Git.  It
does not materialize a Gold Dataset or run a scientific benchmark because G7
has not been approved and no independent human Ground Truth exists yet.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import sha256_file, write_json  # noqa: E402
from matcurvs_patch.model_optimization.scientific_validation import (  # noqa: E402
    ANNOTATION_PROTOCOL_PATH,
    GOLD_DATASET_SPEC_PATH,
    METRICS_CONTRACT_PATH,
    TOOL_QUALITY_SCHEMA_PATH,
    audit_historical_results,
    build_gold_dataset_manifest,
    build_pre_g7_readiness,
    load_wp9_contracts,
    utc_now,
)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else ""

    status_lines = [line for line in run("status", "--short").splitlines() if line]
    return {
        "head": run("rev-parse", "HEAD") or None,
        "branch": run("branch", "--show-current") or None,
        "dirty": bool(status_lines),
        "changed_entry_count": len(status_lines),
        "staged_count": sum(line[:2] != "??" and line[0] != " " for line in status_lines),
        "unstaged_count": sum(line[:2] != "??" and line[1] != " " for line in status_lines),
        "untracked_count": sum(line.startswith("??") for line in status_lines),
    }


def _model_rows(audit: Mapping[str, Any]) -> list[str]:
    assets = ((audit.get("model_assets") or {}).get("assets") or [])
    rows = [
        "| Asset | Status | Project path | Hash state | License |",
        "| --- | --- | --- | --- | --- |",
    ]
    for asset in assets:
        rows.append(
            "| {asset} | {status} | {path} | {hash_state} | {license} |".format(
                asset=asset.get("asset_id") or "",
                status=asset.get("status") or "",
                path=asset.get("project_path") or "external/none",
                hash_state=asset.get("hash_status") or "",
                license=asset.get("license_spdx") or "unknown",
            )
        )
    return rows


def _task_metric_lines(metrics_contract: Mapping[str, Any]) -> list[str]:
    rows: list[str] = []
    for task, detail in (metrics_contract.get("matcurvs") or {}).items():
        if isinstance(detail, Mapping):
            names = ", ".join(f"`{name}`" for name in detail.get("metrics") or [])
            rows.append(f"- **{task}**：{names}")
    return rows


def _write_reports(
    output: Path,
    *,
    generated_at: str,
    git: Mapping[str, Any],
    historical: Mapping[str, Any],
    gold_manifest: Mapping[str, Any],
    readiness: Mapping[str, Any],
    contracts: Mapping[str, Mapping[str, Any]],
) -> None:
    governance = historical.get("data_governance") or {}
    identity = governance.get("identity") or {}
    splits = governance.get("splits") or {}
    round2 = historical.get("round2_holdout") or {}
    model_summary = ((historical.get("model_assets") or {}).get("summary") or {})
    experiments = historical.get("experiments") or {}
    error_prop = historical.get("historical_error_propagation") or {}
    auto = error_prop.get("auto_k_overall") or {}
    oracle = error_prop.get("oracle_k_overall") or {}
    direction = error_prop.get("auto_k_by_count_direction") or {}
    stage10 = historical.get("evaluation_evidence") or {}

    historical_lines = [
        "# WP9.0 历史结果与模型评测审计",
        "",
        f"- 生成时间：`{generated_at}`",
        f"- Git HEAD：`{git.get('head')}`；branch：`{git.get('branch')}`；dirty：`{git.get('dirty')}`",
        f"- 审计状态：`{historical.get('status')}`",
        "- 本审计只读取历史证据，没有重新训练、加载模型或运行 Holdout。",
        "",
        "## 1. 历史 Holdout 边界",
        "",
        f"- `historical_holdout_consumed_for_round2 = {str(round2.get('historical_holdout_consumed_for_round2')).lower()}`",
        f"- `holdout_reuse_allowed = {str(round2.get('holdout_reuse_allowed')).lower()}`",
        f"- Round 2 状态：`{(round2.get('execution') or {}).get('status')}`；结论：`{(round2.get('execution') or {}).get('decision')}`",
        f"- Gate 报告摘要匹配：`{str((round2.get('evidence_checks') or {}).get('gate_report_hash_match')).lower()}`",
        "- 该 Holdout 只能用于历史错误分析和回归背景，不能用于新参数选择、新候选晋级或独立科学验证。",
        "",
        "## 2. Stage 4–10 数据与训练资产",
        "",
        f"- 数据集：`{identity.get('dataset_id')}` / `{identity.get('dataset_version')}` / `{identity.get('source_version')}`",
        f"- 样本 {identity.get('sample_count')}，曲线 {identity.get('curve_count')}；label_origin=`{identity.get('label_origin')}`；publication_eligible=`{identity.get('publication_eligible')}`",
        f"- Split 样本数：{json.dumps(splits.get('sample_counts') or {}, ensure_ascii=False, sort_keys=True)}",
        f"- Split 曲线数：{json.dumps(splits.get('curve_counts') or {}, ensure_ascii=False, sort_keys=True)}",
        f"- Holdout locked=`{splits.get('holdout_locked')}`；锁定样本 {splits.get('locked_sample_count')}，论文组 {splits.get('locked_group_count')}。",
        f"- 训练/评测脚本 {((historical.get('training_code') or {}).get('script_count'))} 个，训练/评测配置 {((historical.get('training_configs') or {}).get('config_count'))} 个。",
        f"- 模型实验登记 {((experiments.get('registry') or {}).get('record_count'))} 条；可解析 training_run {experiments.get('training_run_count')} 个。",
        "",
        "## 3. 权重与运行入口",
        "",
        f"- Manifest 资产 {model_summary.get('asset_count')} 个；已做内容哈希验证 {model_summary.get('verified_count')} 个；通过外部 runtime binding 解析 {model_summary.get('runtime_bound_outside_project_count')} 个；哈希不一致 {model_summary.get('mismatch_count')} 个。",
        "- 超过 512 MiB 的单个文件本轮只核对存在性和大小，不重复读取多 GB 内容；这不等于科学验证。",
        "",
        *_model_rows(historical),
        "",
        "## 4. 历史评测与错误传播证据",
        "",
        f"- Stage 10 最终状态：`{(stage10.get('stage10_acceptance.json') or {}).get('status')}`；release_ready=`{(stage10.get('stage10_acceptance.json') or {}).get('release_ready')}`。",
        f"- 已有统一协议报告 {((stage10.get('evaluation_protocol_audit.json') or {}).get('report_count'))} 份，无效报告 {((stage10.get('evaluation_protocol_audit.json') or {}).get('invalid_report_count'))} 份。",
        f"- 历史 Auto-K：Exact-K=`{auto.get('exact_count_rate')}`，MAE=`{auto.get('mean_abs_count_error')}`，Panel LR@0.5=`{auto.get('panel_lr05')}`。",
        f"- 历史 Oracle-K：Panel LR@0.5=`{oracle.get('panel_lr05')}`，Mean matched IoU=`{oracle.get('mean_matched_iou')}`。",
        "- 以上数字只用于历史错误定位；当前 WP9 没有重新运行模型或 Holdout。",
        "",
        "## 5. 审计检查",
        "",
        *[
            f"- `{name}` = `{str(value).lower()}`"
            for name, value in (historical.get("audit_checks") or {}).items()
        ],
        "",
        "## 6. 限制",
        "",
        *[f"- {item}" for item in historical.get("limitations") or []],
    ]
    _write_text(output / "WP9_0_HISTORICAL_AUDIT.md", "\n".join(historical_lines))

    protocol = contracts["annotation_protocol"]
    annotation_lines = [
        "# WP9.1 人工标注与仲裁规范",
        "",
        f"规范版本：`{protocol.get('protocol_version')}`；真值来源：`{protocol.get('ground_truth_origin')}`。",
        "",
        "## 1. 标注状态",
        "",
        ", ".join(f"`{item}`" for item in protocol.get("annotation_statuses") or []),
        "",
        "证据不足时必须允许 `abstain`，不得强迫标注者猜出确定值。",
        "",
        "## 2. 标注对象",
        "",
        *[
            f"- **{name}**：{', '.join(fields)}"
            for name, fields in (protocol.get("objects") or {}).items()
        ],
        "",
        "## 3. 独立标注与仲裁",
        "",
        f"- Accepted 记录至少需要 {((protocol.get('independence') or {}).get('minimum_annotators_for_accepted_record'))} 名独立标注者。",
        "- 两名标注者不得看到对方结果；不一致时进入第三方仲裁。",
        "- 原始标注和修订历史必须保留，不能静默覆盖。",
        "- 仲裁触发条件：" + "、".join(f"`{item}`" for item in (protocol.get("arbitration") or {}).get("required_when") or []),
        "",
        "## 4. 禁止事项",
        "",
        *[f"- `{item}`" for item in protocol.get("forbidden") or []],
    ]
    _write_text(output / "WP9_ANNOTATION_PROTOCOL.md", "\n".join(annotation_lines))

    gold_spec = contracts["gold_dataset"]
    gold_lines = [
        "# WP9.2 独立 Gold Dataset 规范",
        "",
        f"- 当前状态：`{gold_manifest.get('status')}`",
        f"- `materialized = {str(gold_manifest.get('materialized')).lower()}`",
        "- 该文件定义未来数据集的准入规则；当前没有创建样本、标注或伪造 Gold 数据。",
        "",
        "## 1. 逻辑目录",
        "",
        *[
            f"- `{name}` → `{path}`"
            for name, path in (gold_spec.get("logical_layout") or {}).items()
        ],
        "",
        "## 2. 独立性与真值要求",
        "",
        "- 每张图片必须有来源、DOI/Paper ID、PDF/图片 SHA-256 和可追溯的图片使用权证据。",
        "- 论文组必须同时与 MatCurvs 既有 Train/Validation/Holdout 和 Round 2 隔离。",
        "- 只接受 `human_manual` 人工真值；伪标签、模型预测和 Starrydata2 数值曲线不能替代图像级真值。",
        "- 至少两名独立人工标注，存在争议时由第三方仲裁。",
        "",
        "## 3. 划分与封存",
        "",
        f"- 按 `{(gold_spec.get('split_policy') or {}).get('group_key')}` 分组。",
        f"- 建议比例：`{json.dumps((gold_spec.get('split_policy') or {}).get('proposed_ratios') or {}, ensure_ascii=False, sort_keys=True)}`。",
        "- 划分一旦冻结不得修改；Holdout 在正式评测前封存，且不得用于调参。",
        "",
        "## 4. 当前阻断",
        "",
        *[f"- {reason}" for reason in gold_manifest.get("blocking_reasons") or []],
        "",
        "## 5. 物化前置条件",
        "",
        *[f"- `{item}`" for item in gold_spec.get("materialization_prerequisites") or []],
    ]
    _write_text(output / "WP9_GOLD_DATASET_SPEC.md", "\n".join(gold_lines))

    metrics_contract = contracts["metrics"]
    benchmark_lines = [
        "# WP9.3–WP9.5 科学指标契约",
        "",
        f"契约版本：`{metrics_contract.get('contract_version')}`；阈值状态：`{metrics_contract.get('threshold_status')}`。",
        "",
        "## MatCurvs 指标",
        "",
        *_task_metric_lines(metrics_contract),
        "",
        "## 其他材料工具",
        "",
        *[
            f"- **{task}**：{', '.join(f'`{name}`' for name in names)}"
            for task, names in (metrics_contract.get("other_material_tools") or {}).items()
        ],
        "",
        "## 统一聚合规则",
        "",
        *[
            f"- `{name} = {str(value).lower()}`"
            for name, value in (metrics_contract.get("aggregation_rules") or {}).items()
        ],
        "",
        "所有阈值仍标记为 `proposed_pending_g7`。在 G7 人工确认前，不启动正式评测。",
    ]
    _write_text(output / "WP9_BENCHMARK_CONTRACT.md", "\n".join(benchmark_lines))

    benchmark_report = [
        "# WP9 基准评测报告",
        "",
        "- 状态：`not_executed_pending_g7`",
        "- 正式评测执行：`false`",
        "- 结果原因：缺少获批的独立人工 Gold Dataset，且没有 G7 执行授权。",
        "",
        "## 结果",
        "",
        "所有任务分数保持 `null`，不能写成 0，也不能用历史已消耗 Holdout 结果填充。",
        "",
        "- Panel Detection：`null`",
        "- Curve Count：`null`",
        "- Curve Instance：`null`",
        "- Curve Tracking：`null`",
        "- Axis Calibration：`null`",
        "- Legend Binding：`null`",
        "- Numeric Recovery：`null`",
        "- End-to-End Scientifically Valid Result Rate：`null`",
    ]
    _write_text(output / "WP9_BENCHMARK_REPORT.md", "\n".join(benchmark_report))

    error_lines = [
        "# WP9.5 历史错误传播分析",
        "",
        "- 来源：既有的 Stage 1 MatCurvs 锁定基线只读分析。",
        "- 历史 Holdout 已被 Round 2 消耗，本报告不重新执行评测，也不调整任何阈值。",
        "",
        "## 已确认的历史观察",
        "",
        f"- Auto-K 精确计数面板：`{auto.get('exact_count_panels')}` / `{auto.get('panels')}`；计数错误面板：`{(((error_prop.get('error_propagation') or {}).get('wrong_count_panels') or {}).get('panels'))}`。",
        f"- Auto-K 整体 Panel LR@0.5=`{auto.get('panel_lr05')}`，Mean matched IoU=`{auto.get('mean_matched_iou')}`。",
        f"- Oracle-K 整体 Panel LR@0.5=`{oracle.get('panel_lr05')}`，Mean matched IoU=`{oracle.get('mean_matched_iou')}`。",
        f"- 精确计数与错计数的 Panel LR@0.5 差值：`{((error_prop.get('error_propagation') or {}).get('panel_lr05_gap_exact_minus_wrong'))}`。",
        "",
        "## 计数方向",
        "",
        "| 方向 | 面板数 | Panel LR@0.5 | 零匹配面板 |",
        "| --- | ---: | ---: | ---: |",
        *[
            f"| {name} | {detail.get('panels')} | {detail.get('panel_lr05')} | {detail.get('zero_lr05_panels')} |"
            for name, detail in direction.items()
            if isinstance(detail, Mapping)
        ],
        "",
        "## WP10 优先顺序建议",
        "",
        "1. 先在 Validation 上验证降低 Auto-K 过计数的通用方法。",
        "2. 对 Lite 与 Plottracer 做相同 Validation 面板的配对比较，拆开路由差异与算法差异。",
        "3. 增加 Instance Router 的受控 Validation 覆盖后再判断净收益。",
        "4. 对 Evidence Fusion 做同路径开/关消融，不只看触发次数。",
        "5. 在新的独立 Gold Dataset 冻结后，再判断这些改动是否真正提高科学有效率。",
    ]
    _write_text(output / "WP9_ERROR_PROPAGATION_REPORT.md", "\n".join(error_lines))

    quality_lines = [
        "# WP9.6 Agent Quality Contract Specification",
        "",
        "这份规范把 WP8 已实现的质量状态与 WP9 科学验证边界对齐；本阶段只定义规范，不重写 Agent。",
        "",
        "## 状态与动作",
        "",
        "| 状态 | 是否能给结论 | 呈现方式 | 默认动作 |",
        "| --- | --- | --- | --- |",
        "| `verified` | 是，仅限当前工具范围 | `conclusive` | `continue` |",
        "| `degraded` | 是，但必须保留限制 | `caveated` | `degrade` |",
        "| `needs_review` | 否 | `review_only` | `needs_review` |",
        "| `failed` | 否 | `error_only` | `retry` 或 `fail` |",
        "",
        "## 判定边界",
        "",
        "- 模型加载成功、进程返回数值或文件存在，都不能单独判为科学 `verified`。",
        "- 像素坐标、未标定 y 轴、未确认 Legend、未完成人工审核时，不得输出定量或确定性科学结论。",
        "- 多工具合并按 `failed > needs_review > degraded > verified` 传播，后续成功不能洗掉前序问题。",
        "- `confidence` 是规则或模型自检分，不是统计准确率。",
        "- 缺少独立 Gold Dataset 时，Agent 最多标注“实现/契约已验证”，不得声称“科学准确率已验证”。",
        "",
        "## Trace 必备字段",
        "",
        "`schema_version`, `status`, `answer_allowed`, `presentation_mode`, `confidence`, `warnings`, `evidence_refs`, `model_id`, `model_version`, `data_version`, `trace_id`, `review_required`, `evidence_sufficiency`, `next_action`, `retryable`, `boundary`。",
    ]
    _write_text(output / "WP9_AGENT_QUALITY_CONTRACT_SPEC.md", "\n".join(quality_lines))

    scientific_lines = [
        "# WP9 科学质量验证阶段报告（G7 前）",
        "",
        f"- 生成时间：`{generated_at}`",
        "- 状态：`pre_g7_ready_blocked_by_independent_gold`",
        "- `scientifically_verified = false`",
        "- `release_ready = false`",
        "",
        "## 阶段完成度",
        "",
        "| 工作包 | 当前状态 | 说明 |",
        "| --- | --- | --- |",
        f"| WP9.0 | `{historical.get('status')}` | 完成 Stage 4–10 历史训练、数据、权重、指标和 Serving 路径只读审计 |",
        "| WP9.1 | `protocol_defined` | 已定义标注状态、双人标注、仲裁和 abstain 规则 |",
        f"| WP9.2 | `{gold_manifest.get('status')}` | 规范已定义，未创建任何未经授权的样本或标签 |",
        "| WP9.3 | `metric_contract_defined_not_executed` | MatCurvs 指标契约已定义，分数保持 null |",
        "| WP9.4 | `metric_contract_defined_not_executed` | 其他材料工具评测维度已定义，未执行 |",
        "| WP9.5 | `historical_analysis_complete_no_new_eval` | 仅复用历史已消耗 Holdout 的错误分析 |",
        "| WP9.6 | `specification_ready_not_rewired` | 已交付质量契约文档和 JSON Schema |",
        "| WP9.7 | `definition_ready_not_executed` | E2E 科学有效率已定义，缺少独立 Gold |",
        "",
        "## 最终停止状态",
        "",
        "- `wp9_complete=false`",
        "- `g7_ready=false`",
        "- `gold_dataset_materialized=false`",
        "- `formal_evaluation_executed=false`",
        "- `scientifically_verified=false`",
        "- `release_ready=false`",
        "",
        "## G7 前必须补齐",
        "",
        *[f"- `{item['id']}`：{item['detail']}" for item in readiness.get("g7_requirements") or []],
        "",
        "完成上述条件并经人工确认后方可进入正式 WP9 评测；本轮在这里暂停。",
    ]
    _write_text(output / "WP9_SCIENTIFIC_VALIDATION_REPORT.md", "\n".join(scientific_lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="Skip content hashes and verify paths/sizes only.",
    )
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (
        args.output_dir.expanduser()
        if args.output_dir is not None
        else ROOT / "docs" / "audit" / f"wp9_pre_g7_{timestamp}"
    ).resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing WP9 audit directory: {output}")
    output.mkdir(parents=True)

    generated_at = utc_now()
    contracts = load_wp9_contracts(ROOT)
    historical = audit_historical_results(
        ROOT,
        generated_at=generated_at,
        verify_hashes=not args.skip_hashes,
    )
    gold_manifest = build_gold_dataset_manifest(
        ROOT,
        historical,
        generated_at=generated_at,
    )
    readiness = build_pre_g7_readiness(
        ROOT,
        historical,
        gold_manifest,
        generated_at=generated_at,
    )
    git = _git_state()

    write_json(output / "WP9_0_HISTORICAL_AUDIT.json", historical)
    write_json(output / "WP9_GOLD_DATASET_MANIFEST.json", gold_manifest)
    write_json(output / "WP9_PRE_G7_READINESS.json", readiness)
    write_json(output / "WP9_TOOL_QUALITY_SCHEMA.json", contracts["tool_quality_schema"])
    write_json(output / "wp9_annotation_protocol.json", contracts["annotation_protocol"])
    write_json(output / "wp9_metrics_contract.json", contracts["metrics"])
    write_json(output / "wp9_gold_dataset_spec.json", contracts["gold_dataset"])
    _write_reports(
        output,
        generated_at=generated_at,
        git=git,
        historical=historical,
        gold_manifest=gold_manifest,
        readiness=readiness,
        contracts=contracts,
    )

    report_files = sorted(
        path for path in output.iterdir()
        if path.is_file() and path.name != "wp9_artifact_manifest.json"
    )
    key_files = (
        "matcurvs_patch/model_optimization/scientific_validation.py",
        "scripts/run_wp9_pre_g7_audit.py",
        "configs/scientific_validation/annotation_protocol.v1.json",
        "configs/scientific_validation/metrics.v1.json",
        "configs/scientific_validation/gold_dataset.v1.json",
        "configs/scientific_validation/tool_quality.schema.v1.json",
        "agent/quality_contract.py",
        "agent/tests/test_wp9_scientific_validation.py",
    )
    artifact_manifest = {
        "schema_version": "mat-ai/wp9-pre-g7-artifact-manifest/v1",
        "generated_at": generated_at,
        "git": dict(git),
        "files": [
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in report_files
        ],
        "key_code_and_config_files": [
            {
                "path": relative,
                "exists": (ROOT / relative).is_file(),
                "sha256": sha256_file(ROOT / relative) if (ROOT / relative).is_file() else None,
            }
            for relative in key_files
        ],
        "safety": {
            "models_downloaded_or_modified": False,
            "dependencies_installed_or_modified": False,
            "services_started_or_restarted": False,
            "production_database_modified": False,
            "matcurvs_holdout_executed": False,
            "git_mutated": False,
            "gold_dataset_created": False,
            "formal_release_manifest_created": False,
        },
    }
    write_json(output / "wp9_artifact_manifest.json", artifact_manifest)

    relative_output = output.relative_to(ROOT).as_posix()
    print(json.dumps({
        "output_dir": relative_output,
        "historical_audit_status": historical.get("status"),
        "g7_ready": readiness.get("g7_ready"),
        "gold_dataset_status": gold_manifest.get("status"),
        "formal_evaluation_executed": readiness.get("formal_evaluation_executed"),
        "scientifically_verified": readiness.get("scientifically_verified"),
        "wp9_complete": readiness.get("wp9_complete"),
        "release_ready": readiness.get("release_ready"),
    }, ensure_ascii=False, indent=2))
    return 0 if historical.get("status") == "verified_historical_audit" else 2


if __name__ == "__main__":
    raise SystemExit(main())
