# 阶段七：端到端验收与发布

阶段七把工具契约、核心流程、复杂图表场景、模型回归、Trace、性能记录、发布清单和回滚计划放到同一个验收入口。它用于判断当前环境能够用于演示、继续开发还是可以发布，不用一组互不关联的脚本和人工记忆拼结果。

## 1. 最短验收

在仓库根目录执行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage7_acceptance.py \
  --no-hardware-probes \
  --output data/reports/stage7_acceptance.json
```

命令会检查当前源码、7 个 MCP Server 的 41 个工具、公开样例、15 类图表场景、已有 Holdout 报告、Tool/Model Trace 关联、发布清单与回滚逻辑，并写出 JSON 报告。`--no-hardware-probes` 只跳过当前进程的 CPU/GPU 内存读取，不影响延迟、缓存和错误率统计。

退出码含义：

- `0`：没有失败项；仍可能因为缺少真实模型、真实 PDF 或在线部署而保留待实测项。
- `2`：存在 `unavailable`，或用户显式要求发布就绪但没有达到要求。

需要严格检查发布条件时执行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage7_acceptance.py \
  --require-live-models \
  --http-base-url http://127.0.0.1:8090 \
  --output data/reports/stage7_release_acceptance.json \
  --require-release-ready
```

这一命令要求 `full_demo` 模型资产存在并通过 SHA-256 校验，同时探测运行中的 `/health`、`/ready` 和 `/version`。

## 2. 报告状态

| 状态 | 含义 |
| --- | --- |
| `verified` | 对应检查已经实际运行并通过，例如工具契约、错误分类、Trace 关联或发布自检 |
| `contract_verified` | 输入、输出、标注和失败处理契约通过；不代表模型在真实数据上的精度 |
| `requires_live_dataset` | 仓库中没有可公开的足够数据，或本次没有要求加载真实资产、探测在线服务 |
| `unavailable` | 检查失败或必要组件不可用，需要处理后再发布 |

合成图表上的通过只证明数据治理、文件结构和评测契约可以运行，不会被写成 Holdout 精度。`evidence_fusion` 没有可用 Holdout 样本时保持 `requires_live_dataset`。

## 3. 验收覆盖内容

### 3.1 工具与核心流程

- 从运行时 MCP 注册表读取 41 个工具，核对输入 Schema、严格 `ToolResultEnvelope`、来源字段和错误字段。
- 依次运行 `parse_composition`、`predict_xrd_peaks`、`analyze_curve_file` 和 `detect_image_type`，写入同一个 `trace_id`。
- 把模型推理写入同一个 `trace_id`，再分别回读 Tool Trace 和 Model Trace。
- `/v1/traces/{trace_id}` 同时返回 `invocations`、`chain` 和 `model_trace`。

完整多页论文与真实实验图谱的流程需要用户文档或有授权的本地数据。仓库不放置虚构论文来冒充这项验收，因此没有真实数据时该项保持 `requires_live_dataset`。

### 3.2 15 类图表与模型场景

场景覆盖单曲线、多曲线、同色曲线、曲线交叉、长遮挡、虚线/点线、多子图、线性轴、对数轴、复杂图例、低质量 OCR、模型推理失败、GPU 显存不足、模型仲裁冲突和低置信度拒答。

前 11 项验证合成图像、像素对齐标注、坐标轴映射和低质量 OCR 的降级契约；后 4 项实际经过模型服务、仲裁或结果门禁，并验证：

- 推理失败保留稳定错误码，不把空预测当作成功。
- 显式 fallback 成功后标记 `degraded`，保留原错误、尝试链和调整后的置信度。
- CUDA OOM 映射为 `gpu_insufficient_memory`。
- 相互独立的模型给出高置信度冲突时进入 `needs_review` 并拒答。
- 低置信度结果进入复核流程，不直接输出为确定答案。

### 3.3 关键模型回归

验收读取 `configs/evaluation/protocol.v1.json`，核对已有报告是否满足同一协议：Holdout 锁定、禁止调参、数据集摘要、必需指标和指标范围。当前仓库中的可用报告会逐项校验；需要私有数据或未生成报告的模型项保持待实测状态。

### 3.4 性能记录

报告中的 `performance` 字段单独记录：

- Tool 与模型的 P50/P95 延迟。
- GPU/CPU 内存观测结果。
- 冷加载时间与模型热命中率。
- fallback 率、错误率和复核率。
- Tool 与模型样本数量。

没有观测值时返回 `null` 和 `not_measured`，不填零来掩盖缺失。阶段七默认报告是确定性控制链路测量，不能代替生产流量压测。

## 4. 发布清单

正式发布前先生成不可变清单：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/build_release_manifest.py \
  --release-id v1.1.0 \
  --data-manifest data/governance/manifest.json \
  --evaluation-report data/reports/stage7_release_acceptance.json \
  --previous-manifest releases/v1.0.0.json \
  --output releases/v1.1.0.json
```

清单记录 Git Commit、配置哈希、模型权重 SHA-256、数据 Manifest、评估报告、依赖清单、已知问题和回滚目标。首次发布时可省略 `--previous-manifest`。

校验清单：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/verify_release_manifest.py \
  --input releases/v1.1.0.json \
  --verify-files --check-git --require-rollback --require-complete --json
```

## 5. 回滚计划

```bash
"$MATERIAL_AGENT_PYTHON" scripts/plan_rollback_release.py \
  --manifest releases/v1.1.0.json \
  --mode dual \
  --output data/reports/rollback_plan.json
```

脚本只做只读校验并输出操作顺序，不会自动停止服务、切换 Commit 或覆盖文件。计划会核对当前版本、目标版本、目标 Commit 的祖先关系和模型哈希，然后给出停止服务、切换代码、重新校验、启动和验收命令。执行前应先备份未提交改动，并确认回滚目标清单仍存在且通过校验。

## 6. 自动测试

```bash
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage7_end_to_end_release.py
"$MATERIAL_AGENT_PYTHON" scripts/run_stage7_acceptance.py --no-hardware-probes --json
```

专项测试覆盖完整验收、Tool/Model Trace 共用 ID、`/v1/traces/{trace_id}`、`/metrics`、`/metrics/prometheus`、Trace sink 异常隔离和回滚计划 CLI。
