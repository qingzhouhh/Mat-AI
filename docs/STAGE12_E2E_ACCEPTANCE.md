# Stage 12：端到端材料 AI 验收

Stage 12 验证材料数据服务、模型服务、Agent 工具执行、结果验证和 Trace 能否在同一条链路中工作。它检查的是端到端行为和证据边界，不代表材料结论已经得到实验验证，也不替代 Stage 8 的正式发布门禁。

当前补充报告状态为 `verified_with_boundaries`：7/7 个验收任务按各自边界通过，`release_ready=false`。

## 1. 七类任务

| 任务 | 实际执行内容 | Verifier 状态 | 科学边界 |
| --- | --- | --- | --- |
| 单材料结构与性质查询 | `parse_composition` 经共享 `ToolExecutor` 调用；读取真实 Si CIF；运行 BandGap 预测 | `verified` | `runtime_evidence_only`：结构解析与模型预测是两类证据，不能互相替代 |
| MP/JARVIS 交叉查询 | 分别查询 Materials Project 与 JARVIS；保留各自版本、来源和方法 | `verified` | `needs_review`：不按化学式自动合并跨来源身份；JARVIS `ehull` 单位保持 `pending_review` |
| 实验曲线查询 | 从 Starrydata2 返回真实曲线摘要、原始单位、来源版本和 `trace_id` | `verified` | `retrieved_not_interpreted`：只确认曲线可检索、可追溯，不做峰位或标量解释 |
| 计算和实验性质比较 | 比较 MP 计算性质与 Starrydata2 实验曲线记录 | `needs_review` | `needs_review`：实验侧是曲线而非同属性标量，`comparable=false` |
| 模型性质预测 | 使用 BandGap 模型预测 LiFePO4；记录模型 SHA-256、输入哈希和训练指标 | `verified` | `model_prediction_not_experimental`：不确定度状态为 `unavailable`，不伪造置信区间 |
| 证据不足与冲突 | 查询不存在的 MP ID；运行空主动学习队列；用隔离夹具检查数值冲突 | `needs_review` | `needs_review`：空结果保持空；冲突夹具标记 `fixture_only=true` |
| 数据源不可用时的降级 | `production` 模式查询 MP、JARVIS、Starrydata2；检查 MLIP 真实运行条件不满足时的行为 | `degraded` | `not_applicable`：外部数据按 Registry fail-closed；MLIP 返回 `requires_live_model` 和 `prediction=null` |

`acceptance_status=verified` 只表示系统按预期执行并保留了正确边界。Verifier 的 `needs_review` 或 `degraded` 状态不会被改写成“科学结论已验证”。

当前统计：

| 项目 | 数量 |
| --- | ---: |
| 验收任务 | 7 |
| 行为验收通过 | 7 |
| Verifier `verified` | 4 |
| Verifier `needs_review` | 2 |
| Verifier `degraded` | 1 |
| Trace 字段完整 | 7 |

## 2. 服务与 API

验收会同时检查两层健康状态：

| 检查层 | 含义 |
| --- | --- |
| 隔离 API 契约 | 使用隔离 `TestClient` 检查 `/health` 和 `/ready` 路由已注册；不启动生产服务 |
| 本机只读探测 | 传入 `--api-base-url` 后，只读请求本机 `/health` 和 `/ready`，不修改服务状态 |

当前正式补充报告使用本机 `http://127.0.0.1:8090` 进行只读探测：`/health`、`/ready` 均通过，`api_scope=local_loopback`，`live_verified=true`。报告同时保留隔离契约结果。

系统运行状态文件中的 GPU 完整性结果为 `passed`。该结果只能说明对应时间的显存回环探针通过，不替代长时间压力测试。

错误定位探针调用不存在的工具，检查返回是否包含明确错误码。本次结果为 `tool_not_found`，说明错误可以被定位。重试和故障恢复证据引用 Stage 8 已验收报告，Stage 12 没有在生产服务上重新注入故障。

## 3. Trace、版本和来源

每条任务都有独立 `trace_id`，并写入以下字段：

```text
task_id, trace_id, user_intent, task_plan, tool_calls, model_calls,
input_artifacts, output_artifacts, evidence, citations, verification,
errors, fallback_attempts, final_status
```

报告保留以下溯源信息：

- Materials Project 数据版本：`2026.09.28`；
- JARVIS 数据版本：`jarvis-tools v2024.10.30` 与 `jdft_3d-12-12-2022.json`；
- Starrydata2 数据版本：`data-20261224` 与 Figshare `20261201_starrydata2`；
- BandGap 模型文件 SHA-256 和输入哈希；
- Si CIF 输入 SHA-256；
- `config.json` 与 11 个保护文件的运行前后哈希。

Starrydata2 报告只保留曲线数量、属性、单位、来源版本和 `trace_id`，不复制大段曲线数组。Trace 原文单独保存在 `stage12_trace_bundles.json`，便于定位调用过程。

## 4. 发布检查清单

检查结果记录在 `data/reports/stage12/stage12_release_checklist.json`。`release_ready` 始终为 `false`。

| 检查项 | 当前状态 | 说明 |
| --- | --- | --- |
| 七项端到端任务 | `verified` | 7/7 按边界通过 |
| 服务健康 | `verified` | 本机只读探测和隔离契约均通过 |
| 保护文件 | `verified` | 11 个保护文件哈希未变化 |
| 正式 Release Manifest | `needs_review` | 当前没有正式发布清单，属于发布阻断项 |
| 工作区状态 | `needs_review` | 本地仍有未提交改动，属于发布阻断项 |
| Stage 8 发布门禁 | `needs_review` | `current_release_audit` 等门禁尚未关闭，属于发布阻断项 |
| Evidence Fusion 独立 Holdout | `requires_live_dataset` | 没有治理绑定的真实 Holdout，属于发布阻断项 |
| 回滚验证 | `needs_review` | 尚无可执行回滚验收，属于发布阻断项 |
| MLIP 权重与运行条件 | `requires_live_model` | 权重文件存在也不等于模型可运行；当前没有真实推理适配器时仍不具备能量、力或应力预测能力 |
| 主动学习真实候选 | `requires_live_dataset` | 当前只有契约夹具，没有真实候选队列 |
| 外部数据生产暴露 | `needs_review` | MP、JARVIS、Starrydata2 未获得生产服务暴露授权 |

## 5. 运行验收

运行前需准备项目依赖和现有本地数据。该验收不下载外部数据、不训练模型、不写生产 ELN、不修改 MatCurvs Train/Validation/Holdout。

使用独立的输出目录：

```bash
PY=/root/autodl-tmp/local-llama/venv/bin/python

"$PY" scripts/run_stage12_e2e_acceptance.py \
  --output-dir data/reports/stage12/e2e_candidate_run \
  --api-base-url http://127.0.0.1:8090 \
  --require-all-tasks \
  --json
```

不探测本机服务时，去掉 `--api-base-url`。此时只验证隔离 API 契约，报告中的 `api_scope` 为 `isolated_contract_only`。

脚本默认拒绝覆盖已有输出。需要重新生成同一目录时，显式增加 `--overwrite`。`--require-all-tasks` 只要求 7/7 任务按边界通过，不会把 `release_ready` 改成 `true`。

相关入口有两个：

| 脚本 | 范围 |
| --- | --- |
| `scripts/run_stage12_acceptance.py` | 原有模型服务边界验收：BandGap、晶体结构、MLIP 和主动学习契约 |
| `scripts/run_stage12_e2e_acceptance.py` | 本次端到端系统验收：7 类任务、服务健康、Trace、来源和发布检查清单 |

## 6. 输出文件

端到端验收生成以下文件，不覆盖原有 Stage 12 模型服务报告：

| 文件 | 内容 |
| --- | --- |
| `data/reports/stage12/stage12_e2e_execution.json` | 七类任务、系统检查、来源版本和异常边界 |
| `data/reports/stage12/stage12_e2e_execution.md` | 面向阅读的验收摘要 |
| `data/reports/stage12/stage12_trace_bundles.json` | 七条完整 Trace Bundle |
| `data/reports/stage12/stage12_service_health.json` | 隔离 API 契约、本机只读探测和错误定位结果 |
| `data/reports/stage12/stage12_release_checklist.json` | 发布前检查和阻断项 |

## 7. 测试

```bash
"$PY" -m pytest -q --tb=short \
  agent/tests/test_stage12_model_services.py \
  agent/tests/test_stage12_e2e_acceptance.py
```

专项测试使用真实本地材料数据和 BandGap 模型，报告写入临时目录，并检查 `config.json`、原有 `stage12_acceptance.json` 及其他保护文件未被修改。测试还覆盖生产数据访问不回退到 `local_audit`、MLIP 不生成伪预测、比较任务保持 `needs_review`、Trace 完整、输出默认防覆盖，以及隔离与实时健康检查的口径差异。

## 8. 尚未完成

本次验收通过后仍存在以下缺口：

1. 没有正式 Release Manifest，当前工作区也未形成干净发布候选。
2. Stage 8 的发布门禁、Evidence Fusion 独立 Holdout 和回滚验证尚未关闭。
3. MLIP 即使本地存在候选权重，也必须区分“资产存在”“依赖可导入”“真实加载推理通过”和“科学一致性通过”；当前不能宣称具备能量、力、应力或结构优化预测能力。
4. 主动学习还没有真实候选队列，不能启动自动训练或数据入库。
5. 三个外部数据源仍只允许隔离审计，未获得生产服务暴露授权。
6. 七类任务验收只能说明系统行为和证据边界正确，不构成新的材料准确率或 Holdout 结论。

以上条件关闭前，`release_ready=false` 保持不变。
