# Mat-AI 治理能力补齐与线上复验报告

生成日期：2026-12-30（UTC）  
仓库：`/root/autodl-tmp/mat-ai/projects/material-agent`  
Git HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`（分支 `main`）

## 1. 结论

本轮已补齐并在线验证三项工程治理能力：

1. 工具调用工程化：幂等、统一重试、退避与总预算、超时和 Trace。
2. 状态与上下文管理：约束提取、显式修订、冲突阻断、上下文压缩和 checkpoint 校验。
3. 评测与成本核算：真实 Token 计量、缓存收益、运行指标、Prometheus 和 badcase 归因。

当前状态：

- `engineering_governance_verified=true`
- `live_stack_verified=true`
- `live_model_verified=true`
- `scientifically_verified=false`
- `release_ready=false`
- `production_promotion_allowed=false`

本轮没有执行 Git 写操作，没有修改生产配置、模型权重、数据库、MatCurvs Holdout 或共享 Python 环境，也没有创建 Release Manifest。

## 2. 三项治理能力

### 2.1 工具调用工程化

实现位置：

- `agent/execution/governance.py`
- `agent/execution/retry_policy.py`
- `agent/execution/timeout_policy.py`
- `agent/execution/tool_executor.py`
- `agent/core.py`
- `agent/orchestration/runtime.py`

已落实：

- 幂等键与请求参数绑定；同一个 key + 相同参数重放，不重复执行副作用。
- 同一个 key + 不同参数返回冲突，不静默覆盖。
- 并发中的同 key 请求识别为 `in_progress`。
- 非幂等写操作不缓存、不自动重试。
- 统一重试决策、指数退避、最大尝试次数和 `max_total_retry_seconds` 总预算。
- 每次工具执行保留策略、尝试次数、耗时、错误和重试元数据。
- Guard 拒绝时不会进入模型或工具执行路径。

### 2.2 状态与上下文管理

实现位置：

- `agent/context_governance.py`
- `agent/worker.py`

已落实：

- 从多轮输入中提取材料、温度、压力、方法等约束。
- 显式修订会更新旧约束；没有显式修订的冲突进入 `needs_review`。
- 冲突发生时直接阻断 Agent、工具和模型执行。
- 历史上下文按轮数、字符数和单轮长度压缩，并生成 SHA-256 摘要。
- Job checkpoint 可校验是否续跑及上下文是否被篡改。

### 2.3 评测与成本核算

实现位置：

- `agent/runtime_metrics.py`
- `agent/trace_store.py`
- `agent/response_cache.py`
- `agent/ollama.py`

已落实：

- 优先使用 Provider 返回的真实 usage 或 llama.cpp `timings`。
- 未获得真实计量时保持 unavailable/partial，不用估算值伪装精确结果。
- 统一统计模型调用、工具调用、延迟、错误率、复核率、缓存命中与幂等重放收益。
- 输出 `/metrics` 与 `/metrics/prometheus`。
- 补充 badcase 归因基础。
- 未配置价格时明确返回 `cost_available=false`、`reason="pricing_not_configured"`。
- 工程运行观测与科学准确性仍严格隔离，不使用成功率推导科学正确率。

## 3. v1 / v2 调用链

v1 与 v2 共享 Planner、Router、ToolExecutor、Workflow、Job、Trace、Artifact 主干，不是两套并行状态系统。

- `v1`：兼容历史证据验证，侧重数值溯源、来源与单位检查。
- `v2`：在 v1 上增加质量合同、`evidence_sufficiency`、`answer_allowed`、`review_required`，并将证据不足和语料外结果引导到复核流程。
- 默认 profile 为 v2；设置 `MATERIAL_AGENT_ORCHESTRATION_PROFILE=v1` 可显式回退。
- profile 在进程初始化时读取，当前不支持进程内热切换；切换需要重启 API 和 Worker。

当前 API 与四个 Worker 均已确认加载：

```text
MATERIAL_AGENT_ORCHESTRATION_PROFILE=v2
```

## 4. 最新本地服务快照

服务通过以下命令重启并加载 v2：

```bash
MATERIAL_AGENT_ORCHESTRATION_PROFILE=v2 ./scripts/local_stack.sh restart local
```

当前进程：

- `agent-api`：781465
- `agent-worker-cpu`：781480
- `agent-worker-model`：781509
- `agent-worker-vision`：781548
- `agent-worker-gpu`：781586
- `llama-server`：781260
- 7 个 MCP Server：all OK，共 44 个工具
- `ocr-paddle`：781615
- `plottracer`：783261

健康检查：

- `llama-server=healthy`
- `agent-readiness=ready`
- `agent-gpu-integrity=passed`
- `/health`：`status=ok`
- `/ready`：`ready=true`、`core_ready=true`，`chat/ocr/plottracer/vision/mcp` 全部 `ok`
- `/studio`、`/metrics`、`/metrics/prometheus`、`/docs` 均返回 HTTP 200
- `scripts/local_stack.sh check-http`：7/7 MCP Server 成功

## 5. 实时复验证据

### 5.1 真实模型问答与 v2 质量合同

- Request ID：`wp-live-v2-final-1798615582`
- Job ID：`job_7deb92ec4bbb4cb2a26c`
- Trace ID：`trace_982bb3ef169d4eacbf95d87043e52c3d`
- Job 状态：`succeeded`
- 结果状态：`ok`
- 验证 Schema：`evidence-verification/v2`
- `verification.status=verified`
- `evidence_sufficiency=sufficient_for_current_tool_scope`
- `answer_allowed=true`
- `review_required=false`
- `provenance_issues=[]`
- 真实调用了 `search_literature`，返回带来源的 XRD 物相分析回答。
- Trace 包含 1 次 `search_literature` 调用，状态 `ok`，调用链长度 4，未截断。
- Workbench 聚合接口可读取该 Job，`result.available=true`、`trace_count=1`。

本轮同时修复了两个线上验证暴露的问题：

1. `agent/tool_contracts.py` 缺少 `Mapping` 导入，导致真实 Worker 工具路径出现 `NameError`；已增加导入和回归测试。
2. `search_literature` 的来源位于嵌套 `results[]`，旧校验器误报 `missing_source`；已补充嵌套来源识别，并让 Worker 汇总 v2 验证器的复核要求。

### 5.2 上下文冲突、Review 和幂等

- Request ID：`wp-live-v2-conflict-20261230-final`
- Job ID：`job_5f8d605fbf3543d8b3ec`
- 结果状态：`needs_review`
- `review_required=true`
- `warnings=["context_constraint_conflict"]`
- 识别冲突：`temperature: 300 K vs 600 K`
- 系统明确返回“不执行工具或模型”，未进入模型推理。
- 生成 Review：`rev_44b929bc633d509090c9`
- Workbench 可查询到 1 条 Job 级 Review。
- 相同 `X-Request-Id` + 相同内容重放：`created=false`，返回同一 Job。
- 相同 `X-Request-Id` + 不同内容：HTTP 409，`detail=request_id_conflict`。

### 5.3 Token、缓存和成本指标

`/metrics` 最新快照：

- 24 小时模型调用：7 次，状态 `ok=7`
- Token：输入 23,208，输出 572，合计 23,780
- 计量：7/7 measured，0 estimated；来源为 `llama_cpp_timings` 与 `provider_usage`
- 工具调用：3 次，状态 `ok=3`
- 成本：`cost_available=false`，原因是 `pricing_not_configured`

因此当前可以报告真实 Token 消耗和运行成本口径，但尚不能报告货币化成本；也不能把运行成功率写成科学准确率。

## 6. 自动化测试与安全检查

专项回归（本轮修复后）：

```text
113 passed, 1 warning
```

完整 Agent 测试：

```text
1510 passed, 1 failed, 7 warnings
```

静态与安全检查：

- `python -m compileall -q agent`：通过
- `scripts/release_security_check.py`：`ok=true`，0 failures，检查 1,421 个 tracked files
- `scripts/scan_secrets.py ... --fail-on-findings`：0 findings
- `git diff --check`：通过

## 7. 唯一未通过的测试：WP10.6 冻结源差异

失败测试：

```text
agent/tests/test_wp10_6_axis_calibration.py::test_audit_artifacts_are_self_verifying_and_keep_release_closed
```

错误：

```text
ModelOptimizationError: source_sha256_mismatch:scripts/calibrate_axis_ocr.py
```

证据：

- WP10.6 历史冻结 SHA-256：`d73159b0919f9e924c58e1b5654d79ec392880a731e12ac2aa2cc93802a5aff6`
- 当前 `scripts/calibrate_axis_ocr.py` SHA-256：`17d201cdbf5cba7212020c48733df1ed3a0d685fb4a9e3b8bbc877fae01cc687`
- 当前工作区相对 Git HEAD 变更：`278 insertions, 21 deletions`
- 变更内容集中于轴校准鲁棒映射、两刻度端点证书、log 轴适用条件、稳定拟合和拒绝逻辑。

该文件在本轮开始时已经处于未提交修改状态。本轮没有修改、回滚或重新冻结它，也没有修改历史冻结 SHA 或测试预期。

待用户选择：

1. 将该脚本变化作为 WP10.6 新版本，生成新的冻结版本与审计记录；或
2. 明确批准恢复到历史冻结版本。

在获得明确授权前，该项保持 `unresolved_source_freeze_mismatch`。

## 8. 未决事项与边界

- 科学准确性仍未验证：本轮只验证工程运行、质量合同和证据链路。
- 成本货币化未启用：没有配置价格，不输出虚构费用。
- WP10.6 冻结 SHA 差异未裁决。
- 未创建正式 Release Manifest，未进入生产切换或模型晋级。
- 未执行 Git add、commit、push、merge、rebase、reset、checkout、clean、stash 或 tag。

## 9. 关键文件与证据

机器可读验收结果见同目录 `wp_governance_remediation_acceptance.json`；关键文件 SHA-256 见 `ARTIFACT_MANIFEST.json` 与 `SHA256SUMS`。
