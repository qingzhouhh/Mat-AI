# 工具契约、调用策略与追踪

本文说明 41 个 MCP 工具共同遵守的输出格式、超时与重试规则、失败分类和调用追踪。
首次部署见 [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)，工具清单见
[Agent 工具注册表](AGENT_TOOL_REGISTRY.md)。

## 1. 为什么需要统一契约

科研任务可能由对话模型、OCR、视觉模型、确定性算法、公式库或数据库完成。如果每个工具
自行返回不同结构，调用方就无法判断一个数字来自原始数据、模型推断还是降级算法。因此，
所有注册工具都通过统一外层 `ToolResultEnvelope` 返回结果；各工具的业务载荷放在
`result` 中，保持各自所需的专业字段。

主要实现：

```text
deploy/mcp_registry.json       工具、参数、类别和策略的唯一注册入口
agent/tool_contracts.py        ToolResultEnvelope、策略和结果归一化
agent/tool_registry.py         注册表加载、懒加载和 MCP 调用
agent/trace_store.py           工具调用追踪
agent/api.py                   registry 与 trace 查询接口
```

## 2. 统一输出 `ToolResultEnvelope`

| 字段 | 含义 | 使用方式 |
| --- | --- | --- |
| `schema_version` | 外层契约版本，当前为 `1.0` | 检查兼容性 |
| `tool` | 实际调用的已注册工具名 | 用于日志、审计和复现 |
| `status` | `ok / degraded / partial / needs_review / error` | 判断证据可用状态 |
| `outcome_class` | `success / degraded / model_failure / recognition_failure / low_confidence / no_match / validation_failure / internal_failure` | 用于自动分流和统计 |
| `result` | 工具专业结果 | 按具体工具读取，字段不强行统一 |
| `source` | 实际执行的引擎、模型或数据源 | 核对是否发生替代 |
| `caveat` | 面向使用者的限制说明 | 展示在结果卡片中 |
| `error` | `code / error_class / retryable / detail` | 仅在真正失败时解释原因 |
| `confidence` | `0–1` 的工具自检或规则质量分 | 不是统计意义上的正确概率 |
| `review_required` | 是否需要人工复核 | 与 Job 成功状态一起判断 |
| `fallback` | 是否发生回退、回退工具和原因 | 追踪降级路径 |
| `attempts` | 工具层实际尝试次数 | 与 `max_attempts` 对照 |
| `duration_ms` | 本次调用耗时 | 性能观察和排障 |

外层模型设置为严格校验：不允许未声明字段混入。`status=needs_review` 表示工具已返回结果，
但证据需要复核，并不等同于运行失败；只有 `status=error` 才应写入运行时错误信息。

## 3. 每个工具都有显式调用策略

`policy_for_tool()` 从注册表推导每项策略，并通过运行时的 `/v1/mcp/registry` 暴露：

```text
timeout_seconds
max_attempts
retry_backoff_seconds
retryable_outcomes
read_only
idempotent
```

默认规则：

- 模型、文档、图谱等只读工具可按类别获得有限重试预算，通常最多 2 次。
- 输入、权限、路径或参数错误只尝试 1 次，不用重试掩盖根因。
- 低置信、`needs_review` 和曲线/图例冲突不做盲目重试，直接进入人工复核。
- 写操作默认只尝试 1 次；只有注册表明确声明幂等，或调用方提供幂等键时才允许安全重放。
- ELN 写入支持 `idempotency_key`。相同键和相同载荷返回已有记录；相同键但载荷不同返回
  `idempotency_conflict`，避免重复写入或静默覆盖。

工具内部还可以有自己的降级路径，但每一层都必须保留独立的 `source`、`fallback` 和限制，
不能把备用算法的产物标记成主模型结果。完整的四层重试与通讯边界见
[降级、重试与通讯策略](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

## 4. 失败与降级的分流规则

| 情况 | 系统行为 | 调用方应检查 |
| --- | --- | --- |
| 模型不可用、临时超时 | 在工具或 Job 预算内有限重试 | `attempts`、`max_attempts`、`retry_reason` |
| 识别失败 | 按已登记顺序切换算法或返回结构化失败 | `source`、`fallback`、`error.code` |
| 低置信或专业假设冲突 | 不盲目重跑，标记 `needs_review` | `confidence`、`caveat`、`review_required` |
| 替代路径成功 | 返回 `degraded`，保留替代来源与原因 | `fallback.used`、`degradation_reasons` |
| 输入非法、越权或不存在 | 单次失败，不自动重试 | `error_class`、`retryable=false` |
| 写操作结果未知且无幂等键 | 停止重放并交给调用方确认 | `error.detail`、记录 ID 或幂等键 |

Worker 完成一个 Job，和证据满足科研使用条件是两个不同结论。Job 可以是 `succeeded`，而
工具结果仍是 `degraded` 或 `needs_review`。页面和 API 调用方必须同时检查 Job 状态与结果
状态。

## 5. 常驻调用与资源边界

自然语言 Agent 通过懒加载代理使用注册表工具：启动时只读取名称、描述和策略，第一次调用
时才导入对应模块。传输方式由 `MATERIAL_AGENT_TOOL_TRANSPORT` 控制：

```text
inprocess    在当前 Python 进程直接执行
mcp_http     通过 Streamable HTTP 调用常驻 MCP Server
auto         先尝试 MCP HTTP；轻量只读工具可在不可用时进入进程内回退
```

为避免 Worker 重复加载大模型，默认将 `materials-literature` 和 `matcurvs` 设为共享服务：

```text
MATERIAL_AGENT_SHARED_ONLY_SERVERS=materials-literature,matcurvs
```

这两个服务调用失败时，系统会返回错误或降级信息，而不会在 Worker 中静默重复加载
embedding、reranker 或视觉权重。`auto` 不是“所有工具无条件本地重跑”。

## 6. 调用追踪

自然语言 Agent 的每一次工具尝试都会写入 Job SQLite 数据库的 `tool_invocations` 表，主要
记录：

```text
trace_id, step_id, user_id, session_id, task_id
tool_name, tool_version, attempt, max_attempts
started_at, duration_ms, status, outcome_class
error_code, error_class, retryable, retry_reason
fallback_tool, fallback_reason
confidence, review_required
input_hash, output_hash, result_json
```

原始输入以哈希保存，不把用户私有文件原文复制到追踪表；`result_json` 经过敏感信息清理和
长度限制。`MaterialsAgent.run()` 返回 `trace_id`，可通过以下接口查询：

```text
GET /v1/mcp/registry
GET /v1/traces/{trace_id}
```

追踪用于回答“调用了什么、尝试几次、为何回退、是否要求复核”。它不是完整论文语料库，也
不应代替原始谱表、模型输出或人工复核记录。

## 7. 验收方法

```bash
# 7 个 MCP Server 的 HTTP 协议与工具列表
./scripts/local_stack.sh check-http

# 注册表、Agent 核心、依赖和能力状态
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py

# 单机 API、Job、重试、注册表与降级路径
"$MATERIAL_AGENT_PYTHON" scripts/verify_single_host_runtime.py

# 契约、调用策略和追踪相关测试
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests
```

验收时同时检查：工具是否返回 `ToolResultEnvelope`，运行注册表是否包含实时输入/输出
Schema 与策略，一次真实调用是否写入 `tool_invocations`，以及 `succeeded + needs_review`
是否仍保持 `review_required=true`。
