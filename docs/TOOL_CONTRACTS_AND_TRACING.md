# 工具返回格式、重试和调用记录

44 个 MCP 工具使用相同的返回外壳，也使用统一的超时、重试和记录方式。本页说明这些公共字段怎么理解。首次部署见 [部署指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)，工具列表见 [MCP 工具清单](AGENT_TOOL_REGISTRY.md)。

## 1. 为什么要统一返回格式

同一个任务可能用到对话模型、OCR、视觉模型、算法、公式库或数据库。如果每个工具返回的格式都不同，调用方就看不出结果来自原始数据、模型推断还是备用算法。所以所有工具都用同一层 `ToolResultEnvelope`，具体业务数据放在 `result` 中。

主要实现：

```text
deploy/mcp_registry.json       工具、参数、类别和策略的唯一注册入口
agent/tool_contracts.py        ToolResultEnvelope、策略和结果归一化
agent/tool_registry.py         注册表加载、懒加载和 MCP 调用
agent/trace_store.py           工具调用追踪
agent/api.py                   registry 与 trace 查询接口
```

## 2. 公共返回字段

| 字段 | 含义 | 使用方式 |
| --- | --- | --- |
| `schema_version` | 返回外壳版本，当前为 `1.0` | 检查兼容性 |
| `tool` | 实际调用的工具名 | 用于日志、审计和复现 |
| `status` | `ok / degraded / partial / needs_review / error` | 判断结果能否使用 |
| `outcome_class` | `success / degraded / model_failure / recognition_failure / low_confidence / no_match / validation_failure / internal_failure` | 用于分类和统计 |
| `result` | 工具专业结果 | 按具体工具读取，字段不强行统一 |
| `source` | 实际执行的引擎、模型或数据源 | 核对是否用了备用路径 |
| `caveat` | 面向使用者的限制说明 | 展示在结果卡片中 |
| `error` | `code / error_class / retryable / detail` | 仅在真正失败时解释原因 |
| `confidence` | `0–1` 的工具自检或规则质量分 | 不是统计概率 |
| `review_required` | 是否需要人工复核 | 与 Job 成功状态一起判断 |
| `fallback` | 是否发生回退、回退工具和原因 | 追踪降级路径 |
| `attempts` | 工具层实际尝试次数 | 与 `max_attempts` 对照 |
| `duration_ms` | 本次调用耗时 | 性能观察和排障 |

返回外壳会严格校验，不允许出现未声明字段。`status=needs_review` 表示工具已经算出结果，但需要人工复核，不代表运行失败；只有 `status=error` 才算运行错误。

## 3. 每个工具的运行策略

`policy_for_tool()` 从 `deploy/mcp_registry.json` 推导执行策略，`contract_for_tool()` 再把策略与工具身份、来源、权限、风险等级和实时 MCP Schema 合成为完整契约。`/v1/mcp/registry` 会同时返回 `policy` 和 `contract`：

```text
tool_name, version, category, server, source
timeout_seconds
max_attempts, retry_backoff_seconds, retryable_outcomes, retry_policy
read_only, idempotent
risk_level, requires_confirmation, permissions
input_schema, output_schema, required_predecessors
```

默认规则：

- 模型、文档、图谱等只读工具通常最多重试 2 次。
- 输入、权限、路径或参数错误只尝试 1 次，重试解决不了这些问题。
- 低置信、`needs_review` 或曲线与图例冲突时，不反复重跑，直接交给人工复核。
- 写操作默认只尝试 1 次。只有工具明确支持幂等，或调用方提供幂等键时才会重放。
- ELN 写入支持 `idempotency_key`。同一个键、同一份内容会返回已有记录；同一个键但内容不同会返回 `idempotency_conflict`，避免重复写入或覆盖。
- 标记 `requires_confirmation`，或风险等级为 `high` / `critical` 的工具，不能只靠自然语言说明执行。`POST /v1/tools/run` 必须显式传 `confirmed: true`，否则返回 `409 confirmation_required`，不会创建 Job；Worker 在真正调用工具前会再次检查，因此直接提交 `tool.run` Job 也不能绕过该门槛。Studio 工具实验室会为这类工具显示确认勾选框。

`confirmed: true` 只表示调用方明确确认了本次目标和参数，不等于人工审批已经完成，也不能替代 ELN 审批记录、权限校验或外部系统自身的授权。

同步工具调用会在 `timeout_seconds` 内等待。超过上限后，调用方立即收到 `error.code=tool_timeout`，再按策略决定是否重试。Python 线程不能被安全强杀，因此超时线程可能在后台继续运行直到自然结束；`tool_timeout` 只表示调用方已停止等待，不表示工具副作用已经取消。非幂等写操作即使超时也只尝试 1 次，避免后台线程尚未结束时再次写入。

工具内部还可以继续回退，但每一层都要保留自己的 `source`、`fallback` 和限制，不能把备用算法的结果标成主模型结果。四层重试和通信方式见 [降级、重试与通信](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

## 4. 出错时怎么处理

| 情况 | 系统怎么做 | 调用方看什么 |
| --- | --- | --- |
| 模型不可用、临时超时 | 在工具或 Job 预算内有限重试 | `attempts`、`max_attempts`、`retry_reason` |
| 识别失败 | 按已登记顺序切换算法或返回结构化失败 | `source`、`fallback`、`error.code` |
| 低置信或专业假设冲突 | 不盲目重跑，标记 `needs_review` | `confidence`、`caveat`、`review_required` |
| 替代路径成功 | 返回 `degraded`，保留替代来源与原因 | `fallback.used`、`degradation_reasons` |
| 输入非法、越权或不存在 | 单次失败，不自动重试 | `error_class`、`retryable=false` |
| 写操作结果未知且无幂等键 | 停止重放并交给调用方确认 | `error.detail`、记录 ID 或幂等键 |

Job 显示 `succeeded` 只表示任务跑完了，不代表结果可以直接用于科研计算。工具结果仍可能是 `degraded` 或 `needs_review`，所以页面和 API 调用方需要同时看 Job 状态和结果状态。

## 5. 常驻调用和资源限制

Agent 启动时只读取工具名称、描述和策略，第一次调用时才加载对应模块。调用方式由 `MATERIAL_AGENT_TOOL_TRANSPORT` 控制：

```text
inprocess    在当前 Python 进程直接执行
mcp_http     通过 Streamable HTTP 调用常驻 MCP Server
auto         先尝试 MCP HTTP；轻量只读工具可在不可用时进入进程内回退
```

为了避免每个 Worker 重复加载大模型，`materials-literature` 和 `matcurvs` 默认作为共享服务：

```text
MATERIAL_AGENT_SHARED_ONLY_SERVERS=materials-literature,matcurvs
```

这两个服务失败时，系统会返回错误或降级信息，不会在 Worker 里悄悄重复加载 embedding、reranker 或视觉模型。`auto` 也不表示所有工具都会无条件改在本进程重跑。

## 6. 调用记录

Agent 每次尝试调用工具，都会写入任务数据库的 `tool_invocations` 表，主要记录：

```text
trace_id, step_id, user_id, session_id, task_id
tool_name, tool_version, attempt, max_attempts
started_at, duration_ms, status, outcome_class
error_code, error_class, retryable, retry_reason
fallback_tool, fallback_reason
confidence, review_required
input_hash, output_hash, result_json
```

原始输入只保存哈希，不把用户文件原文写进记录表；`result_json` 会做敏感信息清理和长度限制。`MaterialsAgent.run()` 会返回 `trace_id`，可通过以下接口查询：

```text
GET /v1/mcp/registry
GET /v1/traces/{trace_id}
```

`GET /v1/traces/{trace_id}` 保留逐次调用的 `invocations`，并额外返回 `chain`。`chain` 按 `step_id` 汇总每一步及其重试，包含 `schema_version`、`step_count`、`invocation_count` 和 `steps`。每个步骤给出最终工具名、版本、最终状态、尝试次数、累计耗时、重试原因、回退工具、复核状态和逐次尝试摘要；逐次摘要只带错误码、耗时和输入/输出哈希，不复用原始输入或完整结果。

这些记录用来查看调用了什么、试了几次、为什么回退、是否需要复核。记录本身不能代替原始谱表、模型输出或人工复核。

## 7. 怎么检查

```bash
# 7 个 MCP Server 的 HTTP 协议与工具列表
./scripts/local_stack.sh check-http

# 注册表、Agent 核心、依赖和能力状态
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py

# 单机 API、Job、重试、注册表与降级路径
"$MATERIAL_AGENT_PYTHON" scripts/verify_single_host_runtime.py

# 返回格式、调用策略和追踪相关测试
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests
```

检查时确认四件事：工具返回 `ToolResultEnvelope`；运行中的注册表有实时输入、输出 Schema 和策略；一次真实调用写入了 `tool_invocations`；任务成功但结果需要复核时，`review_required` 仍为 `true`。
