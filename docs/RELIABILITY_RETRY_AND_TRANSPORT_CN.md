# 降级、重试和通信怎么工作

本文用来说明三件事：

1. **降级**：模型、服务或算法不可用时，还能做什么，结果里怎么标注限制。
2. **Max Try**：哪一层会重试、最多试几次、哪些错误才会重试。
3. **通信**：浏览器、API、Worker、MCP、模型和常驻 OCR/Plottracer 之间怎么传数据。

三者互不替代：重试用来处理短暂的失败，降级用来在能力缺失时继续给出可用结果，通信决定请求怎么到达执行单元。任何一层都不能把失败悄悄当成成功。

## 0. 一页速查

| 触发情况 | 系统行为 | 检查字段与入口 | 怎么看结果 |
| --- | --- | --- | --- |
| 模型权重、OCR、Plottracer 或 GPU 缺失 | 核心服务可启动，对应能力标记 `unavailable` / `degraded`；确定性计算继续 | `/ready`、`verify_model_assets.py`、`degradation_reasons` | “进程在跑”不等于完整视觉能力已就绪 |
| 对话模型连接暂时失败 | 在 `agent.max_tries` 内重试；仍失败则返回 `model_unavailable` | `error_code`、`attempts`、日志 | 图片/PDF/结构/单位/XRD 的确定性结果不会因此全部失效 |
| MatCurvs/Plottracer/PDF 后端失败 | 按后备链继续，并标明实际使用的替代引擎 | `status`、`source`、`fallback`、`caveat` | `degraded` 结果不能冒充官方 checkpoint 或完整精度 |
| Dense 索引损坏、维度不符或含非有限值 | 不加载该索引，不做向量检索，明确降级到 BM25 | `degradation_reasons`、`dense_index_integrity_failed`、`dense_executed=false` | 关键词检索仍可用，但本轮不能声称使用语义召回 |
| 页面 SSE 断开或隧道不支持流式 | 后台 Job 不取消；浏览器改为 HTTP 轮询状态与回答增量 | Network 中的 `/events` 与 `/v1/jobs/{id}` | 页面显示中断不等于后台任务失败 |
| 证据低置信、曲线数/图例冲突 | 不盲目重跑模型；标记 `needs_review` / `review_required` | `review_ids`、冲突项、`coordinate_space` | Job `succeeded` 不等于科研结果 `ok` |
| 输入非法、越权路径、401/403/404 | 直接报错，不重试、不换引擎掩盖 | HTTP 状态、`error_class`、`detail` | 权限和输入错误应该直接暴露，不该被重试掩盖 |

## 1. 失败后怎么降级

### 1.1 五个层级

| 层级 | 触发条件 | 系统行为 | 用户能看到什么 |
| --- | --- | --- | --- |
| 1. 部署缺件 | 模型权重、OCR、Plottracer、GPU 或本地索引缺失 | 允许核心进程启动；只把对应能力标为 `unavailable` / `degraded` | `/ready`、页面能力卡片和日志显示具体缺失项 |
| 1a. 索引完整性失败 | Dense 数组含 NaN/Inf、零向量、维度或 Chunk 映射不一致 | 构建阶段阻止覆盖，运行阶段拒绝加载并降级 BM25 | `dense_index_integrity_failed` 和具体原因码 |
| 2. 路由改道 | 按附件类型或任务内容走确定性路径；模型不可用 | 图片/PDF 优先走确定性分析器；普通问答需要模型时返回明确错误 | 页面显示“模型服务暂不可用；图片或 PDF 的确定性分析仍可用” |
| 3. 工具内部降级 | MatCurvs 官方链、视觉模型、OCR、PDF 后端或外部服务失败 | 按预设的替代算法或后备工具继续执行，并写入 `source`、`fallback`、`degradation_reasons` | 结果仍可用，但 `status=degraded/partial`，并附提示 |
| 4. 作业层重试 | 临时超时、模型不可用、Worker 租约过期 | 按作业策略重新入队；超过 `max_attempts` 或总截止时间后失败 | Job 的 `attempt_count/max_attempts` 和 SSE 状态可见 |
| 5. 结果需要复核 | 低置信、坐标未标定、曲线数冲突、峰位或图例存在歧义 | 不把结果说成确定结论；标记 `needs_review` / `review_required` 并登记 Review | 页面显示结果能用在哪、不能用在哪，并提示人工复核 |

需要注意：**Job 成功不等于结果可以放心用**。一个 Job 在队列层可以是 `succeeded`，但结果仍是 `result.status=degraded`、`review_required=true`，并带有 `review_ids`。页面和调用方要同时看 Job 状态和结果状态。

### 1.2 状态字段含义

| 字段 | 含义 |
| --- | --- |
| `status=ok` | 当前工具或流程完成，必要的检查都通过 |
| `status=degraded` | 结果仍可用，但走了替代引擎、缺少真实坐标或有其他限制 |
| `status=partial` | 多产物任务中部分成功、部分失败 |
| `status=needs_review` | 存在冲突或置信度低，需要人工确认后才能定量 |
| `status=insufficient_input` | 缺少必要输入，例如没有比例尺、没有真实坐标轴或缺少原始谱表 |
| `status=error` | 实际失败，结果不能当证据用 |
| `source` | 实际产出结果的引擎或模型；降级后不会继续显示成官方主链 |
| `fallback` / `fallback_used` | 是否发生工具或引擎切换，以及切换原因 |
| `degradation_reasons` | 程序可读的降级原因，例如 `official_checkpoint_missing`、`x_axis_calibration_failed` |
| `caveat` / `warnings` | 给人看的使用限制和复核建议 |
| `attempts` | 当前工具或子链实际尝试次数 |
| `coordinate_space` | 结果所处坐标空间；像素坐标不会被悄悄当成真实物理量 |

### 1.3 典型降级链

#### MatCurvs 曲线提取

```text
主链：官方 stage/schema（权重和环境存在时）
  -> trajectory cache（参数、源码和配置指纹一致时复用）
  -> Plottracer 常驻服务
  -> lite_engine / adaptive graph
  -> L1 foreground / 传统视觉
  -> OpenCV 像素域提取 + 候选峰位
  -> 仍不可用时返回结构化 error，并保留失败原因
```

每一步都要保留 `source`、`status`、`degradation_reasons`、`attempts` 和提示。缺少官方权重时不能说是“复现官方 MatCurvs”；只在像素域提取时，也不能输出假的物理坐标。

#### PDF 文档与 Figure

```text
用户指定的 MinerU / Docling 后端
  -> 失败后回退本地 PyMuPDF / 规则提取
  -> Figure / panel / caption 或曲线提取失败时标记为 partial
  -> 不存在的图、页或数值不补写
```

#### 模型服务

- `llama-server` 或 Ollama 不可用时，文本规划/回答返回 `model_unavailable`。
- 图片、PDF、结构、单位、电荷、XRD 计算等确定性工具仍可运行。
- `/ready` 会区分 `chat=ok`、`chat=unavailable` 与 `vision=degraded`，不能只看进程有没有在跑。

#### 文献检索与 Dense 索引

```text
BM25 关键词检索 + Dense 语义检索
  -> Dense 先做完整性校验（形状、维度、有限性、零向量、Chunk/Metadata 对应）
  -> 校验通过时才做向量召回；否则记录 dense_index_integrity_failed 并跳过 Dense
  -> 融合候选（Dense 跳过后保留 BM25 候选）
  -> Reranker 可用时重排；不可用时保留融合顺序并标注
  -> 实体、条件和证据检查后再组织答案
```

Dense 只能补语义召回，不能替代 BM25、Reranker 或科学证据检查。坏索引被拒绝时，结果必须保留 `dense_loaded=false`、`dense_executed=false`、`degradation_reasons`，不能把仅由 BM25 返回的结果标成完整混合检索。

### 1.4 哪些情况不该重试或降级

- 输入不合法、路径不在允许根目录、缺少必要字段：直接返回输入错误。
- 低置信、曲线数或图例冲突：不反复重跑模型，直接标记复核。
- 非幂等写操作且没有幂等键：不自动重放，避免重复写入。
- 没有真实坐标、比例尺或原始谱表：保留相对/像素结果，但禁止报告绝对物理量。
- 认证失败、越权路径、404、参数错误：直接返回错误，不靠重试或换后端掩盖。
- GPU 显存完整性失败：停止在该 GPU 上做视觉推理或明确降级，不把损坏的随机结果当成模型输出。

### 1.5 一次请求的状态变化示例

下面是一次图谱请求可能出现的完整过程（不是每次都会触发所有分支）：

```text
1. 浏览器 POST 创建 Job
   -> Job: queued，attempt_count=0

2. Worker 领取 Job，开始执行
   -> Job: running，attempt_count=1
   -> Agent 调用 extract_curves

3. MatCurvs 子进程暂时超时
   -> matcurvs 在 timeout_sec=300 内最多尝试 max_tries=3 次
   -> 若短暂恢复：继续主链；若仍失败：进入 Plottracer/lite/OpenCV 后备链

4. 后备链产出曲线，但坐标只恢复到 x 轴、y 轴仍是像素
   -> 科学结果: status=degraded，coordinate_space=x_real_y_pixel，
      source=实际引擎，fallback 记录切换原因，review_required=true
   -> Job: succeeded（队列层已完成）

5. 浏览器读取结果
   -> 如果 SSE 正常：收到 answer_delta/status/result/done
   -> 如果 SSE 断开：改用 GET /v1/jobs/{id} 轮询，不重跑 Job
```

如果第 3 步不是即时降级，而是依赖服务暂时不可用，Job 可能按 JobPolicy 重新入队，`attempt_count` 变为 2，并出现 `retry_scheduled` 事件；一旦达到 `max_attempts` 或总截止时间，Job 才进入 `failed`。因此要先分清是队列失败、结果降级，还是浏览器连接方式变了，再判断链路状态。

## 2. Max Try：四层各自重试

### 2.1 四层怎么分工

```text
第 1 层：对话模型请求
  config.json -> agent.max_tries / agent.retry_backoff_sec

第 2 层：Agent 调用单个工具
  deploy/mcp_registry.json -> 每个工具的 ToolCallPolicy

第 3 层：Worker 执行一个 Job
  agent/job_store.py -> 每个 operation 的 JobPolicy

第 4 层：MatCurvs 调用官方 run_chart.py
  config.json -> matcurvs.max_tries / matcurvs.backoff_sec
```

四层可能叠加。例如一次图片分析可以由 `agent.chat` Job 进入 Agent，再调用 `extract_curves` 工具，工具内部再启动官方 `run_chart.py`。每层只重试自己负责的短暂故障；不会把一个错误在四层里无限放大，因为每层都有 `max_attempts`、可重试条件、总截止时间和降级出口。

所有 `max_tries` / `max_attempts` 都是**总尝试次数**：`max_attempts=2` 表示首次加一次重试，共两次；`max_tries=3` 表示最多调用三次，不是额外再试三次。每层的次数、错误分类和降级出口互不影响；前端从 SSE 切到轮询也不会增加 Job 的 `attempt_count`。

### 2.2 第 1 层：对话模型

配置在 `config.json`：

```json
"agent": {
  "max_iterations": 3,
  "max_tries": 3,
  "retry_backoff_sec": 1
}
```

`agent/core.py::_chat_with_retry` 只对模型连接类的短暂错误重试，例如 `timeout`、`connection`、`temporar*`、`unavailable`。默认 `max_tries=3` 表示最多请求三次；第 `attempt` 次失败后等待
`min(30, retry_backoff_sec * 2^(attempt-1)) + random(0, min(1, delay * 0.2))`，再试下一次。输入错误、工具错误、权限错误或模型返回的无效内容不会被当成连接问题反复调用；次数用完才返回 `model_unavailable`。

最终回答启用流式生成时，只有在尚未向页面发送可见文本前才会重试；一旦已有文本显示，再次重试会拼接两段回答，因此直接报告传输错误。JSON 规划调用不流式。`llama-server` 由 `local_stack.sh` 的监督器管理，进程异常退出会有限次指数退避重启；模型服务不可用时，确定性的结构、单位、XRD 和文件工具不受影响。

### 2.3 第 2 层：Agent 调用工具

每个工具的策略由 `agent/tool_contracts.py::policy_for_tool` 从 `deploy/mcp_registry.json` 推导，主要字段：

```text
timeout_seconds
max_attempts
retry_backoff_seconds
retryable_outcomes
read_only
idempotent
```

`agent/tool_contracts.py::contract_for_tool` 还会补全 `tool_name`、`version`、`category`、`server`、`source`、`risk_level`、`requires_confirmation`、`permissions` 和输入/输出 Schema，并通过 `/v1/mcp/registry` 的 `contract` 字段返回。

默认规则：

- 只读且属于模型/识别/文档/视觉类别的工具：一般 `max_attempts=2`，仅对 `model_failure` 重试。
- 纯确定性计算、结构、单位、电荷等：一般 `max_attempts=1`，不因逻辑错误重试。
- 非只读工具：默认 `max_attempts=1`；只有明确 `idempotent=true` 且调用方提供幂等键时才能重试。
- 在线或高成本检索（如在线文献、Materials Project 发现/对比）：注册表设为 `max_attempts=1`，避免请求重复放大。
- `matcurvs.extract_curves` / `extract_curves_precision` 这类非只读入口：工具层默认 1 次；内部官方子进程和后续降级链另算。
- 同步工具超过 `timeout_seconds` 后返回 `tool_timeout`。Python 线程无法安全强杀，超时只表示调用方不再等待；非幂等写工具不会因为后台线程尚未结束而自动重放。

每次尝试都会写入 `tool_invocations`，包含 `attempt`、`max_attempts`、`duration_ms`、`status`、`error_code`、`retryable`、`retry_reason` 和 `fallback_tool`，可通过 `GET /v1/traces/{trace_id}` 查询。该接口同时返回按步骤聚合的 `chain`。`GET /v1/mcp/registry` 会返回每个工具的实时 `input_schema`、`output_schema`、`policy` 和完整 `contract`。

工具层重试发生在拿到 ToolEnvelope 之后：只有 `outcome_class` 在 `retryable_outcomes` 中（默认 `model_failure`）且还有次数时，才按 `retry_backoff_seconds` 做指数退避再调一次；非只读工具如果调用参数里没有幂等键，实际次数会被限制为 1，即使注册表配了更大的值。重试耗尽后仍返回最后一次失败结果，不会被改成“成功”。

### 2.4 第 3 层：Worker 任务

`agent/job_store.py` 为不同 operation 定义独立 JobPolicy。下面是与常用入口最相关的值：

| Operation | 资源类 | 单次超时 | `max_attempts` | 退避 | 可重试错误类 | 总截止 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `agent.chat` | `model` | 900s | 1 | — | — | 900s |
| `tool.run` | `cpu` | 1800s | 1 | — | — | 1900s |
| `vision.image.analyze` | `vision` | 900s | 2 | 5s | `timeout`, `model_unavailable` | 1000s |
| `matcurvs.extract` / `extract.precision` | `gpu` | 900s | 2 | 5s | `timeout`, `model_unavailable` | 1000s |
| `pdf.chart.workflow` | `vision` | 1800s | 2 | 5s | `timeout`, `model_unavailable` | 1900s |
| `pdf.document.figures` | `vision` | 3600s | 2 | 5s | `timeout`, `model_unavailable` | 3700s |
| `paper.process` | `vision` | 3600s | 2 | 5s | `timeout`, `model_unavailable` | 3700s |
| `paper.batch` | `vision` | 7200s | 1 | — | — | 7200s |
| `document.extract` | `cpu` | 180s | 2 | 2s | `timeout`, `internal` | 400s |
| `literature.search` | `gpu` | 180s | 2 | 3s | `timeout`, `model_unavailable` | 400s |
| `retrieval.semantic.build` | `gpu` | 3600s | 2 | 10s | `timeout`, `model_unavailable` | 7300s |

训练、批量构建和普通维护操作通常 `max_attempts=1`，避免长时间任务因瞬时错误被重复排队。`debug.transient` 是验证重试链的测试 operation，配置为最多 3 次。

Worker 层面的关键限制：

- 只有 `error.retryable=true`、错误类在 `retryable_classes` 中，并且 `attempt_count < max_attempts` 才重新入队。
- 重试前设置 `retry_at`；`claim_next_job` 使用 SQLite `BEGIN IMMEDIATE`，避免多个 Worker 重复领取。
- 超过 `total_deadline_seconds` 或剩余时间不足一次退避等待时，直接失败，不再重试。
- Worker 心跳超时形成 stale lease：还有尝试额度时重新入队，已经用尽则记为 `stale_attempts_exhausted`。

Worker 重新入队的退避是 `base_delay + random(0, min(2, base_delay * 0.25))`，其中 `base_delay=max(1, retry_backoff_seconds)`；它和对话模型层的指数退避、MatCurvs 子进程的指数退避不是同一个算法。表中写明 `total_deadline_seconds` 时以它为准；没写时才按 `timeout_seconds * max_attempts + retry_backoff_seconds * (max_attempts - 1)` 估算。到截止时间就不再重试，避免一直占着 Worker。

### 2.5 第 4 层：MatCurvs 子进程

`config.json` 中的 `matcurvs.timeout_sec=300`、`matcurvs.max_tries=3`、`matcurvs.backoff_sec=2` 只控制上游脚本（默认 `scripts/run_chart.py`，可用 `matcurvs.script` 覆盖）单次超时和重复启动次数，不是整个 Agent 的重试次数：

- 对每个 `curve_count_chain` 来源分别执行；
- 单次 `subprocess.run` 超时为 `timeout_sec=300` 秒；`max_tries=3` 是每个来源的总调用次数；
- 只对超时、`temporarily unavailable`、`resource temporarily unavailable`、连接重置、OOM、CUDA error、进程被 kill 等可重试错误继续；返回码非零但错误不属于这些类别时不会盲目重跑；
- 退避为 `min(30, 2 * 2^(attempt-1))` 再加少量抖动；
- 一个来源失败后进入下一个 K 来源，或由 `_degrade()` 走多引擎兜底；
- 返回值保留累计 `attempts` 和失败原因，避免把“降级成功”写成“官方主链成功”。

例如 `curve_count_chain=["cached","silhouette"]` 时，两个来源各自都有最多 3 次子进程调用机会；因此 `attempts` 是实际累计值，而不是单一固定值。某次上游子进程失败后，结果必须继续显示真实来源和降级原因，不能再写回 `engine=matcurvs_official`。

### 2.6 在哪里能看到重试信息

| 位置 | 可见字段 |
| --- | --- |
| Job 详情与 SSE | `attempt_count`、`max_attempts`、`status`、`error_code`、`error_detail` |
| ToolEnvelope | `attempts`、`status`、`error.retryable`、`fallback` |
| Tool trace | 每次 attempt 的 `attempt/max_attempts/retry_reason` |
| MatCurvs 结果 | 子链累计 `attempts`、`source`、`degradation_reasons` |
| MCP registry | 每个工具的 `timeout_seconds`、`max_attempts`、`retry_backoff_seconds`、`retryable_outcomes` |

## 3. 各服务之间怎么通信

### 3.1 整体连接图

```text
浏览器 / CLI / REST 客户端 / 自动化脚本
        │  HTTPS 或本机 HTTP：JSON、multipart 文件提交、REST
        │  GET /v1/jobs/{id}/events：SSE；断开时 GET 轮询
        ▼
FastAPI Agent API（local 8090；dual 模式 8090 + 受控 8091）
        │
        ├── SQLite Job Store（共享状态、事件、重试、心跳、租约）
        │          ▲
        │          │ Worker 领取/提交/续租
        │          ▼
        └── 资源 Worker：cpu / model / vision / gpu
                   │
                   ├── Agent Core → Tool Registry
                   │       ├── MCP Streamable HTTP（8103-8109 /mcp）
                   │       └── 只读非共享工具可回退 inprocess
                   │
                   ├── HTTP → llama-server（127.0.0.1:8080）或 Ollama（11434）
                   ├── Unix socket → 常驻 PaddleOCR / Plottracer
                   └── HTTPS（按需）→ Materials Project / 在线开放文献

Codex / 其他 MCP Harness
        └── Streamable HTTP（8103-8109 /mcp）或 stdio 子进程
```

`local` 与 `public` 入口使用同一个 `agent.api:app`、配置、路由和持久化后端；区别只在监听端口、是否鉴权和按身份的授权。两个进程启动时会记录源码、配置和 OpenAPI 指纹，并由 `check_api_consistency.py` 与当前工作区及彼此比较。业务请求、重试、降级和错误处理不在入口层重复实现。

### 3.2 通信方式对照

| 链路 | 协议/传输 | 用途 | 失败时怎么办 |
| --- | --- | --- | --- |
| Studio/Chat → FastAPI | HTTP REST/JSON、multipart 文件提交 | 提交附件、创建 Job、读取结果、下载 Artifact | 返回明确 HTTP 错误；任务不会因前端断开而丢失 |
| FastAPI → 浏览器任务进度 | SSE（`text/event-stream`） | 单向推送 `answer_delta/status/result/done` 事件 | SSE 断开、浏览器不支持或公共隧道不稳定时改用 `GET /v1/jobs/{id}` 轮询 |
| API/Worker → Job Store | 本机 SQLite WAL + `BEGIN IMMEDIATE` | 持久化状态、事件、心跳、重试计划和取消标志 | 事务重试或返回持久化错误；不依赖内存队列 |
| Agent → MCP 工具 | MCP Streamable HTTP JSON-RPC | 调用 7 个常驻 MCP Server、44 个工具 | `MATERIAL_AGENT_TOOL_TRANSPORT=auto` 可对只读、非共享工具回退 inprocess；共享服务和写操作失败会直接上报 |
| Codex/Harness → MCP | Streamable HTTP 或 stdio | 直接使用材料工具 | 外部 Harness 自己控制重试；stdio 不占端口 |
| Worker → 对话模型 | HTTP | 规划、语义判断、答案组织 | 模型连接类错误有限重试；不可用则返回 `model_unavailable`，确定性工具仍可运行 |
| MatCurvs → OCR/Plottracer | Linux `AF_UNIX` Unix domain socket，换行分隔 JSON | 复用常驻 OCR 和轨迹服务，减少冷启动 | 服务不可用时按工具降级链接管；跨进程用文件槽位避免并发压垮 |
| Worker/工具 → 外部数据 | HTTPS | 仅在用户要求或调用对应工具时访问 Materials Project、OpenAlex、Crossref、arXiv、Europe PMC | 保留来源和失败信息；默认不联网 |
| Artifact/用户文件/日志 | 本地文件系统 | 内容寻址、SHA-256、下载与审计 | 不跨主机；多机部署需替换为共享对象存储 |

### 3.3 SSE、Streamable HTTP 和 stdio 分别做什么

- **SSE**：本项目里主要用于 `GET /v1/jobs/{job_id}/events`，是 FastAPI 向浏览器推送任务进度的事件流，不是工具调用协议。
- **MCP Streamable HTTP**：Agent/Codex 调用 `8103-8109/mcp` 的工具协议，使用 JSON-RPC 请求/响应和会话；不是页面进度流。
- **MCP stdio**：Harness 为一次会话启动 MCP 子进程，通过标准输入输出交换 JSON-RPC；不监听端口，适合本地隔离测试。

前端 `web/assets/mat-ai-job-stream.js` 的默认连接策略是：本机或普通域名优先 SSE；连接超时 `6000ms`、空闲超时 `45000ms`、单次状态请求超时 `15000ms`。遇到网络中断、流提前结束、浏览器不支持、解析不完整或 `408/425/429/5xx` 等可重试 HTTP 错误时切到短轮询。对 `*.tunnelmole.net` 这类公共隧道域名直接优先轮询，避免隧道缓冲/断开 SSE 造成“后台任务已运行、页面却显示链接失败”的假象。

轮询间隔为 `1000ms`；网络或服务暂时失败时，等待时间按 `min(4000, 600 * 2^(failures-1))` 增长，连续瞬态失败达到 `24` 次后报错并停止等待（“网络持续中断，任务仍在后台运行，恢复后可继续查询”）。`401/403/404` 不重试，直接提示凭证、权限或任务不存在。SSE 失败后切轮询是**浏览器恢复读取方式**，不会重新提交任务，也不会改变 Worker 的 `attempt_count`。

模型生成的可见文本按约 80ms 批量写入 `answer_delta`，SSE 和轮询都通过事件 ID 增量读取，不重复发送旧片段。事件包含 `sequence` 和 `attempt`；重试进入新执行时序列从 1 重新开始，页面据此清掉失败尝试残留的文本。最终 `result` 到达后以完整答案覆盖临时流式文本，排版和来源保持一致。

Agent 调用 MCP 时，`local_stack.sh` 默认设置 `MATERIAL_AGENT_TOOL_TRANSPORT=auto`：先试 Streamable HTTP；只有失败的是只读且不属于共享服务的工具时才回退 `inprocess`。默认共享服务为 `materials-literature,matcurvs`（可用 `MATERIAL_AGENT_SHARED_ONLY_SERVERS` 调整）。`mcp_http` 强制走 HTTP、失败不回退；`inprocess` 不经过 MCP 服务进程，只适合本地测试和脚本，不能说明生产部署的 MCP 已经配好。

### 3.4 端口和安全限制

- 对外入口统一走 FastAPI 的 `8090`（local/dual 本机）或 `8091`（dual 的受控 API 入口），并配合 API Key。
- 8090 与 8091 只是不同的暴露方式；二者共用 API 实现、SQLite Job、Worker、MCP 注册表和 Artifact。`dual` 模式在启动和状态检查时都会核对两个入口是否一致。
- `8103-8109` 是内部 MCP 端口，默认只监听 `127.0.0.1`，不要直接暴露到公网。
- OCR 和 Plottracer 使用本机 Unix socket，权限设为 `0600`；不开放 TCP 端口。
- `MATERIAL_AGENT_TOOL_TRANSPORT` 支持 `inprocess`、`mcp_http`、`auto`。`auto` 优先 Streamable HTTP；`materials-literature`、`matcurvs` 在 `MATERIAL_AGENT_SHARED_ONLY_SERVERS` 中默认只允许共享常驻服务，避免每个 Worker 重复加载模型。

### 3.5 静态回答缓存

常驻 Agent 进程对重复、无附件、无会话历史的静态概览使用进程内有界 LRU + TTL 缓存。缓存键包含标准化问题、回答模式和静态数据文件指纹；默认最多 128 条、有效期 600 秒，可在 `agent.response_cache` 配置，或用 `MATERIAL_AGENT_RESPONSE_CACHE_ENABLED=false` 关闭。

只有来自本地静态工具、状态正常且没有 fallback/error 的回答才会写入缓存。实时 Materials Project 查询、在线文献、附件、会话历史、模型通用知识和降级结果始终绕过缓存。命中时返回新的 `trace_id`，并标记 `cache.hit=true`，不会复用旧任务 ID 或执行记录。
- 只有用户要求联网，或调用了 Materials Project/在线文献工具时，才会访问外部 HTTPS；本地默认用离线快照。

### 3.5 怎么避免重复加载和重复请求

- 常驻 OCR/Plottracer 通过 Unix socket 复用进程内模型。
- `service_queue.py` 使用文件锁槽位限制 OCR、Plottracer、检索和 VLM 的并发，并记录等待/运行时间；等待超时返回可重试错误。
- 共享 MCP Server 的 `materials-literature` 和 `matcurvs` 不回退到 Worker 进程内加载，避免重复占用显存和 CPU。
- 用户文件、Artifact 和 Trace 都走本地可审计存储；服务重启后任务状态和产物仍可恢复。

## 4. 验证方法

### 4.1 验证降级与就绪

```bash
curl -fsS http://127.0.0.1:8090/ready
./scripts/local_stack.sh status
./scripts/local_stack.sh diagnose --json
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

能力状态以 `/ready` 中的 `ok/degraded/unavailable` 为准，进程 PID 只表示进程存活。结果接口需检查 `status`、`source`、`fallback_used`、`degradation_reasons`、`review_required` 和 `coordinate_space`。

### 4.2 验证 MCP 与通讯

```bash
./scripts/local_stack.sh check-http
./scripts/local_stack.sh check-stdio
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
```

如需强制验证不同 transport：

```bash
MATERIAL_AGENT_TOOL_TRANSPORT=mcp_http "$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
MATERIAL_AGENT_TOOL_TRANSPORT=inprocess "$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

### 4.3 验证重试与 Job 状态

- 提交任务后查看 `GET /v1/jobs/{job_id}` 的 `attempt_count` 和 `max_attempts`。
- 用 `curl -N http://127.0.0.1:8090/v1/jobs/<job_id>/events` 观察 `answer_delta/status/result/done` 事件。
- 用 `GET /v1/traces/{trace_id}` 查看每次工具 attempt 的重试原因，并从 `chain.steps` 核对每一步的最终状态、累计耗时和回退。
- 通过 `debug.transient` 作业或 `scripts/verify_single_host_runtime.py` 验证瞬时失败后的重新入队。

### 4.4 失败定位顺序

按“进程 → 能力 → 传输 → Job → 证据”的顺序定位。页面显示“失败”不足以直接重启全部服务：

1. **进程是否在运行**：`./scripts/local_stack.sh status`。如果主 API、Worker 或对应 MCP 不在，先看 `data/logs/`。
2. **能力是否就绪**：`curl -fsS http://127.0.0.1:8090/ready`。区分 `chat=unavailable`、OCR/Plottracer 缺失、GPU 完整性失败和部分能力降级。
3. **文件请求能否到达**：确认上传接口已返回 `job_id`。如果返回 `401/403`，检查 API Key/分享令牌；如果 `404`，检查 Job ID 和当前入口；这两类错误不会被自动重试。
4. **浏览器读不到进度还是任务没跑完**：浏览器 Network 中看到 `/v1/jobs/{id}/events` 断了、超时或在不支持隧道的网络环境下无法流式传输，通常不是 Job 失败；观察是否出现 `/v1/jobs/{id}?include_result=false` 轮询，以及轮询响应中的 `status/progress`。
5. **工具层有没有重试或切换**：查看 `GET /v1/traces/{trace_id}` 的 `attempt/max_attempts`、`retry_reason`、`error_code`、`fallback_tool`；如果共享 MCP Server 不可用，检查 8103-8109 的 `/mcp` 探测结果，`auto` 不会把共享服务偷偷改成 inprocess。
6. **Job 是否耗尽预算**：查看 Job 的 `error_code`、`error_detail` 和 `attempt_count`。`total_deadline_exceeded` 表示总截止预算用完，不是可以继续无限重试。
7. **结果是否只是证据降级**：即使 Job 为 `succeeded`，仍需读取结果的 `status`、`source`、`fallback`、`degradation_reasons`、`coordinate_space` 和 `review_required`。`degraded`/`needs_review` 既不记为 `error`，也不记为 `ok`。

几个常见的快速判断：

| 现象 | 优先检查 | 结论 |
| --- | --- | --- |
| 页面显示 `SSE 连接失败`，但 Job 仍在变化 | 浏览器 Network、轮询接口 | 后台 Job 未丢；属于前端传输恢复 |
| `/ready` 显示 `chat=unavailable` | `llama-server`/Ollama 端口和健康接口 | 只有需要模型的开放问答受影响，确定性工具仍可测 |
| 图谱结果 `status=degraded` | `source`、`fallback`、`coordinate_space` | 曲线可能可用，但不能当作官方完整精度或定量物理结果 |
| Job `failed` 且 `attempt_count=max_attempts` | `error_code` 与 trace | 已到重试上限；修复根因，不得绕过安全边界增加无限重试 |

## 5. 对应代码和配置

| 主题 | 文件和配置 |
| --- | --- |
| 对话模型重试 | `config.json` 的 `agent.max_tries` / `retry_backoff_sec`；`agent/core.py` |
| 对话模型监督 | `config.json` 的 `llama_server`；`scripts/llama_server_manager.py`；`scripts/local_stack.sh` |
| 静态回答缓存 | `config.json` 的 `agent.response_cache`；`agent/response_cache.py`；`agent/core.py` |
| 结构化计划与校验 | `agent/planning/`；`agent/routing/planner_router.py` |
| 工具执行与策略 | `agent/execution/`；`agent/tool_contracts.py` |
| 证据类别与数值溯源 | `agent/verification/`；`agent/core.py` 的 `_verify` 兼容入口 |
| Agent 编排组装 | `agent/orchestration/runtime.py`；`agent/core.py` |
| 运行诊断 | `scripts/runtime_diagnostic_report.py`；`scripts/local_stack.sh diagnose` |
| 单工具注册与契约 | `deploy/mcp_registry.json`；`agent/tool_contracts.py`；`agent/tool_registry.py` |
| Job 状态与重试 | `agent/job_store.py`；`agent/worker.py` |
| API、SSE、鉴权 | `agent/api.py`；`web/assets/mat-ai-job-stream.js` 的 `DEFAULTS`、`preferPolling` 与 HTTP 重试集合 |
| MCP 服务端点 | `deploy/mcp_registry.json`；`scripts/run_mcp_http.py`；`mcp_servers/` |
| MatCurvs 降级与子进程重试 | `config.example.json` 的 `matcurvs`；`mcp_servers/matcurvs_tool.py`；`matcurvs_patch/` |
| OCR/Plottracer 常驻服务 | `scripts/ocr_calibration_service.py`；`scripts/plottracer_service.py`；`data/runtime/*.sock` |
| 共享槽位与等待遥测 | `agent/service_queue.py`；`data/runtime/service_queue.db` |

相关文档：[系统架构](ARCHITECTURE.md)、[工具返回格式、重试和调用记录](TOOL_CONTRACTS_AND_TRACING.md)、[操作与 Harness 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)、[MatCurvs 适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)。
