# Materials Agent 与 MCP 面试材料：从 Workflow 到可审计 Agent

> 2026-12-14 历史运行基线：当时为 34 tools、`resolve_material`、
> `ChatProvider`、SSE、Mat-AI Studio。当前 2026-12-20 为 7 个 MCP Server / 41 tools；
> Materials Project 作为 `materials-property:8107` 的内部底层 Provider，不单独开 8110。
> 当前状态请以
> [04_AGENT_ARCHITECTURE_INTERVIEW_GUIDE.md](04_AGENT_ARCHITECTURE_INTERVIEW_GUIDE.md)
> 为准。文中浏览器轮询部分属于历史设计，当前请使用 `/v1/jobs/{job_id}/events`。

配套文档：

- [MatCurvs 数据、模型与链路优化](01_MATCURVS_OPTIMIZATION.md)
- [框架代码与使用手册](03_FRAMEWORK_CODE_AND_USAGE.md)

本文回答“Agent 是怎么搭起来的、具体怎么跑、为什么不是一个大模型直接回答”，
并详细说明 MCP 通讯、工具契约、降级、Max Try、任务队列、持久化和部署。

## 1. 一句话定位

这是一个面向材料科学的多模态 Agent：

```text
自然语言请求
-> 上传图片/PDF/文字
-> 异步任务
-> 规划或确定性路由
-> 调用 7 个 MCP server / 41 个工具
-> 保留证据和 trace
-> 生成有来源、有 caveat 的答案和 artifact
```

它不是：

- 让 14B 文本模型直接“看图猜峰”；
- 让 VLM 直接输出物理数值；
- 一个大 prompt 里塞所有工作流；
- 只有一个同步 HTTP 请求的 demo。

## 2. 系统分层

```text
Browser / REST client / Codex MCP client
                    |
                    v
             Agent API / MCP gateway
                    |
         +----------+-----------+
         |                      |
  durable SQLite job      MCP tool servers
         |                      |
 CPU/GPU/model workers     deterministic tools
         |                      |
         +----------+-----------+
                    |
       llama-server + local models/data
```

五层职责：

| 层 | 责任 |
| --- | --- |
| Interaction | `/chat`、REST API、远程 MCP |
| Orchestration | `MaterialsAgent`、确定性路由、JSON ReAct |
| Tools | 7 个 MCP server、41 个确定性/模型工具 |
| Durable runtime | job state machine、worker、heartbeat、retry |
| Data/model | L1/L2、PDF、索引、Qwen、MatCurvs、ELN |

## 3. 用户请求的完整生命周期

以“分析上传的图”为例：

```text
1. Browser POST /v1/uploads
2. Browser POST /v1/chat
3. API 创建 agent.chat job，状态 queued
4. model worker BEGIN IMMEDIATE 领取 job，状态 running
5. worker 启动独立 handler 子进程
6. MaterialsAgent 从 registry 注册 41 个工具
7. 检测附件路径和文件类型
8. line chart -> extract_curves
   PDF -> PDF workflow
   micrograph -> analyze_image
9. tool 返回 ToolResultEnvelope
10. ChartAnalyzer 做图型指标和 QuestionPlanner
11. Agent 生成带 source/caveat 的答案
12. worker 压缩大数组并登记 artifact
13. job 状态 succeeded，结果写 SQLite
14. Browser 停止轮询并拉取 result
15. 页面立即显示答案，trace 在被展开时才加载
16. artifact 按需预览，完整调用记录仍可按 trace_id 查询
```

### 3.1 REST 提交

入口：

```http
POST /v1/chat
{
  "message": "分析一下上传的图",
  "attachment_path": "upload_xxx.jpg",
  "conversation": [],
  "session_id": "chat_demo"
}
```

返回：

```json
{
  "created": true,
  "job": {
    "job_id": "job_...",
    "status": "queued"
  }
}
```

长任务立即返回 `job_id`，HTTP 连接不等待完整提取。

### 3.2 为什么必须异步

单个 chart 可能包含：

```text
VLM count
Plottracer
Axis YOLO
PaddleOCR
RapidOCR
peak analysis
export
```

首次常见耗时从几秒到几十秒，PDF 可能到数分钟。如果在一次请求里同步完成：

- 浏览器和反代容易超时；
- 用户无法取消；
- worker 崩溃后状态丢失；
- 不能显示 heartbeat；
- 不能安全重试。

### 3.3 轮询

运行中只取轻量 job：

```http
GET /v1/jobs/{job_id}?include_result=false
```

完成后单独取结果：

```http
GET /v1/jobs/{job_id}/result
```

这样避免每次轮询都读取和解码完整 `result_json`。

当前页面采用 120ms 起步的自适应轮询，快速任务不用等满 1 秒；长任务逐步
退避到 2 秒。页面还提供等待计时、取消任务、artifact 折叠、图片视口加载和
PDF 点击预览。

`agent.chat` 和 `agent.batch` 使用可重启的常驻 Agent 服务。父 worker 通过
Unix socket 发请求，并继续负责 heartbeat、取消和超时；异常时杀掉常驻服务并
回退一次性隔离子进程。同图缓存任务从约 1.8 秒降到热服务约 0.4 秒。

## 4. MaterialsAgent 内部结构

### 4.1 JSON ReAct 循环

`agent/core.py` 实现的是有边界的 JSON ReAct：

```text
question
-> planner prompt
-> {"thought": "...", "tool": "...", "args": {...}}
-> deterministic tool call
-> evidence
-> final grounded answer
```

边界：

```text
max_iterations: 3
temperature: 0.2
Qwen3 thinking: disabled
```

为什么要 `/no_think`：

- Qwen3 思考内容会消耗 token；
- 本地上下文窗口较小；
- 关闭后规划/回答更稳定、更快。

### 4.2 确定性路由优先

Agent 不会把所有选择交给小模型。当前有两类直接路由。

图片：

```text
detect_image_type
-> line_chart: extract_curves
-> xrd_or_spectrum + extract intent: extract_curves
-> micrograph: analyze_image
```

PDF：

```text
process_pdf_chart_workflow
或整篇批量 process_pdf_document_figures
```

优点：

- 小模型把“分析图片”误判成知识问答的问题被绕过；
- 路径可测试；
- tool 失败会形成结构化 evidence，而不是静默幻觉；
- 成功的确定性图片路径不再继续调用无关 literature/micrograph tool。

### 4.3 证据和答案

每条 evidence 保留：

```text
tool
args
ToolResultEnvelope(status/source/caveat/confidence/fallback)
attempts
```

答案规则：

- 具体数值必须来自工具；
- `degraded n_curves>0` 不能写成“提取失败”；
- 只有 real 或 x-real 坐标才能做相应计算；
- 答案附 `[来源: tool]`；
- 数值 verifier 对浮点格式差异使用容差比较。

### 4.4 数值 verifier

启发式检查答案中的数字是否出现在 evidence：

```text
answer numbers
-> compare with evidence numbers
-> allow rounding tolerance
-> report unsupported_numbers
```

它不是形式证明，但能抓出明显幻觉。此前 `0.80` 和证据里的 `0.8` 被字符串
比较误判，现在改为浮点容差。

## 5. Workflow 如何变成 Agent 工具

原则：

```text
Workflow 代码保持确定性
Agent 只传参数、选路径、组合证据
```

例如 PDF workflow：

```text
PDF
-> metadata/text/images
-> page BM25
-> figure caption binding
-> non-chart caption gate
-> figure ranking
-> panel split
-> chart classify
-> count K
-> MatCurvs extraction
-> axis calibration
-> ChartAnalyzer
-> artifacts
```

Agent 看到的是：

```python
process_pdf_chart_workflow(
    pdf_path,
    query,
    figure_label=None,
    page=None,
    curve_count=None,
    material_task="peaks",
    analysis_args={},
)
```

模型没有权限自己改 `caption`、线程、OCR 或曲线算法。

## 6. 七个 MCP server 和 41 个工具

### 6.1 Server 划分

| Server | Port | Tools | 主要功能 |
| --- | ---: | ---: | --- |
| materials-calc | 8103 | 13 | pymatgen/ASE、XRD 匹配、单位/电荷、图像、曲线计算 |
| materials-document | 8104 | 10 | PDF 解析、page search、figure/panel、chart workflow、paper |
| matcurvs | 8105 | 6 | 曲线计数、分类、提取、precision extraction |
| materials-literature | 8106 | 2 | 本地 BM25 + dense + RRF + rerank；在线开放源检索 |
| materials-property | 8107 | 3 | 本地属性预测；Materials Project 档案/筛选与确定性对比 |
| materials-structure | 8108 | 3 | 成分解析、材料解析、SMACT 成分筛查 |
| materials-eln | 8109 | 4 | 实验、审批、检索、历史记录 |

总计：

```text
7 servers
41 tools
```

Materials Project 不是独立 MCP Server：`agent/materials_project.py` 保留 REST v2、
cache、bounded retry 和 API key 隔离，`agent/materials_capabilities.py` 把它包装为
`discover_materials`、`compare_materials` 两个研发语义能力，
统一挂在 `materials-property:8107`。低层 database CRUD 不再作为公开工具；能力工具
外层 `max_attempts=1`，网络重试由内部 Provider 统一管理，避免嵌套重试放大。

### 6.2 为什么按域拆 server

如果所有工具塞一个进程：

- OCR/Plottracer 的 CPU 峰值影响文献检索；
- pymatgen 依赖和 MatCurvs 环境冲突；
- timeout 粒度只能按整个进程；
- 安全边界和副作用权限无法区分；
- 升级一个工具需要重启所有功能。

当前拆分的代价是进程多，但：

- 各域独立重启；
- tool 级 timeout；
- 可按 server 设置 GPU/volume；
- MCP client 可只连接需要的域；
- 日志和问题定位更清晰。

## 7. MCP 是怎么搭的

### 7.1 SDK 兼容层

`mcp_servers/_compat.py` 同时支持：

```text
mcp 1.x FastMCP
mcp 2.x MCPServer
```

在此之前，SDK 迁移导致 import 失败，server 静默降级成纯 Python 函数库，
Codex 根本发现不到工具。兼容层修复了“看起来有 MCP、实际没启动”的硬伤。

### 7.2 工具注册

每个 server：

```python
mcp = make_server("materials-calc")
register_tools(mcp, {"analyze_structure": analyze_structure, ...})
run_stdio(mcp)
```

`register_tools` 会做：

```text
wrap raw function
-> preserve input signature
-> normalize output to ToolResultEnvelope
-> register structured_output=True
```

### 7.3 两种 transport

stdio：

```text
Codex/local client
-> subprocess stdin/stdout
-> MCP JSON-RPC
```

Streamable HTTP：

```text
MCP client
-> POST http://127.0.0.1:8105/mcp
-> initialize
-> tools/list
-> tools/call
```

`scripts/run_mcp_http.py` 负责：

- 从 allowlist 选择 server；
- 创建 `streamable_http_app`；
- 加 auth middleware；
- 加 request-body/session limit；
- 根据 MCP `tools/call` 的 tool name 选择 timeout。

### 7.4 通讯不只是 JSON

一次可靠工具通讯包含：

```text
transport
+ authentication
+ input schema
+ output schema
+ timeout
+ max attempts
+ error classification
+ fallback
+ correlation IDs
+ persistent trace
```

### 7.5 Readiness 不是 PID

`GET /ready` 会：

- 检查索引、目录、checkpoint、worker PID；
- 对 7 个 HTTP MCP 做 `initialize`；
- 调用 `tools/list`；
- 返回每台 server 的工具数量和错误。

所以“端口开着”不等于 ready，必须完成 MCP 协议握手。

## 8. 统一 ToolResultEnvelope

所有工具输出：

```json
{
  "schema_version": "1.0",
  "tool": "extract_curves",
  "status": "degraded",
  "outcome_class": "degraded",
  "result": {},
  "source": "plottracer",
  "caveat": "x real, y pixel",
  "error": null,
  "confidence": null,
  "review_required": true,
  "fallback": {
    "used": true,
    "tool": "plottracer",
    "reason": "official checkpoint unavailable"
  },
  "attempts": 1,
  "duration_ms": 38120.0
}
```

`status`：

```text
ok
degraded
partial
needs_review
error
```

`outcome_class`：

```text
success
degraded
model_failure
recognition_failure
low_confidence
no_match
validation_failure
internal_failure
```

域数据放在 `result`，不同工具可以有不同 schema，但外层永远一致。

## 9. Max Try、重试和降级

这是最容易讲混的部分。系统有三层，不能用一句“重试三次”概括。

### 9.1 第一层：工具内部降级

MatCurvs：

```text
official-first
-> Plottracer
-> Axis rescue
-> trained foreground
-> Lite
-> OpenCV peaks
```

这是“换算法”，不是重复相同调用。结果必须标 `fallback.used=true` 和
`source`。

### 9.2 第二层：Agent tool Max Try

策略来自 registry：

```text
timeout_seconds
max_attempts
retry_backoff_seconds
retryable_outcomes
read_only
idempotent
```

默认：

- read-only model/retrieval/image 工具最多 2 次；
- 确定性 calculation/validation 通常 1 次；
- 非 read-only 工具默认 1 次；
- 非 read-only 且 idempotent 的工具，最多 2 次；
- 没有 idempotency key 的写操作绝不自动重试。

可重试 outcome 当前主要是 `model_failure`，不是所有 `status=error`。

### 9.3 第三层：Job Max Try

operation policy：

```text
timeout_seconds
max_attempts
retry_backoff_seconds
retryable_classes
total_deadline_seconds
stale_after_seconds
```

例子：

| Operation | Attempt timeout | Max Try | Total deadline | Stale |
| --- | ---: | ---: | ---: | ---: |
| agent.chat | 900s | 1 | 900s | 300s |
| matcurvs.extract | 900s | 2 | 1000s | 180s |
| pdf.chart.workflow | 1800s | 2 | 1900s | 300s |
| pdf.document.figures | 3600s | 2 | 3700s | 300s |
| document.extract | 180s | 2 | 400s | 120s |
| model.instance.embedding.train | 21600s | 1 | 21600s | 3600s |

### 9.4 为什么不能无限乘

最坏情况可能变成：

```text
job attempts
* Agent tool attempts
* MatCurvs source attempts
```

所以每层都必须独立有界，外层还有 total deadline 截断。

### 9.5 哪些错误不重试

- 文件不存在；
- 路径越权；
- 参数非法；
- 不支持的 operation；
- 坐标范围不适用；
- 低置信但不属于临时模型故障；
- 不明确的写操作结果。

### 9.6 CUDA OOM

不把 OOM 当普通瞬时错误无限重试。策略是：

- 预检显存；
- 交互模式快速切换小 VLM；
- batch 模式停止文本模型释放显存；
- 避免长时间 CPU offload/OOM stall。

## 10. Durable Job State Machine

状态：

```text
queued
running
needs_review
succeeded
failed
cancelled
```

合法迁移：

```text
queued -> running/cancelled
running -> queued/needs_review/succeeded/failed/cancelled
needs_review -> running/succeeded/failed/cancelled
terminal -> no transition
```

关键字段：

```text
request_id
workflow_id
resource_class
priority
attempt_count/max_attempts
timeout_seconds
checkpoint_json
result_json
error_code/error_class
retry_at
heartbeat_at
cancel_requested
```

### 10.1 幂等

唯一约束：

```text
(user_id, request_id)
```

相同 request_id + 相同 input hash 返回已有 job；不同 input 返回 conflict。
这样网络重发不会无声创建两份任务。

### 10.2 原子领取

```sql
BEGIN IMMEDIATE
SELECT queued...
UPDATE status='running'
INSERT claimed event
COMMIT
```

CPU/GPU worker 不会同时领取同一 job。

### 10.3 Retry 不阻塞 worker

失败后不原地 sleep，而是：

```text
status=queued
retry_at=now+delay
event=retry_scheduled
```

worker 在 `retry_at` 前会继续处理其他 job。

### 10.4 Heartbeat 和 stale recovery

handler 子进程运行期间，父 worker：

- 每 2 秒 heartbeat；
- 每 250ms 检查 cancel；
- 超过 timeout 杀完整 process group；
- 每 60 秒检查 stale jobs。

没有 heartbeat，“正在跑 30 分钟的任务”和“worker 已死”无法区分。

### 10.5 读写分离修复

发现过一个真实生产故障：

```text
GET /v1/jobs/{id}?include_result=false
前 9 次 200，第 10 次裸 500
```

原因是磁盘满时，旧 `connect()` 即使 GET 也执行建表、迁移、UPDATE。现在：

- 读连接 `PRAGMA query_only=ON`；
- GET 不执行 schema write；
- `include_result=false` 不查询 `result_json`；
- 数据库暂时不可用返回结构化 503 + Retry-After；
- 未知异常返回结构化 500 + request_id；
- GET 可有限重试，POST 不盲目重试。

## 11. Worker 与 Handler 隔离

父 worker 不直接执行重 handler，而是启动：

```text
python -m agent.job_runner
```

原因：

- handler 崩溃不拖垮 worker loop；
- timeout 可以 kill child process group；
- cancel 能真正停止；
- worker 自身继续 heartbeat；
- 训练脚本、PDF、Plottracer 子进程不共享主进程异常。

结果写入独立 `job-results/job_attempt_N.json`，父 worker 读取后更新 SQLite。

Agent 对话是例外优化项：它使用常驻 `agent.agent_service` 复用
`MaterialsAgent`、registry 和模块缓存。服务并不绕过控制面，父 worker 仍监控
timeout、cancel 和 heartbeat；超时或取消会终止该服务，下一次请求自动重建。

## 12. MCP Tool Policy

### 12.1 为什么有 policy

工具不是都一样：

- `search_literature` 可安全重试；
- `parse_composition` 参数错不该重试；
- `extract_curves` 首次慢但 read-only；
- `record_experiment` 是写操作；
- 训练 operation 不应该自动重复。

### 12.2 副作用安全

ELN 写操作支持 `idempotency_key`：

```text
same key + same payload -> return existing
same key + different payload -> idempotency_conflict
```

没有 idempotency key 的写操作只尝试一次。

## 13. MCP 通讯安全

默认只绑定 loopback。

HTTP MCP 支持：

```text
Bearer token
X-API-Key
multi-user API_KEYS_JSON
```

限制：

- request body 上限；
- session 数；
- session idle timeout；
- per-process request rate；
- per-tool timeout。

非 loopback 且没有 auth 时直接拒绝启动，除非显式
`--allow-insecure-remote`。

## 14. 七类工具分别做什么

### materials-calc

12 个确定性工具：

```text
analyze_structure
validate_units
validate_charge
validate_recipe_record
build_crystal
predict_xrd_peaks
analyze_image
detect_image_type
analyze_xrd_image
dft_interface
md_interface
analyze_curve_file
```

DFT/MD 接口只生成模板，不执行昂贵计算。

### materials-document

8 个工具：

```text
extract_pdf_document
extract_pdf_document_mineru
extract_pdf_document_docling
search_pdf_document
find_pdf_figures
extract_pdf_figure_curves
process_pdf_chart_workflow
process_pdf_document_figures
```

### matcurvs

6 个工具：

```text
extract_curves
extract_curves_precision
count_chart_curves
count_chart_curves_consensus
count_chart_curves_cv
classify_chart_panel
```

### 其他

- literature：混合检索；
- property：属性模型；
- structure：成分；
- ELN：实验与审批。

## 15. 文献检索链路

```text
BM25 top30
-> Qwen3-Embedding dense top30
-> reciprocal rank fusion
-> BGE reranker top20
-> final top_k evidence
```

BM25：

- 中文单字 + bigram；
- 英文/化学式整词；
- k1=1.5, b=0.75；
- IDF 与长度归一化。

Dense：

- Qwen3-Embedding-0.6B；
- 1024 维；
- cosine cosine。

RRF：

```text
score += 1 / (60 + rank)
```

Reranker：

```text
BAAI/bge-reranker-v2-m3
```

如果 dense/reranker 不可用，保留 BM25 结果，不导致整个检索失败。

## 16. Artifact 与证据保存

artifact 是 content-addressed：

```text
sha256 file
-> blob 去重
artifact_id = sha256前缀 + user/task 身份 hash
```

为什么不是只按文件 hash：

- 相同文件可能被不同用户或 task 使用；
- blob 可以共享；
- metadata/ownership 必须隔离。

artifact envelope 保存：

```text
type
producer
task/user/session
status
source
parent_ids
coordinate_space
units
confidence
caveats
metadata
sha256
```

worker 自动识别 `*_file`、`*_files`、`*_path` 等输出并注册。

## 17. 持久化 Trace

每次工具尝试都写 `tool_invocations`：

```text
trace_id / step_id
tool/version
attempt/max_attempts
duration/status/outcome
error/retry/fallback
confidence/review
input_hash/output_hash
result_json
```

查询：

```http
GET /v1/traces/{trace_id}
```

输入只保存 hash，避免 trace 复制私人原文。大 result 用合法 JSON 包装截断，
旧版截断记录也能容错读取。

## 18. ELN 和科研记忆

ELN 不是聊天记录的别名。结构化记录包含：

```text
project/sample/batch
formula
recipe and process conditions
measurement
artifact/evidence
failure reason
operator/approval
```

写实验和 approval 使用幂等键。高风险实验、昂贵 HPC 和 destructive write 必须
human-in-the-loop。

## 19. 安全边界

### 用户路径

```text
data/uploads/<user_id>/
data/outputs/<user_id>/<task_id>/<job_id>/
```

所有路径 `resolve().relative_to(root)`，阻止 traversal。

### Operator 路径

训练任务只允许：

```text
data/
training_runs/
eval/
/root/autodl-tmp/matcurvs/ read-only roots
```

普通 user 不能提交 debug/model training operation。

### Quotas

- max request JSON size；
- max upload size；
- max active jobs；
- max artifact count；
- per-user request rate；
- MCP body/session/rate。

## 20. 官方 workflow 的工程缺点与本项目优化

| 官方/原 workflow 痛点 | 本项目改动 | 受益 |
| --- | --- | --- |
| workflow 只在脚本里，长任务同步阻塞 | REST 提交 job + worker 异步执行 | 可轮询、取消、heartbeat |
| 失败只有异常或大段 raw error | structured `ToolResultEnvelope` | 前端和自动化可判断 retryable/fallback |
| workflow 和模型工具边界模糊 | Agent 选工具，workflow 保持确定性 | 模型不能编像素和坐标 |
| 一个异常会拖死 worker | handler child process | worker 保持可响应 |
| 重复网络请求可能重复创建任务 | request idempotency | 安全重放 |
| retry 可能无限叠加 | 三层有界重试 + total deadline | 可控成本 |
| fallback 难以区分 | source/fallback/caveat/status | 不把 degraded 当 official |
| MCP 端口开了就算可用 | protocol readiness | 7/7 initialize+tools/list |
| 工具输出 schema 不统一 | 41/41 typed schema | registry 和自动验证 |
| 写操作重试可能重复记录 | idempotency key | ELN 安全 |
| 用户路径/配额不安全 | auth + root validation + quota | 可受控演示 |
| PDF/图片分析结果过大 | compact result + artifacts | 轮询轻量 |
| 图型回答模板串词 | ChartAnalyzer family-specific answer | XRD 不再出现 Raman D/G |

## 21. 部署现状

本地进程：

```text
agent-api             127.0.0.1:8090
agent-worker-cpu      SQLite queue
agent-worker-model    SQLite queue
agent-worker-vision   SQLite queue
agent-worker-gpu      SQLite queue
mcp-materials-calc    8103
mcp-document          8104
mcp-matcurvs          8105
mcp-literature        8106
mcp-property          8107
mcp-structure         8108
mcp-eln               8109
llama-server          8080
```

`materials-literature` 与 `matcurvs` 是共享常驻模型服务，worker 通过 MCP HTTP
复用同一份 embedding/reranker/VLM，不允许在 `auto` 模式下静默回退到进程内
重复加载。当前实际并发上限仍是单卡 24 GiB GPU；共享服务解决的是重复加载、
缓存碎片、worker 阻塞和降级不一致。

管理：

```bash
scripts/local_stack.sh start
scripts/local_stack.sh status
scripts/local_stack.sh restart
scripts/local_stack.sh stop
```

Docker Compose skeleton 已定义服务边界，但当前主机没有实际构建声明。
PostgreSQL/Redis/MinIO 仍为 profile-gated production placeholders。

单机限制：

- SQLite 不能多主机共享；
- rate limiter 是进程内；
- artifact 是本地文件；
- GPU/vision concurrency 要限制；
- 公网需要 TLS、OIDC/API gateway、备份和对象存储。

## 22. 对外访问方式

普通用户：

```text
SSH tunnel -> REST /chat -> artifacts
```

MCP client：

```text
private network / VPN / Tailscale
-> authenticated Streamable HTTP MCP
```

不建议直接把 8103-8109 暴露公网。

## 23. 当前验证

当前 agent 测试：

```text
60 passed
```

运行验证：

```text
ready=true
7/7 MCP protocol ready
41 tools registered
CPU/GPU workers alive
自然语言 job queued -> running -> succeeded
同图 v10 trajectory cache 约 1.75s
数值 verifier passed
```

其他已验证：

- retry 在 attempt 2 恢复；
- Max Try 在 attempt 3 停止；
- running cancel 小于 1 秒；
- timeout child 被 kill；
- stale job 恢复或失败；
- DB 暂时错误返回 503，而不是 raw 500；
- malformed result 的轮询不被解码；
- 单条 event 损坏不会拖垮 job detail。

## 24. 面试讲稿：三分钟版本

> 我把原来脚本式的材料工具拆成 Agent、MCP 和 durable worker 三层。Agent 不直接
> 猜数值，而是根据确定性证据选择工具；图像和 PDF 有专门的 fast route，避免小
> 模型误选。七个 MCP server 通过统一 ToolResultEnvelope、input/output schema、
> timeout、Max Try、read-only 和 idempotency policy 暴露 41 个工具。长任务进入
> SQLite job queue，worker 原子领取，handler 子进程隔离，heartbeat、cancel、
> retry_at、total deadline 和 stale recovery 都在状态机里。MatCurvs 内部自己做
> official->Plottracer->Axis->Lite 的算法降级；Agent 层只对明确的
> model_failure 做有界重试；写操作没有幂等键不重试。所有工具调用写 trace，
> artifact 内容寻址，前端只轮询轻量 job，完成后拉取 result 和下载文件。当前
> 单机 7/7 MCP、42 工具、CPU/GPU worker 和全量回归都通过。Materials Project
> 作为内部底层 Provider 挂在 materials-property:8107，不新增 8110 端口。

## 25. 常见追问

### 为什么不用一个大 workflow 直接到 finish？

长任务需要持久化、取消、重试和证据；大 workflow 本身也不能替代工具级 contract。
Agent 负责路由，workflow 负责确定性步骤。

### 为什么 MCP 要拆成多 server？

依赖、资源、权限、timeout 和重启边界不同。拆分后一个 OCR/MatCurvs 故障不会
阻塞文献检索。

### Fallback 和 retry 有什么区别？

Retry 重复同样的契约；fallback 换算法并改变精度适用域，必须标 degraded。

### 为什么有些工具只 Max Try 1？

确定性参数错误和写操作不应该重试。只有 read-only 且可能遇到临时模型故障的
工具默认最多 2 次。

### 为什么 job 还需要 retry？

Agent tool retry 处理工具级失败；job retry 处理整个 handler 崩溃、超时或模型
服务短暂不可用。两层目的不同，但都受 total deadline 限制。

### 当前最大的生产化缺口是什么？

SQLite/Redis/对象存储和分布式 lease 还没有迁移，单机 demo 不能直接当高并发
生产集群。
