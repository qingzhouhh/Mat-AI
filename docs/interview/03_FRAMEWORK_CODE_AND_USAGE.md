# Materials Agent 框架代码与使用手册

> 2026-12-20 当前运行版本：7 个 MCP Server / 41 个工具。最新命令见
> [LOCAL_AGENT_TESTING_AND_TOOL_MATRIX](../LOCAL_AGENT_TESTING_AND_TOOL_MATRIX.md)，
> 最新架构见 [04_AGENT_ARCHITECTURE_INTERVIEW_GUIDE](04_AGENT_ARCHITECTURE_INTERVIEW_GUIDE.md)。
> 浏览器轮询已由 SSE 取代。

配套文档：

- [MatCurvs 数据、模型与链路优化](01_MATCURVS_OPTIMIZATION.md)
- [Agent 与 MCP 工作流](02_AGENT_MCP_WORKFLOW.md)
- [本地部署、Codex、HTML 与各环境使用指南](../AGENT_LOCAL_DEPLOYMENT_AND_CLIENTS.md)
- [代码精简、模块拆分与官方差异标记](../CODEBASE_SIMPLIFICATION_AND_MARKERS.md)

本文是工程 README 和面试阅读指南，回答：

- 代码在哪里；
- 一次请求从哪里进、经过哪些函数、在哪里结束；
- 模块如何解耦；
- 别人如何运行、调用和扩展；
- 如何新增 MCP 工具、worker operation、模型或存储后端；
- 如何验证和部署。

## 1. 推荐阅读顺序

第一次阅读建议：

```text
config.json
-> agent/contracts.py
-> agent/tool_contracts.py
-> deploy/mcp_registry.json
-> agent/tool_registry.py
-> agent/core.py
-> agent/api.py
-> agent/job_store.py
-> agent/worker.py
-> agent/job_runner.py
-> mcp_servers/*
-> scripts/local_stack.sh
-> deploy/*
```

如果只关心曲线：

```text
mcp_servers/matcurvs_tool.py
-> mcp_servers/document_tool.py
-> mcp_servers/materials_calc.py::analyze_curve_file
-> agent/chart_analyzer.py
```

## 2. 仓库目录

```text
material-agent/
├── agent/                  Agent、API、worker、contracts、trace、artifact
├── mcp_servers/            7 个 MCP server
├── web/                    chat/demo/tool registry 页面
├── scripts/                启动、评测、训练、数据生成、打包
├── deploy/                 registry、compose、Dockerfile、security env
├── docs/                   设计、实验、故障、面试材料
├── matcurvs_repo/          MatCurvs/MatDeplot reference checkout
├── matcurvs_patch/         fallback、adapter、postprocess、实验模型
├── training_runs/          checkpoint、数据集 split、metrics
├── data/
│   ├── literature/
│   ├── papers/
│   ├── uploads/<user>/
│   ├── outputs/<user>/
│   ├── artifacts/
│   ├── jobs/
│   ├── documents/
│   ├── matcurvs_outputs/
│   └── model_datasets/
└── config.json
```

## 3. 环境准备

当前验证环境：

```text
Linux
Python 3.12
NVIDIA GPU
本地 llama-server
Node.js only for HTML JS syntax check
```

主要 Python 依赖：

```text
deploy/requirements-api.txt
deploy/requirements-agent.txt
```

示例安装：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r deploy/requirements-agent.txt
```

实际项目环境中使用：

```text
/root/autodl-tmp/local-llama/venv/bin/python
```

`local_stack.sh` 使用 `MATERIAL_AGENT_PYTHON` 或默认上述 Python。启动前还应确认：

- `llama-server` 已在 `127.0.0.1:8080` 运行；
- MatCurvs reference checkout 存在；
- YOLO/foreground checkpoint 路径与 `config.json` 一致；
- `data/`、`training_runs/` 和模型目录已挂载；
- 磁盘空间足够，运行数据包含 jobs、artifacts、uploads 和 outputs。

## 4. 运行时进程和端口

| 进程 | 地址 | 责任 |
| --- | --- | --- |
| `agent-api` | `127.0.0.1:8090` | REST、chat、job、artifact、trace |
| `agent-worker-cpu` | SQLite queue | CPU/document/retrieval/training support |
| `agent-worker-model` | SQLite queue | 文本 Agent/交互 chat |
| `agent-worker-vision` | SQLite queue | 图片/PDF 视觉任务 |
| `agent-worker-gpu` | SQLite queue | GPU/训练等后台任务 |
| `mcp-materials-calc` | `:8103/mcp` | 材料和曲线计算 |
| `mcp-document` | `:8104/mcp` | PDF workflow |
| `mcp-matcurvs` | `:8105/mcp` | 曲线提取 |
| `mcp-literature` | `:8106/mcp` | 检索 |
| `mcp-property` | `:8107/mcp` | 属性 |
| `mcp-structure` | `:8108/mcp` | 成分 |
| `mcp-eln` | `:8109/mcp` | 实验记录 |
| `llama-server` | `127.0.0.1:8080` | Qwen3-14B planner/answer |

启动：

```bash
scripts/local_stack.sh start
scripts/local_stack.sh status
scripts/local_stack.sh restart
scripts/local_stack.sh stop
```

日志：

```text
data/logs/agent-api.log
data/logs/agent-worker-cpu.log
data/logs/agent-worker-model.log
data/logs/agent-worker-vision.log
data/logs/agent-worker-gpu.log
data/logs/mcp-*.log
data/logs/jobs/<job_id>.log
```

PID：

```text
data/runtime/pids/
```

## 5. 核心模块

### 5.1 `agent/contracts.py`

定义跨层契约：

- `TaskContext`；
- `ArtifactEnvelope`；
- `resolve_within_root`；
- `sha256_file`；
- 安全 identifier。

`TaskContext`：

```text
user_id
session_id
task_id
workflow_id
request_id
```

跨 API、job、tool trace、artifact 使用同一上下文。

### 5.2 `agent/tool_contracts.py`

定义：

- `ToolResultEnvelope`；
- `ToolErrorInfo`；
- `ToolFallbackInfo`；
- `ToolCallPolicy`；
- `normalize_tool_result`；
- `wrap_tool_callable`；
- input/output hash。

职责是让所有工具有统一外层 schema。

### 5.3 `deploy/mcp_registry.json`

单一声明源：

```text
server name/module/port/path
tool name/mcp_name/callable
category
read_only
idempotent
description
```

registry 同时服务：

- Agent 自然语言工具加载；
- `/v1/mcp/registry`；
- HTTP MCP timeout；
- planner 工具说明；
- 测试中的 42 工具 contract 检查。

### 5.4 `agent/tool_registry.py`

做四件事：

```text
load registry
import module
get callable
wrap + register
```

关键函数：

```python
register_all(agent)
build_runtime_registry()
planner_tool_text()
```

新增 registry 工具后，Agent 不需要改 `MaterialsAgent.__init__`。

工具实现使用懒加载：41 个名称、描述和 policy 先进入 registry，只有被选中
的模块才 import。工具通讯支持：

```bash
export MATERIAL_AGENT_TOOL_TRANSPORT=inprocess
export MATERIAL_AGENT_TOOL_TRANSPORT=mcp_http
export MATERIAL_AGENT_TOOL_TRANSPORT=auto
```

本地栈默认 `auto`。轻量只读工具在 HTTP MCP 不可达时可回退进程内实现，写工具
不会自动双执行；`materials-literature` 和 `matcurvs` 默认属于
`MATERIAL_AGENT_SHARED_ONLY_SERVERS`，避免 worker 重复加载 VLM、embedding 或
reranker。当前工具总数是 41，schema 和 policy 均由 registry 统一生成。

Materials Project 是内部底层数据能力，不单独开 8110：`agent/materials_project.py`
负责 REST v2、cache、bounded retry 和密钥隔离；`agent/materials_capabilities.py`
把低层读取包装成 `discover_materials`、`compare_materials`，
并与本地 `predict_property` 一起挂在 `materials-property:8107`。这两个能力工具的
外层 `max_attempts=1`，网络重试只在 Provider 内部发生一次，避免多层重试相乘。

### 5.5 `agent/core.py`

职责：

- planner/answer prompt；
- JSON ReAct；
- 图片和 PDF 确定性路由；
- tool call 重试；
- evidence；
- grounded answer；
- ChartAnalyzer；
- trace 写入；
- numeric verification。

重要函数：

| 函数 | 作用 |
| --- | --- |
| `MaterialsAgent.register` | 注册 callable 和 policy |
| `_call_tool` | 执行 tool policy、重试、trace |
| `_image_evidence_answer` | 图型专用答案 |
| `_pdf_evidence_answer` | PDF workflow 答案 |
| `run` | 一次 Agent 请求主循环 |

### 5.6 `agent/chart_analyzer.py`

职责：

- 图型分类；
- XPS/Raman/XRD 峰特征；
- EIS/CV/GCD/Cycling 指标；
- XRD d-spacing；
- QuestionPlanner；
- 系列标签与 confidence 传播。

它只使用已提取坐标，不重新看图猜数据。

### 5.7 `agent/ollama.py`

两个后端：

```text
Ollama native
llama-server OpenAI-compatible
```

处理：

- Qwen3 `/no_think`；
- context overflow 的逐级裁剪；
- JSON mode prompt；
- timeout；
- local hash embedding fallback。

### 5.8 `agent/api.py`

FastAPI 入口。

主要 endpoint：

```text
GET  /health
GET  /ready
GET  /version
GET  /metrics
GET  /chat
GET  /demo
GET  /demo/tools

POST /v1/uploads
POST /v1/chat
POST /v1/chat/batch
POST /v1/jobs
GET  /v1/jobs
GET  /v1/jobs/{id}
GET  /v1/jobs/{id}/result
POST /v1/jobs/{id}/cancel

GET  /v1/operations
GET  /v1/mcp/registry
GET  /v1/traces/{trace_id}

POST /v1/artifacts
GET  /v1/artifacts
GET  /v1/artifacts/{id}
GET  /v1/artifacts/{id}/download
```

安全：

- auth middleware；
- request id；
- rate limit；
- structured 4xx/5xx；
- DB transient error -> 503；
- unknown error -> safe 500。

### 5.9 `agent/job_store.py`

SQLite durable state machine。

关键函数：

```text
create_job
claim_next_job
update_job
set_job_progress
heartbeat_job
cancel_requested
request_cancel
requeue_stale_jobs
job_events
```

状态和 policy 也在这里。

### 5.10 `agent/worker.py`

职责：

- 原子领取 job；
- 选择 resource class；
- handler 子进程；
- heartbeat/cancel/timeout；
- retry/deadline；
- handler result；
- artifact 自动登记；
- job log。

`HANDLERS` 是 operation dispatch 表。

### 5.11 `agent/job_runner.py`

child process 入口：

```text
read JSON from stdin
-> find handler
-> execute
-> write result JSON atomically
```

这样 handler 可以被父 worker kill。

### 5.11.1 `agent/agent_service.py`

常驻 Agent 服务：

```text
worker parent
-> Unix socket request
-> reusable MaterialsAgent
-> response line
```

复用 `MaterialsAgent`、工具代理和模块缓存。父 worker 每 2 秒 heartbeat，每
250ms 检查取消；超时或取消时杀掉服务。默认处理 100 个请求后主动重启，避免
长期内存漂移。服务不可用时回退一次性 handler。

### 5.12 `agent/artifacts.py`

本地 content-addressed artifact：

```text
SHA-256 blob
metadata JSON
user/task ownership
list/get/download
```

未来可替换 MinIO/S3，调用方契约不变。

### 5.13 `agent/trace_store.py`

SQLite `tool_invocations`：

```text
trace/step/tool/attempt
status/outcome/error
retry/fallback
confidence/review
input/output hash
result_json
```

### 5.14 `agent/security.py`

- `Identity`；
- static/multi-key auth；
- Bearer/X-API-Key；
- per-process rate limiter。

### 5.15 Retrieval

`agent/retriever.py`：

```text
tokenize
build_index
BM25 score/search
```

`agent/semantic_retrieval.py`：

```text
Qwen3Embedder
BGEReranker
DenseIndex
RRF
hybrid_search
```

## 6. 一次代码执行怎么走

### 6.1 Chat

```text
web/chat.html sendMessage()
-> POST /v1/uploads
-> POST /v1/chat
-> api.submit_chat()
-> submit_job()
-> job_store.create_job()
-> worker.claim_next_job()
-> worker.execute_job()
-> job_runner.main()
-> worker._agent_chat()
-> MaterialsAgent.run()
-> tool call
-> analyze_chart()
-> grounded answer
-> compact result
-> artifact register
-> job succeeded
```

### 6.2 Image

```text
_detect_image_request()
-> detect_image_type
-> line_chart/extract request
   -> mcp_servers.matcurvs_tool.extract_curves
-> micrograph
   -> mcp_servers.materials_calc.analyze_image
-> chart_analysis
-> _image_evidence_answer
```

### 6.3 PDF

```text
_detect_pdf_request()
-> process_pdf_chart_workflow
-> document_tool.extract_pdf_document
-> search_pdf_document
-> find_pdf_figures
-> panel split/classification
-> matcurvs_tool.extract_curves
-> calibration / chart analysis
-> figure/panel/overlay/bundle
```

### 6.4 Tool dispatch

```text
MaterialsAgent._call_tool()
-> policy lookup
-> normalize args/result
-> call wrapped tool
-> ToolResultEnvelope
-> retry if outcome in policy
-> trace_store.record()
```

## 7. 解耦方式

### 7.1 编排与执行解耦

Agent 不 import 像素算法；它只调用 registry 里的 tool。

MatCurvs 不知道聊天界面，只接收 image path/parameters。

### 7.2 输入输出契约解耦

所有 MCP tool 外层相同：

```text
ToolResultEnvelope
```

因此 API、trace、前端、测试可以处理不同领域工具。

### 7.3 传输解耦

同一 tool 可通过：

```text
in-process wrapper
stdio MCP
Streamable HTTP MCP
```

### 7.4 状态与计算解耦

SQLite 保存 job；worker 执行；handler child 执行重计算。API 只读写状态。

### 7.5 存储后端解耦

- job：SQLite now -> PostgreSQL later；
- artifact：local content-addressed now -> MinIO/S3 later；
- ELN：SQLite；
- queue：SQLite claim now -> Redis/Temporal later。

契约保持，后端可换。

### 7.6 模型解耦

OllamaClient 支持 Ollama/llama-server；MatCurvs 的 Qwen-VL 是独立 callable，
不在 planner context 里常驻。

## 8. 别人怎么用

### 8.1 Web

启动后访问：

```text
http://127.0.0.1:8090/chat
http://127.0.0.1:8090/demo
http://127.0.0.1:8090/demo/tools
http://127.0.0.1:8090/docs
```

外部机器推荐 SSH tunnel：

```bash
ssh -N -p <autodl-port> \
  -L 8090:127.0.0.1:8090 \
  user@host
```

页面交互特性：

- `/health` 先返回在线状态，`/ready` 在后台补充 MCP 状态；
- 120ms 起步的自适应 job 轮询；
- 运行中显示等待秒数、进度条和取消按钮；
- 最多 3 个附件并行上传；
- PDF 点击后才加载预览；
- artifact 图片进入视口后才下载；
- 超过 4 个 artifact 默认折叠；
- persistent trace 展开时才请求；
- 分析表格在移动端卡片内部横向滚动，不撑破页面。

### 8.2 REST

Health：

```bash
curl http://127.0.0.1:8090/ready
```

上传：

```bash
curl -H 'X-User-Id: demo-user' \
  -F 'file=@chart.jpg' \
  http://127.0.0.1:8090/v1/uploads
```

提交 chat：

```bash
curl -X POST http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: demo-user' \
  -H 'X-Session-Id: demo-session' \
  -H 'X-Request-ID: req-demo-001' \
  -d '{
    "message": "分析一下上传的图",
    "attachment_path": "upload_xxx.jpg",
    "conversation": [],
    "session_id": "demo-session"
  }'
```

轮询：

```bash
curl -H 'X-User-Id: demo-user' \
  'http://127.0.0.1:8090/v1/jobs/<job_id>?include_result=false'
```

结果：

```bash
curl -H 'X-User-Id: demo-user' \
  'http://127.0.0.1:8090/v1/jobs/<job_id>/result'
```

### 8.3 认证

设置：

```bash
export MATERIAL_AGENT_API_KEY='long-random-token'
export MATERIAL_AGENT_REQUIRE_AUTH=true
scripts/local_stack.sh restart
```

请求加：

```http
X-API-Key: long-random-token
```

或：

```http
Authorization: Bearer long-random-token
```

多用户：

```bash
export MATERIAL_AGENT_API_KEYS_JSON='{
  "token-user-a": {"user": "user-a", "role": "user"},
  "token-admin": {"user": "admin", "role": "admin"}
}'
```

有 auth 时 `X-User-Id` 不能覆盖认证身份。

### 8.4 MCP client

生成 Codex 配置：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/generate_codex_mcp_config.py \
  --host materials.example.com \
  --output .codex/config.toml
```

环境：

```bash
export MATERIAL_AGENT_MCP_TOKEN='token'
```

MCP URL：

```text
http://<host>:8103/mcp materials-calc
http://<host>:8104/mcp document
http://<host>:8105/mcp matcurvs
...
```

### 8.5 直接调用 Python tool

```python
from mcp_servers.materials_calc import analyze_curve_file

result = analyze_curve_file(
    "curve.csv",
    task="peaks",
    prominence_fraction=0.08,
)
print(result)
```

### 8.6 直接提交 operation

```bash
curl -X POST http://127.0.0.1:8090/v1/jobs \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: demo-user' \
  -d '{
    "operation": "matcurvs.extract",
    "input": {
      "image_path": "chart.jpg",
      "curve_count": 3
    }
  }'
```

可见 operations：

```http
GET /v1/operations
```

## 9. 如何新增一个 MCP 工具

### Step 1：实现纯函数

放在对应 `mcp_servers/*.py`：

```python
def my_tool(formula: str, threshold: float = 0.5) -> dict:
    return {
        "status": "ok",
        "result": {
            "formula": formula,
            "threshold": threshold,
        },
        "source": "my_engine",
        "caveat": "",
    }
```

### Step 2：注册到 server

```python
register_tools(mcp, {
    "my_tool": my_tool,
})
```

### Step 3：加入 `deploy/mcp_registry.json`

```json
{
  "name": "my_tool",
  "callable": "my_tool",
  "category": "calculation",
  "read_only": true,
  "description": "..."
}
```

### Step 4：测试

```bash
PYTHONPATH=. pytest agent/tests/test_tool_contracts.py -q
python scripts/check_mcp_stack.py
```

Agent 会在启动时自动加载，不需要修改 `core.py`。

## 10. 如何新增 worker operation

### Step 1：实现 handler

```python
def _my_operation(input_payload, job):
    source = _input_path(input_payload, job, "source")
    output = _output_dir(job, "my_operation")
    return {"status": "ok", "result": {"source": str(source)}}
```

### Step 2：加入 HANDLERS

```python
HANDLERS["my.operation"] = _my_operation
```

### Step 3：加入 operation policy

在 `agent/job_store.py`：

```python
"my.operation": JobPolicy(
    600,
    2,
    5,
    frozenset({"timeout", "model_unavailable"}),
    total_deadline_seconds=700,
    stale_after_seconds=180,
),
```

并加入：

```text
OPERATION_RESOURCES
KNOWN_OPERATIONS
```

### Step 4：加权限

如果是 operator-only，在 `api.submit_job` 明确拒绝普通 user。

### Step 5：加测试

- queued -> claimed；
- success；
- timeout；
- retry；
- cancellation；
- artifact registration。

## 11. 如何替换存储后端

### PostgreSQL

替换 `job_store.py` 的 SQLite connection/transaction 实现，保留：

```text
create_job
claim_next_job
update_job
heartbeat
stale recovery
```

### Redis

用于：

- distributed lease；
- rate limit；
- short-lived cache；
- queue visibility timeout。

### MinIO/S3

替换 `LocalArtifactStore` 的 blob 存储，保留 `ArtifactEnvelope`。

## 12. 如何扩展模型

### Planner/answer

改：

```json
"ollama": {
  "base_url": "...",
  "model": "...",
  "backend": "llama-server"
}
```

或实现兼容 `OllamaClient.chat` 的 client。

### VLM

MatCurvs config：

```json
"count_primary_model": "qwen2.5-vl-7b",
"count_verifier_model": "qwen3-vl-4b"
```

显存不足时优先切换 verifier 或减少并发，不让每个 MCP 重新加载同一模型。

### New embedding/reranker

在 `agent/semantic_retrieval.py` 保持：

```text
embed(texts)
score(query, passages)
```

接口不变。

## 13. 测试

常用：

```bash
PYTHONPATH=. pytest agent/tests -q
```

当前：

```text
60 passed
```

全仓：

```bash
PYTHONPATH=. pytest -q
```

曾有一次全仓结果为 185 passed、3 failed，失败均因为环境缺少可执行的 Python
`build` 模块，与业务代码无关。写文档或汇报时应区分业务回归和环境打包测试。

运行：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/verify_single_host_runtime.py
```

MCP：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_mcp_stack.py
```

JS 语法：

```bash
node -e '
const fs=require("fs");
const h=fs.readFileSync("web/chat.html","utf8");
for(const m of h.matchAll(/<script>([\s\S]*?)<\/script>/g))
  new Function(m[1]);
console.log("ok");
'
```

## 14. 常见故障排查

### API 500

1. 看 `X-Request-ID`；
2. 查 `data/logs/agent-api.log`；
3. SQLite operational error 应为 503，不是 raw 500；
4. 检查磁盘、DB lock、job JSON 是否损坏；
5. GET 可重试，POST 不盲目重试。

### worker 活着但不处理任务

检查：

```bash
tail -f data/logs/agent-worker-cpu.log
tail -f data/logs/agent-worker-gpu.log
```

进程存在不代表数据库循环健康。磁盘满时曾出现持续
`unable to open database file`，需要清理空间并重启 worker。

### MCP /ready 失败

```bash
python scripts/check_mcp_stack.py
```

检查 token、端口、module import、MCP initialize/list_tools。

### Job 长时间 running

查看：

```http
GET /v1/jobs/{id}?include_result=false
```

字段：

```text
heartbeat_age_seconds
stale
deadline_remaining_seconds
```

### 曲线慢

检查：

```text
curve_count_cache
calibration_cache
semantic_cache
trajectory_cache
```

首次与缓存命中要分开报告。

### 标签错误

检查：

```text
semantic_version
series_bindings
phase_legend
label_confidence
```

修改语义逻辑必须 bump `SEMANTIC_VERSION`。

## 15. 官方 workflow 缺点的工程层优化

| 原 workflow 问题 | 框架层改动 | 受益 |
| --- | --- | --- |
| 脚本入口难被自然语言调用 | registry + Agent tool loading | 42 工具可发现 |
| 工具返回结构不一致 | strict ToolResultEnvelope | 可自动追踪和重试 |
| 长任务同步执行 | durable job + worker | 不阻塞、可取消 |
| 失败不可恢复 | heartbeat + retry + stale lease | 单机故障恢复 |
| 子进程超时杀不干净 | handler process group | 防止僵尸任务 |
| 模型误选工具 | deterministic image/PDF routes | 稳定闭环 |
| fallback 冒充 success | status/source/caveat | 结果诚实 |
| 大 result 轮询慢 | include_result=false + artifact | 页面轻量 |
| SQLite 读操作也写迁移 | read-only connect | 磁盘满不再 raw 500 |
| MCP auth 不可用 | token/API key + body/session/rate limit | 可受控访问 |
| 无调用审计 | trace_store | 每次 attempt 可查 |
| 写操作重试重复记录 | idempotency key | 安全持久化 |

## 16. 演示脚本

### 16.1 五分钟演示

1. `GET /ready` 展示 workers + 7 MCP + 41 tools；
2. `/chat` 问 `LiCoO2 的摩尔质量是多少？`；
3. 上传一张 XRD/Raman 图，展示图型卡片、峰、confidence、artifact；
4. 打开 `trace_id` 证据；
5. 上传 PDF，展示 Figure/panel/caption/坐标可靠性；
6. 打开 `/v1/operations` 讲 timeout/Max Try/stale；
7. 打开 `/v1/mcp/registry` 讲 schema 和 policy。

### 16.2 十五分钟演示

在 5 分钟基础上增加：

1. 讲 L0/L1/L2 数据边界；
2. 讲官方 checkpoint 缺失和 alternative 边界；
3. 讲 count -> foreground -> instance -> calibration 的失败分解；
4. 展示一个 degraded 结果，解释为什么它不能做物理计算；
5. 展示 artifact ZIP、CSV、JSON；
6. 展示同图 cache 加速；
7. 展示 DB 瞬时错误 503 和前端有限重试代码；
8. 讲 PostgreSQL/Redis/MinIO 的后续替换点。

## 17. 对外 API 最小集成示例

Python：

```python
import time
import requests

base = "http://127.0.0.1:8090"
headers = {
    "X-User-Id": "integration-user",
    "X-Session-Id": "session-1",
    "X-Request-ID": "client-request-1",
}

job = requests.post(
    f"{base}/v1/chat",
    headers=headers,
    json={
        "message": "提取这张图的曲线",
        "attachment_path": "upload_xxx.jpg",
        "conversation": [],
        "session_id": "session-1",
    },
).json()["job"]["job_id"]

while True:
    state = requests.get(
        f"{base}/v1/jobs/{job}",
        headers=headers,
        params={"include_result": "false"},
    ).json()
    if state["job"]["status"] in {"succeeded", "failed", "cancelled"}:
        break
    time.sleep(1)

result = requests.get(
    f"{base}/v1/jobs/{job}/result",
    headers=headers,
).json()["result"]
print(result["answer"])
```

生产客户端应：

- 自己设置稳定 request ID；
- 轮询失败做有限重试；
- 不在 POST 超时后盲目重发；
- terminal 后只拉一次完整 result；
- 下载 artifact 并校验 SHA-256。

## 18. 当前未完成项

- PostgreSQL job/audit migration；
- Redis distributed lease/rate limit；
- MinIO/S3 artifact backend；
- 多主机 worker lease；
- 公网 OIDC/TLS/API gateway；
- backup/retention/DR；
- 高并发 Qwen-VL service；
- 更完整的 human review UI；
- 官方 subfigure/foreground checkpoint 的可获得性。

## 19. 面试讲稿：框架层

> 这个仓库最先做的不是加模型，而是定义 contract。所有工具统一为
> ToolResultEnvelope，registry 负责声明工具、schema、timeout、Max Try 和
> read-only；Agent 通过 registry 自动注册工具。长任务从 REST 进入持久化 job，
> CPU/GPU worker 原子领取，重 handler 跑在独立子进程，父进程负责 heartbeat、
> cancel 和 timeout。MCP 同时支持 stdio 和 Streamable HTTP，readiness 会真实
> initialize 和 list_tools。MatCurvs 内部是算法 fallback，Agent 只对明确的
> model_failure 做有界重试，写操作必须幂等。trace 和 artifact 分别记录调用证据
> 与数据文件，前端轮询不拉大结果。这样别人可以用 Web、REST 或 MCP 三种方式接入，
> 而不用改 Agent 内部代码。

## 20. 快速命令卡片

```bash
# 启动
scripts/local_stack.sh restart
scripts/local_stack.sh status

# 测试
PYTHONPATH=. pytest agent/tests -q

# MCP
python scripts/check_mcp_stack.py

# 单机验证
python scripts/verify_single_host_runtime.py

# 打包
./scripts/package_bundles.sh all
cd dist/latest && sha256sum -c SHA256SUMS
```
