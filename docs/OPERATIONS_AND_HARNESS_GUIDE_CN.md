# Mat-AI 本地部署、使用与 Codex 接入指南

本文从使用者视角说明三件事：怎样在本机把 Mat-AI 跑起来、怎样使用完整 Agent、怎样把 Mat-AI 接入 Codex 或其他 MCP 客户端。

---

## 0. 先选正确的使用方式

Mat-AI 有两层可以独立使用：

1. **完整 Agent**：包含 REST/SSE、SQLite Job、4 类 Worker、Agent Core、Request Router、Trace、Review 和 Artifact。
2. **MCP 工具层**：包含 7 个 MCP Server、41 个工具，可以被 Codex、Claude Code 或其他 Harness 直接调用。

| 使用目标 | 正确入口 | 编排者 | 经过 Mat-AI Job/Worker | 结果 |
| --- | --- | --- | --- | --- |
| 浏览器体验全部功能 | Studio / Chat / 工具实验室 | Mat-AI Agent | 是 | 进度、卡片、Trace 和 artifact |
| CLI、Python、REST 自动化 | `/v1/chat`、`/v1/tools/run`、`/v1/papers/process` | Mat-AI Agent | 是 | Job 结果、SSE、产物 |
| 让 Codex 调用材料工具 | Codex + 7 个 MCP Server | Codex | 否 | Codex 自己组织答案和调用顺序 |
| 让 Codex 调用完整 Mat-AI Agent | Codex 终端调用 REST，或新增薄 MCP bridge | Mat-AI Agent | 是 | 完整任务队列、Trace、Review 和 Artifact |

关键边界：

- `.codex/config.toml` 只负责把 **MCP 工具**暴露给 Codex；
- 它不会让 Codex 自动进入 Mat-AI 的 `agent/core.py`、SQLite Job 或 Worker；
- 仓库目前没有“完整 Agent MCP Server”。要让 Codex 以 MCP 方式调用完整 Agent，需要增加一个把 `ask_mat_ai` 转发到 `POST /v1/chat` 的薄 bridge。

---

## 1. 环境准备

### 1.1 Python 与服务栈

要求 Python 3.12+。在仓库根目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r deploy/requirements-api.txt -r deploy/requirements-agent.txt

cp config.example.json config.json
chmod 600 config.json
export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"
```

这里的三个文件不要混淆：

| 文件 | 用途 | 是否提交 |
| --- | --- | --- |
| `config.example.json` | 可移植配置模板 | 是 |
| `config.json` | 当前部署机的模型地址、路径和参数 | 否 |
| `data/runtime/security.env` | API Key 等运行凭据 | 否 |

### 1.2 可选能力

最小文本 Agent 只需要 Python 环境、`config.json` 和一个可用的对话模型服务。

完整视觉和曲线演示还需要：

- `docs/MODEL_ASSETS_AND_RELEASE_CN.md` 中登记的模型资产；
- PaddleOCR 独立 Python 环境，默认路径 `.venv-paddle/bin/python`；
- Plottracer 独立 Python 环境，默认路径 `.venv-plottracer/bin/python`；
- 本地文献、CIF/相库和用户上传目录。

可用以下环境变量覆盖隔离环境路径：

```bash
export MATERIAL_AGENT_PADDLE_PYTHON="/path/to/paddle-env/bin/python"
export MATERIAL_AGENT_PLOTTRACER_PYTHON="/path/to/plottracer-env/bin/python"
```

能力缺失时系统应显示 `unavailable` 或 `degraded`，不能把未加载的模型写成可用。

---

## 2. 启动本地模型服务

`scripts/local_stack.sh` 不会自动启动对话模型。模型服务必须先在 `config.json` 中的 `ollama.base_url` 地址就绪。

### 2.1 方案 A：`llama-server`（默认）

`config.example.json` 默认配置：

```json
{
  "ollama": {
    "base_url": "http://127.0.0.1:8080",
    "model": "Qwen3-14B-Q4_K_M.gguf",
    "backend": "llama-server",
    "timeout": 300
  }
}
```

在单独终端启动 llama.cpp 的 OpenAI-compatible 服务：

```bash
export LLAMA_BIN=/path/to/llama-server
export MODEL_FILE=/path/to/Qwen3-14B-Q4_K_M.gguf

"$LLAMA_BIN" \
  -m "$MODEL_FILE" \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -b 1024 -ub 512 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 --temp 0.6 --top-p 0.95 --top-k 20
```

GPU 节点在通过显存健康检查后可加 `-ngl 99`；CPU 节点不要加这个参数。

健康检查：

```bash
curl -fsS http://127.0.0.1:8080/health
```

### 2.2 方案 B：Ollama

```bash
ollama serve
ollama pull qwen3:14b
curl -fsS http://127.0.0.1:11434/api/tags
```

然后把 `config.json` 改为：

```json
{
  "ollama": {
    "base_url": "http://127.0.0.1:11434",
    "model": "qwen3:14b",
    "embed_model": "nomic-embed-text",
    "backend": "ollama",
    "timeout": 300
  }
}
```

`llama-server` 适合单机 GPU 演示；Ollama 适合已经统一使用 Ollama 的部署环境。二者都只通过本地回环地址访问。

---

## 3. 验证模型资产并启动 Mat-AI

### 3.1 检查可选模型资产

```bash
# 检查完整视觉/曲线演示资产是否存在
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --json

# 同时验证单文件 SHA-256
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

# 可选 RAG 资产允许缺失
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

`ok=true` 只说明文件存在且大小/哈希符合清单，不代表 GPU 显存健康，也不代表模型精度。

### 3.2 启动服务栈

最小 CPU 或降级模式：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

最小或降级模式允许服务进程启动，但 `local_stack.sh status` 仍可能显示 `partial` 并返回非零，因为模型、OCR、Plottracer 或视觉 checkpoint 没有全部就绪。这不是进程启动失败；完整演示应看到 `ready`。

完整 GPU 演示节点，先检查显存完整性：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json
./scripts/local_stack.sh start local
```

显存完整性失败时应停止 GPU 视觉服务，保持 `CUDA_VISIBLE_DEVICES=''` 或更换健康节点。`vision=ok` 只表示模型文件和 Worker 存在，不等于 GPU 显存安全。

`local_stack.sh` 管理的常驻进程：

```text
agent-api              FastAPI REST/SSE
agent-worker-cpu       资源类 cpu
agent-worker-model     资源类 model
agent-worker-vision    资源类 vision
agent-worker-gpu       资源类 gpu
ocr-paddle             Unix socket 常驻 OCR
plottracer             Unix socket 常驻轨迹提取
mcp-*                  7 个 Streamable HTTP MCP Server
```

### 3.3 部署模式

| 模式 | `8090` | `8091` | 场景 |
| --- | --- | --- | --- |
| `local` | 仅回环、免鉴权 | 不启动 | 本机体验、CLI、同机 Codex |
| `api` | 强制鉴权 | 不启动 | 单一受控入口 |
| `dual` | 仅回环、免鉴权 | 强制鉴权 | 本机体验 + 外部受控访问 |

生成 `dual` 模式凭据并启动：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/init_api_key.py
./scripts/local_stack.sh start dual
```

`init_api_key.py` 会写入 `data/runtime/security.env`，权限为 `600`，该文件已被 Git 忽略。

### 3.4 启动后验收

```bash
# API 与能力状态
curl -fsS http://127.0.0.1:8090/ready

# 进程与模式
./scripts/local_stack.sh status

# 7 个 MCP Server 初始化并列出工具
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1

# 协议层检查
./scripts/local_stack.sh check-http
./scripts/local_stack.sh check-stdio

# 配置、路径、模型和 Agent 核心检查
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

`check_agent_readiness.py` 面向完整部署：缺少任何已配置模型资产或服务时会返回非零，并列出缺失项。降级模式主要用于确定性路径排障，不能据此宣称完整视觉能力可用。

预期结果：

```text
7 个 MCP Server 均可初始化，合计 41 个工具
8103-8109 可访问 /mcp
stdio 模式可启动独立 MCP 子进程
Agent 核心、配置路径、数据库和已声明资产符合预期
```

公网 `/ready` 只返回最小状态，不暴露内部端口和完整工具拓扑；详细探针通过鉴权后的 `/v1/diagnostics/readiness` 获取。

### 3.5 打开页面

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

浏览器上传文件后，页面通过 `/v1/uploads` 或 `/v1/uploads/archive` 提交文件，再创建 Job、读取 SSE/轮询并下载 artifact。

---

## 4. 使用完整 Mat-AI Agent

### 4.1 CLI

CLI 会构建完整 `MaterialsAgent`，并检查 `config.json` 中的模型服务是否就绪。

```bash
# 确定性材料计算
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic \
  --show-trace

# 图片分析
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析上传的图谱，提取曲线、峰值和可靠性" \
  --image /path/to/spectrum.png \
  --answer-mode auto

# PDF 分析
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取有价值的图表与曲线" \
  --pdf /path/to/paper.pdf \
  --answer-mode auto
```

`--answer-mode` 的含义：

| 模式 | 行为 |
| --- | --- |
| `auto` | 能走确定性路径就走确定性路径，必要项目再由模型组织和补充 |
| `deterministic` | 优先要求结构化计算或确定性分析，不主动扩展到开放式知识 |
| `knowledge` | 明确需要知识解释和跨证据归纳，可调用模型组织答案 |

### 4.2 REST + SSE 主链路

文本任务：

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "NaCl 的组成和摩尔质量是什么？",
    "session_id": "demo",
    "answer_mode": "auto"
  }'
```

上传图片再分析：

```bash
curl -sS http://127.0.0.1:8090/v1/uploads \
  -F 'file=@/path/to/spectrum.png'
```

上传响应会返回 `path`。把它填入 `attachment_path`：

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "分析上传的图谱，提取曲线、峰值和可靠性",
    "attachment_path": "upload_xxx.png",
    "session_id": "demo",
    "answer_mode": "auto"
  }'
```

任务提交接口会返回 `job_id`。查询结果和事件：

```bash
curl -sS http://127.0.0.1:8090/v1/jobs/JOB_ID
curl -N http://127.0.0.1:8090/v1/jobs/JOB_ID/events
curl -sS http://127.0.0.1:8090/v1/jobs/JOB_ID/result
```

SSE 事件通常按 `status`、`result`、`done` 顺序发送。连接中断只表示传输层中断；任务状态仍以 SQLite Job Store 为准，页面会自动切换为短轮询。

直接调用一个工具：

```bash
curl -sS http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -d '{
    "tool_name": "parse_composition",
    "arguments": {"formula": "SiO2"},
    "session_id": "tool-demo"
  }'
```

论文 PDF 工作流：

```bash
curl -sS http://127.0.0.1:8090/v1/papers/process \
  -H 'Content-Type: application/json' \
  -d '{
    "pdf_path": "upload_xxx.pdf",
    "mode": "full",
    "max_figures": 12,
    "pdf_backend": "pymupdf",
    "session_id": "paper-demo"
  }'
```

其中 `upload_xxx.pdf` 是上传接口响应里的 `path`，不是主机绝对路径；`paper.process` 要求附件为 PDF。

### 4.3 鉴权

在 `api` 模式或 `dual` 模式的 `8091` 入口，REST 请求必须带：

```bash
-H "Authorization: Bearer $MATERIAL_AGENT_API_KEY"
```

也可以使用：

```bash
-H "X-API-Key: $MATERIAL_AGENT_API_KEY"
```

MCP HTTP 客户端使用：

```bash
-H "Authorization: Bearer $MATERIAL_AGENT_MCP_TOKEN"
```

不要把真实 Key 写入 README、脚本、TOML 示例或截图。

---

## 5. 将 Mat-AI 加载到 Codex

### 5.1 方式 A：Codex 调用 7 个 MCP Server

这是当前仓库直接支持的项目级 Codex 接入方式。

#### 使用 Streamable HTTP

先确认本地服务栈已经启动，然后在项目根目录执行：

```bash
mkdir -p .codex

"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 \
  --no-auth \
  --output .codex/config.toml

codex
```

生成结果包含 7 个 `[mcp_servers.<name>]` 段：

| MCP Server | 默认地址 | 工具数 |
| --- | --- | ---: |
| `materials-calc` | `http://127.0.0.1:8103/mcp` | 13 |
| `materials-document` | `http://127.0.0.1:8104/mcp` | 10 |
| `matcurvs` | `http://127.0.0.1:8105/mcp` | 6 |
| `materials-literature` | `http://127.0.0.1:8106/mcp` | 2 |
| `materials-property` | `http://127.0.0.1:8107/mcp` | 3 |
| `materials-structure` | `http://127.0.0.1:8108/mcp` | 3 |
| `materials-eln` | `http://127.0.0.1:8109/mcp` | 4 |

Codex 会读取仓库根目录的 `.codex/config.toml`，并加载对应工具。`.codex/` 已被 `.gitignore` 排除，不应提交。

#### 使用远程 MCP 地址和令牌环境变量

```bash
export MATERIAL_AGENT_MCP_TOKEN='<your-token>'

"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host your-controlled-host.example.com \
  --token-env MATERIAL_AGENT_MCP_TOKEN \
  --output .codex/config.toml
```

生成器只写环境变量名 `bearer_token_env_var = "MATERIAL_AGENT_MCP_TOKEN"`，不把真实令牌写入配置文件。

#### 使用 stdio

如果 Harness 希望由自己启动 MCP 子进程，把下面示例加入 Harness 配置，并将路径替换为本机绝对路径：

```toml
[mcp_servers.materials-calc]
command = "/path/to/Mat-AI/.venv/bin/python"
args = ["-m", "mcp_servers.materials_calc"]
cwd = "/path/to/Mat-AI"
startup_timeout_sec = 30
tool_timeout_sec = 300
```

全部 7 个 Server 的模板见 [`mcp-config.example.toml`](mcp-config.example.toml)。stdio 由 Harness 每次启动独立子进程；Streamable HTTP 使用常驻服务，适合同机多个客户端复用。

### 5.2 在 Codex 中验证 MCP 工具

在仓库根目录启动 Codex 后发送：

```text
请列出你当前看到的 MCP Server 和工具，确认是否为 7 个 Server、41 个工具。
然后调用 parse_composition_tool，参数 formula="SiO2"，
只报告工具实际返回的 status、elements、atom_fractions、
mass_fractions 和 molar_mass_g_mol。
```

再验证一个曲线或 XRD 工具：

```text
调用 predict_xrd_peaks，参数 formula="SiO2"、source="local"、
max_two_theta=80。报告 source、status、caveat 和 2θ 峰位，
并说明这是理想粉末衍射计算，不是实验图谱或 Rietveld 精修。
```

```text
调用 matcurvs 的 extract_curves 分析 /path/to/sample.png，
报告 curve_count、coordinate_space、status、confidence 和 caveat。
如果返回 degraded，说明哪些量不能当作真实物理量使用。
```

### 5.3 方式 B：在 Codex 中调用完整 Mat-AI Agent

当前项目的 7 个 MCP Server 暴露的是工具层，不包括完整 Agent 的 `MaterialsAgent`、Job Store、Worker 和 Review 流程。要让 Codex 使用完整 Agent，有两种落地方式。

#### 方案 1：Codex 通过终端调用 REST

Codex 可以运行 shell 命令，因此可以直接提交 Job：

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "分析上传的图谱，提取曲线、峰值和可靠性",
    "attachment_path": "upload_xxx.png",
    "session_id": "codex-demo",
    "answer_mode": "auto"
  }'
```

然后按 `job_id` 读取 `GET /v1/jobs/{job_id}`、`GET /v1/jobs/{job_id}/events` 或 `GET /v1/jobs/{job_id}/result`。这条路径复用 Mat-AI 的完整任务和追溯链，但编排仍由 Codex 发起。

#### 方案 2：增加薄 MCP bridge（当前仓库未内置）

如果希望 Codex 像调用其他 MCP 工具一样调用完整 Agent，可以新建一个轻量 MCP Server，只提供一个 `ask_mat_ai` 工具：

```text
Codex
  -> ask_mat_ai(question, attachment_path, answer_mode, session_id)
  -> POST /v1/chat
  -> 轮询 /v1/jobs/{job_id} 或读取 SSE
  -> 返回 Mat-AI 最终结果、Trace 和 Artifact 链接
```

这个 bridge 不复制计算逻辑，只做 HTTP 转发和状态读取。当前仓库尚未注册该 bridge，因此不要把现有 7 个 MCP Server 误认为完整 Agent MCP。

### 5.4 配置文件职责

| 文件 | 作用 | 不要混淆 |
| --- | --- | --- |
| `.codex/config.toml` | Codex 的 MCP 客户端配置 | 不是 Mat-AI 的业务配置，也不应提交真实令牌 |
| `AGENTS.md` | 项目级 Agent 行为约束 | 提醒优先调用工具、保留 provenance、不得伪造数值 |
| `config.json` | Mat-AI 服务端配置 | 包括模型地址、数据目录、MatCurvs 和检索参数 |
| `*.jsonl` | 训练数据、批任务清单或日志 | 不是 Codex 或 MCP 的配置文件 |

---

## 6. 模块说明与请求逻辑

### 6.1 核心模块

| 模块 | 是什么 | 处理什么逻辑 |
| --- | --- | --- |
| `agent/api.py` | API 入口 | 鉴权、上传、REST/SSE、Job 提交、Artifact 下载、readiness |
| `agent/request_router.py` | 快路由 | 根据附件类型、公式和问题语义给出资源队列提示；不打开图片、不调用模型 |
| `agent/job_store.py` | 持久化 Job | `queued → running → succeeded/failed/cancelled/needs_review`、幂等、重试、心跳和取消 |
| `agent/worker.py` | 资源 Worker | 按 `cpu/model/vision/gpu` 领取 Job，执行 Agent、工具、PDF、MatCurvs 或维护任务 |
| `agent/agent_service.py` | 常驻 Agent 服务 | 在 CPU Worker 中复用 Agent 和工具环境，减少重复导入与加载 |
| `agent/core.py` | Agent 编排 | 有界规划、工具选择、调用、证据校验、限制过滤和答案组织 |
| `agent/tool_registry.py` | 工具注册表 | 读取 `deploy/mcp_registry.json`，懒加载 41 个工具，路由 HTTP MCP 或进程内调用 |
| `agent/contracts.py`、`agent/tool_contracts.py` | 共享契约 | 坐标空间、单位、状态、置信度、超时、重试、错误归一化和 provenance |
| `agent/chart_analyzer.py`、`agent/analyzers/` | 图型规则 | 区分 XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/显微图并调用对应分析器 |
| `agent/paper_processor.py` | 论文处理 | PDF 正文、Figure/panel、曲线、结构化摘要、配方草稿和 ZIP 打包 |
| `agent/artifacts.py` | Artifact 管理 | 用户隔离、内容寻址、SHA-256、配额和下载 |
| `agent/trace_store.py` | Trace | 记录工具、参数摘要、尝试次数、耗时、状态、输入/输出哈希和错误 |
| `agent/review_store.py` | Review | 保存人工复核项和 `accept/reject/request_changes` 决策 |
| `mcp_servers/` | MCP Server 实现 | 将同一批工具以 stdio 和 Streamable HTTP 暴露 |
| `matcurvs_patch/` | 曲线提取链路 | 轴/图例/前景/实例路由、Plottracer、候选分离、标定和降级 |
| `web/` | 前端页面 | Studio、Chat、工具实验室、任务轮询和结果展示 |
| `deploy/` | 部署契约 | MCP 注册表、Compose、镜像、依赖和模型资产清单 |
| `scripts/` | 运行和验收入口 | 启停、健康检查、索引、模型校验、训练和发布检查 |

### 6.2 一次图片请求的完整逻辑

```text
POST /v1/chat + attachment_path
  -> agent/api.py 保存上传记录并调用 request_router.py
  -> 生成 job（agent.chat，资源类由附件/问题给出提示）
  -> SQLite Job Store 排队
  -> 对应资源 Worker 领取任务
  -> Agent Core/Request Router 做权威路由
  -> Tool Registry 调用 matcurvs/materials-calc/analyzers
  -> 独立服务（OCR、Plottracer、视觉模型）或确定性库执行
  -> 统一 ToolEnvelope：status、coordinate_space、units、confidence、caveat
  -> 写入 Trace、Review（如有需要）和 Artifact
  -> 返回结构化结果、中文结论和下载文件
```

确定性图片路径不等于“无模型可启动”。它只是优先使用确定性规则和工具，不要求对话模型参与每一步；完整视觉演示仍可能需要视觉模型、OCR 或 Plottracer。

### 6.3 一次 PDF 请求的完整逻辑

```text
POST /v1/papers/process 或页面 PDF 上传
  -> paper.process
  -> PDF 正文/页码解析
  -> Figure caption 定位与 panel 切分
  -> 按 panel 进行图型识别、曲线提取或视觉降级
  -> 结构化摘要、实验条件、配方草稿与可靠性标记
  -> artifact：paper.json、paper.md、图表、曲线表、paper_bundle.zip
```

扫描件、复杂跨栏 Figure、缺少 caption 或图表不可解析时，结果会保持 `partial` 或 `degraded`，而不是补写不存在的数值。

### 6.4 材料问答与计算逻辑

```text
化学式/结构问题
  -> request_router.py 识别结构化快路径
  -> Tool Registry 选择 parse_composition / analyze_structure / validate_* / XRD 工具
  -> pymatgen / ASE / Pint / 本地 CIF 库
  -> 返回公式、单位、来源和限制

开放式知识问题
  -> 先尝试本地文献与实体校验
  -> 工具证据不足时明确标注“通用知识”或“未找到本地证据”
  -> 不把相近论文硬归属给未命中的实体
```

### 6.5 资源类与状态

资源类：

```text
cpu      材料计算、结构解析、轻量确定性任务
model    文本规划、知识组织、开放对话
vision   图片/PDF 视觉解析与曲线提取
gpu      需要显存的重模型任务
```

Job 状态：

```text
queued → running → succeeded
                 → needs_review
                 → failed
                 → cancelled
```

`request_id` 用于幂等或冲突检测；不要用新的请求 ID 重放同一个已提交任务。

---

## 7. MCP 工具层细节

### 7.1 7 个 Server

| Server | 端口 | 工具数 | 能力边界 |
| --- | ---: | ---: | --- |
| `materials-calc` | `8103` | 13 | pymatgen/ASE、Pint、XRD、图像和曲线计算 |
| `materials-document` | `8104` | 10 | PDF、Figure/panel、论文摘要和批处理 |
| `matcurvs` | `8105` | 6 | 曲线提取、精提取、计数、共识计数、CV 计数和图型分类 |
| `materials-literature` | `8106` | 2 | 本地混合检索和显式在线检索 |
| `materials-property` | `8107` | 3 | 性质预测、Materials Project 查询/筛选、材料对比 |
| `materials-structure` | `8108` | 3 | 成分解析、材料解析、化学计量可行性 |
| `materials-eln` | `8109` | 4 | 实验记录、查询和人工审批 |

工具的真实名称、参数、超时、重试和只读属性以 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

### 7.2 通讯方式

```text
Streamable HTTP：常驻进程，多个客户端共享，经过超时/限流/可选鉴权
stdio：Harness 为每次会话启动子进程，不监听端口，适合本地隔离
inprocess：仅适合单测和脚本，不能替代常驻服务
```

Agent 调用工具的 transport：

```bash
export MATERIAL_AGENT_TOOL_TRANSPORT=auto       # 默认：优先 HTTP，失败按策略回退
export MATERIAL_AGENT_TOOL_TRANSPORT=mcp_http   # 强制 HTTP MCP
export MATERIAL_AGENT_TOOL_TRANSPORT=inprocess  # 进程内，适合测试
```

`materials-literature` 和 `matcurvs` 默认作为共享常驻服务，避免多个 Worker 重复加载模型。限制共享服务回退时可设置：

```bash
export MATERIAL_AGENT_SHARED_ONLY_SERVERS=materials-literature,matcurvs
```

---

## 8. 常驻服务、日志与数据

常驻服务的目的是避免每个请求重复启动 Python、加载 OCR 或加载 Plottracer：

```text
data/logs/               各服务日志
data/runtime/            PID、Unix socket、部署模式、GPU 完整性报告
data/jobs/               SQLite Job 和事件
data/artifacts/          可下载产物
data/uploads/            用户上传文件
data/literature/         本地文献静态快照
data/semantic_index_*/   可选 dense 索引
```

这些目录全部被 `.gitignore` 排除。排障时先看：

```bash
./scripts/local_stack.sh status

tail -n 100 data/logs/agent-api.log
tail -n 100 data/logs/agent-worker-model.log
tail -n 100 data/logs/mcp-matcurvs.log
tail -n 100 data/logs/ocr-paddle.log
tail -n 100 data/logs/plottracer.log
```

常驻 OCR 和 Plottracer 的独立说明见 [常驻 OCR 服务](PERSISTENT_OCR_SERVICE.md) 与 [常驻 Plottracer 服务](PERSISTENT_PLOTTRACER_SERVICE.md)。

---

## 9. 常见问题与排障

| 现象 | 常见原因 | 处理 |
| --- | --- | --- |
| `connection refused` | 服务栈未启动，或模型/API 端口不对 | 运行 `local_stack.sh status`，检查对应日志 |
| `/ready` 显示 `chat=unavailable` | llama-server/Ollama 没启动或 `base_url` 错误 | 先检查 8080 或 11434，再重启或修正 `config.json` |
| `/ready` 显示 `vision=degraded` | 视觉模型、OCR、Plottracer 或 GPU 完整性未通过 | 检查 `verify_model_assets.py`、隔离环境和 GPU 探针 |
| HTTP 401 | 正处于 `api/dual` 鉴权模式但请求未带正确 Key | 带 `Authorization: Bearer ...` 或 `X-API-Key` |
| Codex 看不到工具 | 不在项目根目录、`.codex/config.toml` 未加载或 MCP 未启动 | 在根目录运行 `check_mcp_stack.py --host 127.0.0.1`，再启动 Codex |
| Codex 只看到工具，不会进入 Mat-AI Job | Codex 的 MCP 配置只连接工具层 | 用 REST 调用 `/v1/chat`，或增加 `ask_mat_ai` MCP bridge |
| stdio MCP 退出 | Python 路径错误、依赖缺失或 stdout 被调试输出污染 | 使用 `$MATERIAL_AGENT_PYTHON`；不要把 `print` 写入 stdio 协议流 |
| 工具返回 `insufficient_input` | 缺文件、页码、单位、比例尺、化学式或必需参数 | 补齐输入；不要把 `pixel` 当成真实物理量 |
| 工具返回 `degraded` | 模型/权重/OCR/坐标标定不完整 | 查看 `warnings`、`caveat`、`provenance` 和 `review_required` |
| PDF 结果 `partial` | 扫描件、无 caption、复杂 Figure 或解析失败 | 下载 JSON/CSV/XLSX 复核，必要时指定 `page`、`figure_label`、`requested_family` |
| GPU 相关任务失败或服务异常 | 显存不足、显存完整性故障或模型未加载 | 停 GPU 服务，运行 `check_gpu_memory_integrity.py`；未通过前用 `CUDA_VISIBLE_DEVICES=''` |
| 409 / 任务冲突 | `request_id`、幂等键或重复任务冲突 | 查询已有 Job；更换 ID 后重新提交新任务 |

---

## 10. 安全、能力边界与发布

- 不在 Git、README、截图或命令历史中保存 `config.json`、`security.env`、API Key、模型权重、上传文件或数据库；
- MCP 8103-8109 默认只监听 `127.0.0.1`；外部访问必须经过 `api/dual` 模式、鉴权代理或受控隧道；
- `confidence` 和规则质量分不是统计正确概率，不能改写成“准确率”；
- `pixel`、`normalized_manual`、`x_real_y_pixel`、`real` 必须保留原样，不能把像素 y 轴包装成绝对强度；
- 本地文献是静态快照，默认不联网；只有明确调用在线检索工具时才访问开放来源；
- 官方 MatCurvs 权重缺失时，不得宣称当前替代链路复现了官方精度；
- GPU 进程存活不等于显存健康，完整性失败必须降级或更换节点。

详细契约见 [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md)、[工具契约与追踪](TOOL_CONTRACTS_AND_TRACING.md)、[Provenance 与资产边界](PROVENANCE.md) 和 [模型资产与发布](MODEL_ASSETS_AND_RELEASE_CN.md)。

---

## 11. 使用者最小验证清单

每个部署环境完成后，按顺序执行：

```bash
export MATERIAL_AGENT_PYTHON="${MATERIAL_AGENT_PYTHON:-$PWD/.venv/bin/python}"

# 1. API 与服务栈
curl -fsS http://127.0.0.1:8090/ready
./scripts/local_stack.sh status

# 2. 7 个 MCP Server / 41 个工具
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1

# 3. Agent、配置、依赖与模型服务
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py

# 4. 完整 Agent 确定性任务
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic --json

# 5. 上传一张图谱并走 /v1/chat 或 Studio
```

完成后再启动 Codex：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --no-auth --output .codex/config.toml
codex
```

在 Codex 中先列出工具，再调用一个确定性工具和一个图片工具。若工具调用正确但回答中出现工具输出之外的数值，应检查 Harness 的工具回传和提示约束，而不是修改科学计算实现。

---

## 12. 相关文档

- [系统架构说明](ARCHITECTURE.md)
- [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md)
- [工具契约、策略与追踪](TOOL_CONTRACTS_AND_TRACING.md)
- [Agent 工具注册表](AGENT_TOOL_REGISTRY.md)
- [MatCurvs 生产链路、补丁与收益](MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)
- [模型资产与发布说明](MODEL_ASSETS_AND_RELEASE_CN.md)
- [MCP 配置示例](mcp-config.example.toml)
- [配置示例](../config.example.json)
