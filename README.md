# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)

Mat-AI 是面向材料科研的多模态 Agent 工作台。它提供**网页版 Studio/Chat/工具实验室**、**命令版 CLI/Python**、**REST/SSE** 和 **Codex/MCP** 四种接入方式，可完成图谱曲线与峰位分析、论文 PDF 工作流、材料计算、文献检索、Materials Project 查询以及实验记录与复核。

> **核心原则：确定性工具优先，模型按需参与；结果必须带来源、坐标空间、置信度、能力边界和复核状态。**

Mat-AI 不把“调用一次大模型”当作科研分析。公式、数据库、文件解析或视觉追踪能完成的步骤优先交给确定性工具；模型负责规划、语义判断和结果组织；证据不足或能力缺失时，必须显式返回 `degraded`、`partial`、`needs_review` 或 `insufficient_input`，不能静默包装成成功。

**快速入口：** [快速开始](#1-快速开始) · [网页版与命令版](#2-交互方式与功能入口) ·
[能做什么](#3-能做什么) · [系统架构](#4-系统架构) ·
[降级与通信](#5-请求降级重试与通信) · [MCP 工具](#6-工具层7-个-mcp-server41-个工具与-6-类-skill) ·
[Codex 接入](#8-codex-接入) · [文档索引](docs/README.md)

---

## 1. 快速开始

这一节给出首次 clone 后在本机运行文本 Agent、网页版、命令版和核心工具的最短路径。完整视觉/曲线演示所需的模型包、OCR 与 Plottracer 环境见[第 7 节](#7-安装目录与模型资产)和[完整部署指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

### 1.1 安装主环境

要求 Python 3.12+。完整 Agent 依赖包含 PyTorch，首次安装需要足够的磁盘和网络时间。

```bash
git clone https://github.com/qingzhouhh/Mat-AI.git
cd Mat-AI

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r deploy/requirements-agent.txt

cp config.example.json config.json
chmod 600 config.json

export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"
export PY="$MATERIAL_AGENT_PYTHON"
```

### 1.2 启动对话模型

`scripts/local_stack.sh` 会启动 API、Worker、MCP、OCR 和 Plottracer，但**不会自动启动对话模型**。模型推理程序需要单独安装。

使用 `llama-server` 时，在另一个终端执行（CPU 节点去掉 `-ngl 99`）：

```bash
llama-server \
  -m /path/to/Qwen3-14B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -b 1024 -ub 512 -ngl 99 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 --temp 0.6 --top-p 0.95 --top-k 20

curl -fsS http://127.0.0.1:8080/health
```

也可以安装 Ollama 后执行 `ollama pull qwen3:14b`，并把 `config.json` 的 backend 改为 `ollama`、端口改为 `11434`。不要把 `llama-server` 或 Ollama 可执行程序复制进 `models/`。

### 1.3 启动服务栈

```bash
./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

没有模型或完整视觉资产时，可以使用显式降级模式先验证确定性能力：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

降级模式下进程可以启动，但 `status` 可能返回 `partial`，表示部分能力没有就绪，不代表完整视觉演示已完成。

### 1.4 验收网页版、命令版与工具层

**网页版入口：**

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

**命令版入口：** `scripts/demo_cli.py` 会在本机进程内构建完整 `MaterialsAgent` 并检查模型服务是否就绪。它既支持一次性命令，也支持直接进入交互式会话；它不经过 FastAPI、SQLite Job 或 Worker。

```bash
"$PY" scripts/demo_cli.py \
  --question "NaCL的组成和价态" \
  --answer-mode auto \
  --json
```

> 化学式建议使用标准大小写，例如 `NaCl`；`demo_cli.py` 会对常见材料写法做实体归一化。上面的 `--answer-mode auto` 会优先把材料组成/价态问题送入确定性解析，而不是直接让大模型自由回答。

**MCP 工具层验收：**

```bash
"$PY" scripts/check_mcp_stack.py --host 127.0.0.1
"$PY" scripts/check_agent_readiness.py
```

预期看到 `7` 个 MCP Server、共 `41` 个工具。完整视觉链路还需要 `full_demo` 模型资产、PaddleOCR 环境、Plottracer 环境和可选外部 MatCurvs 源码。

### 1.5 轻量样例数据

仓库自带 4 个可直接使用的轻量样例，位于 [`examples/sample_data/`](examples/sample_data/README.md)，包含显微图、XRD 图和两条合成已标定曲线。它们用于确认网页版文件选择、图型分析、曲线计算和 Artifact 下载链路，不需要私有模型或第三方论文数据。

---

## 2. 交互方式与功能入口

Mat-AI 的四种入口共用同一套 Agent 能力、工具注册表和结果契约；区别在于是否经过 API/Job/Worker。网页版和 REST 走完整任务队列，命令版在进程内直接运行 Agent，Codex/MCP 则直接调用工具层。

| 入口 | 使用方式 | 适用场景 | 执行路径 |
| --- | --- | --- | --- |
| **网页版** | `/studio`、`/chat`、`/demo/tools` | 文件选择、任务进度、结果卡片、工具实验室和产物下载 | FastAPI → Job → Worker → Agent Core |
| **命令版** | `scripts/demo_cli.py`、Python 调用 `MaterialsAgent` | 单次问答、交互式会话、图谱/PDF 分析、脚本自动化和回归验证 | 进程内 `MaterialsAgent` → Tool Registry（不经 API/Job/Worker） |
| **REST/SSE** | `/v1/uploads`、`/v1/chat`、`/v1/jobs/*`、`/v1/artifacts/*` | 服务化集成、自动化流程、长任务状态和事件读取 | FastAPI → Job → Worker → Agent Core |
| **Codex/MCP** | 7 个 MCP Server、41 个工具 | 让 Codex 直接使用材料工具；或作为独立 MCP 客户端调用 | 直接到工具层（不经 API/Job/Worker） |

**关键区别：** 给 Codex 加载 MCP 配置，是让 Codex 使用 Mat-AI 的**工具层**，不是在 Codex 内启动完整 Mat-AI Agent。需要持久化 Job、Worker、SSE 进度或复核队列时，请使用网页版或 REST `/v1/chat`；命令版适合本机单次/交互验证和脚本调用，可运行完整 Agent，但不创建持久化 Job。

### 2.1 网页版：Studio / Chat / 工具实验室

- **Studio**：上传文件、选择任务、查看进度和结果卡片、下载产物。
- **Chat**：对话式问答，可附带图片或 PDF，并在结果中查看工具证据、限制和复核状态。
- **工具实验室**：逐项查看 41 个工具的用途、参数、样例和输出，适合做单工具验证与演示。
- 长任务进入 SQLite 持久化队列；SSE 中断时会切换为短轮询，不会把“连接断开”误判为任务失败。

### 2.2 命令版：CLI / Python

`scripts/demo_cli.py` 是完整 Agent 的命令行入口。它支持一次性执行和交互式会话，也会在启动时检查 `config.json` 中的模型服务是否就绪。

**进入交互式会话：**

```bash
"$PY" scripts/demo_cli.py
# 输入问题后回车；输入 quit / exit / q 退出
```

**一次性文本问答并输出 JSON：**

```bash
"$PY" scripts/demo_cli.py \
  --question "NaCL的组成和价态" \
  --answer-mode auto \
  --json
```

**确定性计算并显示工具调用与 Trace：**

```bash
"$PY" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic \
  --show-trace
```

**分析图谱图片：**

```bash
"$PY" scripts/demo_cli.py \
  --question "分析这份图谱，提取曲线、峰值和可靠性" \
  --image /path/to/spectrum.png \
  --answer-mode auto
```

**分析 PDF 并提取图表与曲线：**

```bash
"$PY" scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取有价值的图表与曲线" \
  --pdf /path/to/paper.pdf \
  --answer-mode auto
```

常用参数：

| 参数 | 作用 |
| --- | --- |
| `--question "..."` | 提交单个问题；不传问题时进入交互式会话 |
| `--image PATH` | 附带一张图谱图片 |
| `--pdf PATH` | 附带一份 PDF |
| `--attachment PATH` | 通用附件参数；`--image`、`--pdf` 是更明确的别名 |
| `--answer-mode auto` | 自动路由：能走确定性路径就走确定性路径，必要时使用模型 |
| `--answer-mode deterministic` | 优先要求结构化计算或确定性分析，不主动扩展到开放式知识 |
| `--answer-mode knowledge` | 明确允许模型做知识解释和跨证据归纳 |
| `--json` | 输出结构化结果，便于脚本消费；包含 `answer`、`evidence`、`trace`、`verification` 等字段 |
| `--show-trace` | 在人类可读模式或交互式模式下显示 Trace；`--json` 本身已包含结构化 Trace |

`--answer-mode deterministic` 仍会启动完整 CLI 并检查模型服务可用性；它表示执行阶段不主动扩展知识，并不等同于“没有配置模型服务也能启动 CLI”。如果只需要直接验证单个原子工具，请使用工具实验室、MCP 客户端或对应 Python 工具函数。

命令版直接构造 `MaterialsAgent` 并注册工具，适合本机调试与自动化；网页版和 REST 额外提供 SQLite Job、Worker 调度、SSE 进度、取消/恢复和统一复核。两者共享同一批工具实现和结果契约。

### 2.3 REST + SSE

**提交附件：**

```bash
curl -sS http://127.0.0.1:8090/v1/uploads -F 'file=@/path/to/spectrum.png'
```

**提交完整 Agent 任务：** 把上传接口返回的 `path` 填入 `attachment_path`。

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "分析这份图谱，提取曲线、峰值和可靠性",
    "attachment_path": "upload_xxx.png",
    "session_id": "demo",
    "answer_mode": "auto"
  }'
```

**读取结果和任务事件：**

```bash
curl -sS http://127.0.0.1:8090/v1/jobs/JOB_ID/result
curl -N  http://127.0.0.1:8090/v1/jobs/JOB_ID/events
```

`api` 或 `dual` 的 `8091` 入口需要 `Authorization: Bearer $MATERIAL_AGENT_API_KEY` 或 `X-API-Key`。完整接口、鉴权和部署模式见[操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

---

## 3. 能做什么

| 方向 | 能力 |
| --- | --- |
| 对话与材料问答 | 本地文献检索、实体校验、证据引用、通用知识回答和明确的知识边界 |
| 图谱分析 | 图型识别；提取曲线、候选峰、单位与可靠性；输出 JSON、CSV、XLSX 和 overlay |
| PDF 工作流 | 正文解析、Figure/panel 定位、曲线提取、中英结构化摘要、配方草稿和 ZIP 包 |
| 曲线计算 | XRD 峰位/d-spacing/Scherrer、Raman D/G、XPS 分峰、EIS、GCD/CV/UV-Vis 指标 |
| 材料计算 | 化学式/电荷/单位校验、pymatgen/ASE 晶体计算、本地 CIF/XRD、DFT/MD 任务模板 |
| 材料数据 | Materials Project 材料档案、条件筛选和多性质确定性对比；显式调用时才联网 |
| 实验与追溯 | SQLite ELN、人工审批、复核队列、Trace、Provenance 和 artifact SHA-256 |
| 平台能力 | 网页版与 CLI、REST/SSE、SQLite 持久化 Job、4 类资源 Worker、7 个 MCP Server、41 个工具 |

---

## 4. 系统架构

![Mat-AI 横向系统架构图](docs/assets/architecture.svg)

```text
网页版 / REST 主链路
  -> FastAPI（鉴权、文件提交、REST、SSE）
  -> SQLite Job Store（幂等、重试、取消、状态）
  -> 资源 Worker（cpu / model / vision / gpu）
  -> Agent Core + Request Router + Tool Registry
  -> 7 个 MCP Server / 41 个工具
  -> 模型与数据适配层
  -> Trace / Provenance / Review / Artifact

命令版本地路径
CLI / Python
  -> 进程内 MaterialsAgent
  -> 同一套 Agent Core + Tool Registry / 同一批工具
  -> 同一份结果契约与可下载产物（不经过 API / Job / Worker）

Codex 直接工具路径
Codex / MCP Harness
  -> Streamable HTTP 或 stdio
  -> 7 个 MCP Server / 41 个工具
  -> 同一批确定性实现
```

三条路径共用 [`deploy/mcp_registry.json`](deploy/mcp_registry.json) 和同一批工具实现，不复制科学计算逻辑。完整分层职责和代码落点见[系统架构文档](docs/ARCHITECTURE.md)。

| 概念 | 在 Mat-AI 中的职责 | 位置示例 |
| --- | --- | --- |
| Agent | 理解请求、选择路径、调用工具、组织有证据的答案 | `agent/core.py`、`agent/request_router.py` |
| Workflow | 固定顺序的多步骤流程，如 PDF → Figure → panel → 曲线 → 分析 | `agent/paper_processor.py`、`mcp_servers/document_tool.py` |
| Tool | 可单独调用、可校验输入的原子能力 | `mcp_servers/`、`matcurvs_patch/` |
| MCP Server | 用 MCP 协议暴露一组 Tool 的服务边界 | `deploy/mcp_registry.json`、端口 `8103-8109` |
| Skill | 任务路由策略、领域先验和边界说明；不直接生成数值 | `SKILLS.md`、`agent/analyzers/`、`matcurvs_patch/` |
| Artifact | 可下载结果与校验信息，如 JSON、CSV、XLSX、PNG、ZIP | `agent/artifacts.py`、`data/artifacts/` |
| Trace | 记录工具、参数、状态、耗时、错误、重试和证据 | `agent/trace_store.py` |

`AGENTS.md` 约束代码 Agent 的协作行为；`SKILLS.md` 是面向人的任务→工具映射。两者都不是 MCP 配置，也不会自动执行计算。Codex 加载 MCP 工具不需要创建 `.jsonl` 配置。

---

## 5. 请求、降级、重试与通信

### 5.1 请求主链路

```text
网页版 / REST
  -> FastAPI + SQLite Job Store
  -> cpu / model / vision / gpu Worker
  -> Agent Core + Tool Registry
  -> MCP Streamable HTTP、stdio 或登记的进程内只读回退
  -> 确定性库、OCR/Plottracer Unix socket、本地模型 HTTP
  -> status / source / fallback / attempts / caveat / artifact

命令版 CLI / Python
  -> 进程内 MaterialsAgent + Tool Registry
  -> 同一批科学工具与模型适配层
  -> 同一份 status / source / fallback / caveat / artifact 契约（不创建 Job）
```

### 5.2 降级规则：缺什么，哪些能力继续，结果如何标记

降级不是“把失败隐藏掉”，而是明确说明**哪个能力不可用、系统改走了什么路径、结果还能用到什么程度**。降级分为五层：

| 层级 | 触发场景 | 系统如何处理 | 用户可以看到什么 |
| --- | --- | --- | --- |
| 1. 能力就绪 | 对话模型、视觉模型、OCR、Plottracer、GPU 或本地索引缺失 | 允许核心进程启动；只把缺失能力标记为 `unavailable` / `degraded` | `/ready`、页面能力状态、启动日志中的缺失项 |
| 2. 请求路由 | 问题可由确定性工具完成，或模型服务不可用 | 确定性工具继续执行；必须依赖模型的通用问答返回 `model_unavailable` | `mode`、`source`、错误或降级原因 |
| 3. 工具内部 | Plottracer、YOLO、视觉模型、PDF 后端或外部数据源失败 | 按登记的后备链继续，并写入 `source`、`fallback`、`degradation_reasons` | `status=degraded/partial`、caveat 和可用备选结果 |
| 4. 作业恢复 | 临时超时、服务短暂不可用、Worker 租约过期 | 按预算重新入队；超过 `max_attempts` 或截止时间后置为 `failed` | `attempt_count/max_attempts`、SSE 状态变化和重试原因 |
| 5. 证据复核 | 置信度低、坐标未标定、曲线数冲突、峰位或图例歧义 | 不把结果包装成确定结论；标记 `needs_review` / `review_required` 并进入复核队列 | 科研可用性说明、冲突项和人工复核入口 |

常见场景的明确表现：

- **对话模型不可用**：普通开放问答返回 `model_unavailable`；图片、PDF、结构解析、单位/电荷校验、XRD 等确定性路径仍可继续执行。`/ready` 会分别显示 `chat=unavailable` 与各项工具能力。
- **OCR / Plottracer / 视觉服务不可用**：MatCurvs 曲线提取按登记顺序回退到轻量引擎、OCR 或 OpenCV 像素域提取；结果保留 `source`、`fallback`、`degradation_reasons` 和坐标空间，不会把像素值伪装成真实物理量。
- **MatCurvs 官方权重缺失**：走 Plottracer、轻量引擎或 OpenCV 后备链；结果不会标记为官方 checkpoint 复现。
- **PDF 后端失败**：显式请求的 MinerU/Docling 失败后，回退到本地 PyMuPDF/规则解析；不存在的 Figure、页或数值不补写，部分失败保留 `partial`。
- **GPU 显存完整性检查失败**：视觉能力必须停用或降级，CPU 确定性工具不受影响；进程存活不等于 GPU 健康。
- **证据冲突**：即使 Job 已完成，只要标签、曲线数、坐标或物理规则冲突，结果仍进入 `needs_review`，不能直接用于定量结论。

**关键边界：网页版/REST 中 Job 的 `succeeded` 不等于科学证据的 `ok`；命令版没有 Job，同样以结果中的 `status` 和 `review_required` 为准。** 调用方必须同时读取任务状态与结果中的 `status`、`coordinate_space`、`confidence`、`warnings`、`review_required` 与 `degradation_reasons`。

常用状态字段：

| 字段 | 含义 |
| --- | --- |
| `status=ok` | 当前工具或流程完成，必要检查和边界满足 |
| `status=degraded` | 结果仍可用，但走了替代引擎、缺少真实坐标或存在限制 |
| `status=partial` | 多产物任务中部分成功、部分失败 |
| `status=needs_review` | 存在冲突或低置信，需要人工确认后才能定量 |
| `status=insufficient_input` | 缺少必要输入，例如没有比例尺、真实坐标轴或原始谱表 |
| `status=error` | 实际失败，结果不能当作可用证据 |
| `source` | 实际产出结果的引擎或模型；降级后不会继续显示成官方主链 |
| `fallback` / `degradation_reasons` | 是否发生切换、切到哪条后备链以及机器可读原因 |
| `caveat` / `warnings` | 面向人的使用边界和复核建议 |

### 5.3 四层 Max Try

| 层级 | 控制位置 | 管什么 |
| --- | --- | --- |
| 对话模型请求 | `config.json` 的 `agent.max_tries` | 模型临时错误的有界重试 |
| 单工具调用 | `deploy/mcp_registry.json` 的 ToolPolicy | 可重试工具、退避和截止时间 |
| Worker 作业 | `agent/job_store.py` 的 JobPolicy | Job 租约、重新入队和最大尝试次数 |
| MatCurvs 子进程 | `config.json` 的 `matcurvs.max_tries` | 官方 `run_chart.py` 子进程重试 |

各层只重试明确可重试的短暂错误，不重试非法输入、无权限、确定性物理规则失败或已耗尽预算的任务。详细数值和验证命令见[降级策略、Max Try 与通讯策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

### 5.4 通信方式与端口边界

| 链路 | 方式 | 作用 |
| --- | --- | --- |
| 网页版 → API | HTTP REST + SSE | 提交文件与 Job、接收进度事件、读取结果和 Artifact |
| 命令版 CLI / Python → Agent Core | 本机进程内调用；工具传输可配置为 `inprocess`、`mcp_http` 或 `auto` | 直接运行完整 Agent 或调用工具，不创建 Job；适合单次/交互分析和脚本验证 |
| Agent / Codex → MCP | Streamable HTTP（8103-8109）或 stdio | 调用 7 个 MCP Server、41 个工具 |
| API / Worker → Job Store | 本机 SQLite WAL | 持久化队列、状态、事件、心跳和重试计划 |
| Worker → OCR / Plottracer | Unix domain socket | 复用常驻进程，减少重复加载和资源竞争 |
| Agent → 本地模型 | HTTP | `llama-server:8080` 或 Ollama `11434` |
| 外部数据 | 显式 HTTPS | Materials Project、在线开放文献等仅在明确调用时联网 |

`local` 模式使用仅回环的 `8090` 免鉴权入口；`dual` 模式同时启动本机 `8090` 和必须鉴权的 `8091` 入口。`8103-8109` 默认只监听回环地址，不应直接暴露到公网。

**SSE 与 MCP 不要混淆：** SSE 是网页读取 Job 进度的事件流；MCP Streamable HTTP 是模型客户端调用工具的 JSON-RPC 协议；MCP stdio 是本地子进程通信，不监听端口。网页任务 SSE 中断时会切换到短轮询。

---

## 6. 工具层：7 个 MCP Server、41 个工具与 6 类 Skill

| MCP Server | 端口 | 工具数 | 主要能力 |
| --- | ---: | ---: | --- |
| `materials-calc` | `8103` | 13 | pymatgen/ASE、单位/电荷/配方校验、XRD、图像与曲线计算 |
| `materials-document` | `8104` | 10 | PDF 解析、Figure/panel、曲线工作流、论文摘要 |
| `matcurvs` | `8105` | 6 | 曲线提取、精提取、曲线计数、图型分类 |
| `materials-literature` | `8106` | 2 | 本地文献混合检索、显式在线开放文献检索 |
| `materials-property` | `8107` | 3 | 性质预测、Materials Project 发现/筛选、材料对比 |
| `materials-structure` | `8108` | 3 | 成分解析、材料解析、化学计量可行性筛查 |
| `materials-eln` | `8109` | 4 | 实验记录、查询和人工审批 |

完整工具名、参数、超时、重试和只读属性以 [`deploy/mcp_registry.json`](deploy/mcp_registry.json) 为准；逐工具说明见 [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)。工具输出应保留 `status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`review_required` 和 provenance。

### 6.1 Skill 与 MCP Server 的分工

Skill 描述“遇到哪类科研任务、应按什么顺序调用工具、要检查哪些证据”；MCP Server 描述“哪些工具在同一个独立进程中通过 MCP 协议提供”。

| Skill | 对应 MCP Server | 说明 |
| --- | --- | --- |
| 图谱分析 | `matcurvs` + `materials-calc` | `matcurvs` 负责曲线追踪与图型分类；`materials-calc` 负责图型识别、XRD 分析和曲线计算 |
| 论文与 PDF 工作流 | `materials-document` | 正文、Figure/panel、曲线工作流和论文摘要 |
| 材料发现与材料档案 | `materials-property` + `materials-structure` | 结构与组成解析、Materials Project 查询/筛选和多材料性质对比 |
| 结构与确定性材料计算 | `materials-structure` + `materials-calc` | 名称/组成解析、电荷与单位校验、晶体/XRD 和任务模板 |
| 文献证据与材料问答 | `materials-literature` | 本地静态文献快照检索与显式在线检索 |
| 实验记录与人工复核 | `materials-eln` | 实验记录、查询、修订和人工审批 |

7 个 MCP Server 不需要凑成 7 类 Skill。`materials-calc` 是同时服务图谱分析和结构计算的通用计算 Server；`materials-structure` 也会被材料发现流程复用。完整说明见 [`SKILLS.md`](SKILLS.md)。

---

## 7. 安装目录与模型资产

`git clone` 只获得源码、配置模板、资产清单、依赖清单和验证脚本。模型权重、OCR 环境和运行数据不随 Git 分发，默认放在仓库根目录。源码包自带 3 个基础公共 CIF（NaCl、Si、α-SiO2）和静态实体先验，用于无外部数据时验证本地 XRD 与材料消歧；`data/` 中的完整运行资产会优先覆盖内置基线。

### 7.1 目录与运行数据

| 路径 | 放什么 | 准备方式 | 进入 Git |
| --- | --- | --- | --- |
| `.venv/` | 主 Agent、API、Worker、MCP 的 Python 3.12+ 环境 | 安装 `deploy/requirements-agent.txt` | 否 |
| `.venv-paddle/` | PaddleOCR/PP-OCRv5 隔离环境 | Python 3.12，见部署指南 | 否 |
| `.venv-plottracer/` | Plottracer + RapidOCR 隔离环境 | Linux + Python 3.14，见部署指南 | 否 |
| `models/` | 对话 GGUF、视觉 VLM、Axis/Legend、项目 checkpoint | Hugging Face、授权模型包、Release 或对象存储 | 否 |
| `training_runs/` | 可选的原始训练归档与 checkpoint 回退路径 | 只有取得项目训练归档时准备 | 否 |
| `data/cache/paddlex/` | PaddleOCR PP-OCRv5 推理缓存 | 首次联网下载或离线预置 | 否 |
| `data/literature/`、`data/index.json` | 本地静态语料与 BM25 索引 | 放入真实语料后运行 `scripts/build_index.py` | 否 |
| `data/` 其余目录 | 用户文件、artifact、SQLite Job/ELN/Review、日志、socket、PID | 服务运行时创建 | 否 |
| `matcurvs_repo/` | 可选外部 MatCurvs/MatDeplot 源码 checkout | `git clone` 后固定提交；缺失时显式降级 | 否 |
| `config.json` | 当前机器的模型地址、路径和工具参数 | 从 `config.example.json` 复制并 `chmod 600` | 否 |
| `data/runtime/security.env` | `api`/`dual` 模式 API Key 等运行凭据 | `scripts/init_api_key.py` 或受控密钥管理 | 否 |
| 系统安装的 `llama-server` / Ollama | 对话模型推理程序 | 由 llama.cpp 或 Ollama 单独安装 | 否 |

`models/` 只放权重和 checkpoint，不放推理程序。统一资产清单和存在性、大小、SHA-256 校验以 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json) 为准。

### 7.2 模型资产 Profile

| Profile | 用途 | 典型资产 |
| --- | --- | --- |
| `chat` | 文本规划与问答 | Qwen3-14B GGUF |
| `full_demo` | 完整视觉/图谱演示 | Qwen3-VL、Qwen2.5-VL、Axis/Legend YOLO、前景与实例模型 |
| `rag` | 可选 dense 检索与重排 | Qwen3-Embedding、BGE reranker |

```bash
"$PY" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

"$PY" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

`ok=true` 只表示清单中的路径、大小和已登记哈希通过，不代表 GPU 显存健康、许可证允许再分发或模型精度。完整规则见[模型资产与发布说明](docs/MODEL_ASSETS_AND_RELEASE_CN.md)。

### 7.3 下载模型资产

下载器把“公开上游模型”和“项目自有模型包”分开处理。公开上游模型直接按 manifest 中的固定 commit 拉取；项目训练 checkpoint 从私有 Hugging Face 仓库 `qingzhouhh/Mat-AI-model-assets` 拉取，初始保持私有，完成许可证、来源和文件校验后才可改为公开。下载器不会把缺失或未授权的资产伪装成可用状态。

```bash
"$PY" -m pip install -r deploy/requirements-model-download.txt

# 只预览将下载的资产
"$PY" scripts/download_model_assets.py \
  --profile full_demo --dry-run --json

# 下载文本对话资产；统一使用 Hugging Face 令牌登录，不把令牌写进命令或仓库
hf auth login
"$PY" scripts/download_model_assets.py --profile chat --json

# 完整演示：公开模型 + 私有项目模型包；<commit> 使用私有仓库已核验的提交号
"$PY" scripts/download_model_assets.py \
  --profile full_demo \
  --release-repo qingzhouhh/Mat-AI-model-assets \
  --release-revision <commit> \
  --allow-missing \
  --json

# 离线校验或复制已经准备好的授权模型包
"$PY" scripts/download_model_assets.py \
  --profile full_demo \
  --local-release-dir /path/to/release-package \
  --allow-missing --json
```

`--profile full_demo` 会明确报告尚不能下载的 Axis/Legend 权重；这些权重只有在确认上游再分发许可后，才应加入独立本地发布目录。`--force` 只有在确认需要替换损坏文件时才使用，下载内容会先写入临时目录，通过大小与已登记 SHA-256 校验后再替换目标。

### 7.4 完整视觉/PDF 演示的额外依赖

核心源码和确定性工具可以只靠主环境运行；完整视觉与曲线演示还需要：

1. `full_demo` 模型资产（对话、视觉、Axis/Legend 和曲线追踪模型）。
2. PaddleOCR 隔离环境 `.venv-paddle/`。
3. Plottracer + RapidOCR 隔离环境 `.venv-plottracer/`。
4. 可选的 `matcurvs_repo/` 上游源码 checkout（用于对照和完整链路）。
5. 可选的本地文献语料与 `data/index.json` 索引。

具体安装步骤、环境变量和降级模式见[操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

### 7.5 可复现边界

| 层级 | 仅凭 Git clone 能否复现 | 说明 |
| --- | --- | --- |
| 源码、API、MCP 接口、确定性算法和降级行为 | 可以 | 安装依赖、复制 `config.json` 后可运行；缺模型时显式标记状态 |
| 对话模型行为 | 下载固定版本模型并运行推理程序 | `download_model_assets.py` 可从固定上游 revision 拉取；仓库不提交权重 |
| 完整视觉/曲线演示 | 需要公开上游模型、项目模型包、OCR/Plottracer 和外部源码 | 项目 checkpoint 从私有模型包取得；Axis/Legend 与官方 MatCurvs 权重需确认授权 |
| 权重级 bit-exact 复现 | 固定上游 revision 和项目模型包提交号后可以 | 需要核对 `SHA256SUMS`；目录型上游模型由 Hugging Face commit ID 保证内容一致性 |

---

## 8. Codex 接入

### 8.1 方式 A：把 7 个 MCP Server 加载到 Codex

Codex 负责规划和回答，Mat-AI 提供 41 个工具：

```bash
mkdir -p .codex
"$PY" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --no-auth --output .codex/config.toml

codex
```

生成的 `.codex/config.toml` 包含 7 个 `[mcp_servers.<name>]` 段，指向 `http://127.0.0.1:8103/mcp` 到 `8109/mcp`。在仓库根目录启动 Codex 后，它会读取项目级配置并发现工具。鉴权模式使用环境变量传令牌，不把真实值写进 TOML：

```bash
export MATERIAL_AGENT_MCP_TOKEN='<same-as-api-key>'
"$PY" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --token-env MATERIAL_AGENT_MCP_TOKEN \
  --output .codex/config.toml
```

在 Codex 中验证：

```text
请列出当前可见的 MCP Server 和工具，确认是否为 7 个 Server、41 个工具。
然后调用 parse_composition_tool 计算 SiO2，只报告工具实际返回的 status、
elements、atom_fractions、mass_fractions 和 molar_mass_g_mol。
```

### 8.2 方式 B：从 Codex 调用完整 Mat-AI Agent

当前仓库没有把完整 Agent 暴露为 MCP Server。若要让 Codex 使用 Mat-AI 自己的路由、Job、Worker、Trace 和复核链，可在 Codex 中通过终端调用 REST，或新增一个把 `ask_mat_ai` 转发到 `POST /v1/chat` 的薄 MCP bridge。

```text
POST /v1/uploads                    文件提交入口
POST /v1/chat                       提交完整 Agent 任务
POST /v1/tools/run                  显式调用单个 Tool
POST /v1/papers/process             提交论文 PDF 工作流
GET  /v1/jobs/{id}                  查询任务状态和结果
GET  /v1/jobs/{id}/events           SSE 事件流
GET  /v1/artifacts/{id}/download    下载产物
```

### 8.3 配置文件怎么区分

| 文件 | 作用 |
| --- | --- |
| `.codex/config.toml` | Codex 的 MCP 客户端配置；不是 Mat-AI 服务端配置，不提交真实令牌 |
| `AGENTS.md` | 代码 Agent 的行为约束：优先工具、保留 provenance、不得伪造数值或泄露密钥 |
| `SKILLS.md` | 六类任务的触发条件、推荐工具顺序、硬边界和代码落点 |
| `config.json` | Mat-AI 服务端的模型地址、数据目录、工具和服务参数；不进入 Git |
| `*.jsonl` | 训练数据、批任务清单或日志格式；不是 Codex/MCP 的配置文件 |

---

## 9. 可信性、结果状态与产物

典型结果同时保留 `status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`review_required`、`provenance`、Trace 和 Artifact。`confidence` / rule-quality score 是规则或模型自检分，不是统计意义上的“正确概率”。

```text
pixel / normalized_manual   只能做形状、候选峰或相对比较
x_real_y_pixel              x 轴已恢复真实物理量，y 仍是像素或相对值
real / x_real_y_real        才允许进入要求双物理轴的定量计算
```

峰高不等于峰面积；XPS 价态面积比需要背景、峰形和灵敏度约束；渲染图不能替代 Rietveld 原始输出；Raman `I_D/I_G` 必须说明峰高比还是面积比及窗口；没有频率轴的 EIS 图不能做电路拟合。常见产物包括 `extraction.json`、CSV、XLSX、`curve_overlay.png` 和 `paper_bundle.zip`，详细字段见[材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)与[Provenance 与资产边界](docs/PROVENANCE.md)。

---

## 10. MatCurvs 生产链路与补丁

| 层 | 位置 | 进入 Git | 职责 |
| --- | --- | --- | --- |
| 上游源码 | `matcurvs_repo/`（外部 checkout） | 否 | 上游 MatCurvs/MatDeplot 代码；用于完整链路和实验对照 |
| 生产适配 | `matcurvs_patch/` | 是 | 坐标修正、领域先验、证据排序、Plottracer 适配、降级规则和补丁 |
| Agent/MCP 接口 | `mcp_servers/matcurvs_tool.py` | 是 | 包装 6 个工具，统一坐标空间、置信度、overlay 和 artifact |

`matcurvs` 是面向调用者的工具入口，`matcurvs_patch` 是它依赖的生产适配层。公开上游是 code-only，论文使用的完整 checkpoint 和 raw40k 数据未随源码公开，因此当前 `official_hybrid_enabled=false`，不能把替代链路数字宣称为官方 checkpoint 复现。

![MatCurvs 官方链路与当前生产链路对比](docs/assets/matcurvs_official_vs_production.svg)

完整补丁、生产增强、固定口径收益和未进入生产链路的负结果见[MatCurvs 补丁、优化、收益与遗留问题](docs/MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)。

---

## 11. 项目结构

```text
Mat-AI/
├─ agent/                    # API、Worker、Agent Core、路由、契约、存储与分析器
├─ mcp_servers/              # 7 个 MCP Server 和 41 个工具实现
├─ matcurvs_patch/           # 生产适配、规则、模型定义和上游 diff
├─ web/                      # Studio、Chat、工具实验室与前端资源
├─ deploy/                   # 注册表、Compose、Dockerfile、依赖和模型资产 manifest
├─ scripts/                  # 启动、验收、索引、训练/评测和发布检查
├─ docs/                     # 架构、契约、运维和发布文档
├─ examples/                 # 轻量样例数据
├─ AGENTS.md                 # 代码 Agent 协作约束
├─ SKILLS.md                 # 任务→工具映射、Skill 边界和调用说明
├─ CONTRIBUTING.md           # 开发、测试和扩展 Tool 的流程
├─ CHANGELOG.md              # 面向使用者的变更记录
├─ config.example.json       # 可移植配置模板
├─ SECURITY.md               # 安全与漏洞报告说明
└─ THIRD_PARTY_NOTICES.md    # 第三方软件、模型与数据边界
```

不应进入 Git：`config.json`、`.env*`、`security.env`、`data/`、`models/`、`training_runs/`、`eval/`、`outputs/`、`blobs/`、`dist/`、`matcurvs_repo/`、`.codex/`、`.claude/`、私有历史记录，以及 `*.gguf`、`*.safetensors`、`*.onnx`、`*.pt`、`*.pth`、`*.ckpt`、`*.pem`、`*.key`。

`scripts/` 当前保留 46 个脚本，按“日常启动 / 验收安全 / 常驻服务 / 文献索引 / 受保护训练 / 回归门禁”分类，见 [`scripts/README.md`](scripts/README.md)。

---

## 12. 已知限制

1. **重合、相切、交叉和长遮挡曲线**仍可能产生身份歧义；自动 K、图例绑定和端点范围需要复核。
2. **y 轴常为像素坐标**，很多输出只能是 `x_real_y_pixel`，不能报告绝对强度、面积或元素含量。
3. **PDF 复杂子图、跨栏 Figure、扫描件**仍可能出现 panel 切分或 caption 绑定错误。
4. **本地文献是静态快照**；在线检索只在明确调用时发生，通用模型知识必须与本地证据分开标注。
5. **官方 MatCurvs 权重缺失**，当前替代链路的数字不能宣称为官方 checkpoint 结果。
6. **GPU 显存完整性必须单独验证**。探针失败时视觉能力应降级，不能把进程存活当作硬件健康。
7. **项目模型包仍需固定提交号并确认许可证**；公开上游模型已固定 revision，目录型模型以 Hugging Face 提交内容作为一致性边界。
8. **`deploy/docker-compose.yml` 是迁移骨架**，不是完整视觉资产的单命令交付包。

---

## 13. 开发、测试与验收

| 文件 | 用途 |
| --- | --- |
| `deploy/requirements-api.txt` | API 最小依赖 |
| `deploy/requirements-core.txt` | 确定性分析、文档解析和材料科学依赖 |
| `deploy/requirements-vision.txt` | PyTorch、Transformers 和视觉分割依赖 |
| `deploy/requirements-agent.txt` | 组合 API、核心和视觉依赖，用于完整 Agent |
| `deploy/requirements-dev.txt` | 完整 Agent 加 `pytest`，用于开发和 CI |
| `deploy/requirements-model-download.txt` | 可选的 Hugging Face 模型资产下载客户端 |

依赖设置了主版本上限以减少跨大版本漂移；当前还不是哈希锁定文件。部署级完全复现可在目标平台安装后生成并审计自己的约束文件。贡献流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

```bash
"$PY" -m pip install -r deploy/requirements-dev.txt
"$PY" -m compileall -q agent mcp_servers matcurvs_patch scripts

# 缺少外部 MatCurvs 源码时，可选 matdeplot 集成测试会显式 skip
"$PY" -m pytest -q agent/tests
"$PY" scripts/self_test.py

"$PY" scripts/release_security_check.py
"$PY" scripts/scan_secrets.py \
  README.md AGENTS.md SKILLS.md CONTRIBUTING.md CHANGELOG.md \
  agent mcp_servers matcurvs_patch scripts deploy docs web \
  --exclude 'agent/tests/*' --fail-on-findings
```

---

## 14. 文档导航

- [文档索引与权威关系](docs/README.md)
- [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)
- [系统架构](docs/ARCHITECTURE.md)
- [降级策略、Max Try 与通讯策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)
- [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)
- [材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)
- [MatCurvs 补丁、优化与负结果](docs/MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)
- [模型资产与发布](docs/MODEL_ASSETS_AND_RELEASE_CN.md)
- [项目级 Skill 目录](SKILLS.md)
- [脚本说明](scripts/README.md)

---

## 15. 安全与许可

不要提交凭据、私有数据、模型权重或用户私有文件。发现疑似泄露时，应立即在对应平台吊销并轮换；仅删除文件或写入 `.gitignore` 不能使已泄露密钥失效。漏洞报告方式见 [SECURITY.md](SECURITY.md)。

项目源码采用 [Apache License 2.0](LICENSE)。第三方代码、预训练模型、数据库、论文图表和数据集保留各自许可证与引用要求，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
