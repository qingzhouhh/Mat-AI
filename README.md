# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)

Mat-AI 是面向材料科研的多模态 Agent 工作台：分析图谱和论文 PDF、执行确定性材料计算、
检索本地文献、查询 Materials Project，并把每次调用的证据、边界和可下载产物保留下来。

> **核心原则：确定性工具优先，模型按需参与；结果必须带来源、坐标空间、置信度、能力边界和复核状态。**

Mat-AI 不把“调用一次大模型”当作科研分析。公式、数据库、文件解析或视觉追踪能完成的
步骤优先交给确定性工具；模型负责规划、语义判断和结果组织；证据不足时明确返回
`degraded`、`needs_review` 或 `insufficient_input`。

**快速入口：** [5 分钟快速开始](#快速开始) · [系统架构](#系统架构) ·
[Skill 与 MCP](#6-类-skill-与-7-个-mcp-server) ·
[MCP 工具](#7-个-mcp-server--41-个工具) · [Codex 接入](#codex-接入) ·
[文档索引](docs/README.md) · [完整部署指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)

## 快速开始

这是首次 clone 后在本机运行文本 Agent 和核心工具的最短路径。完整视觉/曲线演示所需的
模型包、OCR 和 Plottracer 环境见[完整部署指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

### 1. Clone 并安装主环境

要求 Python 3.12+。完整 Agent 依赖包含 PyTorch，首次安装需要足够磁盘和网络时间。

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
```

### 2. 启动本地对话模型

`scripts/local_stack.sh` 会启动 API、Worker、MCP、OCR 和 Plottracer，但**不会自动启动
对话模型**。模型推理程序需要单独安装。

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

也可以安装 Ollama 后执行 `ollama pull qwen3:14b`，并把 `config.json` 的 backend 改为
`ollama`、端口改为 `11434`。不要把 `llama-server` 或 Ollama 可执行程序复制进 `models/`。

### 3. 启动服务栈并检查

```bash
./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

没有模型或完整视觉资产时，可以使用显式降级模式：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

降级模式下 `status` 可能返回 `partial`。这表示进程可用但部分能力没有就绪，不代表完整
视觉演示已完成。

### 4. 打开页面

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

验收 MCP 工具和完整部署：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

预期看到 `7` 个 MCP Server、共 `41` 个工具。完整视觉链路还需要 `full_demo` 模型资产、
PaddleOCR 环境、Plottracer 环境和可选外部 MatCurvs 源码。

仓库自带 4 个可直接使用的轻量样例，位于
[`examples/sample_data/`](examples/sample_data/README.md)，包含显微图、XRD 图和两条合成
已标定曲线。它们用于确认文件选择、图型分析、曲线计算和 Artifact 下载链路，不需要
私有模型或第三方论文数据。

## 能做什么

| 方向 | 能力 |
| --- | --- |
| 对话与材料问答 | 本地文献检索、实体校验、证据引用、通用知识回答和明确的知识边界 |
| 图谱分析 | 图型识别；提取曲线、候选峰、单位与可靠性；输出 JSON、CSV、XLSX 和 overlay |
| PDF 工作流 | 正文解析、Figure/panel 定位、曲线提取、中英结构化摘要、配方草稿和 ZIP 包 |
| 曲线计算 | XRD 峰位/d-spacing/Scherrer、Raman D/G、XPS 分峰、EIS、GCD/CV/UV-Vis 指标 |
| 材料计算 | 化学式/电荷/单位校验、pymatgen/ASE 晶体计算、本地 CIF/XRD、DFT/MD 任务模板 |
| 材料数据 | Materials Project 材料档案、条件筛选和多性质确定性对比；显式调用时才联网 |
| 实验与追溯 | SQLite ELN、人工审批、复核队列、Trace、Provenance 和 artifact SHA-256 |
| 平台能力 | REST/SSE、SQLite 持久化 Job、4 类资源 Worker、7 个 MCP Server、41 个工具 |

## 选择接入方式

| 你想怎么用 | 推荐入口 | 经过完整 Agent/Job/Worker | 说明 |
| --- | --- | --- | --- |
| 浏览器体验完整工作台 | Studio / Chat / 工具实验室 | 是 | 选择文件、查看进度和结果卡片、下载产物最方便 |
| 脚本、自动化或受控服务 | CLI / REST / SSE | 是 | 复用 Agent、持久化队列、Worker 和复核链 |
| 让 Codex 直接调用材料工具 | Codex + MCP | 否 | Codex 自己规划并调用 7 个 MCP Server、41 个工具 |
| 让 Codex 调用完整 Mat-AI Agent | Codex 调用 REST，或新增薄 MCP bridge | 是 | 当前没有把完整 Agent 直接暴露为 MCP 的 Server |

**关键区别：** 加载 MCP 配置给 Codex，是让 Codex 使用 Mat-AI 的工具层，不是在 Codex
内启动完整 Mat-AI Agent。需要 Job、Worker、Trace 和复核流程时，请调用 `/v1/chat`。

## 系统架构

![Mat-AI 横向系统架构图](docs/assets/architecture.svg)

```text
完整 Agent 路径
Studio / CLI / REST
  -> FastAPI（鉴权、文件提交、REST、SSE）
  -> SQLite Job Store（幂等、重试、取消、状态）
  -> 资源 Worker（cpu / model / vision / gpu）
  -> Agent Core + Request Router + Tool Registry
  -> 7 个 MCP Server / 41 个工具
  -> 模型与数据适配层
  -> Trace / Provenance / Review / Artifact

Codex 直接工具路径
Codex / MCP Harness
  -> Streamable HTTP 或 stdio
  -> 7 个 MCP Server / 41 个工具
  -> 同一份确定性实现
```

两条路径共用 `deploy/mcp_registry.json` 和同一批工具实现，不复制科学计算逻辑。完整分层
职责和代码落点见[系统架构文档](docs/ARCHITECTURE.md)。

| 概念 | 在 Mat-AI 中的职责 | 位置示例 |
| --- | --- | --- |
| Agent | 理解请求、选择路径、调用工具、组织有证据的答案 | `agent/core.py`、`agent/request_router.py` |
| Workflow | 固定顺序的多步骤流程，如 PDF → Figure → panel → 曲线 → 分析 | `agent/paper_processor.py`、`mcp_servers/document_tool.py` |
| Tool | 可单独调用、可校验输入的原子能力 | `mcp_servers/`、`matcurvs_patch/` |
| MCP Server | 用 MCP 协议暴露一组 Tool 的服务边界 | `deploy/mcp_registry.json`、端口 `8103-8109` |
| Skill | 任务路由策略、领域先验和边界说明；不直接生成数值 | `SKILLS.md`、`agent/analyzers/`、`matcurvs_patch/` |
| Artifact | 可下载结果与校验信息，如 JSON、CSV、XLSX、PNG、ZIP | `agent/artifacts.py`、`data/artifacts/` |
| Trace | 记录工具、参数、状态、耗时、错误、重试和证据 | `agent/trace_store.py` |

`AGENTS.md` 约束代码 Agent 的协作行为；`SKILLS.md` 是面向人的任务→工具映射。两者都不是
MCP 配置，也不会自动执行计算。Codex 加载 MCP 工具不需要创建 `.jsonl` 配置。

## 请求、降级、重试与通讯

```text
Studio / CLI / Codex / REST
  -> FastAPI + SQLite Job Store
  -> cpu/model/vision/gpu Worker
  -> Agent Core + Tool Registry
  -> MCP Streamable HTTP、stdio 或登记的进程内只读回退
  -> 确定性库、OCR/Plottracer Unix socket、本地模型 HTTP
  -> status / source / fallback / attempts / caveat / artifact
```

### 五层降级

| 层级 | 典型情况 | 输出要求 |
| --- | --- | --- |
| 能力就绪 | 对话、视觉、OCR 或本地索引缺失 | `/ready`、`availability`、`degraded` 或 `unavailable` |
| 路由 | 目标不需外部模型，或走确定性快路径 | 明确 `mode`、`source` 和未使用模型的原因 |
| 工具内部 | Plottracer、YOLO、视觉模型或外部数据源失败 | 保留降级链、`fallback`、`warnings` 和坐标空间 |
| 作业恢复 | 临时超时、模型短暂不可用、租约过期 | 按预算重试；耗尽后失败或进入复核 |
| 证据复核 | 标签、曲线数、坐标或物理规则冲突 | `needs_review`、`review_required`、`degradation_reasons` |

Job 的 `succeeded` 不等于科学证据的 `ok`。最终能否用于定量结论，还要看 `status`、坐标
空间、资料完整性和限制字段。

### 四层 Max Try

| 层级 | 控制位置 | 管什么 |
| --- | --- | --- |
| 对话模型请求 | `config.json` 的 `agent.max_tries` | 模型临时错误的有界重试 |
| 单工具调用 | `deploy/mcp_registry.json` 的 ToolPolicy | 可重试工具、退避和截止时间 |
| Worker 作业 | `agent/job_store.py` 的 JobPolicy | Job 租约、重新入队和最大尝试次数 |
| MatCurvs 子进程 | `config.json` 的 `matcurvs.max_tries` | 官方 `run_chart.py` 子进程重试 |

各层只重试明确可重试的短暂错误，不重试非法输入、无权限、确定性物理规则失败或已耗尽
预算的任务。详细数值和验证命令见[降级策略、Max Try 与通讯策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

### 通讯边界

| 链路 | 方式 | 作用 |
| --- | --- | --- |
| Studio/CLI → API | HTTP REST + SSE | 提交文件与 Job、接收进度事件、读取结果和 Artifact |
| Agent/Codex → MCP | Streamable HTTP（8103-8109）或 stdio | 调用 7 个 MCP Server、41 个工具 |
| API/Worker → Job Store | 本机 SQLite WAL | 持久化队列、状态、事件、心跳和重试计划 |
| Worker → OCR/Plottracer | Unix domain socket | 复用常驻进程，减少重复加载和资源竞争 |
| Agent → 本地模型 | HTTP | `llama-server:8080` 或 Ollama `11434` |
| 外部数据 | 显式 HTTPS | Materials Project、在线开放文献等仅在明确调用时联网 |

`local` 模式使用仅回环的 `8090` 免鉴权入口；`dual` 模式同时启动本机 `8090` 和必须鉴权的
`8091` 入口。`8103-8109` 默认只监听回环地址，不应直接暴露到公网。

## 7 个 MCP Server / 41 个工具

| MCP Server | 端口 | 工具数 | 主要能力 |
| --- | ---: | ---: | --- |
| `materials-calc` | `8103` | 13 | pymatgen/ASE、单位/电荷/配方校验、XRD、图像与曲线计算 |
| `materials-document` | `8104` | 10 | PDF 解析、Figure/panel、曲线工作流、论文摘要 |
| `matcurvs` | `8105` | 6 | 曲线提取、精提取、曲线计数、图型分类 |
| `materials-literature` | `8106` | 2 | 本地文献混合检索、显式在线开放文献检索 |
| `materials-property` | `8107` | 3 | 性质预测、Materials Project 发现/筛选、材料对比 |
| `materials-structure` | `8108` | 3 | 成分解析、材料解析、化学计量可行性筛查 |
| `materials-eln` | `8109` | 4 | 实验记录、查询和人工审批 |

完整工具名、参数、超时、重试和只读属性以 [`deploy/mcp_registry.json`](deploy/mcp_registry.json)
为准；逐工具说明见 [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)。工具输出应保留
`status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`review_required` 和 provenance。

## 6 类 Skill 与 7 个 MCP Server

Skill 描述“遇到哪类科研任务、应按什么顺序调用工具、要检查哪些证据”，MCP Server
描述“哪些工具在同一个独立进程中通过 MCP 协议提供”。两者是不同层次，不必一一对应。

| Skill | 对应 MCP Server | 说明 |
| --- | --- | --- |
| 图谱分析 | `matcurvs` + `materials-calc` | `matcurvs` 负责曲线追踪与图型分类；`materials-calc` 负责图型识别、XRD 分析和曲线计算 |
| 论文与 PDF 工作流 | `materials-document` | 正文、Figure/panel、曲线工作流和论文摘要 |
| 材料发现与材料档案 | `materials-property` + `materials-structure` | 结构与组成解析、Materials Project 查询/筛选和多材料性质对比 |
| 结构与确定性材料计算 | `materials-structure` + `materials-calc` | 名称/组成解析、电荷与单位校验、晶体/XRD 和任务模板 |
| 文献证据与材料问答 | `materials-literature` | 本地静态文献快照检索与显式在线检索 |
| 实验记录与人工复核 | `materials-eln` | 实验记录、查询、修订和人工审批 |

因此 7 个 MCP Server 并不需要凑成 7 类 Skill。除六个直接对应任务领域的 Server
（`matcurvs`、`materials-document`、`materials-property`、`materials-structure`、
`materials-literature`、`materials-eln`）外，`materials-calc` 是同时服务图谱分析和
结构计算的通用计算 Server；此外 `materials-structure` 也会被材料发现流程复用。没有
“多出来但无归属”的 Server。完整说明见 [`SKILLS.md`](SKILLS.md)。

## 安装目录与模型资产

`git clone` 只获得源码、配置模板、资产清单、依赖清单和验证脚本。模型权重、OCR 环境和
运行数据不随 Git 分发，默认放在仓库根目录。源码包自带 3 个基础公共 CIF（NaCl、Si、
α-SiO2）和静态实体先验，用于无外部数据时验证本地 XRD 与材料消歧；`data/` 中的完整
运行资产会优先覆盖内置基线。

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
| `data/runtime/security.env` | `api/dual` 模式 API Key 等运行凭据 | `scripts/init_api_key.py` 或受控密钥管理 | 否 |
| 系统安装的 `llama-server` / Ollama | 对话模型推理程序 | 由 llama.cpp 或 Ollama 单独安装 | 否 |

`models/` 只放权重和 checkpoint，不放推理程序。统一资产清单和存在性/大小/SHA-256 校验
以 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json) 为准：

| Profile | 用途 | 典型资产 |
| --- | --- | --- |
| `chat` | 文本规划与问答 | Qwen3-14B GGUF |
| `full_demo` | 完整视觉/图谱演示 | Qwen3-VL、Qwen2.5-VL、Axis/Legend YOLO、前景与实例模型 |
| `rag` | 可选 dense 检索与重排 | Qwen3-Embedding、BGE reranker |

```bash
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

`ok=true` 只表示清单中的路径、大小和已登记哈希通过，不代表 GPU 显存健康、许可证允许
再分发或模型精度。完整规则见[模型资产与发布说明](docs/MODEL_ASSETS_AND_RELEASE_CN.md)。

当前可复现边界：

| 层级 | 能否仅凭 Git clone 复现 | 说明 |
| --- | --- | --- |
| 源码、API、MCP 接口、确定性算法和降级行为 | 可以 | 安装依赖、复制 `config.json` 后可运行；缺模型时显式标记状态 |
| 对话模型行为 | 下载固定版本模型并运行推理程序 | `download_model_assets.py` 可从固定上游 revision 拉取；仓库不提交权重 |
| 完整视觉/曲线演示 | 需要公开上游模型、项目模型包、OCR/Plottracer 和外部源码 | 项目 checkpoint 从私有模型包取得；Axis/Legend 与官方 MatCurvs 权重需确认授权 |
| 权重级 bit-exact 复现 | 固定上游 revision 和项目模型包提交号后可以 | 需要核对 `SHA256SUMS`；部分目录型上游模型由 Hugging Face commit ID 保证内容一致性 |

### 下载模型资产

下载器把“公开上游模型”和“项目自有模型包”分开处理。公开上游模型直接按 manifest 中
的固定 commit 拉取；项目训练 checkpoint 从私有 Hugging Face 仓库
`qingzhouhh/Mat-AI-model-assets` 拉取，初始保持私有，完成许可证、来源和文件校验后才可
改为公开。下载器不会把缺失或未授权的资产伪装成可用状态。

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-model-download.txt

# 只预览将下载的资产
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile full_demo --dry-run --json

# 下载文本对话资产；统一使用 Hugging Face 令牌登录，不把令牌写进命令或仓库
hf auth login
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py --profile chat --json

# 完整演示：公开模型 + 私有项目模型包；<commit> 使用私有仓库已核验的提交号
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile full_demo \
  --release-repo qingzhouhh/Mat-AI-model-assets \
  --release-revision <commit> \
  --allow-missing \
  --json

# 离线校验或复制已经准备好的授权模型包
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile full_demo \
  --local-release-dir /path/to/release-package \
  --allow-missing --json
```

`--profile full_demo` 会明确报告尚不能下载的 Axis/Legend 权重；这些权重只有在确认
上游再分发许可后，才应加入独立本地发布目录。`--force` 只有在确认需要替换损坏文件
时才使用，下载内容会先写入临时目录，通过大小与已登记 SHA-256 校验后再替换目标。

## 使用方式

### 浏览器 Studio

Studio 负责文件选择与提交、进度展示、结果卡片和 Artifact 下载。长任务进入 SQLite 持久化队列；SSE 中断
时会切换为短轮询，不会把连接断开误判为任务失败。

### CLI

```bash
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" --answer-mode deterministic --show-trace

"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析这份图谱，提取曲线、峰值和可靠性" \
  --image /path/to/spectrum.png --answer-mode auto

"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取图表与曲线" \
  --pdf /path/to/paper.pdf --answer-mode auto
```

### REST + SSE

```bash
curl -sS http://127.0.0.1:8090/v1/uploads -F 'file=@/path/to/spectrum.png'

# 将文件提交接口返回的 path 填入 attachment_path
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "分析这份图谱，提取曲线、峰值和可靠性",
    "attachment_path": "upload_xxx.png",
    "session_id": "demo",
    "answer_mode": "auto"
  }'

# 使用返回的 job_id
curl -sS http://127.0.0.1:8090/v1/jobs/JOB_ID/result
curl -N http://127.0.0.1:8090/v1/jobs/JOB_ID/events
```

`api` 或 `dual` 的 `8091` 入口需要 `Authorization: Bearer $MATERIAL_AGENT_API_KEY` 或
`X-API-Key`。完整接口和鉴权见[操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## Codex 接入

### 方式 A：把 7 个 MCP Server 加载到 Codex

Codex 负责规划和回答，Mat-AI 提供 41 个工具：

```bash
mkdir -p .codex
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --no-auth --output .codex/config.toml

codex
```

生成的 `.codex/config.toml` 包含 7 个 `[mcp_servers.<name>]` 段，指向
`http://127.0.0.1:8103/mcp` 到 `8109/mcp`。在仓库根目录启动 Codex 后，它会读取项目级
配置并发现工具。鉴权模式使用环境变量传令牌，不把真实值写进 TOML：

```bash
export MATERIAL_AGENT_MCP_TOKEN='<same-as-api-key>'
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --token-env MATERIAL_AGENT_MCP_TOKEN \
  --output .codex/config.toml
```

在 Codex 中验证：

```text
请列出当前可见的 MCP Server 和工具，确认是否为 7 个 Server、41 个工具。
然后调用 parse_composition_tool 计算 SiO2，只报告工具实际返回的 status、
elements、atom_fractions、mass_fractions 和 molar_mass_g_mol。
```

### 方式 B：从 Codex 调用完整 Mat-AI Agent

当前仓库没有把完整 Agent 暴露为 MCP 的 Server。若要让 Codex 使用 Mat-AI 自己的路由、
Job、Worker、Trace 和复核链，可在 Codex 中通过终端调用 REST，或新增一个把 `ask_mat_ai`
转发到 `POST /v1/chat` 的薄 MCP bridge。

```text
POST /v1/uploads                    文件提交入口（接口名保持不变）
POST /v1/chat                       提交完整 Agent 任务
POST /v1/tools/run                  显式调用单个 Tool
POST /v1/papers/process             提交论文 PDF 工作流
GET  /v1/jobs/{id}                  查询任务状态和结果
GET  /v1/jobs/{id}/events           SSE 事件流
GET  /v1/artifacts/{id}/download    下载产物
```

### 配置文件怎么区分

| 文件 | 作用 |
| --- | --- |
| `.codex/config.toml` | Codex 的 MCP 客户端配置；不是 Mat-AI 服务端配置，不提交真实令牌 |
| `AGENTS.md` | 代码 Agent 的行为约束：优先工具、保留 provenance、不得伪造数值或泄露密钥 |
| `SKILLS.md` | 六类任务的触发条件、推荐工具顺序、硬边界和代码落点 |
| `config.json` | Mat-AI 服务端的模型地址、数据目录、工具和服务参数；不进入 Git |
| `*.jsonl` | 训练数据、批任务清单或日志格式；不是 Codex/MCP 的配置文件 |

## MatCurvs：补丁、生产链路与资产边界

| 层 | 位置 | 进入 Git | 职责 |
| --- | --- | --- | --- |
| 上游源码 | `matcurvs_repo/`（外部 checkout） | 否 | 上游 MatCurvs/MatDeplot 代码；用于完整链路和实验对照 |
| 生产适配 | `matcurvs_patch/` | 是 | 坐标修正、领域先验、证据排序、Plottracer 适配、降级规则和补丁 |
| Agent/MCP 接口 | `mcp_servers/matcurvs_tool.py` | 是 | 包装 6 个工具，统一坐标空间、置信度、overlay 和 artifact |

`matcurvs` 是面向调用者的工具入口，`matcurvs_patch` 是它依赖的生产适配层。公开上游是
code-only，论文使用的完整 checkpoint 和 raw40k 数据未随源码公开，因此当前
`official_hybrid_enabled=false`，不能把替代链路数字宣称为官方 checkpoint 复现。

![MatCurvs 官方链路与当前生产链路对比](docs/assets/matcurvs_official_vs_production.svg)

完整补丁、生产增强、固定口径收益和未进入生产链路的负结果见
[MatCurvs 补丁、优化、收益与遗留问题](docs/MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)。

## 可信性与产物

典型结果同时保留 `status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、
`review_required`、`provenance`、Trace 和 Artifact。`confidence` / rule-quality score 是规则
或模型自检分，不是统计意义上的“正确概率”。

```text
pixel / normalized_manual   只能做形状、候选峰或相对比较
x_real_y_pixel              x 轴已恢复真实物理量，y 仍是像素或相对值
real / x_real_y_real        才允许进入要求双物理轴的定量计算
```

峰高不等于峰面积；XPS 价态面积比需要背景、峰形和灵敏度约束；渲染图不能替代 Rietveld
原始输出；Raman `I_D/I_G` 必须说明峰高比还是面积比及窗口；没有频率轴的 EIS 图不能做
电路拟合。常见产物包括 `extraction.json`、CSV、XLSX、`curve_overlay.png` 和
`paper_bundle.zip`，详细字段见[材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)与
[Provenance 与资产边界](docs/PROVENANCE.md)。

## 项目结构

```text
Mat-AI/
├─ agent/                    # API、Worker、Agent Core、路由、契约、存储与分析器
├─ mcp_servers/              # 7 个 MCP Server 和 41 个工具实现
├─ matcurvs_patch/           # 生产适配、规则、模型定义和上游 diff
├─ web/                      # Studio、Chat、工具实验室与前端资源
├─ deploy/                   # 注册表、Compose、Dockerfile、依赖和模型资产 manifest
├─ scripts/                  # 启动、验收、索引、训练/评测和发布检查
├─ docs/                     # 架构、契约、运维和发布文档
├─ AGENTS.md                 # 代码 Agent 协作约束
├─ SKILLS.md                 # 任务→工具映射、Skill 边界和调用说明
├─ CONTRIBUTING.md           # 开发、测试和扩展 Tool 的流程
├─ CHANGELOG.md              # 面向使用者的变更记录
├─ config.example.json       # 可移植配置模板
├─ SECURITY.md               # 安全与漏洞报告说明
└─ THIRD_PARTY_NOTICES.md    # 第三方软件、模型与数据边界
```

不应进入 Git：`config.json`、`.env*`、`security.env`、`data/`、`models/`、`training_runs/`、
`eval/`、`outputs/`、`blobs/`、`dist/`、`matcurvs_repo/`、`.codex/`、`.claude/`、私有历史
记录，以及 `*.gguf`、`*.safetensors`、`*.onnx`、`*.pt`、`*.pth`、`*.ckpt`、`*.pem`、`*.key`。

`scripts/` 当前保留 46 个脚本，按“日常启动 / 验收安全 / 常驻服务 / 文献索引 / 受保护训练 /
回归门禁”分类，见 [`scripts/README.md`](scripts/README.md)。

## 已知限制

1. **重合、相切、交叉和长遮挡曲线**仍可能产生身份歧义；自动 K、图例绑定和端点范围需要复核。
2. **y 轴常为像素坐标**，很多输出只能是 `x_real_y_pixel`，不能报告绝对强度、面积或元素含量。
3. **PDF 复杂子图、跨栏 Figure、扫描件**仍可能出现 panel 切分或 caption 绑定错误。
4. **本地文献是静态快照**；在线检索只在明确调用时发生，通用模型知识必须与本地证据分开标注。
5. **官方 MatCurvs 权重缺失**，当前替代链路的数字不能宣称为官方 checkpoint 结果。
6. **GPU 显存完整性必须单独验证**。探针失败时视觉能力应降级，不能把进程存活当作硬件健康。
7. **项目模型包仍需固定提交号并确认许可证**；公开上游模型已固定 revision，目录型模型以 Hugging Face 提交内容作为一致性边界。
8. **`deploy/docker-compose.yml` 是迁移骨架**，不是完整视觉资产的单命令交付包。

## 依赖与开发环境

| 文件 | 用途 |
| --- | --- |
| `deploy/requirements-api.txt` | API 最小依赖 |
| `deploy/requirements-core.txt` | 确定性分析、文档解析和材料科学依赖 |
| `deploy/requirements-vision.txt` | PyTorch、Transformers 和视觉分割依赖 |
| `deploy/requirements-agent.txt` | 组合 API、核心和视觉依赖，用于完整 Agent |
| `deploy/requirements-dev.txt` | 完整 Agent 加 `pytest`，用于开发和 CI |
| `deploy/requirements-model-download.txt` | 可选的 Hugging Face 模型资产下载客户端 |

依赖设置了主版本上限以减少跨大版本漂移；当前还不是哈希锁定文件。部署级完全复现可在
目标平台安装后生成并审计自己的约束文件。贡献流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-dev.txt
"$MATERIAL_AGENT_PYTHON" -m compileall -q agent mcp_servers matcurvs_patch scripts

# 缺少外部 MatCurvs 源码时，可选 matdeplot 集成测试会显式 skip
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py

"$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
"$MATERIAL_AGENT_PYTHON" scripts/scan_secrets.py \
  README.md AGENTS.md SKILLS.md CONTRIBUTING.md CHANGELOG.md \
  agent mcp_servers matcurvs_patch scripts deploy docs web \
  --exclude 'agent/tests/*' --fail-on-findings
```

## 文档导航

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

## 安全与许可

不要提交凭据、私有数据、模型权重或用户私有文件。发现疑似泄露时，应立即在对应平台吊销
并轮换；仅删除文件或写入 `.gitignore` 不能使已泄露密钥失效。漏洞报告方式见
[SECURITY.md](SECURITY.md)。

项目源码采用 [Apache License 2.0](LICENSE)。第三方代码、预训练模型、数据库、论文图表和
数据集保留各自许可证与引用要求，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
