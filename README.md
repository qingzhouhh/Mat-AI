# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)

Mat-AI 是一个面向材料科研的多模态 Agent 工作台，用来分析图谱、论文 PDF 和材料计算任务，并把每一步证据、限制和可下载产物保留下来。

它覆盖材料问答、XRD/Raman/XPS/EIS/电化学/UV-Vis/显微图分析、PDF 图表与曲线提取、CIF 与材料性质计算、Materials Project 查询、本地文献检索和实验记录。核心原则是：

> **确定性工具优先，模型按需参与；结果必须带来源、坐标空间、置信度、能力边界和复核状态。**

Mat-AI 不把“调用一次大模型”当作科研分析。公式、数据库、文件解析或视觉追踪能完成的步骤优先交给确定性工具；模型用于任务规划、语义判断和结果组织；证据不足时明确返回 `degraded`、`needs_review` 或 `insufficient_input`。

**快速导航：** [能做什么](#能做什么) · [接入方式](#选择接入方式) · [系统架构](#系统架构) · [本地部署](#快速开始) · [安装目录](#01-安装目录总表) · [Codex 接入](#codex-接入) · [MCP 工具](#7-个-mcp-server--41-个工具) · [操作指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)

## 能做什么

| 方向 | 能力 |
| --- | --- |
| 对话与材料问答 | 本地文献检索、实体校验、证据引用、通用知识回答和明确的知识边界 |
| 图谱分析 | 图型识别；提取曲线、候选峰、单位与可靠性；输出 JSON、CSV、XLSX 和 overlay |
| PDF 工作流 | 正文解析、Figure/panel 定位、曲线提取、中英结构化摘要、配方草稿和 ZIP 结果包 |
| 曲线计算 | XRD 峰位/d-spacing/Scherrer、Raman D/G、XPS 分峰、EIS 几何指标、GCD/CV/UV-Vis 指标 |
| 材料数据与计算 | 化学式/电荷/单位校验、pymatgen/ASE 晶体计算、本地 CIF/XRD、可选 Materials Project |
| 实验记录 | SQLite ELN、人工审批、复核队列、artifact hash 和追溯信息 |
| 平台能力 | REST/SSE、SQLite 持久化任务、4 类资源 Worker、7 个 MCP Server、41 个工具 |

## 选择接入方式

| 你想怎么用 | 推荐入口 | 是否经过 Mat-AI 自己的 Agent 与任务队列 | 说明 |
| --- | --- | --- | --- |
| 浏览器体验完整工作台 | Studio / Chat / 工具实验室 | 是 | 上传、进度、结果卡片和产物下载最方便 |
| 本机脚本或自动化 | CLI / Python / REST | 是 | 可复用完整 Agent、SQLite Job、Worker、Trace 和 Artifact |
| 让 Codex 直接调用材料工具 | Codex + MCP | 否 | Codex 自己负责规划和回答，Mat-AI 暴露 7 个 MCP Server / 41 个工具 |
| 让 Codex 调用完整 Mat-AI Agent | Codex 通过终端调用 REST，或增加薄 MCP bridge | 是 | 当前仓库没有“完整 Agent MCP Server”；最直接的是调用 `/v1/chat` |

关键区别：**加载 MCP 配置给 Codex，是让 Codex 使用 Mat-AI 的工具层；不是在 Codex 内启动 Mat-AI 的完整 Agent。** 如果要复用 Mat-AI 的路由、任务队列、Worker、Trace 和复核链，请调用 REST/CLI，或为 `/v1/chat` 增加一个薄的 MCP 转发器。

## 系统架构

![Mat-AI 分层架构图](docs/assets/architecture.svg)

### 两条调用路径

```text
完整 Agent 路径
Studio / CLI / REST
  -> FastAPI（鉴权、上传、REST、SSE）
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

两条路径共用同一份 `deploy/mcp_registry.json` 和同一批工具实现，不复制科学计算逻辑。区别在于编排者是谁：完整 Agent 路径由 Mat-AI 的 Agent Core 规划和管理任务；MCP 直连路径由 Codex 自己规划和调用工具。

### Agent、Workflow、Tool、MCP、Skill、Artifact、Trace

| 概念 | 在 Mat-AI 中的职责 | 位置示例 |
| --- | --- | --- |
| Agent | 理解请求、选择路径、调用工具、组织有证据的答案 | `agent/core.py`、`agent/request_router.py` |
| Workflow | 固定顺序的可复用多步骤流程，例如 PDF → Figure → panel → 曲线 → 分析 | `agent/paper_processor.py`、`mcp_servers/document_tool.py` |
| Tool | 可单独调用、可校验输入的原子能力 | `mcp_servers/`、`matcurvs_patch/` |
| MCP Server | 用统一协议暴露一组 Tool 的服务边界 | `deploy/mcp_registry.json`、端口 `8103-8109` |
| Skill | 面向某类任务的路由策略、先验规则、提示模板和操作说明；不等同于计算结果 | `agent/request_router.py`、分析器先验、提示模板 |
| Artifact | 可下载的结果文件及其来源，例如 JSON、CSV、XLSX、PNG、ZIP | `agent/artifacts.py`、`data/artifacts/` |
| Trace | 记录工具、参数、状态、耗时、错误、重试和证据 | `agent/trace_store.py` |

`Skill` 不是绕过工具直接生成数值的权限。它可以描述何时走确定性快路径、何时需要模型、怎样验证结果；真正的数值仍由 Tool 产生。

### 从一次请求看组件如何串联

下面是一次图谱、PDF 或材料问答请求在 Mat-AI 内的主链路。Codex 直接调用 MCP 工具时会从“Tool Registry → MCP”这一段开始，由 Codex 自己完成规划。

```text
1. 调用模型服务（可选）
   llama-server / Ollama 只提供文本规划、知识归纳或视觉判断；
   它们不是任务调度器，也不会绕开 Job、Worker 或证据契约。

2. 进入 API
   Studio、Chat、CLI、REST 或自动化脚本调用 FastAPI；
   上传文件先写入用户目录，任务以 Job 形式提交。

3. 快速分流与 durable job
   request_router.py 只看问题、附件后缀和 answer_mode，给出资源类队列提示；
   SQLite Job Store 保存 queued/running/needs_review/succeeded/failed/cancelled 状态、
   幂等键、尝试次数、心跳、取消和事件。

4. 资源 Worker 领取任务
   cpu/model/vision/gpu 四类 Worker 各领取匹配队列；
   Worker 负责租约、超时、重试、取消以及最终 Trace/Artifact 登记。

5. Agent Core 与 Skill 策略
   Agent Core 做权威路由；Skill 体现为确定性快路径、领域先验和提示约束，
   只决定“何时用哪个工具”，不直接生成物理数值。

6. Tool Registry 与 MCP
   Tool Registry 从 deploy/mcp_registry.json 懒加载 41 个工具；
   默认优先调用常驻 Streamable HTTP MCP，失败时按部署策略回退到进程内工具。

7. 工具执行与统一契约
   工具调用 pymatgen/ASE、Pint、PDF 解析器、OCR、Plottracer、视觉模型或本地数据；
   返回统一 ToolEnvelope，携带 status、coordinate_space、unit、confidence、
   caveat、review_required 和 provenance。

8. 结果落盘与展示
   Trace、Review 和 Artifact 先落盘；前端通过 SSE 接收 status/result/done，
   SSE 断开时回退到 GET /v1/jobs/{id} 轮询，任务真实性以 SQLite 为准。
```

这里最容易混淆的是 **Skill 与 Tool**：Skill 是“如何选择、约束和解释”，Tool 才是“真正计算或读取”的执行单元。仓库没有单独的 Skill 插件市场；Codex 侧也不需要额外 `.jsonl` 或 `.codex/skills/` 才能加载本项目 MCP 工具。完整映射见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md#66-skill-在本仓库中的实际落点)。

## 模块与逻辑

| 模块 | 是什么 | 主要逻辑 |
| --- | --- | --- |
| `agent/api.py` | FastAPI 服务入口 | 上传、鉴权、REST/SSE、Job 提交、Artifact 下载和 readiness |
| `agent/request_router.py` | 资源路由 | 不打开附件、不调用模型；按后缀、公式和问题语义给出 `cpu/model/vision` 队列提示 |
| `agent/job_store.py` | 持久化任务存储 | SQLite 状态机、幂等、重试、心跳、stale lease、取消和事件记录 |
| `agent/worker.py` | 资源 Worker | 按 `cpu/model/vision/gpu` 领取任务并执行 Agent、Tool、PDF、曲线或维护任务 |
| `agent/agent_service.py` | 常驻 Agent 执行进程 | 复用已加载的 Agent 与工具环境，减少进程重复启动 |
| `agent/core.py` | Agent 编排核心 | 有界 ReAct：规划 → 工具选择 → 调用 → 证据校验 → 带限制作答 |
| `agent/tool_registry.py` | 工具注册与懒加载 | 从注册表读取 41 个工具，支持 HTTP MCP 优先和进程内回退 |
| `agent/contracts.py`、`agent/tool_contracts.py` | 统一契约 | 坐标空间、单位、置信度、状态、错误、超时、重试和 provenance |
| `agent/chart_analyzer.py`、`agent/analyzers/` | 图型分析 | 图型判定、XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/显微图确定性分析 |
| `agent/paper_processor.py` | PDF 工作流 | 正文、Figure/panel、图表曲线、摘要和结果包 |
| `agent/artifacts.py` | 产物存储 | 内容寻址、SHA-256、用户隔离、下载和配额 |
| `agent/trace_store.py`、`agent/review_store.py` | 追溯与复核 | 工具调用轨迹、复核队列和人工决策 |
| `mcp_servers/` | 7 个 MCP Server | 把同一批工具通过 stdio 和 Streamable HTTP 暴露给 Agent 或 Codex |
| `matcurvs_patch/` | 曲线提取生产链路 | 坐标修正、Plottracer/视觉追踪、自动 K、轴标定、降级与上游补丁 |
| `web/` | 浏览器界面 | Studio、Chat、工具实验室、主题、进度和任务流脚本 |
| `deploy/` | 部署与资产契约 | MCP 注册表、Compose、Dockerfile、依赖和模型资产 manifest |
| `scripts/` | 启动与运维入口 | 启停服务、验收、索引、模型校验、训练/评测和安全检查 |

完整操作步骤、模块间调用顺序和排障方法见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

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

完整工具名、输入参数、超时、重试和只读属性以 [`deploy/mcp_registry.json`](deploy/mcp_registry.json) 为准；面向使用者的逐工具说明见 [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)。

## 快速开始

### 0. 全新 clone 后还需要准备什么

`git clone` 只得到源码、配置模板、资产清单、依赖清单、文档和验证脚本。模型权重、OCR 环境、运行数据不随 Git 分发；安装时请以仓库根目录为基准放到下面这些位置。

#### 0.1 安装目录总表

| 路径 | 放什么 | 准备方式 | 进入 Git |
| --- | --- | --- | --- |
| `.venv/` | 主 Agent、API、Worker、7 个 MCP Server 的 Python 3.12+ 环境 | 在仓库根目录创建并安装 `deploy/requirements-api.txt`、`deploy/requirements-agent.txt` | 否 |
| `.venv-paddle/` | PaddleOCR/PP-OCRv5 的隔离 Python 环境 | Python 3.12 创建；见“2.1” | 否 |
| `.venv-plottracer/` | Plottracer 与 RapidOCR 的隔离 Python 环境 | Linux + Python 3.14 创建；见“2.2” | 否 |
| `models/` | 对话 GGUF、视觉 VLM、Axis/Legend 权重、项目 checkpoint | 从 Hugging Face、授权模型包、Release 或对象存储下载；见 0.2 | 否 |
| `training_runs/` | 可选的原始训练目录与 checkpoint 回退路径 | 只有取得项目训练归档时才需要；运行配置优先使用 `models/` | 否 |
| `data/cache/paddlex/` | PaddleOCR `PP-OCRv5_server_det/rec` 推理缓存 | 首次 OCR 可联网下载，离线节点提前拷贝 | 否 |
| `data/literature/`、`data/index.json`、`data/semantic_index_qwen3_0.6b/` | 本地静态语料、BM25 索引和可选 dense 索引 | 放入真实语料后运行索引脚本；空库不会被伪造 | 否 |
| `data/` 其余目录 | 上传文件、输出、artifact、SQLite Job/ELN/Review、日志、socket 与 PID | 服务运行时创建 | 否 |
| `matcurvs_repo/` | 可选的外部 MatCurvs/MatDeplot 上游源码 checkout | `git clone` 后固定提交；轻量链路缺失时显式降级 | 否 |
| `config.json` | 本机的模型地址、资源路径、工具参数 | `cp config.example.json config.json` 后按本机修改 | 否 |
| `data/runtime/security.env` | `api/dual` 模式 API Key 等运行凭据 | `scripts/init_api_key.py` 或其他受控密钥管理生成 | 否 |
| 系统安装的 `llama-server` 或 `ollama` | 对话模型推理程序；由外部安装，不放进 `models/` | llama.cpp 构建或 Ollama 安装；`config.json` 只填服务 URL | 否 |

`llama-server` 和 Ollama 本身是外部程序，不是仓库文件。`models/` 只保存模型权重、配置和 checkpoint；不要把可执行程序复制进去。

#### 0.2 对话、视觉、OCR 与曲线资产装到哪里

| 能力 | 本地安装位置 | 用途与来源 | 缺失时的行为 |
| --- | --- | --- | --- |
| 文本对话与规划（`llama-server`） | `models/Qwen3-14B-Q4_K_M.gguf` | 从 `Qwen/Qwen3-14B-GGUF` 获取，由 `llama-server` 在 `127.0.0.1:8080` 加载 | `chat` 不可用；页面、确定性工具和 MCP 仍可运行 |
| 文本对话（Ollama 方案） | Ollama 自己的模型库；不在仓库 `models/` | `ollama pull qwen3:14b`；`config.json` 指向 `127.0.0.1:11434` | 同上 |
| 视觉模型 | `models/Qwen3-VL-4B-Instruct/`、`models/Qwen2.5-VL-7B-Instruct/` | Hugging Face 目录型权重；用于 K 选择、panel 分类和视觉判断 | 对应视觉阶段标记 `degraded`/`unavailable` |
| PaddleOCR | 环境 `.venv-paddle/`；模型缓存 `data/cache/paddlex/` | PP-OCRv5 `server_det` / `server_rec`；由 PaddleOCR 管理下载或离线预置 | OCR 标定不可用或回退到已登记的 RapidOCR/规则链路 |
| Plottracer + RapidOCR | 环境 `.venv-plottracer/`；CLI `.venv-plottracer/bin/plottracer` | `pip install "plottracer[ocr]==0.2.0"`；常驻服务使用 `.venv-plottracer/bin/python` | Plottracer 阶段跳过，尝试轻量/OpenCV 降级 |
| Axis / Legend YOLO | `models/axisLine.pt`（或 `axis_yolo11_best.pt`）、`models/legend.pt`（或 `legend_yolo11_best.pt`） | 上游 MatCurvs checkpoint；`config.json` 中路径必须指向实际文件 | 使用绘图区/OCR/图例颜色回退，不宣称官方链路 |
| 项目 foreground / instance | `models/mask2foremer_l1_q12_d3_h256_best.pt`、`models/instance_router_best.pt`（也接受 `training_runs/` 下的原始训练路径） | 本项目训练的替代 checkpoint；需受控模型包 | 跳过对应分支，保留基线与显式 `caveat` |
| 小型项目排序模型 | `data/models/evidence_fusion_ranker_v3.json`、`data/models/curve_connection_scorer_v1.json` | 可选的小型线性模型；来自本项目模型包 | 使用内置确定性权重和 `data/` 下的固定规则 |
| 可选 RAG 模型 | `models/Qwen3-Embedding-0.6B/`、`models/BAAI-bge-reranker-v2-m3/` | dense 检索与重排；未启用时仍可用 BM25 | 检索显示 `bm25_only`，不伪装 dense/rerank 已加载 |

所有资产的存在性、大小和已登记 SHA-256 以 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json) 为准。`ok=true` 只表示资产检查通过，不代表 GPU 显存健康、许可证允许再分发或模型推理准确率。

#### 0.3 当前可复现到什么程度

| 层级 | 能否仅凭 Git clone 复现 | 说明 |
| --- | --- | --- |
| 源码、API、MCP 接口、确定性算法和降级行为 | 可以 | 安装主 Python 依赖、复制 `config.json` 后可运行；缺模型时按契约返回显式状态 |
| 对话模型行为 | 需要模型权重与推理程序 | 当前 manifest 中部分公开模型的 `revision` 仍为 `unrecorded-local-snapshot`，未固定所有上游提交和校验和 |
| 完整视觉/曲线演示 | 还需要授权模型包、OCR/Plottracer 环境和外部源码 | 公开仓库不包含训练 checkpoint、官方 MatCurvs 完整权重或 raw40k 数据 |
| 权重级 bit-exact 复现 | 当前不承诺 | 需要补齐固定模型 revision、文件 SHA-256、训练来源和授权模型包后再声明 |

不要为了“让检查通过”创建空的 `data/index.json` 或伪造模型文件；这些文件代表真实资产，缺失时系统会显式返回 `unavailable`、`degraded` 或 `partial`。

| 使用目标 | clone 后还要准备 | 推荐启动方式 | 怎样判断可用 |
| --- | --- | --- | --- |
| 页面、REST、确定性和 MCP 工具 | Python 3.12+ 主环境、`config.json` | 开启降级模式 | 页面与 7 个 MCP Server 可访问；没有模型或视觉资产的部分显示 `unavailable` |
| 文本 Agent / Chat | 主环境 + 一个可用的对话模型服务；使用 `llama-server` 时再准备 `models/Qwen3-14B-Q4_K_M.gguf` | 有视觉缺口时继续开启降级模式 | `/ready` 的 `capabilities.chat=ok`，且 `/v1/chat` 可完成一次真实问答 |
| 完整图谱/曲线视觉链路 | 对话模型 + `full_demo` 资产 + OCR 环境 + Plottracer 环境 + `matcurvs_repo/` | GPU 探针通过后正常启动 | 查询 `/ready` 与 `/v1/diagnostics/readiness`；相关模型、OCR、Plottracer、视觉 Worker 均就绪 |
| 完整部署 `ready=true` | 以上能力 + 真实本地文献/索引及配置中的全部路径 | 正常启动并做完整检查 | `/ready.ready=true`，完整检查脚本返回成功 |
| 本地文献检索 / RAG | `data/literature/`、`data/index.json`；启用 dense 检索时再准备 `rag` 模型和语义索引 | 正常启动 | 文献工具能引用真实本地片段；空库会明确提示没有本地证据 |
| 外部 Materials Project / 在线文献 | 对应 API Key 或服务凭据；当前 RAG 在线检索按工具显式调用 | 写入本机 `config.json` 或 `security.env` | 对应工具实际成功返回来源和状态 |

如果机器没有 Python 3.14，可以继续使用文本 Agent 和降级曲线链路，但不能把 Plottracer 标记为已就绪。可通过 `MATERIAL_AGENT_PADDLE_PYTHON` 和 `MATERIAL_AGENT_PLOTTRACER_PYTHON` 指向其他已准备好的隔离环境。

### 1. 准备主 Python 环境

要求 Python 3.12+。模型权重不进入 Git；缺少时服务仍可启动，但对应对话或视觉能力会显式标记为 `unavailable` 或 `degraded`。完整对话和视觉演示需要配置相应的本地模型。

```bash
git clone https://github.com/qingzhouhh/Mat-AI.git
cd Mat-AI

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r deploy/requirements-api.txt -r deploy/requirements-agent.txt

cp config.example.json config.json
chmod 600 config.json
export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"
```

`config.json` 保存部署机本机配置，不进入 Git。公开模板使用项目相对路径；机器相关设置优先用环境变量覆盖。

### 2. 准备完整视觉链路所需的隔离环境（可选）

只有需要完整 OCR 轴标定和 Plottracer 曲线提取时才执行本节。只使用文本 Agent、确定性材料工具或轻量降级曲线链路时可以跳过。

#### 2.1 PaddleOCR 隔离环境

下面是当前 Linux CPU 部署验证过的组合；使用 GPU Paddle 或其他兼容版本时，保留相同的环境路径和导入接口即可。

```bash
python3.12 -m venv .venv-paddle
.venv-paddle/bin/python -m pip install --upgrade pip
.venv-paddle/bin/python -m pip install \
  paddlepaddle==3.2.1 \
  paddleocr==3.8.0 \
  opencv-contrib-python==4.10.0.84 \
  numpy==2.3.5
```

PaddleOCR 首次启动 PP-OCRv5 时可能需要下载推理模型到 `data/cache/paddlex/`；离线部署应提前把该缓存准备好。

#### 2.2 Plottracer 隔离环境

Plottracer OS 环境要求 Linux，当前版本要求 Python 3.14。`ocr` extra 会安装自动读轴所需的 RapidOCR 和 ONNX Runtime。

```bash
python3.14 -m venv .venv-plottracer
.venv-plottracer/bin/python -m pip install --upgrade pip
.venv-plottracer/bin/python -m pip install "plottracer[ocr]==0.2.0"
```

安装完成后，隔离环境中的解释器和 CLI 分别是 `.venv-plottracer/bin/python` 与 `.venv-plottracer/bin/plottracer`。`config.example.json` 的 `plottracer_bin` 指向后者；常驻服务由 `local_stack.sh` 使用前者的解释器启动。

#### 2.3 外部 MatCurvs 源码

`matcurvs_patch/` 是本项目的生产适配层，不包含完整上游源码。准备外部 checkout 并固定到已验证提交：

```bash
git clone https://github.com/yinliang420/matcurvs.git matcurvs_repo
git -C matcurvs_repo checkout ee46694a364c769cc604b2dfaf0858319d91dee0
```

#### 2.4 模型权重与 checkpoint

按 0.2 节的安装位置放置对话、视觉、OCR 和曲线模型，并让 `config.json` 指向实际存在的文件或目录。统一清单是 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json)：公开预训练模型需要建立固定 revision 的下载记录；上游 MatCurvs checkpoint 和项目训练 checkpoint 需要从已授权的 Release、对象存储或私有模型包获取。仓库不提供这些权重，也不能仅凭源码声称复现官方精度；当前未固定全部 revision 和哈希，因此不承诺 bit-exact 权重复现。

### 3. 启动本地对话模型

`scripts/local_stack.sh` 负责 API、Worker、MCP、OCR 和 Plottracer，**不会自动安装或启动对话模型服务**。`llama-server` 来自单独安装的 llama.cpp，Ollama 也需要单独安装；完整 Agent 必须在 `config.json` 的 `ollama.base_url` 对应地址先启动其中一个模型服务。

#### 方案 A：`llama-server`（默认配置）

在一个单独终端启动，GPU 节点在确认显存健康后加上 `-ngl 99`；CPU 节点去掉它。

```bash
llama-server \
  -m /path/to/Qwen3-14B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -b 1024 -ub 512 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 --temp 0.6 --top-p 0.95 --top-k 20

curl -fsS http://127.0.0.1:8080/health
```

默认 `config.json` 已使用 `backend: "llama-server"` 和 `base_url: "http://127.0.0.1:8080"`。

#### 方案 B：Ollama

```bash
ollama serve
ollama pull qwen3:14b
```

然后把 `config.json` 的 `ollama.backend` 改为 `"ollama"`，`base_url` 改为 `"http://127.0.0.1:11434"`，`model` 改为 `"qwen3:14b"`，再检查：

```bash
curl -fsS http://127.0.0.1:11434/api/tags
```

#### 方案 C：vLLM（当前未内置为后端）

当前 `agent/llm_provider.py` 和 `agent/ollama.py` 正式识别并验证的后端是 `llama-server` 与 `ollama`。vLLM 没有独立 backend，不能把 `config.json` 的 `ollama.backend` 直接写成 `vllm`；当前代码会按“unsupported LLM backend”拒绝。

如果部署环境已经提供 vLLM 的 OpenAI-compatible 服务，仍需先完成并验证一项适配工作：增加 `vllm` backend（或通过已测试的兼容网关映射到现有 OpenAI-compatible 路径），逐一核对 `/health`、`/v1/models`、`/v1/chat/completions`、`max_tokens`、`repeat_penalty` 等参数以及 readiness 探测。完成真实服务回归前，不应把 vLLM 写成“开箱即用”或宣称其已验证。

### 4. 检查模型资产

使用 `llama-server` 时先验证文本模型；使用 Ollama 时直接检查 Ollama 服务。完整视觉演示还需要并检查 `full_demo` 资产：

```bash
# llama-server 文本模型
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile chat --json

# 完整视觉/曲线演示资产
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

# 可选 RAG 模型；缺失时不阻止基础功能
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

模型缺失或哈希不符时，对应能力会标记为 `unavailable` 或 `degraded`，不会假装已经加载。`ok=true` 只说明清单中的路径、大小和可选 SHA-256 通过，不代表 GPU 显存健康或模型精度。`--allow-missing` 可让“可选资产全缺失”的检查退出码为 `0`，但 JSON 中仍保留 `ok=false` 与 `missing`，表示该能力走降级而不是已就绪。资产规则见 [模型资产与发布说明](docs/MODEL_ASSETS_AND_RELEASE_CN.md)。

### 5. 启动本地服务栈

没有完整 OCR、Plottracer 或视觉资产时，使用降级模式启动。它适合页面、REST、确定性工具、文本 Agent 和不依赖视觉模型的功能：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
./scripts/local_stack.sh status
```

最小或降级模式下，`status` 可能显示 `partial` 并返回非零；这表示部分模型/视觉能力没有就绪，不等于进程没有启动。完整演示应看到 `ready`。

完整 GPU 演示节点，先确认显存完整性，再启动：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json
./scripts/local_stack.sh start local
```

显存完整性检查失败时，不要继续加载视觉模型；保持 `CUDA_VISIBLE_DEVICES=''` 或更换健康节点。服务进程存活不等于 GPU 可安全推理。

准备本地文献时，把真实语料放入 `data/literature/` 后构建稀疏索引；需要 dense 检索时，再按配置准备 embedding/reranker 模型并构建语义索引：

```bash
mkdir -p data/literature
"$MATERIAL_AGENT_PYTHON" scripts/build_index.py
"$MATERIAL_AGENT_PYTHON" scripts/build_semantic_index.py
```

没有本地文献时不需要创建空索引：正文和确定性工具仍可使用，文献检索会报告未找到本地证据，完整部署 readiness 也会指出缺少 `index_file`。

### 6. 打开页面并验收

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

基础验收（页面、服务栈和 MCP 工具）：

```bash
curl -fsS http://127.0.0.1:8090/ready
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
./scripts/local_stack.sh check-http
./scripts/local_stack.sh check-stdio
```

完整部署验收在补齐模型、OCR、Plottracer、本地索引和全部配置路径后再执行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

不同状态要分开判断：

| 状态 | 含义 |
| --- | --- |
| 页面或 `/health` 可访问 | 服务进程已启动；不代表模型和视觉能力已就绪 |
| `status` 返回 `partial` | 进程存在，但缺少模型、OCR、Plottracer、视觉资产或本地索引 |
| `/ready` 中 `capabilities.chat=ok` | 文本模型服务可用；即使视觉仍是 `unavailable`，文本 Agent 也可以工作 |
| `/ready` 中 `capabilities.vision=degraded` | 视觉资产缺失或 GPU 完整性失败，不能把它当作完整视觉推理 |
| `/ready.ready=true` | 完整部署检查通过：核心路径、模型、视觉和 MCP 均满足当前配置 |

预期：7 个 MCP Server 可初始化，共发现 41 个工具；完整部署应看到 `/ready.ready=true` 和 `check_agent_readiness.py` 成功。降级模式主要用于核心工具与文本链路排障，不应离开明确的能力限制去宣称完整视觉演示已就绪。

### 部署模式与鉴权

| 模式 | `8090` | `8091` | 适用场景 |
| --- | --- | --- | --- |
| `local` | 仅回环、免鉴权 | 不启动 | 本机开发、CLI、同机 Codex |
| `api` | 强制鉴权 | 不启动 | 单一受控入口 |
| `dual` | 仅回环、免鉴权 | 强制鉴权 | 本机体验 + 外部受控访问 |

`dual` 模式先生成随机 Key，再启动：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/init_api_key.py
./scripts/local_stack.sh start dual
```

生成内容位于 `data/runtime/security.env`，已被 `.gitignore` 排除。外部访问应经过 `api/dual` 模式、反向代理或受控隧道，不要把 `8103-8109` 的 MCP 端口直接暴露到公网。

## 使用方式

### 浏览器 Studio

Studio 负责上传、任务进度、结果卡片和 Artifact 下载。长任务通过 SQLite 持久化队列执行；SSE 中断时会切换为短轮询，不会把连接断开误判为任务失败。

### CLI

```bash
# 化学式与材料计算
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic \
  --show-trace

# 上传图谱分析
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析上传的图谱，提取曲线、峰值和可靠性" \
  --image /path/to/spectrum.png \
  --answer-mode auto

# PDF 分析
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取图表与曲线" \
  --pdf /path/to/paper.pdf \
  --answer-mode auto
```

CLI 会创建完整 Agent，并检查配置中的模型服务是否就绪。

### REST + SSE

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

上传图谱后分析：

```bash
curl -sS http://127.0.0.1:8090/v1/uploads \
  -F 'file=@/path/to/spectrum.png'

# 将上传响应中的 path 填入 attachment_path
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "分析上传的图谱，提取曲线、峰值和可靠性",
    "attachment_path": "upload_xxx.png",
    "session_id": "demo",
    "answer_mode": "auto"
  }'
```

常用接口：

```text
POST /v1/uploads                   上传图片、PDF 或 CSV/JSON 到用户目录
POST /v1/chat                      提交完整 Agent 任务
POST /v1/tools/run                 显式调用单个工具
POST /v1/papers/process            提交论文 PDF 工作流
GET  /v1/jobs/{id}                 查询任务状态和结果
GET  /v1/jobs/{id}/events          SSE 事件流
GET  /v1/artifacts/{id}/download   下载产物
```

`api` 或 `dual` 的 `8091` 入口需要在请求中携带：

```bash
-H "Authorization: Bearer $MATERIAL_AGENT_API_KEY"
```

## Codex 接入

Codex 有两种不同的接法，选择哪种取决于你要复用“工具”还是“完整 Agent”。

### 方式 A：把 7 个 MCP Server 加载到 Codex

这是最直接的项目级接入方式。Codex 负责规划，Mat-AI 提供 41 个工具：

```bash
mkdir -p .codex
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 \
  --no-auth \
  --output .codex/config.toml

codex
```

生成的 `.codex/config.toml` 包含 7 个 `[mcp_servers.<name>]` 段，每段指向 `http://127.0.0.1:8103/mcp` 到 `8109/mcp`。在仓库根目录启动 Codex 后，它会读取项目级配置并发现工具。

如果服务运行在 `api` 模式，用环境变量传令牌，不要把真实令牌写进 TOML：

```bash
export MATERIAL_AGENT_MCP_TOKEN='<same-as-api-key>'
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 \
  --token-env MATERIAL_AGENT_MCP_TOKEN \
  --output .codex/config.toml
```

验证提示词示例：

```text
请列出当前可见的 MCP Server 和工具，确认是否为 7 个 Server、41 个工具。
然后调用 parse_composition_tool 计算 SiO2，并报告 status、elements、
atom_fractions、mass_fractions 和 molar_mass_g_mol。
```

Codex 加载这项配置前应确认：

1. 已启动对话模型服务，且 `config.json` 的 `ollama.base_url` 和 `model` 与之匹配。
2. 已运行 `./scripts/local_stack.sh start local` 或 `dual`，并且 `check_mcp_stack.py` 能看到 7 个 Server、41 个工具。
3. 在仓库根目录启动 Codex；`.codex/config.toml` 是项目级配置，不需要改成 `.jsonl`，也不需要把真实令牌写进 TOML。

### 方式 B：从 Codex 调用完整 Mat-AI Agent

当前仓库没有一个把完整 Agent 暴露为 MCP 的 Server。若要让 Codex 使用 Mat-AI 自己的路由、Job、Worker、Trace 和复核链，有两种做法：

1. 在 Codex 中通过终端运行 `curl` 或 Python 调用 `POST /v1/chat`；
2. 增加一个薄 MCP bridge，把 `ask_mat_ai` 工具转发到 `POST /v1/chat`，再轮询 `GET /v1/jobs/{id}` 或读取 SSE。

方式 1 的最小调用。先上传待分析文件，再把响应中的 `path` 填入 `/v1/chat`：

```bash
curl -sS http://127.0.0.1:8090/v1/uploads \
  -F 'file=@/path/to/sample.png'
```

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

然后使用响应中的 `job_id` 查询结果：

```bash
curl -sS http://127.0.0.1:8090/v1/jobs/JOB_ID/result
curl -N http://127.0.0.1:8090/v1/jobs/JOB_ID/events
```

这条路径会进入完整 Worker 与持久化队列。不要把“Codex 能调用 MCP 工具”误解为“Codex 已加载完整 Mat-AI Agent 的任务系统”；只有把 `ask_mat_ai` 这样的薄 bridge 注册到 Codex 后，它才会以 MCP 工具的形式进入完整 Agent。

### 配置文件怎么区分

| 文件 | 作用 |
| --- | --- |
| `.codex/config.toml` | Codex 的 MCP 客户端配置，声明 7 个 Server 的地址和可选令牌环境变量 |
| `AGENTS.md` | 项目级行为约束：优先使用工具、保留 provenance、不得伪造数值或泄露密钥 |
| `*.jsonl` | 训练数据、批任务清单或日志格式，不是 Codex/MCP 的配置文件 |
| `config.json` | Mat-AI 服务端业务配置：模型地址、数据目录、工具和服务参数 |

其他支持 MCP 的客户端也可以使用 `docs/mcp-config.example.toml` 中的 stdio 模板，或直接填写 Streamable HTTP 地址。

## 可信性与产物

典型结果同时保留：

- `status`：`ok`、`degraded`、`insufficient_input`、`not_trained` 等；
- `coordinate_space`：坐标是否为真实物理量；
- `confidence` / rule-quality score：规则或模型自检分，不是“正确概率”；
- `warnings`、`caveat`、`review_required`：能力边界和人工复核原因；
- `provenance`、trace、artifact：来源、调用链和可下载文件。

```text
pixel / normalized_manual   只能做形状、候选峰或相对比较
x_real_y_pixel              x 轴已恢复真实物理量，y 仍是像素或相对值
real / x_real_y_real        才允许进入要求双物理轴的定量计算
```

峰高不等于峰面积；XPS 价态面积比需要背景、峰形和灵敏度约束；图谱不能替代 Rietveld 原始输出；Raman `I_D/I_G` 必须说明峰高比还是面积比及其基线和窗口；没有频率轴的 EIS 图不能做电路拟合。

### 常见产物

| 产物 | 内容 |
| --- | --- |
| `extraction.json` | 图型、曲线、坐标空间、置信度、峰位、限制、provenance 和 artifact 索引 |
| `job_output.csv`、逐曲线 CSV | 点集、峰位或结构化分析表 |
| `job_output.xlsx`、逐曲线 XLSX | 适合人工复核和进一步的表格分析 |
| `curve_overlay.png`、`job_output.png` | 曲线追踪 overlay 或其他可视化摘要 |
| `paper_bundle.zip` | 论文卡片、Markdown、JSON、图表产物和下载清单 |

## 模型资产与发布

Git 仓库只保存模型加载代码、配置模板、资产清单和验证脚本。模型权重、训练 checkpoint、训练数据、论文、上传文件、SQLite 数据库和评测缓存都不进入 Git。

模型的准确放置目录、OCR 隔离环境和外部推理程序的区别见 [0.1 安装目录总表](#01-安装目录总表) 与 [0.2 模型资产表](#02-对话视觉ocr-与曲线资产装到哪里)。统一清单是 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json)，包含三个资产分组：

| Profile | 用途 | 典型资产 |
| --- | --- | --- |
| `chat` | 文本规划与问答 | Qwen3-14B GGUF |
| `full_demo` | 完整视觉/图谱演示 | Qwen3-VL、Qwen2.5-VL、Axis/Legend YOLO、前景与实例模型 |
| `rag` | 可选 dense 检索与重排 | Qwen3-Embedding、BGE reranker |

Profile 是资产分组，不是准确率档位。模型缺失、大小不符或哈希不符时，相关能力必须标记为 `unavailable` 或 `degraded`。

```bash
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

复现口径必须分清：

| 层级 | 当前状态 |
| --- | --- |
| 源码、API、MCP、确定性工具和降级契约 | 可从当前 Git 仓库复现 |
| 对话/视觉模型推理 | 需要使用者自行提供模型权重和推理服务 |
| 权重级相同推理结果 | 当前不承诺：manifest 中部分公开模型仍为 `unrecorded-local-snapshot`，未固定所有 revision 与 SHA-256 |
| 完整视觉资产包 | 需要另行获取有授权的项目 checkpoint 和上游 MatCurvs checkpoint；不进入主 Git |

推荐发布方式：公开预训练模型从 Hugging Face 固定 commit/revision 下载并记录校验和；项目 checkpoint 放私有对象存储或版本化 Release 包，并附 `SHA256SUMS`、来源、许可证和降级说明。项目自身的 Apache-2.0 许可证不覆盖第三方权重、论文图片或受限 checkpoint。详细规则见 [模型资产与发布说明](docs/MODEL_ASSETS_AND_RELEASE_CN.md)。

## MatCurvs：设计、补丁、收益与资产边界

### MatCurvs 当前怎么做

MatCurvs 在本项目中不是单个模型，而是三层曲线提取栈。公开仓库只分发项目自己的生产适配层，避免把外部源码副本和受限权重混进主仓库：

| 层 | 位置 | 是否进入 Git | 职责 |
| --- | --- | --- | --- |
| 上游源码 | `matcurvs_repo/`（外部 checkout） | 否 | 上游 MatCurvs/MatDeplot 代码；用于完整上游链路和实验对照 |
| 生产适配 | `matcurvs_patch/` | 是 | 坐标/半像素修正、图型与表征先验、证据排序、Plottracer 适配、降级规则和上游补丁 |
| Agent/MCP 接口 | `mcp_servers/matcurvs_tool.py` | 是 | 把适配层包装成 6 个工具，统一输入输出、坐标空间、置信度、overlay 和 artifact |

完整上游链路可在仓库根目录准备独立 checkout，并固定到已验证的提交：

```bash
git clone https://github.com/yinliang420/matcurvs.git matcurvs_repo
git -C matcurvs_repo checkout ee46694a364c769cc604b2dfaf0858319d91dee0
```

只使用项目轻量/降级曲线链路时，上游 checkout 缺失也会显式降级，不会假装完整上游能力已经就绪。完整复现时再把 `matcurvs.repo_dir`、`models_dir`、OCR 隔离环境和 Plottracer 二进制配置到实际路径。上游 MatCurvs 代码是 MIT License，但论文使用的完整 checkpoint 和 raw40k 数据未随 code-only 仓库公开，因此当前 `official_hybrid_enabled=false`，不能宣称复现官方 `45.8%`。

运行时调用关系如下：

```text
Agent / Codex MCP
  -> mcp_servers/matcurvs_tool.py（6 个工具与降级链）
  -> matcurvs_patch（生产规则、坐标修正、证据排序、Plottracer/OCR 适配）
  -> matcurvs_repo（可选外部上游源码）+ 本地模型/Plottracer/OpenCV
  -> 统一 ToolEnvelope + JSON/CSV/XLSX/overlay artifact
```

因此，`matcurvs` 和 `matcurvs_patch` 不是两套并列的曲线算法：前者是面向调用者的业务/MCP 工具入口，后者是它依赖的生产适配与规则层；两者共同包住外部上游实现。不要把上游源码复制进 `matcurvs_patch/`，也不要把实验性负结果模块默认打开。

一次正常请求会按以下顺序选择能力：

```text
输入校验与图型先验
  -> 绘图区、轴线和图例定位（Axis/Legend YOLO、OCR、传统视觉）
  -> K/曲线数候选（缓存、视觉模型、颜色/图例信号）
  -> 候选轨迹（Plottracer、轻量引擎、OpenCV；必要时前景/实例模型）
  -> 坐标回映与双 OCR 轴标定
  -> 证据融合、图例角色绑定、峰检测、物理单位门禁
  -> status / coordinate_space / confidence / warnings / review_required / artifact
```

任何一层缺模型或服务失败时，工具按登记规则回退，并保留真实状态；不会把轻量算法伪装成官方 MatCurvs checkpoint 输出。

### 为什么没有把完整视觉资产放进 Git

当前仓库是 **code + manifest + rules + verification** 发布方式，完整视觉资产有意不随 Git 分发：

1. **模型与源码分离**：`models/`、`training_runs/`、`matcurvs_repo/` 和所有 `*.pt/*.pth/*.gguf` 由 `.gitignore` 排除，避免权重进入源码历史和无限膨胀仓库。
2. **上游本身是 code-only**：公开的 `yinliang420/matcurvs` 仓库没有提供论文使用的完整 checkpoint 和 raw40k 数据，manifest 的 `not_bundled` 明确登记了 `mask2foremer_q12_d3_h256_best.pt` 与 `subfigure_yolo11x_best.pt`。
3. **许可证与训练来源未核清**：上游代码是 MIT，不代表模型权重可再分发；项目训练 checkpoint 的数据谱系和再分发权限也需要单独确认。
4. **必须版本化发布**：完整资产应走独立模型包/对象存储/Hugging Face Release，附带固定 revision、文件清单、`SHA256SUMS`、许可证、依赖版本和降级说明。

因此当前公开仓库可以复现适配层、轻量/OpenCV 降级链路、工具接口和评测口径，但不能独立提供“上游论文完整视觉演示”，也不能声称复现官方 `45.8%`。完整视觉演示应由维护者发布一个受限 `matcurvs-visual-assets-vX` 模型包，再由 `deploy/model_assets.manifest.json` 登记并在 `config.json` 中指向；不要用 `git add -f` 把权重塞回主仓库。

### 对上游仓库的实际补丁

| 补丁 | 修改内容 | 原因 | 已验证结果 |
| --- | --- | --- | --- |
| `trainer_metrics_history.patch` | checkpoint 保存后校验标准化后的历史指标行 | 原逻辑调用行标准化函数后丢弃返回值，重载 checkpoint 时可能误报历史不一致 | `best.pt`、`last.pt` 可通过严格校验；不直接提升曲线精度 |
| `trainer_amp_stability.patch` | CUDA AMP 增加 `GradScaler`、梯度裁剪和安全 step | warm-start 后 objectness/mask logits 可能变为 NaN | 训练后 logits 保持有限；属于训练稳定性修复，不等于精度提升 |

### 进入生产链路的项目能力

| 修改或能力 | 解决的问题 | 固定口径下的观察收益 |
| --- | --- | --- |
| raster/origin 坐标修正 | bottom-left 与 top-left 索引、半像素偏移造成系统误差 | 验证集 LR@0.5：`38.50% -> 45.75%` |
| 绘图区与刻度救援 | 自动轴定位漏检，局部 OCR 可恢复图框 | 恢复 `29/29` 个面板；混合链 LR@0.5：`39.81% -> 41.33%` |
| adaptive graph trace | 固定 KMeans 对重合、交叉轨迹不稳定 | 固定验证集：`26.67% -> 30.74%` |
| ink-support router | 少量候选切换降低错误实例轨迹 | panel LR@0.5：`48.17% -> 49.28%`；curve-weighted：`53.69% -> 54.19%` |
| 双 OCR 标定选择 | 单一 OCR 只恢复到部分刻度 | x-real `20/20`；full-real `3/20`，y 轴仍需复核 |
| 常驻 OCR/Plottracer | 每请求重复加载模型，首次响应慢 | 减少重复初始化和进程间资源竞争 |

这些数字来自不同的固定集合、K 策略和坐标口径，不能直接横向相加，也不能外推到任意论文图。评测细节见 [MatCurvs 补丁、优化与遗留问题](docs/MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)。

### 未进入生产链路的负结果

| 负结果 | 原因 |
| --- | --- |
| `crossing_repair` | 在估计交叉点交换尾段，只在局部样例有效，固定 Hold 子集未形成稳定收益 |
| `trajectory_repair` | 缺口线性补点和平滑容易制造图里不存在的假结构，且指标回退 |
| `centerline_tracer` | 多组中心线路径/实例分配方案未超过锁定基线 |

这些模块没有随公开仓库分发。报告实验结果时必须同时说明数据、K 策略、缓存状态、checkpoint 和坐标口径。

## 已知限制

1. **重合、相切、交叉和长遮挡曲线**仍可能产生身份歧义；自动 K、图例绑定和端点范围需要复核。
2. **y 轴常为像素坐标**，因此很多输出只能是 `x_real_y_pixel`，不能报告绝对强度、面积或元素含量。
3. **PDF 复杂子图、跨栏 Figure、扫描件**仍可能出现 panel 切分或 caption 绑定错误。
4. **本地文献是静态快照**。实时检索只有在用户明确调用在线来源时才发生；通用模型知识必须与本地证据分开标注。
5. **官方 MatCurvs 权重缺失**，当前替代链路的数字不能宣称为官方 checkpoint 结果。
6. **GPU 显存完整性必须单独验证**。探针失败时视觉模型应降级，不能把进程存活当作硬件健康。
7. **公开模型的 revision 与校验和尚未全部固定**。当前仓库可复现代码与契约，不能保证不同时间下载的模型产生 bit-exact 输出。
8. **`deploy/docker-compose.yml` 是迁移骨架**，不是完整视觉资产的单命令交付包；本地完整演示以 `scripts/local_stack.sh` 与独立模型包为准。

## 项目结构

```text
Mat-AI/
├─ agent/                    # API、Worker、Agent Core、路由、契约、存储与分析器
├─ mcp_servers/              # 7 个 MCP Server 和 41 个工具实现
├─ matcurvs_patch/           # 生产适配、规则、模型定义和上游 diff
├─ web/                      # Studio、Chat、工具实验室与前端资源
├─ deploy/                   # MCP 注册表、Compose、Dockerfile、模型资产 manifest
├─ scripts/                  # 启动、验收、索引、训练/评测与发布检查
├─ docs/                     # 可公开的架构、契约、运维和发布文档
├─ docs/assets/              # README 使用的架构图
├─ AGENTS.md                 # 通用代码 Agent 在本仓库的协作约束
├─ config.example.json       # 可移植配置模板
├─ SECURITY.md               # 安全与漏洞报告说明
└─ THIRD_PARTY_NOTICES.md    # 第三方软件、模型与数据边界
```

不应进入 Git：

```text
config.json, .env*, security.env
data/, models/, training_runs/, eval/, outputs/, blobs/, dist/
matcurvs_repo/, .codex/, .claude/, 私有历史记录
*.gguf, *.safetensors, *.onnx, *.pt, *.pth, *.ckpt, *.pem, *.key
```

`scripts/` 当前保留 46 个脚本，按“日常启动 / 验收安全 / 常驻服务 / 文献索引 / 受保护训练 / 回归门禁”分类，见 [`scripts/README.md`](scripts/README.md)。普通使用者只需要启动、验收和少量 CLI 脚本。

## 开发与验证

```bash
# clone-safe 冒烟测试（模型未安装时验证 not_trained 降级）
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py

# 完整部署时，要求真实模型文件存在
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py --require-models

# 语法检查
"$MATERIAL_AGENT_PYTHON" -m compileall -q agent mcp_servers matcurvs_patch scripts

# 核心契约
"$MATERIAL_AGENT_PYTHON" -m pytest -q \
  agent/tests/test_release_security.py \
  agent/tests/test_model_asset_manifest.py \
  agent/tests/test_tool_contracts.py \
  agent/tests/test_worker_contracts.py

# 发布安全
"$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
"$MATERIAL_AGENT_PYTHON" scripts/scan_secrets.py \
  README.md AGENTS.md agent mcp_servers matcurvs_patch scripts deploy docs web \
  --exclude 'agent/tests/*' \
  --fail-on-findings
```

完整测试与 Harness 验收见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)，工具输入输出契约见 [材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)。

## 文档导航

- [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)
- [系统架构](docs/ARCHITECTURE.md)
- [Agent 系统设计](docs/AGENT_SYSTEM_DESIGN.md)
- [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)
- [材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)
- [工具契约、策略与追踪](docs/TOOL_CONTRACTS_AND_TRACING.md)
- [Chart family 数据输出](docs/CHART_FAMILY_DATA_OUTPUTS.md)
- [曲线置信度](docs/CURVE_CONFIDENCE.md)
- [Provenance 与资产边界](docs/PROVENANCE.md)
- [XRD 预测范围](docs/XRD_PREDICTION_SCOPE.md)
- [MatCurvs 补丁、优化与负结果](docs/MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)
- [模型资产与发布](docs/MODEL_ASSETS_AND_RELEASE_CN.md)
- [常驻 OCR 服务](docs/PERSISTENT_OCR_SERVICE.md)
- [常驻 Plottracer 服务](docs/PERSISTENT_PLOTTRACER_SERVICE.md)
- [`scripts/` 脚本说明](scripts/README.md)

## 安全与许可

不要提交凭据、私有数据、模型权重或用户上传文件。发现疑似泄露时，应立即在对应平台吊销并轮换；仅删除文件或写入 `.gitignore` 不能使已泄露密钥失效。漏洞报告方式见 [SECURITY.md](SECURITY.md)。

项目源码采用 [Apache License 2.0](LICENSE)。第三方代码、预训练模型、数据库、论文图表和数据集保留各自许可证与引用要求，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
