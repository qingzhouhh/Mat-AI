# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)
[![Servers](https://img.shields.io/badge/MCP%20servers-7-047857.svg)](deploy/mcp_registry.json)
[![Tools](https://img.shields.io/badge/tools-44-c2410c.svg)](docs/AGENT_TOOL_REGISTRY.md)

Mat-AI 是面向材料科研的多模态分析与证据管理 Agent 工作台，提供 Studio 网页、命令行、REST/SSE API 和 Codex/MCP 接入。系统把确定性工具、模型服务、文献/材料数据和任务追踪组织在同一条可审计链路中。

> **设计原则**：能计算的任务直接调用确定性工具；需要理解的任务再交给模型。结果保留输入、来源、单位、坐标空间、降级状态、Trace 和人工复核边界。

![Mat-AI 系统架构](docs/assets/architecture.svg)

如当前 Markdown 预览器未显示内嵌 SVG，可直接打开 [系统架构原图](docs/assets/architecture.svg)。

**快速导航**：[当前状态](#当前状态) · [主要能力](#主要能力) · [系统架构](#系统架构) · [快速开始](#快速开始) · [文档](#文档)

## 当前状态

- 工具层：7 个 MCP Server、44 个工具，覆盖文献、材料数据、结构、计算、曲线和 ELN。
- 交付状态：`demo_ready_with_restrictions`；正式发布仍为 `release_ready=false`，没有生产切换授权。
- Agent Memory：隔离 SQLite/FTS5 opt-in 初版，默认关闭；召回标记为 `context_only`，不属于工具 Evidence。
- 文献检索：BM25、Dense 与 Reranker 可用；Dense 索引已完成治理级校验和原子切换，加载异常仍会显式降级到 BM25。
- BandGap：保留成分级历史 RF 基线；结构模型、训练授权和独立 Holdout 尚未通过准入。
- 主要阻断与能力边界见 [当前未关闭问题](docs/CURRENT_OPEN_ISSUES.md) 和 [已知限制](docs/KNOWN_LIMITATIONS.md)。

## 主要能力

| 任务域 | 输入 → 输出 | 主要能力 |
| --- | --- | --- |
| 材料查询 | 化学式、`mp-id` 或筛选条件 → 组成、性质、来源和单位 | 化学式解析、电荷/化学计量检查、Materials Project 查询与对比 |
| 晶体结构与 XRD | 化学式、已验证 CIF 或峰位 → 组成、理想谱、候选物相匹配 | 结构构建、XRD 模拟、已验证本地相位候选筛查 |
| 图谱与曲线 | 图像或已校准 CSV → 图型、曲线、峰、坐标空间和质量状态 | 图表识别、曲线追踪、峰位/FWHM/Raman/EIS 计算及降级输出 |
| 文献与 PDF | 问题、PDF 或批次 → 概览、Figure/panel、可定位证据与产物 | 本地/在线文献检索、PDF 解析、论文与图表工作流 |
| 模型预测 | 受支持输入 → 预测值、适用性和模型元数据 | BandGap Guard、输入拒绝、模型执行与科学有效性分离 |
| 批处理与交付 | 多文件或 ZIP → 逐项状态、Manifest、Artifact | Job 队列、SSE 进度、Trace、人工复核和汇总包 |
| 实验记录 | 实验记录或审批 → 可查询记录与审核状态 | ELN 查询、记录和人工审批 |

详细能力、调用样例和边界见 [Studio 与命令行统一演示手册](docs/STUDIO_AND_CLI_DEMO_GUIDE.md) 与 [可验证题目](docs/DEMO_VALIDATION_CASES.md)。

## 系统架构

```text
Studio / CLI / REST / Codex-MCP
              │
              ▼
Single Agent Orchestrator ── Job / Trace / Review / Artifact / Memory
              │
              ▼
7 个 MCP Server / 44 个工具 ── 确定性计算、模型、OCR/Plottracer、材料与文献数据
```

网页与 REST 走完整任务队列；CLI 在进程内运行 Agent；Codex/MCP 由外部 Harness 规划并直接调用工具。三者复用同一批工具和返回约定。

`local`、`api`、`dual` 是同一套 `agent.api:app` 的运行 profile，不是三套业务实现。差异仅在监听地址、鉴权、身份过滤和限流；`dual` 模式会校验入口间的源码、配置和 OpenAPI 指纹。完整分层、检索门禁和降级边界见 [系统架构](docs/ARCHITECTURE.md)，示意图见 [系统架构 SVG](docs/assets/architecture.svg)，接入说明见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## 快速开始

### 1. 安装基础环境

需要 Git 和 Python 3.12+。纯确定性工具无需 GPU；开放问答需要 `llama-server` 或 Ollama；完整视觉和 PDF 链路建议使用 CUDA GPU，并按需准备 PaddleOCR、Plottracer 和 PDF 解析组件。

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

仓库不含 `.venv/`、模型权重、索引、`data/` 和 `config.json`；轻量公开样例位于 [examples/sample_data](examples/sample_data/README.md)。

### 2. 准备模型

模型分为公开上游模型和项目模型；版本与 SHA-256 由 [deploy/model_assets.manifest.json](deploy/model_assets.manifest.json) 固定。按用途选择 profile：

| Profile | 内容 | 适用场景 |
| --- | --- | --- |
| `chat` | 文本模型 | 文本 Agent 与规划 |
| `full_demo` | 文本、视觉和全部项目模型 | 完整图谱与 PDF 链路 |
| `project_models` | 项目模型 | 只补项目资产 |
| `rag` | Embedding 与 reranker | 可选 dense 文献检索 |
| `all` | Manifest 内全部模型 | 完整本地环境 |

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-model-download.txt
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py --profile chat --json
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py --profile chat --verify-hash --json
```

模型来源、本地位置、独立运行组件和缺失时的降级行为见 [模型与运行组件](docs/MODEL_ASSETS_CN.md)。

### 3. 启动服务

`config.example.json` 已包含 `llama_server` 配置。将 `llama-server` 加入 `PATH`，或通过 `config.json` / `MATERIAL_AGENT_LLAMA_BIN` 指定路径；也可改用 Ollama。

```bash
./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

服务栈包含 API、Worker、7 个 MCP Server、常驻 OCR/Plottracer 和对话模型监督器。只验证 API 与确定性工具时可显式降级启动：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

| 模式 | `8090` | `8091` | 用途 |
| --- | --- | --- | --- |
| `local` | 仅本机、免鉴权 | 不启动 | 本机 Studio、CLI、同机 Codex |
| `api` | 强制鉴权 | 不启动 | 单一受控 API |
| `dual` | 仅本机、免鉴权 | 强制鉴权 | 本地体验 + 外部受控入口 |

### 4. 打开入口

```text
http://127.0.0.1:8090/studio      综合工作台
http://127.0.0.1:8090/chat        对话与文件分析
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

### 5. 命令行与 MCP

```bash
# 确定性材料计算
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic --json

# 图谱分析
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析这份图谱，提取曲线、峰值和可靠性。" \
  --image examples/sample_data/02_xrd_pattern.png --answer-mode auto --json
```

生成项目级 Codex MCP 配置：

```bash
mkdir -p .codex
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --no-auth --output .codex/config.toml
```

MCP 配置只连接工具，不会把 Codex 切换为 Mat-AI 的完整任务队列。Job、SSE、Review 和持久化 Artifact 请通过 REST `/v1/chat` 或 `/v1/tools/run` 使用。

## 结果与可靠性

- `confidence` 和质量分是规则/模型自检分，不是统计正确概率。
- `pixel`、`normalized_manual`、`x_real_y_pixel`、`real` 等坐标空间必须原样保留；像素坐标不能直接用于需要真实双物理轴的定量公式。
- Rwp/GOF、相含量等精修指标不能从渲染图可靠反算；理想 XRD 和候选物相匹配也不等于最终物相鉴定。
- 本地文献是静态快照；未调用在线工具时不得声称实时最新。
- 模型、OCR、Plottracer、GPU 或外部数据缺失时，工具应返回 `degraded`、`blocked` 或 `needs_review`，不能静默替换结果。
- 写操作默认不自动重放；连接中断时以 Job 存储状态为准，不以浏览器进度事件猜测执行结果。

字段与协议见 [材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)、[曲线置信度](docs/CURVE_CONFIDENCE.md)、[不同图型输出](docs/CHART_FAMILY_DATA_OUTPUTS.md) 和 [降级、重试与通信](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

## 验收与测试

```bash
./scripts/local_stack.sh check-http
./scripts/local_stack.sh diagnose --json
curl -fsS http://127.0.0.1:8090/ready
"$MATERIAL_AGENT_PYTHON" -m compileall -q agent mcp_servers matcurvs_patch materials_data_service scripts
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py
"$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
```

工具完整性还应检查 7 个 MCP Server、44 个工具；缺少模型、GPU 或隔离数据时，验收脚本必须如实报告未就绪，而不是跳过门禁。

## 文档

完整导航见 [docs/README.md](docs/README.md)。常用入口：

| 目的 | 文档 |
| --- | --- |
| 快速部署和运行 | [部署与启动](docs/DEPLOYMENT.md)、[操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md) |
| 体验与验证全部入口 | [Studio 与 CLI 手册](docs/STUDIO_AND_CLI_DEMO_GUIDE.md)、[可验证题目](docs/DEMO_VALIDATION_CASES.md) |
| 理解架构与工具 | [系统架构](docs/ARCHITECTURE.md)、[Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)、[工具契约与 Trace](docs/TOOL_CONTRACTS_AND_TRACING.md) |
| Memory 与 Agent 边界 | [Agent Memory 架构](docs/AGENT_MEMORY_ARCHITECTURE.md)、[Agent 工作流](docs/AGENT_WORKFLOW.md) |
| 模型、数据与许可 | [模型与运行组件](docs/MODEL_ASSETS_CN.md)、[数据治理](docs/DATA_GOVERNANCE_CN.md)、[BandGap RF 适用范围](docs/BANDGAP_RF_APPLICABILITY.md) |
| 冻结审计与发布证据 | [审计归档索引](docs/AUDIT_ARCHIVE_INDEX.md)、[发布流程](docs/RELEASE_PROCESS.md) |
| 开发与安全 | [贡献指南](CONTRIBUTING.md)、[Agent 约束](AGENTS.md)、[安全策略](SECURITY.md) |

## 安全与许可

`config.json`、`security.env`、API Key、模型权重、训练数据、用户论文、运行数据库、缓存和本机演示草稿不得提交到 Git。发现凭据泄露时，应先吊销并轮换。项目源码采用 Apache License 2.0；第三方代码、模型、数据和论文的许可要求见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
