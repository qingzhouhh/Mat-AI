# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)

Mat-AI 是面向材料科研的多模态分析 Agent 工作台，提供网页版 Studio、命令行工具、REST/SSE API 和 Codex/MCP 接入。它面向图谱与实验曲线分析、论文 PDF 处理、材料结构计算、Materials Project 查询、本地文献检索和实验记录复核。

项目采用“确定性工具优先、模型按需参与”的方式：公式、数据库、文件解析和曲线追踪由可验证工具执行；对话模型负责理解任务、选择工具和组织答案。结果保留 `status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`provenance` 和 `review_required` 等字段。模型或数据不完整时，系统显式返回 `degraded`、`partial`、`unavailable` 或 `insufficient_input`。

## 交互示例

下面的问题可以直接粘贴到 Studio、`/chat`、命令行或 REST `/v1/chat`。带文件的问题先在页面或请求中提供对应附件；纯文本计算、数据库查询和峰位匹配会保留参数、来源与适用边界。

| 可以直接问 | 执行链路 | 返回重点 |
| --- | --- | --- |
| `分析上传的 XRD 图谱，提取曲线、峰值和可靠性。` | 图型识别 → 曲线追踪 → 候选峰与可靠性检查 | 曲线坐标、候选峰、坐标空间、限制和 CSV/XLSX/JSON 产物 |
| `输入实测 2θ 峰位：20.8°, 26.6°, 36.5°, 39.5°，筛查本地已验证 CIF 候选物相。` | `match_xrd_phases`，CPU 确定性链路 | 候选物相排序、峰位覆盖、本地库范围；明确不是最终物相鉴定 |
| `模拟 Fe3O4 的 XRD，明确使用 Materials Project。` | `discover_materials` → `predict_xrd_peaks(source="materials_project")`，CPU 确定性链路 | 自动选定并报告 `material_id`、e_hull 选择依据、理想 XRD 峰；注明使用 DFT 弛豫结构快照而非实验 CIF |
| `对比 mp-19017（Fe2O3）和 mp-19770（Fe3O4）的带隙与 e_hull。` | `compare_materials`，CPU 确定性链路 | 精确 mp-id、实际化学式、性质矩阵；括号中的化学式若与数据库不一致会显式核对 |
| `概述这篇 PDF，并提取有价值的图表与曲线。` | `process_paper` / PDF 图表工作流 | 论文概览、Figure/panel 定位、曲线提取、产物包与未完成项 |
| `XRD 峰位偏移有哪些常见原因？` | 本地文献检索与模型综合 | 带来源的机理说明；没有本地证据时明确标为通用知识，不伪装成文献结论 |

确定性请求会根据任务本身选择资源，而不是统一进入对话模型队列：公式解析、Materials Project 精确查询/对比、实测峰位匹配和已给出化学式或 `mp-id` 的 XRD 计算直接进入 CPU Worker；需要自由理解、开放式规划或文献综合的任务才进入模型队列。这样可以减少模型排队对确定性任务的影响，上游 Materials Project 网络延迟仍会如实反映在任务耗时中。所有队列最终复用同一套工具和结果契约。

## 主要能力

| 功能 | 说明 | 主要工具 / 入口 |
| --- | --- | --- |
| 图谱分析 | 图型识别、面板分类、曲线提取、曲线计数、峰位与相对强度分析、守恒和损耗检查 | `extract_curves`、`classify_chart_panel`、`analyze_xrd_image` |
| 实验曲线计算 | XRD、Raman、XPS、EIS、UV-Vis、显微图等按图型输出指标与能力边界 | `analyze_curve_file`、`materials-calc` |
| 论文与 PDF | 正文抽取、论文概览、Figure/panel 定位、曲线工作流和结果包 | `process_paper`、`process_pdf_chart_workflow` |
| 材料发现与性质对比 | Materials Project 单材料查询与条件筛选、多材料性质矩阵 | `discover_materials`、`compare_materials` |
| 结构与确定性计算 | 化学式解析、单位/电荷校验、晶体构建、理想粉末 XRD、相数据库匹配 | `parse_composition`、`validate_units`、`build_crystal` |
| 文献与证据 | 本地静态文献检索、可选在线开放文献检索、PDF 证据定位 | `search_literature`、`search_online_literature` |
| 实验记录与复核 | 实验记录、查询、修订与人工审批 | `record_experiment`、`record_approval`、`search_experiments` |

当前工具层提供 **7 个 MCP Server、41 个工具**；它们服务 6 类科研任务。Skill 是任务分类、工具顺序和证据边界，MCP Server 是独立进程和协议边界。详见 [SKILLS.md](SKILLS.md) 和 [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)。

## 系统架构

![Mat-AI 系统架构](docs/assets/architecture.svg)

系统有三条主要调用路径，共用同一批工具和结果契约：

```text
网页 / REST / SSE
  -> FastAPI -> SQLite Job -> Worker -> Agent Core -> Tool Registry
  -> 7 个 MCP Server / 41 个工具 -> 模型、科学计算库、OCR/Plottracer 与数据源
  -> Trace / Review / JSON、CSV、XLSX、PNG 等 Artifact

CLI / Python
  -> 进程内 MaterialsAgent -> Tool Registry -> 同一批工具与结果契约

Codex / 其他 MCP Harness
  -> Streamable HTTP 或 stdio -> 7 个 MCP Server
```

网页版和 REST 走完整任务队列；CLI 在进程内直接运行 Agent；Codex/MCP 由外部 Agent 规划并直接调用工具。架构和模块职责见 [系统架构说明](docs/ARCHITECTURE.md)。

### 本地与公开入口的一致性边界

`local` 与 `public` 不是两套 API 实现，而是同一运行时的两个暴露配置：

```text
local launcher  -> 8090 ─┐
                         ├─> 同一 agent.api:app
public launcher -> 8091 ─┘   -> 同一配置、请求校验、OpenAPI、Job DB
                              -> 同一 Worker、MCP 注册表和 Artifact 存储
```

两者必须保持一致：源码与网页资源、`config.json`、OpenAPI 路由契约、确定性计算、任务协议、错误 envelope 和产物路径。仅允许三项边界差异：监听地址、公开入口强制鉴权、基于身份的权限过滤及独立进程限流计数。两个入口统一由 `scripts/run_api.py` 启动，旧 `run_public_api.py` 只是兼容包装。

`/version.runtime_contract` 返回进程启动时计算的源码、配置和 OpenAPI 指纹。`dual` 模式在启动和 `status` 时自动运行 `scripts/check_api_consistency.py`，同时比较两个入口及当前工作区指纹；源码、契约、静态资源或确定性接口不一致会直接判定失败，防止两个入口停留在旧版本或只重启其中一个。

## 快速开始

### 1. 准备基础环境

需要 Git 和 Python 3.12+。只运行确定性工具时不需要 GPU；文本 Agent 需要 `llama-server` 或 Ollama；完整视觉与 PDF 图谱链路建议使用 CUDA GPU，并按需安装 PaddleOCR、Plottracer 和 PDF 解析后端。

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

`git clone` 不包含 `.venv/`、模型权重、索引、`data/` 或 `config.json`。仓库自带 4 个轻量样例，位于 [`examples/sample_data/`](examples/sample_data/README.md)。

### 2. 准备模型资产

模型准备分为“可下载模型”和“独立运行组件”两部分，具体任务、输入输出和降级行为见 [模型资产说明](docs/MODEL_ASSETS_CN.md)。

**公开上游模型**由 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json) 固定来源和 revision：

| 模型 | 上游仓库 | 本地位置 | 用途 |
| --- | --- | --- | --- |
| Qwen3-14B Q4_K_M | [Qwen/Qwen3-14B-GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF) | `models/Qwen3-14B-Q4_K_M.gguf` | 文本 Agent、规划与问答 |
| Qwen3-VL-4B-Instruct | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `models/Qwen3-VL-4B-Instruct/` | 面板分类与视觉复核 |
| Qwen2.5-VL-7B-Instruct | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | `models/Qwen2.5-VL-7B-Instruct/` | 曲线计数主模型 |
| Qwen3-Embedding-0.6B | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `models/Qwen3-Embedding-0.6B/` | 可选 dense 文献检索 |
| BGE reranker v2-m3 | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `models/BAAI-bge-reranker-v2-m3/` | 可选文献重排 |

安装下载依赖后，可按用途准备模型：

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-model-download.txt

# 文本模型、视觉模型和全部项目模型
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile full_demo --json
```

只运行文本 Agent 时改用 `--profile chat`；只补项目模型时使用 `--profile project_models`；可选检索模型使用 `--profile rag`。脚本按 manifest 中的固定 revision 下载，可在命令末尾加 `--dry-run` 先查看计划。

**项目模型文件**统一从以下 Hugging Face 页面获取，页面根目录直接列出文件：

```text
https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main
```

可以打开页面手动选择文件，也可以使用上面的脚本下载。文件在本地配置中的放置位置如下：

| 页面中的文件 | 本地位置 | 作用 |
| --- | --- | --- |
| `axisLine.pt` | `models/axisLine.pt` | 坐标轴与绘图区检测 |
| `legend.pt` | `models/legend.pt` | 图例区域检测 |
| `mask2foremer_l1_q12_d3_h256_best.pt` | `models/mask2foremer_l1_q12_d3_h256_best.pt` | 曲线墨迹前景分割 |
| `instance_router_best.pt` | `models/instance_router_best.pt` | 实例可分离性判断与候选路由 |
| `evidence_fusion_ranker_v3.json` | `data/models/evidence_fusion_ranker_v3.json` | 候选曲线证据融合排序 |
| `curve_connection_scorer_v1.json` | `data/models/curve_connection_scorer_v1.json` | 遮挡、跨列与重合区域的轨迹连接评分 |
| `band_gap_rf.pkl` | `models/band_gap_rf.pkl` | 按组成特征近似预测带隙 |
| `band_gap_meta.json` | `models/band_gap_meta.json` | 带隙模型的来源、特征与验证信息 |

安装后执行完整性检查：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json
```

只运行文本 Agent 时可先准备 `chat` profile；完整图谱与 PDF 链路还需要视觉模型、PaddleOCR、Plottracer 和项目模型文件。PaddleOCR 与 Plottracer 是独立运行组件，不放在 `models/`。

### 3. 启动对话模型

`local_stack.sh` 不会自动启动对话模型。使用 llama.cpp 的 `llama-server` 时，在单独终端运行：

```bash
export LLAMA_BIN="${LLAMA_BIN:-llama-server}"

"$LLAMA_BIN" \
  -m "$PWD/models/Qwen3-14B-Q4_K_M.gguf" \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -b 1024 -ub 512 -ngl 99 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 --temp 0.6 --top-p 0.95 --top-k 20
```

CPU 节点去掉 `-ngl 99`。也可以安装 Ollama，执行 `ollama pull qwen3:14b`，并把 `config.json` 中的 `ollama.backend` 改为 `ollama`、端口改为 `11434`。

检查模型服务：

```bash
curl -fsS http://127.0.0.1:8080/health
```

### 4. 启动 Mat-AI

```bash
./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

三种部署模式按入口和鉴权方式区分：

| 模式 | `8090` 入口 | `8091` 入口 | 适用场景 |
| --- | --- | --- | --- |
| `local` | 仅本机、免鉴权 | 不启动 | 本机页面、CLI 与同机 Codex |
| `api` | 强制鉴权 | 不启动 | 单一受控 API 入口 |
| `dual` | 仅本机、免鉴权 | 强制鉴权 | 本机页面体验 + 外部受控访问 |

服务栈包含 API、CPU/model/vision/GPU Worker、7 个 MCP Server、常驻 PaddleOCR 和 Plottracer。若当前环境只验证源码、API 和确定性工具，可以使用显式降级启动：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

降级启动时，`status` 或 `/ready` 会显示缺失能力；进程存活不等于视觉模型、OCR、Plottracer 或 GPU 已就绪。部署模式 `local`、`api`、`dual`、鉴权方式和外部访问见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

`dual` 模式下，`./scripts/local_stack.sh status` 会同时验证 8090/8091 的运行时指纹和接口契约。也可单独执行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_api_consistency.py --summary
```

### 5. 打开页面

```text
http://127.0.0.1:8090/studio      综合工作台
http://127.0.0.1:8090/chat        对话与文件分析
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

### 6. 命令行使用

```bash
# 确定性材料问答
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic --json

# 图谱分析
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析这份图谱，提取曲线、峰值和可靠性。" \
  --image examples/sample_data/02_xrd_pattern.png \
  --answer-mode auto --json

# PDF 分析
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取有价值的图表与曲线。" \
  --pdf /path/to/paper.pdf --answer-mode auto
```

不传 `--question` 时进入交互式会话。输入 `quit`、`exit` 或 `q` 退出。

### 7. 基础验收

```bash
./scripts/local_stack.sh check-http
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py
```

完整环境可继续执行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py --require-models
```

预期工具层为 7 个 MCP Server、41 个工具；缺少模型或隔离环境时，检查脚本会明确报告对应能力未就绪。

## 接入 Codex / MCP Harness

先生成项目级 MCP 配置：

```bash
mkdir -p .codex
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --no-auth --output .codex/config.toml
codex
```

生成的配置只包含 MCP 工具连接，不会自动把 Codex 切换为 Mat-AI 的完整任务队列。需要 Job、SSE、Review 和持久化产物时，通过 REST `/v1/chat` 调用完整 Agent；需要 `stdio` 或其他远程 MCP 接入时，参见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md) 和 [MCP 配置示例](docs/mcp-config.example.toml)。

| MCP Server | 默认端口 | 工具数 | 能力 |
| --- | ---: | ---: | --- |
| `materials-calc` | 8103 | 13 | 材料计算、单位/电荷校验、XRD、图像与曲线计算 |
| `materials-document` | 8104 | 10 | PDF 解析、Figure/panel、论文摘要和曲线工作流 |
| `matcurvs` | 8105 | 6 | 曲线提取、曲线计数和图型分类 |
| `materials-literature` | 8106 | 2 | 本地文献与显式在线文献检索 |
| `materials-property` | 8107 | 3 | 材料性质预测、Materials Project 查询/筛选和对比 |
| `materials-structure` | 8108 | 3 | 成分解析、材料解析和化学计量可行性检查 |
| `materials-eln` | 8109 | 4 | 实验记录、查询与人工审批 |

## 模型与数据目录

| 路径 | 内容 | 是否随 Git 提供 |
| --- | --- | --- |
| `models/` | 对话模型、视觉模型、YOLO、前景/实例模型、带隙模型 | 否 |
| `data/models/` | 两个小型 JSON 排序/连接模型 | 否 |
| `data/papers/`、`data/literature/` | 用户论文与本地文献语料 | 否 |
| `data/uploads/`、`data/artifacts/`、`data/jobs/` | 运行时文件、产物和任务库 | 否 |
| `.venv-paddle/` | PaddleOCR 隔离环境 | 否 |
| `.venv-plottracer/` | Plottracer/RapidOCR 隔离环境 | 否 |
| `matcurvs_repo/` | 可选上游 MatCurvs 源码 checkout | 否 |
| `examples/sample_data/` | 4 个公开轻量样例 | 是 |

### MatCurvs 与 `matcurvs_patch/`

`matcurvs_repo/` 是可选的外部 MatCurvs 上游源码。`matcurvs_patch/` 是本项目维护的生产适配、确定性规则、降级路由、模型定义和回归保护。缺少上游源码时，工具仍可进入 Plottracer、轻量引擎、OCR 和 OpenCV 等替代路径，但结果会保留实际来源与降级原因，不会标记为官方 checkpoint 输出。

完整组件、规则、训练数据生成、评测口径、有效改动和负结果见 [MatCurvs 模块说明](matcurvs_patch/README.md) 与 [生产适配、优化与评测](matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)。

## 降级、重试与通信

系统按四层处理失败和重试：

1. **入口与 Job 层**：校验请求、保存任务状态，按错误类型决定是否重新入队。
2. **Agent 层**：限制规划与工具调用次数，对瞬时模型失败执行有界退避。
3. **工具层**：由注册表控制超时、尝试次数、只读属性和幂等性；写操作默认不自动重放。
4. **MatCurvs 子进程层**：对超时、资源暂不可用等错误按独立配置重试，随后进入降级路径。

SSE 用于网页读取任务事件；MCP Streamable HTTP 用于模型客户端调用工具；MCP stdio 用于本地子进程通信。连接中断通常只影响进度传输，任务结果以 Job 存储和查询接口为准。详见 [降级、重试与通信策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

## 科研可信性与边界

- `confidence` 和规则质量分是工具自检或质量分，不是统计正确概率。
- `pixel`、`normalized_manual`、`x_real_y_pixel`、`real` 等坐标空间必须原样保留；像素 y 轴不能当作绝对强度。
- Rwp/GOF、相含量、氧化态比例等指标需要原始数据或完整精修/分峰结果，不能从渲染图可靠反算。
- 重合、相切、交叉和长遮挡曲线可能存在身份歧义，自动 K、图例绑定和端点范围需要人工复核。
- 本地文献默认是静态快照，不代表实时最新进展；在线检索只在显式调用相关工具时发生。
- PaddleOCR、Plottracer、MatCurvs 官方 checkpoint 或 GPU 完整性检查缺失时，应保留降级状态。

字段和输出规则见 [材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)、[曲线置信度](docs/CURVE_CONFIDENCE.md) 和 [Chart Family 输出](docs/CHART_FAMILY_DATA_OUTPUTS.md)。

## 测试

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-dev.txt
"$MATERIAL_AGENT_PYTHON" -m compileall -q agent mcp_servers matcurvs_patch scripts
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py
"$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
```

完整测试和贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 文档

完整目录、阅读顺序和每个文档的职责见 [文档索引](docs/README.md)。常用入口：

| 使用目的 | 推荐文档 |
| --- | --- |
| 第一次部署、启动、验收和接入 Codex | [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md) |
| 理解调用路径、模块职责和数据流 | [系统架构](docs/ARCHITECTURE.md) |
| 下载、放置和校验模型 | [模型资产说明](docs/MODEL_ASSETS_CN.md) |
| 核对降级、重试与通讯方式 | [降级、重试与通讯策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md) |
| 查看 7 个 MCP Server 与 41 个工具 | [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md) |
| 理解图谱计算字段与科研边界 | [材料分析契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)、[图型数据输出](docs/CHART_FAMILY_DATA_OUTPUTS.md) |
| 了解 MatCurvs 适配、训练和收益 | [MatCurvs 模块说明](matcurvs_patch/README.md)、[生产适配、优化与评测](matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md) |
| 查看示例、脚本和任务映射 | [样例说明](examples/sample_data/README.md)、[脚本说明](scripts/README.md)、[SKILLS.md](SKILLS.md) |

## 安全与许可

`config.json`、`security.env`、API Key、模型权重、训练数据、用户论文和运行数据库不得提交到 Git。发现凭据泄露时，先在对应平台吊销并轮换。更多说明见 [SECURITY.md](SECURITY.md)。

项目源码采用 Apache License 2.0。第三方代码、模型、数据库和论文资源的许可证与引用要求见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
