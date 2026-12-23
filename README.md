# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)

Mat-AI 是面向材料科研的多模态 Agent 工作台。它提供**网页版 Studio/Chat/工具实验室**、**命令版 CLI/Python**、**REST/SSE** 和 **Codex/MCP** 四种接入方式，可完成图谱曲线与峰位分析、论文 PDF 工作流、材料计算、文献检索、Materials Project 查询以及实验记录与复核。

> **核心原则：确定性工具优先，模型按需参与；结果必须带来源、坐标空间、置信度、能力边界和复核状态。**

Mat-AI 不把“调用一次大模型”当作科研分析。公式、数据库、文件解析或视觉追踪能完成的步骤优先交给确定性工具；模型负责规划、语义判断和结果组织；证据不足或能力缺失时，必须显式返回 `degraded`、`partial`、`needs_review` 或 `insufficient_input`，不能静默包装成成功。

**快速入口：** [快速开始](#1-快速开始) · [模型与 API 准备](#11-准备工作) · [网页版与命令版](#2-交互方式与功能入口) ·
[能做什么](#3-能做什么) · [系统架构](#4-系统架构) ·
[降级与通信](#5-请求降级重试与通信) · [MCP 工具](#6-工具层7-个-mcp-server41-个工具与-6-类-skill) ·
[Codex 接入](#8-codex-接入) · [文档索引](docs/README.md)

---

## 1. 快速开始

这一节给出从干净 clone 到本机可用文本 Agent、网页版、命令版和核心工具的最短路径。先判断自己要运行的层级，不需要一开始就下载全部模型。模型与 API 总表见 [1.1](#11-准备工作)，安装目录、隔离环境和故障排查见[第 7 节](#7-安装目录与模型资产)与[完整部署指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

### 1.1 准备工作

首次部署按以下顺序完成。只使用页面、REST/MCP 或确定性工具时，可以跳过模型、GPU 和 OCR 部分。`git clone` 不包含 `.venv/`、`models/`、`data/`、`config.json`、`training_runs/` 或 `bundle/`，这些内容必须在本机准备，且不要提交回 Git。

1. **选择运行层级。** 最小模式只运行页面、REST/MCP 和确定性工具；文本 Agent 增加 `chat` 模型；完整图谱与 PDF 演示再增加视觉模型、项目模型包、PaddleOCR 和 Plottracer。
2. **确认机器资源。** 最小环境预留约 15 GiB 磁盘；完整演示建议 50 GiB 以上磁盘和 24 GiB 显存级 CUDA GPU。首次安装依赖和下载资产需要联网。
3. **安装基础软件并创建主环境。** 安装 Git、Python 3.12+；文本 Agent 另需 `llama-server` 或 Ollama；只有使用 Tunnelmole 外网分享时才需要 Node.js/npx。按 [1.2 节](#12-获取源码并安装主环境) 创建 `.venv`、复制 `config.json` 并设置 `$PY`。
4. **准备模型与运行组件。** 公开模型从 Hugging Face 按清单固定 revision 下载；Axis/Legend、foreground、instance router、两个 JSON 线性模型和 band-gap 模型统一放在项目模型仓库 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) 的 `bundle/Mat-AI-model-assets-v2.tar.gz` 中；OCR、Plottracer 和 PDF 解析后端按 [1.3 节](#13-选择并准备模型)及[部署指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)安装。
5. **按需准备数据和密钥。** 仓库自带样例数据，自备论文与语料见 [1.4 节](#14-准备数据)。Materials Project、在线文献检索以及 `api`/`dual` 外网鉴权需要的密钥写入环境变量或 `data/runtime/security.env`，不要提交到 Git。
6. **启动并验收。** 按 [1.5 节](#15-启动对话模型) 启动对话模型，按 [1.6 节](#16-启动服务栈) 启动服务，再按 [1.7 节](#17-验收网页版命令版与工具层) 检查网页、CLI、`/ready` 和 7 个 MCP Server 的 41 个工具。

#### 1.1.1 模型与权重

公开模型直接从 Hugging Face 官方仓库下载，并按 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json) 固定 revision。Axis/Legend、foreground、instance router、两个 JSON 线性模型和 band-gap 模型统一放在项目模型仓库 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) 的 `bundle/Mat-AI-model-assets-v2.tar.gz` 中；若访问受限，先按管理员提供的权限执行 `hf auth login`。

| 模型 / 权重 | 下载源 | 功能 | 对应 Skill / 工具 | Profile |
| --- | --- | --- | --- | --- |
| **Qwen3-14B Q4_K_M** `Qwen3-14B-Q4_K_M.gguf` | [Qwen3-14B-GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF) | 任务规划、材料问答、答案组织 | 全部 Skill；Agent Core、CLI、`/v1/chat`、`llama-server` / Ollama | `chat`, `full_demo` |
| **Qwen3-VL-4B-Instruct** | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 面板分类、曲线计数第二意见、图谱语义复核 | 图谱分析、论文与 PDF；`classify_chart_panel`、`count_chart_curves_consensus`、`process_pdf_chart_workflow` | `full_demo` |
| **Qwen2.5-VL-7B-Instruct** | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | 主曲线计数与视觉一致性判断 | 图谱分析、论文与 PDF；`count_chart_curves`、`count_chart_curves_consensus`、`extract_pdf_figure_curves` | `full_demo` |
| **Qwen3-Embedding-0.6B** | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 本地文献语义向量化与 dense 召回 | 文献证据；`search_literature_tool`、`scripts/build_semantic_index.py` | `rag` |
| **BAAI/bge-reranker-v2-m3** | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 文献候选重排 | 文献证据；`search_literature_tool` | `rag` |
| **nomic-embed-text**（可选） | [Ollama · nomic-embed-text](https://ollama.com/library/nomic-embed-text) | Ollama 后端的文本嵌入 | 文献证据；`agent/ollama.py`、`search_literature_tool` | 可选 |
| **Axis YOLO** `axisLine.pt` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz` | 坐标轴与绘图区检测 | 图谱分析、论文与 PDF；`extract_curves`、`extract_curves_precision`、`count_chart_curves_cv` | `full_demo` |
| **Legend YOLO** `legend.pt` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz` | 图例区域检测 | 图谱分析、论文与 PDF；`extract_curves`、`extract_curves_precision`、`process_pdf_chart_workflow` | `full_demo` |
| **Foreground hybrid** `mask2foremer_l1_q12_d3_h256_best.pt` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz` | 曲线墨迹前景分割 | 图谱分析；`extract_curves`、`extract_curves_precision` | `full_demo` |
| **Instance router** `instance_router_best.pt` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz` | 实例可分离性判断与候选路由 | 图谱分析、论文与 PDF；`extract_curves`、`extract_curves_precision` | `full_demo` |
| **Evidence fusion ranker v3** `evidence_fusion_ranker_v3.json` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz` | 候选曲线证据融合与排序 | 图谱分析、论文与 PDF；`extract_curves`、`process_pdf_chart_workflow` | `full_demo` |
| **Curve connection scorer v1** `curve_connection_scorer_v1.json` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz` | 重合、遮挡和相切区域的轨迹连接评分 | 图谱分析、论文与 PDF；`extract_curves`、`extract_curves_precision` | `full_demo` |
| **Band-gap Random Forest** `band_gap_rf.pkl` + `band_gap_meta.json` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz` | 基于化学式特征的本地带隙近似预测 | 材料发现与材料档案；`predict_property_tool` | `full_demo` |

> 生产链路没有 `.jsonl` 运行时模型。`evidence_fusion_ranker_v3.json` 和 `curve_connection_scorer_v1.json` 是 JSON 线性模型；`.jsonl` 只用于训练数据、伪标签或批处理清单。Axis/Legend 的许可证状态仍为 `UNVERIFIED`，只能随受控模型包分发，不能当作可自由再分发权重。

#### 1.1.2 运行组件

这些组件由 PaddleOCR、RapidOCR、Plottracer 或 PDF 解析项目独立安装，不进入项目模型包。主环境 `.venv/` 不安装 PaddleOCR，完整视觉链路使用 `.venv-paddle/` 和 `.venv-plottracer/`。

| 组件 | 安装来源 | 功能 | 对应 Skill / 工具 |
| --- | --- | --- | --- |
| **PaddleOCR PP-OCRv5** | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)；[PP-OCRv5 det](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det) / [rec](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec)；安装到 `.venv-paddle/` | 坐标刻度、标题、图例和峰注释 OCR | 图谱分析、论文与 PDF；常驻 OCR 服务、`extract_curves`、`process_paper` |
| **RapidOCR** | [RapidOCR](https://github.com/RapidAI/RapidOCR)；[SWHL/RapidOCR](https://huggingface.co/SWHL/RapidOCR)；安装到 `.venv-plottracer/` | PaddleOCR 不可用时的轻量 OCR 后备 | 图谱分析、论文与 PDF；`scripts/rapid_ocr_json.py`、`extract_curves` |
| **Plottracer 0.2.0** | [PyPI · plottracer](https://pypi.org/project/plottracer/)；安装到 `.venv-plottracer/` | 曲线几何追踪、坐标轴回映和轨迹导出 | 图谱分析、论文与 PDF；常驻 `plottracer.sock`、`extract_curves` |
| **MinerU**（可选） | [MinerU](https://github.com/opendatalab/MinerU)；独立环境 `.venv-mineru/` | 复杂 PDF 版面、正文和图表解析 | 论文与 PDF；`extract_pdf_document_mineru`、`process_paper` |
| **Docling**（可选） | [Docling](https://github.com/docling-project/docling)；独立环境 `.venv-docling/` | PDF 结构化正文、表格和图表引用提取 | 论文与 PDF；`extract_pdf_document_docling`、`process_paper` |

#### 1.1.3 外部 API

本地确定性工具、本地模型和本地文献检索默认不联网；下表 API 只在显式调用或下载资产时访问。

| API / 服务 | 地址 | 认证 | 功能 | 对应 Skill / 工具 |
| --- | --- | --- | --- | --- |
| **Materials Project REST v2** | `https://api.materialsproject.org/materials/summary/` | `MATERIALS_PROJECT_API_KEY` | 按 mp-id/化学式查询、条件筛选、多性质比较 | 材料发现与材料档案；`discover_materials`、`compare_materials`、`predict_xrd_peaks`（传入 mp-id 时） |
| **OpenAlex** | `https://api.openalex.org/works` | 无需 Key | 开放文献检索 | 文献证据与材料问答；`search_online_literature` |
| **Crossref** | `https://api.crossref.org/works` | 无需 Key | DOI 与文献元数据检索 | 文献证据与材料问答；`search_online_literature` |
| **arXiv** | `https://export.arxiv.org/api/query` | 无需 Key | 预印本检索 | 文献证据与材料问答；`search_online_literature` |
| **Europe PMC** | `https://www.ebi.ac.uk/europepmc/webservices/rest/search` | 无需 Key | 生命科学与交叉领域文献检索 | 文献证据与材料问答；`search_online_literature` |
| **Hugging Face Hub** | `https://huggingface.co`；项目仓库：[qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) | 公开模型匿名下载；项目模型仓库按访问权限登录 | 下载公开模型与项目模型包 | 准备阶段资产管理；`scripts/download_model_assets.py`、`scripts/upload_model_assets.py` |

Qwen3-14B 需要由本机 `llama-server` 或 Ollama 加载；它们是本地模型服务，不是外部 API。`llama-server` 默认监听 `127.0.0.1:8080`，Ollama 默认监听 `127.0.0.1:11434`。`search_literature_tool` 默认只读取 Agent 服务器本地静态文献快照；只有 `search_online_literature` 会访问上表的在线文献 API。

### 1.2 获取源码并安装主环境

完整 Agent 依赖包含 PyTorch；首次安装需要下载较多软件包。

> **Git 仓库中没有 `.venv/`、`.venv-paddle/`、`.venv-plottracer/`、`models/`、`data/`、`training_runs/`、`config.json` 或 `bundle/`。**
> `git clone` 只得到源码、配置模板、依赖清单、资产清单、文档和测试。虚拟环境必须在本机创建；模型权重、OCR 缓存、文献库和运行数据库也必须单独准备。这是正常的发布方式，不代表仓库缺少生成这些文件的脚本。

```bash
git clone https://github.com/qingzhouhh/Mat-AI.git
cd Mat-AI

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r deploy/requirements-agent.txt

# 只有在使用 download_model_assets.py 下载模型时才需要
python -m pip install -r deploy/requirements-model-download.txt

cp config.example.json config.json
chmod 600 config.json

export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"
export PY="$MATERIAL_AGENT_PYTHON"
```

### 1.3 选择并准备模型

先把模型目录参数准备好。普通 clone 默认使用项目内 `models/`；如果 `models/` 是指向外部权重盘的安全软链接，下面的参数会自动显式声明外部目录，避免路径越界校验失败：

```bash
MODEL_ARGS=()
if [ -L models ]; then
  MODEL_STORE="$(dirname "$(readlink -f models/Qwen3-14B-Q4_K_M.gguf)")"
  MODEL_ARGS=(--external-models-dir "$MODEL_STORE")
fi

"$PY" scripts/download_model_assets.py \
  --profile full_demo "${MODEL_ARGS[@]}" --dry-run --json
```

看到 `status=planned`、`already_present` 或 `unavailable` 后再按结果决定是否正式下载；`unavailable` 表示受许可证或授权边界限制，未取得私有包前不能把它当作已安装。`verify_model_assets.py` 会直接读取项目中的软链接，不需要这个参数。

只运行确定性工具时可以跳过模型；要运行对话或完整图谱演示时，按需选择下面的一条主线（`full_demo` 已包含 `chat` 所需的 Qwen3-14B，不要重复下载）：

```bash
# 文本 Agent：从 Hugging Face 固定 revision 下载 Qwen3-14B
hf auth login   # 仅私有模型包或受限速时需要；公开模型通常可匿名下载
"$PY" scripts/download_model_assets.py \
  --profile chat "${MODEL_ARGS[@]}" --json

# 可选：本地文献 dense 检索与重排
"$PY" scripts/download_model_assets.py \
  --profile rag "${MODEL_ARGS[@]}" --json

# 完整视觉演示：公开模型 + 私有 v2 项目模型包
RELEASE_COMMIT="replace-with-verified-commit"
"$PY" scripts/download_model_assets.py \
  --profile full_demo "${MODEL_ARGS[@]}" \
  --release-repo qingzhouhh/Mat-AI-model \
  --release-revision "$RELEASE_COMMIT" \
  --allow-missing --json

# 若已拿到本地私有包，优先用本地 archive 安装，不依赖远端仓库权限
"$PY" scripts/download_model_assets.py \
  --profile full_demo "${MODEL_ARGS[@]}" \
  --local-release-archive /path/to/Mat-AI-model-assets-v2.tar.gz \
  --allow-missing --json
```

这里 `chat` 只需要 Qwen3-14B；`full_demo` 会同时准备 Qwen3-14B、Qwen3-VL-4B、Qwen2.5-VL-7B 以及 Axis/Legend、前景、实例路由、排序 JSON 和带隙模型。完整视觉链路还必须在单独的隔离环境中准备 PaddleOCR 与 Plottracer，不能只靠下载模型完成。模型来源和对应工具见 [1.1.1 模型与权重](#111-模型与权重)，包含输入输出和降级行为的文件说明见[模型包用途表](docs/MODEL_PACKAGE_MANUAL_UPLOAD_AND_INSTALL_CN.md#2-8-个文件分别做什么)。

下载或放入模型后做一次校验；`--allow-missing` 允许把缺少的授权资产报告出来，不会把缺失资产伪装成完成：

```bash
"$PY" scripts/verify_model_assets.py \
  --profile full_demo --allow-missing --json
```

如果只使用确定性工具、没有模型服务或没有隔离 OCR 环境，可以先按 [1.6 节](#16-启动服务栈) 的降级方式启动；此时 `/ready` 会明确显示哪些能力不可用。

### 1.4 准备数据

**样例数据无需下载。** 仓库自带 4 个轻量样例，位于 [`examples/sample_data/`](examples/sample_data/README.md)：显微图、XRD 图、已标定峰位曲线和 Raman D/G 曲线。首次校验：

```bash
(cd examples/sample_data && sha256sum -c SHA256SUMS)
```

**自己的论文或文献库需要手动放入。** 仓库不会自动下载真实论文或实验数据：

```bash
mkdir -p data/papers
cp /path/to/*.pdf data/papers/

"$PY" scripts/pdf_to_text.py
"$PY" scripts/extract_knowledge.py --rule-only
"$PY" scripts/build_index.py
```

`--rule-only` 是纯确定性抽取，不依赖对话模型；如果已经启动对话模型，也可以去掉 `--rule-only` 使用混合抽取。已有 `.md`/`.txt` 语料时，把它们放入 `data/literature/` 后直接运行 `scripts/build_index.py`。如果使用 `rag` 模型，再生成 dense 索引：

```bash
"$PY" scripts/build_semantic_index.py
```

如果需要 Materials Project 查询或在线文献检索，再单独配置 `MATERIALS_PROJECT_API_KEY`：可写入当前 shell 环境变量，或写入被 `.gitignore` 排除的 `data/runtime/security.env`（权限 `600`）。不要把 Key 写入仓库、答案或日志；只做本地计算时不需要该 Key。`data/papers/`、`data/literature/` 和索引均不进入 Git。

### 1.5 启动对话模型

`scripts/local_stack.sh` 会启动 API、Worker、MCP、OCR 和 Plottracer，但**不会自动启动对话模型**。模型推理程序需要单独安装：`llama-server` 来自 llama.cpp，Ollama 从官网安装；不要把可执行程序放进 `models/`。模型后端的作用和下载源见 [1.1.1 模型与权重](#111-模型与权重)。

使用 `llama-server` 时，在另一个终端执行。`LLAMA_BIN` 可以是 PATH 中的 `llama-server`，也可以是本机 llama.cpp 的编译产物绝对路径（CPU 节点去掉 `-ngl 99`）：

```bash
export LLAMA_BIN="${LLAMA_BIN:-llama-server}"
export MODEL_FILE="${MODEL_FILE:-$PWD/models/Qwen3-14B-Q4_K_M.gguf}"

"$LLAMA_BIN" \
  -m "$MODEL_FILE" \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -b 1024 -ub 512 -ngl 99 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 --temp 0.6 --top-p 0.95 --top-k 20

curl -fsS http://127.0.0.1:8080/health
```

也可以安装 Ollama 后执行 `ollama pull qwen3:14b`，并把 `config.json` 的 backend 改为 `ollama`、端口改为 `11434`。不要把 `llama-server` 或 Ollama 可执行程序复制进 `models/`。

### 1.6 启动服务栈

```bash
./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

没有模型、OCR 或 Plottracer 隔离环境时，可以使用显式降级模式先验证源码、API、MCP 和确定性工具：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

降级模式下进程可以启动，但 `status` 的 `agent-readiness` 可能不是 `ready`，应结合 `/ready` 返回的 `capabilities` 判断；这表示完整视觉演示尚未完成，不代表确定性工具不能使用。GPU 不可用或显存探针失败时，保留 `CUDA_VISIBLE_DEVICES=''`，不要用进程存活冒充视觉能力可用。

### 1.7 验收网页版、命令版与工具层

**网页版入口：**

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

**基础验收（不下载模型也可先执行）：**

```bash
./scripts/local_stack.sh check-http
"$PY" scripts/self_test.py
curl -sS http://127.0.0.1:8090/ready
```

`check-http` 应列出 `7` 个 MCP Server、共 `41` 个工具；`self_test.py` 在没有模型时会验证 `not_trained` 降级边界。`scripts/check_agent_readiness.py` 是**完整环境**检查，包含本地索引、dense/RAG 模型、视觉模型和对话服务；缺少其中任一项时它返回非零是预期行为。

**命令版入口：** `scripts/demo_cli.py` 会在本机进程内构建完整 `MaterialsAgent` 并检查模型服务是否就绪。它既支持一次性命令，也支持直接进入交互式会话；它不经过 FastAPI、SQLite Job 或 Worker。先完成 [1.5](#15-启动对话模型)，再运行：

```bash
"$PY" scripts/demo_cli.py \
  --question "NaCL的组成和价态" \
  --answer-mode auto \
  --json
```

> 化学式建议使用标准大小写，例如 `NaCl`；`demo_cli.py` 会对常见材料写法做实体归一化。上面的 `--answer-mode auto` 会优先把材料组成/价态问题送入确定性解析，而不是直接让大模型自由回答。

用仓库自带 XRD 样例验证图片链路（仍需模型服务就绪）：

```bash
"$PY" scripts/demo_cli.py \
  --question "分析这份图谱，提取曲线、峰值和可靠性。" \
  --image examples/sample_data/02_xrd_pattern.png \
  --answer-mode deterministic \
  --json
```

完整视觉链路还需要 `full_demo` 模型资产、PaddleOCR 环境、Plottracer 环境和可选外部 MatCurvs 源码；模型与环境的边界见第 7 节。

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

常见能力的后备顺序可以按下面理解（实际执行结果以返回的 `source`、`fallback` 和 `degradation_reasons` 为准）：

| 能力 | 主路径 | 失败后的后备路径 | 结果如何标注 |
| --- | --- | --- | --- |
| 文本 Agent | `llama-server` / Ollama | 确定性工具路径继续；纯开放问答返回 `model_unavailable` | `mode`、`source`、`error_code`；不伪造模型回答 |
| 图谱曲线 | matcurvs 官方链路 / Plottracer | lite 轨迹、L1 前景或传统视觉、OCR/OpenCV 像素域提取 | `status=degraded/partial`、`source`、`fallback_used`、`coordinate_space` |
| PDF 文档 | MinerU / Docling（显式请求时） | PyMuPDF 与规则提取；Figure/panel/曲线按可用性保留 | `partial`、保留页/图来源，缺失项不补写 |
| 本地文献检索 | Qwen3-Embedding + BGE reranker | BM25-only；空库时返回无证据 | `source`、`degradation_reasons`、空结果原因 |
| 本地带隙预测 | `band_gap_rf.pkl` + 元数据 | Materials Project 查询仍可用；预测缺失返回 `model_missing` / `not_trained` | `status`、`source`、模型元数据与误差说明 |
| GPU 视觉推理 | CUDA/GPU | 受控转 CPU 或跳过依赖 GPU 的分支；确定性计算不受影响 | `inference_device`、CPU fallback 和 GPU 健康状态 |

降级结果不一定意味着任务失败：它表示**当前答案的能力边界变小了**。例如只有像素坐标时，峰位可作为候选相对位置，不能换算成绝对结合能、绝对强度或定量相含量；只有 BM25 时，检索结果仍可读，但不能声称完成了 dense 语义召回。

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

这里的 `max_tries` / `max_attempts` 表示**总尝试次数**，不是“首次之外再重试 N 次”：

| 配置/层 | 仓库默认或示例值 | 实际含义（按总次数计算） | 只对哪些情况生效 |
| --- | --- | --- | --- |
| `agent.max_tries` | 示例 `3` | 一次模型回答最多调用模型 3 次 | 超时、连接失败、暂不可用等瞬时错误；退避从 `1s` 指数增长，单次约封顶 `30s` 并带少量抖动 |
| 单工具 ToolPolicy | 模型/只读类一般 `2`；确定性类一般 `1` | `2` 代表首次加一次重试，共两次调用 | 只读且类别为检索、属性、图像、文档、图表、视觉等，或显式幂等的写工具；默认只对 `model_failure` 重试 |
| Worker JobPolicy | 例如图谱 `2`、`agent.chat` `1`、`document.extract` `2` | `matcurvs.extract` 最多入队执行 2 次；`agent.chat` 不做作业级重放 | 仅限该 operation 明确列出的错误类（如 `timeout`、`model_unavailable`），并受总截止时间约束 |
| `matcurvs.max_tries` | 示例 `3`，`timeout_sec=300`，`backoff_sec=2` | 每个曲线数候选源调用上游 `run_chart.py` 最多 3 次 | 子进程超时、暂不可用、连接重置、OOM、CUDA error、被 kill 等；指数退避并带抖动 |

例如一次图谱请求可能同时经过 Worker 作业、工具调用和 MatCurvs 子进程三层，但这不表示会无限重跑：每层只处理自己负责的短暂故障，非幂等写操作不会自动重放，达到 `max_attempts` 或总截止时间后会显式失败并保留错误原因。非法输入、路径越权、缺少必要字段、确定性物理规则失败、低置信冲突以及已经耗尽预算的任务都不会盲目重试。

查看一次请求到底重试了几次，不要只看前端“正在分析”：网页/SSE 会显示 `attempt_count/max_attempts`，完整 Tool 结果带 `attempts`，Trace 还会记录 `error_code`、`retryable`、`retry_reason` 和 `fallback_tool`。完整参数表、计算方式和验证命令见[降级策略、Max Try 与通讯策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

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

通讯的实际行为：

- **网页任务进度**：本机和普通域名优先连接 `GET /v1/jobs/{job_id}/events` 的 SSE 事件流；连接超时 `6s`、空闲超时 `45s`，流中断或事件不完整时会转 HTTP 状态轮询。`*.tunnelmole.net` 这类公网隧道默认直接优先轮询，轮询间隔 `2s`，遇到网络/5xx/429 等瞬态错误时逐次退避，连续失败达到 `24` 次后报错，但后台 Job 仍可恢复；`401/403/404` 不会重试或降级。
- **Agent 调用工具**：`local_stack.sh` 默认设置 `MATERIAL_AGENT_TOOL_TRANSPORT=auto`，先走 MCP Streamable HTTP JSON-RPC；失败时只对只读且非共享的 Server 回退 `inprocess`。默认共享服务为 `materials-literature,matcurvs`，它们不回退到 Worker 内加载模型；`mcp_http` 可强制 HTTP，`inprocess` 仅适合测试和本地脚本。写工具不会自动走回退路径。
- **模型调用**：API/Worker 通过 HTTP 访问 `llama-server`（默认 `127.0.0.1:8080`）或 Ollama（默认 `11434`）。模型请求由 `agent.max_tries` 控制重试；模型不可用不影响确定性工具。
- **常驻 OCR/Plottracer**：通过本机 Unix socket（`data/runtime/*.sock`）通信，不占 TCP 端口；服务不可用时按工具降级链继续，而不是把 socket 连接错误伪装成分析成功。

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
| `models/` | 对话 GGUF、视觉 VLM、Axis/Legend、前景/实例/带隙模型 | Hugging Face 公开模型、私有模型包或对象存储 | 否 |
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
| `full_demo` | 完整演示：视觉、图谱、PDF 与本地材料属性预测 | Qwen3-VL、Qwen2.5-VL、Axis/Legend、前景/实例模型、两个 JSON 线性模型、band-gap 随机森林 |
| `rag` | 可选 dense 检索与重排 | Qwen3-Embedding、BGE reranker |

```bash
"$PY" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

"$PY" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

`ok=true` 只表示清单中的路径、大小和已登记哈希通过，不代表 GPU 显存健康、许可证允许再分发或模型精度。完整规则见[模型资产与发布说明](docs/MODEL_ASSETS_AND_RELEASE_CN.md)。

### 7.3 模型与外部服务总表

准备阶段的简明清单见 [1.1 准备工作](#11-准备工作)；本节补充资产边界和详细降级行为。机器可读的唯一清单是 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json)。下表区分四类资产：

- **公开上游模型**：从 Hugging Face 固定 revision 下载，体积大且上游会独立版本化，不重复放入项目包。
- **项目模型包**：[qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) 中的 `bundle/Mat-AI-model-assets-v2.tar.gz`，包含项目模型以及许可证仍为 `UNVERIFIED` 的 Axis/Legend；仓库为私有时先 `hf auth login`。
- **可选运行组件**：OCR、曲线追踪和 PDF 解析程序，由隔离 Python 环境或系统安装，不进入模型包。
- **默认不联网的数据源**：Materials Project 和在线文献只在显式调用时访问网络；本地文献检索只查本机静态快照。

> 仓库没有 `.jsonl` 形式的运行时模型；本地可见的 `.jsonl` 是数据、伪标签或训练清单，不会被当作推理模型加载。两个小型线性模型实际是 JSON 文件（`data/models/*.json`），`band_gap_meta.json` 是带隙模型元数据；三者都按版本化模型资产校验。

#### 7.3.1 模型与运行组件

下表不只列“模型名称”，还把每个模型放回生产链路。`输入 → 输出`描述算法边界：视觉模型输出的是候选分类或计数，不会绕过 OCR、追踪、坐标标定和质量门禁直接变成最终科研结论。

| 模型/运行组件 | 任务 | 输入 → 输出 | 在生产链路中的作用 | 对应入口/配置 | 下载源或发布方式 | 缺失或失败时 |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen3-14B Q4_K_M** `Qwen3-14B-Q4_K_M.gguf` | 任务规划、材料问答和答案组织 | 用户问题、对话历史、文献/工具证据 → 自然语言答案或工具计划 | Agent Core 的语义规划与解释层；确定性计算、峰位、单位和数据库值仍由工具提供 | Agent Core、CLI、`POST /v1/chat`、`llama-server` | [Hugging Face · Qwen3-14B-GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF)；固定 revision，不进入私有包 | 纯开放问答返回 `model_unavailable`；图片/PDF/结构/单位/XRD 等确定性路径继续 |
| **Qwen3-VL-4B-Instruct** | 面板与图型分类、曲线计数第二意见、图谱语义复核 | 图谱或 panel 裁剪图 + 分类/计数提示 → 类别、计数候选或文字说明 | 给 `classify_chart_panel` 和 `count_chart_curves_consensus` 提供第二视觉意见；计数仍需共识与追踪门禁 | `classify_chart_panel`、`count_chart_curves_consensus`、`process_pdf_chart_workflow`；`panel_classifier_model` / `count_verifier_model` | [Hugging Face · Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)；固定 revision | 对应 VLM 阶段标记不可用，使用 CV/确定性计数或复核，不伪造 VLM 结果 |
| **Qwen2.5-VL-7B-Instruct** | 主曲线计数与视觉一致性判断 | 图片或裁剪图 + 计数提示 → 曲线数候选、文本判断 | `count_chart_curves` 的主视觉计数来源，也可作为共识计数的主模型或 PDF 曲线工作流输入 | `count_chart_curves`、`count_chart_curves_consensus`、`extract_pdf_figure_curves`；`count_primary_model` | [Hugging Face · Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)；固定 revision | 回退缓存、silhouette/CV 或其它已登记候选；K 冲突时要求复核 |
| **Qwen3-Embedding-0.6B** | 本地文献语义向量化 | 查询文本、文献片段 → dense embedding 向量 | 生成/查询本地语义索引，供 BM25 + dense 召回和 RRF 融合；不直接生成科学结论 | `search_literature_tool`、`scripts/build_semantic_index.py`；`retrieval.embedding_model` | [Hugging Face · Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)；可选公开模型 | 回退 `bm25_only`，结果保留检索来源并标明未使用 dense |
| **BAAI/bge-reranker-v2-m3** | 文献候选重排 | 查询 + top-k 候选片段 → 相关性分数、重排顺序 | 在召回/融合后做 cross-encoder 精排，提升有限上下文的证据密度 | `search_literature_tool`；`retrieval.reranker_model` | [Hugging Face · bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)；可选公开模型 | 保留召回顺序并记录 reranker 缺失，不阻断 BM25/dense 检索 |
| **Axis YOLO** `axisLine.pt` / `axis_yolo11_best.pt` | 绘图区与坐标轴检测 | 图谱图像 → 坐标轴/绘图区候选框、类别与置信度 | 为 OCR 裁切、坐标标定和区域隔离提供候选框；框本身不是刻度值 | `extract_curves`、`extract_curves_precision`、`count_chart_curves_cv`；`matcurvs.axis_checkpoint` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz`；许可证 `UNVERIFIED` | 回退整图 OCR、局部绘图区探测和规则定位；坐标标定降级或标记复核 |
| **Legend YOLO** `legend.pt` / `legend_yolo11_best.pt` | 图例区域检测 | 图谱图像 → 图例框、置信度 | 裁出图例区域供 OCR 读取标签，再与曲线颜色/顺序绑定；不直接输出标签文本 | `extract_curves`、`extract_curves_precision`、PDF 曲线工作流；`matcurvs.legend_checkpoint` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · `bundle/Mat-AI-model-assets-v2.tar.gz`；许可证 `UNVERIFIED` | 图例绑定保持未确认（`legend binding unconfirmed`），结果需复核 |
| **Foreground hybrid** `mask2foremer_l1_q12_d3_h256_best.pt` | 曲线墨迹前景分割 | 归一化绘图区 RGB 图像 → 像素级前景概率/二值 mask | 为受保护的 hybrid/L1 曲线候选、墨迹分离和缺失区域救援提供前景；隶属曲线追踪，不直接输出峰或物相 | `extract_curves`、`extract_curves_precision`；`matcurvs.foreground_checkpoint`；示例中 `official_hybrid_enabled=false` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · 项目模型包 | 走 Plottracer、lite、传统视觉或 OCR/OpenCV；结果保留 `source` 和降级原因 |
| **Instance router** `instance_router_best.pt` | 实例可分离性判断与候选路由 | 绘图区图像 + 候选曲线数 K + 前景阈值 → query 前景概率、归一化像素 embedding、K 个候选 polyline、置信/元数据 | 在配置启用时生成实例候选，与 Plottracer/基线候选按 ink support、K 一致性和 margin 比较；不能绕过门禁 | `extract_curves`、`extract_curves_precision`；`instance_router_enabled`、`instance_router_checkpoint` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · 项目模型包 | 保留基线候选；异常写入路由错误并继续；示例配置为 `true`，代码内建默认值为 `false`，以实际配置为准 |
| **Evidence fusion ranker v3** `evidence_fusion_ranker_v3.json` | 候选轨迹证据融合排序 | 候选特征（覆盖、跨度、文字/图例冲突、间隙、墨迹解释率等）→ 0～1 质量分和排序 | 在启用 `use_evidence_ranker=true` 时，对多个候选轨迹做确定性加权排序；不是生成新轨迹 | `extract_curves`、PDF 曲线工作流；`matcurvs.use_evidence_ranker`、`evidence_ranker_model` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · 项目模型包；示例配置默认关闭 | 使用内置确定性规则权重；不会因为模型缺失停止曲线提取 |
| **Curve connection scorer v1** `curve_connection_scorer_v1.json` | 轨迹连接评分 | 相邻候选端点/轨迹的颜色、间隙、方向、曲率、宽度和重叠特征 → 0～1 连接分数 | 为跨列、遮挡、交叉和相切区域的连接决策提供概率，辅助轨迹分配；不等于独立曲线数 | `extract_curves`、`extract_curves_precision`；`matcurvs.curve_connection_scorer_model` | [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) · 项目模型包 | 使用内置默认连接权重；仍保留不确定性和复核提示 |
| **Band-gap Random Forest** `band_gap_rf.pkl` + `band_gap_meta.json` | 本地带隙近似预测 | 化学式解析出的 11 维成分统计特征 → 带隙预测值、单位、R²/MAE 和模型元数据 | `predict_property_tool` 的快速本地预测；不替代 Materials Project 真值，也不代表可合成 | `predict_property_tool`、`mcp_servers/property.py`；`models/band_gap_*` | 以 [materials-bandgap-prediction](https://huggingface.co/datasets/vinven7/materials-bandgap-prediction) 数据训练；模型与元数据见 [Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) | 返回 `not_trained` 或 `model_missing`；Materials Project 查询仍可用 |
| **PaddleOCR PP-OCRv5** `server_det` / `server_rec` | 图谱刻度、标题、图例和注释 OCR | 图像或 ROI → 文本检测框、识别文字、OCR 置信度 | 为 x/y 轴标定、图例角色绑定和峰标注提取真实文字证据；OCR 文本仍须经规则校验 | 常驻 OCR 服务（`data/runtime/ocr-paddle.sock`）→ `extract_curves`、PDF 工作流；`.venv-paddle/` | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)；[PP-OCRv5 det](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det) / [rec](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec)；缓存 `data/cache/paddlex/` | 尝试 RapidOCR 或保守的规则/Tick 后备；无法确认的轴、标签保持未标定或 `needs_review` |
| **RapidOCR** | 轻量 OCR 后备 | 图像或 ROI → 文本框、文本、置信度 | PaddleOCR 不可用、超时或小注释漏检时的第二 OCR 来源，特别适合常驻进程的轻量恢复 | `scripts/rapid_ocr_json.py`；`.venv-plottracer/` | [RapidOCR](https://github.com/RapidAI/RapidOCR)；[SWHL/RapidOCR](https://huggingface.co/SWHL/RapidOCR) | 继续走启发式刻度检测；若仍失败则保留像素坐标并降低质量标记 |
| **Plottracer 0.2.0** | 曲线几何追踪与坐标回映 | 图谱图像或绘图区 → 坐标轴/曲线折线、像素点和追踪元数据 | 常驻的几何追踪主链/后备引擎之一；把像素点交给坐标标定与后续证据融合 | 常驻服务/CLI（`data/runtime/plottracer.sock`、`.venv-plottracer/`）；`extract_curves`、PDF 工作流 | [PyPI · plottracer](https://pypi.org/project/plottracer/)；Linux + Python 3.14 | 走 matcurvs lite、前景/实例候选或 OpenCV 像素域提取；结果标注来源 |
| **MinerU（可选）** | 复杂 PDF 版面解析 | PDF → 页面正文、版面块、图片/表格和页码结构 | 论文正文与 Figure/panel 定位的高精度可选后端；结果仍保留页码和来源 | `extract_pdf_document_mineru`、`process_paper`；`.venv-mineru/` | [MinerU](https://github.com/opendatalab/MinerU) 独立环境 | 回退 PyMuPDF/规则解析；部分页面或 Figure 失败保留 `partial` |
| **Docling（可选）** | 结构化文档解析 | PDF → Markdown、版面块、表格和图片引用 | 另一种 PDF 结构化后端，适合提取章节、表格与图表上下文 | `extract_pdf_document_docling`、`process_paper`；`.venv-docling/` | [Docling](https://github.com/docling-project/docling) 独立环境 | 回退本地规则解析；不补写不存在的页、图或数值 |
| **nomic-embed-text（可选）** | Ollama 文本嵌入 | 文本批次 → embedding 向量 | 只在 Ollama 后端调用 `/api/embed`；主文献语义索引仍使用 Qwen3-Embedding，`llama-server` 路径使用本地哈希嵌入 | `agent/ollama.py::embed` / `embed_many`；`ollama.embed_model` | [Ollama · nomic-embed-text](https://ollama.com/library/nomic-embed-text) | Ollama embedding 失败时返回明确错误；不冒充 dense 索引已就绪 |

生产链路可以概括为三层：**模型/运行组件层**（上表）→ **工具与证据层**（Axis/OCR、前景、Plottracer、曲线数/峰位、PDF、材料和文献工具）→ **结果契约层**（`status`、`source`、`fallback`、`coordinate_space`、`confidence`、`review_required`、`degradation_reasons` 和 artifact）。模型只负责它擅长的语义或像素任务；没有模型证据时，系统宁可返回 `degraded` / `needs_review`，也不会编造峰位、坐标或物相。

**私有 v2 包的 8 个成员**：`models/axisLine.pt`、`models/legend.pt`、`models/mask2foremer_l1_q12_d3_h256_best.pt`、`models/instance_router_best.pt`、`data/models/evidence_fusion_ranker_v3.json`、`data/models/curve_connection_scorer_v1.json`、`models/band_gap_rf.pkl`、`models/band_gap_meta.json`。Axis/Legend 与其他 `UNVERIFIED` 资产只允许在私有仓库中流转；必须完成许可证、训练谱系和再分发审查后才能公开。

本机若还留有 `Qwen3-4B-Q4_K_M.gguf`、`qwen2.5-1.5b-instruct-q4_k_m.gguf`、`dots.mocr-svg/` 或 `OllamaSetup.exe` 等实验资产，当前生产代码不引用它们，因此不写入 manifest，也不打入模型包。

#### 7.3.2 外部 API、本地模型服务与工具边界

| 服务/API | 官方地址 | 认证或配置 | 在 Agent 中的功能 | 对应 Skill | 对应工具/入口 | 网络边界 |
| --- | --- | --- | --- | --- | --- | --- |
| **llama-server** | `http://127.0.0.1:8080` | 默认无 Key；`config.json` 的 `ollama.base_url` | OpenAI-compatible 对话与规划推理 | 全部 Agent 任务 | Agent Core、CLI、`POST /v1/chat` | 仅本机回环，不把数据发送到第三方 |
| **Ollama（可选）** | `http://127.0.0.1:11434` | 默认无 Key；`backend=ollama` | `/api/chat`、`/api/tags`、`/api/embed` | 全部 Agent 任务 | Agent Core、CLI | 仅本机回环 |
| **Materials Project REST v2** | `https://api.materialsproject.org/materials/summary/` | 必需 `MATERIALS_PROJECT_API_KEY`；可用 `MATERIALS_PROJECT_API_URL` 覆盖地址 | 按 mp-id/化学式查询、条件筛选、多性质矩阵对比 | 材料发现与材料档案 | `discover_materials`、`compare_materials`；`predict_xrd_peaks` 仅在显式传入 mp-id 时使用 | 显式调用才联网；结果记录来源与缓存状态 |
| **OpenAlex** | `https://api.openalex.org/works` | 无 Key | 在线开放文献检索 | 文献证据与材料问答 | `search_online_literature` | 仅显式在线检索；按 provider 隔离 |
| **Crossref** | `https://api.crossref.org/works` | 无 Key | DOI/元数据检索与交叉验证 | 文献证据与材料问答 | `search_online_literature` | 仅显式在线检索 |
| **arXiv** | `https://export.arxiv.org/api/query` | 无 Key | 预印本检索 | 文献证据与材料问答 | `search_online_literature` | 仅显式在线检索 |
| **Europe PMC** | `https://www.ebi.ac.uk/europepmc/webservices/rest/search` | 无 Key | 生命科学与交叉领域文献检索 | 文献证据与材料问答 | `search_online_literature` | 仅显式在线检索 |
| **Hugging Face Hub** | `https://huggingface.co` | 公开模型下载无需 Key；私有包需 `hf auth login` | 下载公开上游模型、上传/下载私有项目模型包 | 部署与资产管理，不是科研 Skill | `scripts/download_model_assets.py`、`scripts/upload_model_assets.py` | 上传只允许官方域名；`HF_ENDPOINT=https://hf-mirror.com` 只用于匿名公开下载，不传 token |

默认行为补充：

- `search_literature_tool` 只读取 Agent 服务器本地静态快照，不联网，也不代表实时最新；只有 `search_online_literature` 会访问上面四个在线文献源。
- `MATERIALS_PROJECT_API_KEY` 只写入本机环境变量、`config.json` 或受控的 `data/runtime/security.env`，不写入仓库、日志或回答。
- 本地 CIF 库默认优先读取内置或 `agent/resources/xrd/cif/`、`data/cif_library/` 的已审核相。`agent/cif_library.py` 来源登记中包含 COD、AFLOW、OQMD、JARVIS-DFT、Materials Project 和 ICSD，但默认不联网抓取；其中 MP 需要 Key，ICSD 是未内置的订阅源。

### 7.4 下载模型资产

下载器把“公开上游模型”和“项目模型包”分开处理。公开上游 Qwen/BGE 模型直接按 manifest 中的固定 commit 拉取，不重复打包上传；项目 v2 包包含 Axis/Legend、前景/实例 checkpoint、两个 JSON 线性模型和 band-gap 模型/元数据，共 8 个文件，从 Hugging Face 仓库 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) 一次下载，完成压缩包与成员校验后再安装。下载器不会把缺失或未授权的资产伪装成可用状态。

项目权重不保存在源码 Git 中。普通使用者从 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) 的 `bundle/Mat-AI-model-assets-v2.tar.gz` 按固定 commit 下载；没有仓库访问权限或离线部署时，使用受控本地压缩包配合 `--local-release-archive`。两种方式都必须校验压缩包和 8 个成员的 SHA-256。

普通项目目录部署可直接运行下面命令。如果 `models/` 或单个权重文件是指向外部盘的软链接，下载器需要显式指定真实物理目录；否则软链接会被安全的越界保护拒绝。

```bash
MODEL_ARGS=()
if [ -L models ]; then
  MODEL_STORE="$(dirname "$(readlink -f models/Qwen3-14B-Q4_K_M.gguf)")"
  MODEL_ARGS=(--external-models-dir "$MODEL_STORE")
fi

"$PY" -m pip install -r deploy/requirements-model-download.txt

# 只预览将下载的资产
"$PY" scripts/download_model_assets.py \
  --profile full_demo "${MODEL_ARGS[@]}" --dry-run --json

# 下载文本对话资产；统一使用 Hugging Face 令牌登录，不把令牌写进命令或仓库
hf auth login
"$PY" scripts/download_model_assets.py \
  --profile chat "${MODEL_ARGS[@]}" --json

# 完整演示：公开模型 + 私有项目模型包；<commit> 使用私有仓库已核验的提交号
"$PY" scripts/download_model_assets.py \
  --profile full_demo "${MODEL_ARGS[@]}" \
  --release-repo qingzhouhh/Mat-AI-model \
  --release-revision <commit> \
  --allow-missing \
  --json

# 推荐：直接从本地 tar.gz 项目模型包安装（v2 包内为 8 个私有发布资产）
"$PY" scripts/download_model_assets.py \
  --profile full_demo "${MODEL_ARGS[@]}" \
  --local-release-archive /path/to/Mat-AI-model-assets-v2.tar.gz \
  --allow-missing --verify-hash --json

# 人工展开并核对过的私有发布目录；仍需逐个核对 manifest 路径与哈希
"$PY" scripts/download_model_assets.py \
  --profile full_demo "${MODEL_ARGS[@]}" \
  --local-release-dir /path/to/release-package \
  --allow-missing --verify-hash --json
```

公开模型下载如无法连接 `huggingface.co`，可临时使用 `HF_ENDPOINT=https://hf-mirror.com`；该镜像只用于下载，不用于登录、私有包或上传，也不要把 token 发给镜像。轴/图例权重若没有获得许可，只能保留在本机或私有模型仓库，不得提交到源码仓库或公开模型仓库。`--force` 只有在确认需要替换损坏文件时才使用；远端项目包会先按 `SHA256SUMS` 校验压缩包，再拒绝路径穿越、链接和重复 member，解压后逐个核对 manifest 的大小与 SHA-256，全部通过才替换目标。

`--local-release-archive` 只替代私有 v2 包的远端下载；如果同一个 profile 里的公开上游模型尚未安装，下载器仍会按 manifest 从 Hugging Face 获取。完全离线部署时，应先预置公开模型及其缓存，或使用只包含私有资产的清单执行本地安装。

manifest 批准的私有发布资产可先预演、再批量上传；上传前需在本机能访问官方 Hugging Face 端点并完成 `hf auth login`：

```bash
"$PY" scripts/upload_model_assets.py "${MODEL_ARGS[@]}" --dry-run --json
hf auth login
hf auth whoami
"$PY" scripts/upload_model_assets.py "${MODEL_ARGS[@]}" --execute --json
```

`MODEL_ARGS` 只映射 manifest 中的 `models/` 路径；`data/models/`、`training_runs/` 等仍留在项目根目录。上传前可以先用 `readlink -f models/axisLine.pt` 核对实际文件位置。

脚本只选择 manifest 中私有包的 8 个成员，把它们打成确定性 `tar.gz` 后与 `MODEL_CARD.md`、`LICENSE_AND_PROVENANCE.md`、`RELEASE_MANIFEST.json`、`README.md` 和 `SHA256SUMS` 作为一个 commit 上传；不上传公开 Qwen/BGE 模型或实验 runs，并强制保持仓库私有。使用 `--bundle-output bundle/Mat-AI-model-assets-v2.tar.gz` 可在不上传时先生成同一个压缩包做离线验收。`hf_R****` 这类脱敏文本不能用于登录，也不要向下载镜像发送 token。完整排查步骤见[模型资产与发布说明](docs/MODEL_ASSETS_AND_RELEASE_CN.md#33-hugging-face-登录与网络排查)。

如果已经从 Hugging Face 或其他渠道下载了 `Mat-AI-model-assets-v2.tar.gz`（也可能命名为 `mat-ai-models-v2.tar.gz`），需要手动上传到私有模型仓库或安装到服务器，按[模型包手动上传与安装说明](docs/MODEL_PACKAGE_MANUAL_UPLOAD_AND_INSTALL_CN.md)逐步操作；其中包含 8 个模型的用途、输入输出、SHA-256 和网页上传路径要求。

### 7.5 完整视觉/PDF 演示的额外依赖

核心源码和确定性工具可以只靠主环境运行；完整视觉与曲线演示还需要：

1. 主环境 `.venv/`（不在 Git 中，由 Python 3.12+ 在仓库根目录创建）。
2. `full_demo` 模型资产（对话、视觉、Axis/Legend、前景/实例、JSON 线性模型和 band-gap 模型）。
3. PaddleOCR 隔离环境 `.venv-paddle/`（不在 Git 中）。
4. Plottracer + RapidOCR 隔离环境 `.venv-plottracer/`（不在 Git 中；需要 Python 3.14）。
5. 可选的 `matcurvs_repo/` 上游源码 checkout（用于对照和完整上游链路）。
6. 可选的本地文献语料与 `data/index.json` 索引（不在 Git 中）。

具体安装步骤、环境变量和降级模式见[操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

### 7.6 可复现边界

**结论先说清：** 公开 Git 仓库可以复现源码、接口、配置、资产清单、依赖、测试和确定性算法；它不是“权重和环境的镜像包”。直接 `git clone` 后不会出现 `.venv/`，也不会自动出现模型或运行数据。按下表补齐后，源码和公开模型链路可以按 README 复现；完整视觉/曲线结果还取决于是否能取得授权模型包。

| 资产/层级 | Git 中是否包含 | `git clone` 后需要做什么 | 复现范围与边界 |
| --- | --- | --- | --- |
| 源码、API、MCP 接口、确定性算法、降级和重试逻辑 | 是 | 创建 `.venv`，安装 requirements，复制 `config.json` | 可复现；无需模型即可运行确定性工具和接口验收 |
| 主环境 `.venv/` | **否** | `python3.12 -m venv .venv` 并安装 `deploy/requirements-agent.txt` | 虚拟环境不进 Git，必须在使用者的机器创建 |
| OCR / Plottracer 隔离环境 | **否** | 分别创建 `.venv-paddle/`、`.venv-plottracer/`，按操作指南安装 | 缺失时对应能力 `unavailable` 或降级 |
| `config.json`、运行数据库、日志和输出 | **否** | 复制 `config.example.json`，按本机路径修改 | 避免把本机路径、Key 或用户数据提交到仓库 |
| 公开上游模型（Qwen3-14B、Qwen3-VL、Qwen2.5-VL、Qwen3-Embedding、BGE reranker） | **否** | 使用 `scripts/download_model_assets.py` 固定 revision 下载，或自行放入 `models/` | 有网络和磁盘即可复现公开模型行为；版本需固定 |
| 项目 v2 模型包（Axis/Legend、foreground、instance router、两个 JSON 模型、band-gap） | **否** | 从 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) 的 `bundle/Mat-AI-model-assets-v2.tar.gz` 按固定 commit 下载；访问受限时先 `hf auth login`，离线部署时用 `--local-release-archive` | 源码仓库不包含权重；按模型包许可证和访问权限分发，缺失时走显式降级，不能宣称复现完整视觉精度 |
| 官方 MatCurvs 未发布 checkpoint（如论文版 foreground/subfigure） | **否** | 只能按上游授权和发布状态单独取得 | 官方上游是 code-only；项目提供的是自己的适配层和替代 checkpoint，不能声称等价于官方权重 |
| 训练数据、合成标签、`training_runs/` 和重新训练 | **否** | 需另行取得数据、标注和训练归档，并按训练脚本配置 | 不能仅凭 Git clone 完整重训；公开仓库只提供训练/校验代码和模型发布边界 |

首次 clone 后可用下面的命令确认自己处在哪一层：

```bash
test -x .venv/bin/python || echo '主环境尚未创建，请回到 1.2 节'
"$PY" scripts/verify_model_assets.py --profile full_demo --allow-missing --json
./scripts/local_stack.sh status || true
# 启动服务后，再验证 MCP 与 HTTP 就绪：
# "$PY" scripts/check_mcp_stack.py --host 127.0.0.1
# curl -fsS http://127.0.0.1:8090/ready
```

`verify_model_assets.py` 的 `missing` 表示资产尚未安装，不等于脚本失败；`bundle/Mat-AI-model-assets-v2.tar.gz` 是本机构建物且被 `.gitignore` 忽略。只有在干净部署机上完成下载、SHA-256、加载和推理验收后，才能把“完整演示已复现”作为结论。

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
