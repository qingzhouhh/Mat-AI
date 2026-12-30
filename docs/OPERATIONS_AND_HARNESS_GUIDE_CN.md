# 本地部署、使用和 Codex 接入指南

本文写给第一次部署和使用 Mat-AI 的人，按“选部署方式 → 准备环境 → 启动 →
验收 → 使用 → 接入 Codex → 排障”的顺序写。每步都给出可以直接复制的命令。

第一次部署先看第 0 节选好目标，再按对应路线做；启动后用第 11 节的清单检查一遍。

---

## 0. 先选怎么用

Mat-AI 可以分成两层单独使用：

1. **完整 Agent**：包含 REST/SSE、SQLite Job、4 类 Worker、Agent Core、Request Router、Trace、Review 和 Artifact。
2. **MCP 工具层**：包含 7 个 MCP Server、44 个工具，可以被 Codex、Claude Code 或其他 Harness 直接调用。

| 使用目标 | 正确入口 | 编排者 | 经过 Mat-AI Job/Worker | 结果 |
| --- | --- | --- | --- | --- |
| 浏览器体验全部功能 | Studio / Chat / 工具实验室 | Mat-AI Agent | 是 | 进度、卡片、Trace 和 artifact |
| CLI、Python、REST 自动化 | `/v1/chat`、`/v1/tools/run`、`/v1/papers/process` | Mat-AI Agent | 是 | Job 结果、SSE、产物 |
| 让 Codex 调用材料工具 | Codex + 7 个 MCP Server | Codex | 否 | Codex 自己组织答案和调用顺序 |
| 让 Codex 调用完整 Mat-AI Agent | Codex 终端调用 REST，或新增薄 MCP bridge | Mat-AI Agent | 是 | 完整任务队列、Trace、Review 和 Artifact |

要注意：

- `.codex/config.toml` 只把 **MCP 工具**提供给 Codex；
- 它不会让 Codex 进入 Mat-AI 的 `agent/core.py`、SQLite Job 或 Worker；
- 仓库目前没有“完整 Agent MCP Server”。如果想让 Codex 通过 MCP 调用完整 Agent，需要加一个把 `ask_mat_ai` 转发到 `POST /v1/chat` 的简单 bridge。

### 0.1 最省事的部署路线

按目标选一条路线，不必一次把所有可选能力都配上：

| 部署目标 | 依次完成 | 完成标志 |
| --- | --- | --- |
| 先跑通文本 Agent、材料计算和 MCP | 1.1 → 2 → 3.2 → 3.4 → 3.5 | 页面可打开，`/ready` 可访问，7 个 MCP Server 共 44 个工具可初始化 |
| 体验完整图谱与 PDF 分析 | 1.1-1.7 → 2 → 3.1-3.5 → 4 | `/ready` 中对话、视觉、OCR、Plottracer 等已准备能力均为 `ok` |
| 让 Codex 直接使用材料工具 | 先完成文本 Agent 路线，再执行 5.1 | Codex 能看到 7 个 MCP Server、44 个工具 |
| 让 Codex 使用完整 Agent | 完成文本或完整部署，再执行 5.3 | Codex 可通过 REST 提交任务并读取 Job/SSE/Artifact |

如果暂时没有模型或完整的视觉文件，先用第 1.7 节的降级启动方式验证确定性能力。降级模式会
明确列出缺了什么，不会把没加载的模型说成可用。

### 0.2 6 类任务和 7 个 MCP Server 怎么对应

本项目中的 Skill 是对任务分类、调用顺序和证据要求的人类可读命名，不是单独的运行时插件或 Skill Engine；运行时策略由 Agent 代码实现。MCP Server 是工具所在的独立进程。
两者不是一一对应：`materials-calc` 同时承担图谱曲线计算和材料结构计算，
`materials-structure` 也同时用于材料查询和结构计算：

| 任务类别 | 对应 MCP Server | 覆盖能力 |
| --- | --- | --- |
| 图谱分析 | `matcurvs`、`materials-calc` | 曲线提取/计数、图型分类、XRD 与曲线指标计算 |
| 论文与 PDF 工作流 | `materials-document` | 正文解析、Figure/panel、曲线工作流和论文摘要 |
| 材料发现与材料档案 | `materials-property`、`materials-structure` | 名称/组成解析、Materials Project 查询/筛选和多材料性质对比 |
| 结构与确定性材料计算 | `materials-structure`、`materials-calc` | 组成解析、电荷/单位、晶体/XRD 和任务模板 |
| 文献证据与材料问答 | `materials-literature` | 本地静态文献和在线检索 |
| 实验记录与人工复核 | `materials-eln` | 实验记录、查询、修订与审批 |

所以当前是 **6 类 Skill、7 个 MCP Server、44 个工具**。除六个对应任务领域的
Server 外，同时用于图谱分析和结构计算的 `materials-calc` 是通用计算层，没有多出来
却没人用的服务。完整说明见 [`SKILLS.md`](../SKILLS.md)。

---

## 1. 准备环境

### 1.0 clone 之后先确认要跑什么

Git 仓库里只有源码、配置模板、文件清单、依赖、文档和检查脚本。`git clone` 之后，下面这些内容还要放到仓库根目录的固定位置：

> **重要：`git clone` 后不存在 `.venv/`、`.venv-paddle/`、`.venv-plottracer/`、`models/`、`data/`、`training_runs/` 或 `config.json`。** 这些内容由部署者按本文在本机创建或放置，`.gitignore` 已排除它们。首次运行 `local_stack.sh` 前，至少先完成 1.1 的主环境创建。

| 路径 | 内容 | 准备方式 | Git |
| --- | --- | --- | --- |
| `.venv/` | 主 Agent、API、Worker、MCP Python 3.12+ 环境 | 在根目录创建并安装 `deploy/requirements-agent.txt`（汇总三份依赖） | 否 |
| `.venv-paddle/` | PaddleOCR/PP-OCRv5 隔离环境 | Python 3.12；依赖见 1.2 | 否 |
| `.venv-plottracer/` | Plottracer + RapidOCR 隔离环境 | Linux + Python 3.14；依赖见 1.3 | 否 |
| `models/` | 公开上游模型与项目模型权重 | 上游 Hugging Face 仓库或项目模型页面 | 否 |
| `training_runs/` | 可选的原始训练归档/checkpoint 回退路径 | 仅在取得项目训练归档时准备 | 否 |
| `data/cache/paddlex/` | PP-OCRv5 推理模型缓存 | 首次联网下载，或离线预置 | 否 |
| `data/literature/`、`data/index.json` | 本地文献与 BM25 索引 | 放真实语料后运行 `build_index.py` | 否 |
| `data/` 其他目录 | 用户文件、输出、artifact、SQLite、日志和 socket | 运行服务时创建 | 否 |
| `matcurvs_repo/` | 可选外部 MatCurvs/MatDeplot 上游 checkout | 单独 clone 并固定提交 | 否 |
| `config.json` | 当前机器的模型地址、路径和参数 | 从 `config.example.json` 复制 | 否 |
| `data/runtime/security.env` | `api/dual` 入口 API Key 等凭据 | 受控生成并 `chmod 600` | 否 |
| 系统安装的 `llama-server` / Ollama | 对话模型推理程序 | 由 llama.cpp 或 Ollama 单独安装，不放 `models/` | 否 |

模型和组件放在哪：

| 模型 / 能力 | 位置 | 说明 |
| --- | --- | --- |
| `llama-server` 文本模型 | `models/Qwen3-14B-Q4_K_M.gguf` | 来源 `Qwen/Qwen3-14B-GGUF`；服务监听 `127.0.0.1:8080` |
| Ollama 文本模型 | Ollama 自己的模型库 | `ollama pull qwen3:14b`，不复制到仓库 `models/`；服务监听 `127.0.0.1:11434` |
| 视觉 VLM | `models/Qwen3-VL-4B-Instruct/`、`models/Qwen2.5-VL-7B-Instruct/` | Hugging Face 目录型权重；缺失则对应视觉阶段降级 |
| PaddleOCR | 环境 `.venv-paddle/`；缓存 `data/cache/paddlex/` | 模型由 PaddleOCR 按 `PP-OCRv5_server_det/rec` 加载 |
| Plottracer/RapidOCR | 环境 `.venv-plottracer/` | 解释器 `.venv-plottracer/bin/python`，CLI `.venv-plottracer/bin/plottracer` |
| Axis / Legend YOLO | `models/axisLine.pt` 或 `models/axis_yolo11_best.pt`；`models/legend.pt` 或 `models/legend_yolo11_best.pt` | 上游 MatCurvs checkpoint；路径必须与 `config.json` 一致 |
| 项目 foreground / instance | `models/mask2foremer_l1_q12_d3_h256_best.pt`、`models/instance_router_best.pt`；也接受 `training_runs/` 下的原始路径 | 项目训练的替代 checkpoint；缺失时跳过对应分支 |
| 小型排序模型 | `data/models/evidence_fusion_ranker_v3.json`、`data/models/curve_connection_scorer_v1.json` | 可选，缺失时使用确定性内置权重 |
| 本地带隙模型 | `models/band_gap_rf.pkl`、`models/band_gap_meta.json` | `predict_property` 使用；模型与元数据必须成对存在 |
| 可选 RAG 模型 | `models/Qwen3-Embedding-0.6B/`、`models/BAAI-bge-reranker-v2-m3/` | 缺失时直接使用 `bm25_only` |

`models/` 放模型权重，不放 `llama-server`、Ollama 这类独立运行组件。文件清单在 `deploy/model_assets.manifest.json`。公开上游模型按清单里的仓库和版本获取；项目模型都在 [qingzhouhh/Mat-AI-model · main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)。每个模型的任务、输入输出、线上作用和缺失时的行为见 [模型准备与校验](MODEL_ASSETS_CN.md)。

不要用空文件或假权重绕过 readiness 检查。缺少文件时保持 `unavailable`、`degraded` 或 `partial`，把限制如实标出来。

仓库提供 4 个轻量样例，位于 `examples/sample_data/`：显微图、XRD 图、合成峰位曲线和合成 Raman D/G 曲线。它们用于验证文件选择、图型分析、曲线计算和 Artifact 下载，不依赖外部模型、论文库或第三方样例。

| 目标 | clone 后要补什么 | 启动方式 | 怎么算通过 |
| --- | --- | --- | --- |
| 页面、REST、确定性与 MCP 工具 | 主 Python 环境、`config.json` | 降级模式 | 页面可打开，7 个 MCP Server 可列出 44 个工具 |
| 文本 Agent / Chat | 上述环境 + 一个对话模型服务 | 缺少视觉资产时用降级模式 | `/ready` 的 `capabilities.chat=ok`，并完成一次真实 `/v1/chat` |
| 完整视觉与曲线分析 | 对话模型 + `full_demo` 资产 + OCR/Plottracer 环境；需要上游官方链路时再准备 `matcurvs_repo/` | GPU 探针通过后正常启动 | 相关能力均 `ok`，模型、OCR、Plottracer 和 Worker 均可探测 |
| 完整部署 `ready=true` | 以上能力 + 真实本地文献及全部配置路径 | 正常启动并运行完整检查 | `/ready.ready=true` 且完整 readiness 脚本成功 |
| 本地文献检索 / RAG | `data/literature/`、`data/index.json`；启用 dense 时再加 RAG 模型与语义索引 | 正常启动 | 检索结果带真实本地来源；空库明确返回无证据 |

clone 后先看一眼当前状态，再继续安装：

```bash
git rev-parse --is-inside-work-tree
test -f config.example.json && echo '源码与配置模板已就绪'
test -x .venv/bin/python || echo '尚未创建 .venv；完成 1.1 后复测'
test -d models || echo '尚无模型目录；完成 1.5 或启用降级模式'
./scripts/local_stack.sh status || true
```

### 1.1 创建主 Python 环境和配置

要求 Python 3.12+。先克隆仓库，再在仓库根目录执行：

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

`deploy/requirements-agent.txt` 会组合 `requirements-api.txt`、`requirements-core.txt` 和
`requirements-vision.txt`。只部署 API 时可单独安装 `requirements-api.txt`；本地开发和
全量测试使用 `requirements-dev.txt`，它额外安装 `pytest`。

三个运行时文件的职责如下：

| 文件 | 用途 | 是否提交 |
| --- | --- | --- |
| `config.example.json` | 可移植配置模板 | 是 |
| `config.json` | 当前部署机的模型地址、路径和参数 | 否 |
| `data/runtime/security.env` | API Key 等运行凭据 | 否 |

`config.example.json` 中的路径是项目相对路径。部署机的绝对路径或密钥不得复制回公开仓库。

### 1.2 PaddleOCR 独立环境（完整视觉需要）

主 `.venv` 不安装 PaddleOCR，避免其依赖与 Agent、视觉模型和其他库冲突。当前 Linux CPU 部署验证过的组合是：

```bash
python3.12 -m venv .venv-paddle
.venv-paddle/bin/python -m pip install --upgrade pip
.venv-paddle/bin/python -m pip install \
  paddlepaddle==3.2.1 \
  paddleocr==3.8.0 \
  opencv-contrib-python==4.10.0.84 \
  numpy==2.3.5
```

PaddleOCR 首次加载 PP-OCRv5 时可能需要联网下载模型到 `data/cache/paddlex/`；离线或无外网节点应预先准备该缓存。

使用 GPU Paddle 或其他兼容版本时，保留相同入口接口，并通过环境变量覆盖解释器路径：

```bash
export MATERIAL_AGENT_PADDLE_PYTHON="/path/to/paddle-env/bin/python"
```

### 1.3 Plottracer 独立环境（完整曲线分析需要）

当前 Plottracer `0.2.0` 要求 Linux + Python 3.14，且未发布到 PyPI，需要从 GitHub 固定标签安装。`ocr` extra 会安装 RapidOCR 和 ONNX Runtime：

```bash
git clone --branch v0.2.0 --depth 1 \
  https://github.com/SMTG-Bham/plottracer.git .venv-plottracer-src
python3.14 -m venv .venv-plottracer
.venv-plottracer/bin/python -m pip install --upgrade pip
.venv-plottracer/bin/python -m pip install "./.venv-plottracer-src[ocr]"
```

安装后 CLI 位于 `.venv-plottracer/bin/plottracer`，与 `config.example.json` 中的 `plottracer_bin` 一致；常驻服务仍由 `local_stack.sh` 使用 `.venv-plottracer/bin/python` 启动。

如果机器没有 Python 3.14，可以不安装它并继续使用文本 Agent、确定性和轻量降级曲线链路，但必须把 Plottracer 标记为 `unavailable`，不能宣称完整曲线追踪已就绪。自定义环境路径时：

```bash
export MATERIAL_AGENT_PLOTTRACER_PYTHON="/path/to/plottracer-env/bin/python"
```

### 1.4 外部 MatCurvs 源码（可选）

`matcurvs_patch/` 是项目自己的生产适配层；完整上游源码需要在仓库外单独 checkout：

```bash
git clone https://github.com/yinliang420/matcurvs.git matcurvs_repo
git -C matcurvs_repo checkout ee46694a364c769cc604b2dfaf0858319d91dee0
```

项目按 `config.json`、`MATCURVS_REPO_DIR`、`MATCURVS_ROOT` 和默认 `matcurvs_repo/` 解析该源码。缺少它时保留轻量/降级链路，不复制上游源码进 `matcurvs_patch/`。

### 1.5 模型文件

所有模型资产以 [`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json) 为准。Git 仓库不下载权重，也不会在首次启动时自动拉取。

完整视觉链路至少涉及：

```text
models/Qwen3-14B-Q4_K_M.gguf
models/Qwen3-VL-4B-Instruct/
models/Qwen2.5-VL-7B-Instruct/
models/axisLine.pt                    # 或 axis_yolo11_best.pt，并让 config.json 指向实际文件
models/legend.pt                      # 或 legend_yolo11_best.pt，并让 config.json 指向实际文件
models/mask2foremer_l1_q12_d3_h256_best.pt
models/instance_router_best.pt
data/models/evidence_fusion_ranker_v3.json
data/models/curve_connection_scorer_v1.json
models/band_gap_rf.pkl
models/band_gap_meta.json
```

公开上游 Qwen 模型和项目模型都登记在 `deploy/model_assets.manifest.json` 中。项目模型共 8 个文件，统一列在 [qingzhouhh/Mat-AI-model · main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)，也可以由仓库脚本按固定 revision 下载到正确位置。`config.json` 中的 `axis_checkpoint`、`legend_checkpoint`、`foreground_checkpoint`、`instance_router_checkpoint` 等必须指向实际存在的文件。

安装下载依赖后，完整演示使用 `full_demo`；只准备文本 Agent 时使用 `chat`：

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-model-download.txt

"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile full_demo --json
```

只补 8 个项目模型时使用 `--profile project_models`；可选检索模型使用 `--profile rag`；需要先检查计划时加 `--dry-run`。也可以直接打开 [Mat-AI-model 页面根目录](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main) 手动下载，再按 [模型资产说明](MODEL_ASSETS_CN.md) 放置。

下载或放置完成后执行校验：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json
```

若 `models/` 指向外部权重盘，校验和下载脚本可追加 `--external-models-dir /path/to/real/models`。空文件不能通过就绪检查。上游仓库是 code-only，未提供论文使用的完整官方 foreground/subfigure checkpoint 与 raw40k 数据；这些缺失项登记在 manifest 的 `not_bundled` 中，缺失时保留降级状态。

### 1.6 本地文献、索引和可选数据

`data/` 不随 Git 提供；仓库只在 `examples/sample_data/` 提供 4 个轻量样例。只用确定性计算、文件解析或对话模型时，可以先保持本地文献为空；此时检索会明确返回“本地库未找到证据”。

需要从用户自己的 PDF 建立本地检索时，先把合法取得的 PDF 放入 `data/papers/`，再执行保留页码证据的三阶段链路：

```bash
mkdir -p data/papers
cp /path/to/*.pdf data/papers/
"$MATERIAL_AGENT_PYTHON" scripts/pdf_to_text.py
"$MATERIAL_AGENT_PYTHON" scripts/extract_knowledge.py --rule-only
"$MATERIAL_AGENT_PYTHON" scripts/build_index.py
```

`--rule-only` 不依赖对话模型；如果已经启动模型，可去掉该参数使用混合抽取。已有真实 `.md`/`.txt` 语料时，放入 `data/literature/` 后可直接建立稀疏索引；需要 dense 语义检索时再运行：

```bash
# 仅在已安装 dense embedding 模型时执行
"$MATERIAL_AGENT_PYTHON" scripts/build_semantic_index.py
```

`scripts/prepare_local_papers.py` 是“PDF 直接转 Markdown 全文”的兼容入口，不生成问答条目；它与上述三阶段链路二选一。同一批 PDF 经两条链路写入同一索引会产生重复片段。

空的 `data/index.json` 不能通过 readiness 语义检查。增强检索模型、Materials Project API Key 和在线文献凭据都是独立可选配置，按需写入本机配置或 `data/runtime/security.env`。

### 1.7 缺组件时怎么降级运行

只跑文本 Agent 时，只需要 Python 环境、`config.json` 和一个可用的对话模型服务。

完整视觉和曲线演示还需要：

- [模型准备与校验](MODEL_ASSETS_CN.md) 里列出的模型文件；
- PaddleOCR 独立 Python 环境，默认路径 `.venv-paddle/bin/python`；
- Plottracer 独立 Python 环境，默认路径 `.venv-plottracer/bin/python`；
- 本地文献、CIF/相库和用户文件目录。

如果组件还没备齐，可以允许降级启动；缺了哪些能力会在状态里显示：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

降级模式下进程能启动，但 OCR、Plottracer、视觉或本地索引会显示 `unavailable`/`degraded`，`status` 也可能返回非零。具体能力看 `/ready` 的 `capabilities`；进程在跑不代表能力就绪。

---

## 2. 配置和启动对话模型

`scripts/local_stack.sh` 不安装模型推理程序，但会管理已安装的 `llama-server`：启动时检查模型与二进制，后台运行并把日志写入 `data/logs/`，异常退出后有限次指数退避重启，`stop`/`restart` 也会停止或替换该进程。如果 `127.0.0.1:8080` 已有健康的外部服务，启动器会复用它，不会重复拉起。Ollama 后端由 Ollama 自身管理。

`config.example.json` 已给出完整配置。`ollama` 段决定客户端地址、模型名和后端类型，`llama_server` 段决定本机进程参数：

```json
{
  "ollama": {
    "base_url": "http://127.0.0.1:8080",
    "model": "Qwen3-14B-Q4_K_M.gguf",
    "backend": "llama-server",
    "timeout": 300
  },
  "llama_server": {
    "bin": "/path/to/llama-server",
    "model": "models/Qwen3-14B-Q4_K_M.gguf",
    "host": "127.0.0.1",
    "port": 8080,
    "context_size": 8192,
    "batch_size": 1024,
    "ubatch_size": 512,
    "gpu_layers": 0,
    "threads": 0,
    "extra_args": ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--temp", "0.6", "--top-p", "0.95", "--top-k", "20"]
  }
}
```

`llama_server.bin` 可以写可执行文件路径，或依赖 `PATH` 查找；`model` 可写绝对路径或相对项目根目录的路径。环境变量 `MATERIAL_AGENT_LLAMA_BIN`、`MATERIAL_AGENT_LLAMA_MODEL`、`MATERIAL_AGENT_LLAMA_PORT`、`MATERIAL_AGENT_LLAMA_GPU_LAYERS` 和 `MATERIAL_AGENT_LLAMA_ARGS` 会覆盖配置。GPU 节点将 `gpu_layers` 设为可放入显存的正整数（示例机为 `26`），CPU 节点保持 `0`。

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

配置完成后先查看解析结果，再启动服务栈：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/llama_server_manager.py inspect --json
./scripts/local_stack.sh start local
curl -fsS http://127.0.0.1:8080/health
```

监督器日志为 `data/logs/llama-server-supervisor.log`，模型进程日志为 `data/logs/llama-server.log`。若需要接管已有进程并验证自动恢复，请用 `local_stack.sh stop` 后通过服务栈重新启动。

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

### 2.3 vLLM：当前没有内置后端

当前代码支持的 `ollama.backend` 只有：

```text
llama-server  -> OpenAI-compatible /v1/chat/completions, /v1/models, /health
ollama        -> /api/chat, /api/tags, /api/embed
```

`agent/llm_provider.py` 会拒绝不认识的 backend，`agent/health_probes.py` 也只探测这两类后端。所以不要直接把 `config.json` 的 backend 改成 `"vllm"`。如果已经部署了 vLLM，要先做适配和验证：

1. 增加 `vllm` backend，或验证一个固定版本的 OpenAI-compatible 网关；
2. 验证 `/health`、`/v1/models` 和 `/v1/chat/completions`；
3. 验证 `max_tokens`、`temperature`、`top_p`、`repeat_penalty` 与上下文长度行为；
4. 验证 readiness 探测、模型名匹配、超时和错误回退；
5. 在真实模型服务上跑一次图谱、PDF 和普通问答，再把它写成已验证能力。

这些步骤做完之前，vLLM 不要写进 `config.json`，也不要在 `/ready` 或架构图里标为可用。当前支持的模型后端是 `llama-server` 和 Ollama。

---

## 3. 检查模型并启动 Mat-AI

### 3.1 检查模型文件

```bash
# 检查本地对话 GGUF；使用 Ollama 时改查模型服务
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile chat --json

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

`ok=true` 只说明文件存在且大小/已登记哈希符合清单，不代表 GPU 显存健康，也不代表模型精度。资产缺失时脚本返回退出码 `2`；`--allow-missing` 只适用于可选资产组，不代表缺失的模型已加载。公开上游模型按清单中的固定 revision 获取；项目模型从 [Mat-AI-model main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main) 获取，并通过 manifest 校验大小与已登记 SHA-256。

如下载器确认公开上游模型的路径、版本和来源计划，可运行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile chat --dry-run --allow-missing --json
```

项目模型同样由 `scripts/download_model_assets.py` 按清单中的固定 revision 下载到正确位置。

### 3.2 启动服务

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

### 3.3 三种部署模式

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

`api` 和 `dual` 的公开入口使用 `public` profile，`local` 和 `dual` 的 8090 使用 `local` profile；两种 profile 都由 `scripts/run_api.py` 启动同一个 `agent.api:app`，共用配置、请求校验、OpenAPI、SQLite Job、Worker、MCP 注册表和 Artifact 目录。profile 只控制监听地址、鉴权、身份授权和单进程限流，不复制业务路由。

`dual` 模式启动时和 `status` 时会自动检查两个入口是否一致：比较两个进程和当前工作区的源码、配置指纹，并核对 OpenAPI、健康状态、版本、网页资源、确定性接口和错误格式。排查时可单独运行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_api_consistency.py
"$MATERIAL_AGENT_PYTHON" scripts/check_api_consistency.py --summary
```

`aligned` 表示两个入口来自同一份运行快照；`mismatch` 表示至少一个入口还在跑旧代码、旧配置，或路由不同，这时执行 `./scripts/local_stack.sh restart dual`。

### 3.4 启动后检查

```bash
# API 与能力状态
curl -fsS http://127.0.0.1:8090/ready

# 进程与模式
./scripts/local_stack.sh status

# dual 模式：单独检查本地和公开入口是否来自同一份代码
if [[ "$(cat data/runtime/stack.mode)" == "dual" ]]; then
  "$MATERIAL_AGENT_PYTHON" scripts/check_api_consistency.py --summary
fi

# 7 个 MCP Server 初始化并列出工具
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1

# 协议层检查
./scripts/local_stack.sh check-http
./scripts/local_stack.sh check-stdio

# 配置、路径、模型和 Agent 核心检查
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py

# clone-safe 冒烟测试；完整部署再加 --require-models
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py --require-models
```

`check_agent_readiness.py` 用于完整部署检查：缺少任何已配置的模型文件或服务时会返回非零，并列出缺什么。降级模式主要用来排查确定性路径，不能据此说完整视觉能力可用。

预期结果：

```text
7 个 MCP Server 均可初始化，合计 44 个工具
8103-8109 可访问 /mcp
stdio 模式可启动独立 MCP 子进程
Agent 核心、配置路径、数据库和已声明资产符合预期
```

公网 `/ready` 只返回最小状态，不暴露内部端口和完整工具拓扑；详细探针通过鉴权后的 `/v1/diagnostics/readiness` 获取。

### 3.5 打开网页

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

浏览器选择文件后，页面通过 `/v1/uploads` 或 `/v1/uploads/archive` 提交文件，再创建 Job、读取 SSE/轮询并下载 artifact。

---

## 4. 使用 Mat-AI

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
  --question "分析这份图谱，提取曲线、峰值和可靠性" \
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

### 4.2 REST 和 SSE 调用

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

提交图片再分析：

```bash
curl -sS http://127.0.0.1:8090/v1/uploads \
  -F 'file=@/path/to/spectrum.png'
```

文件提交接口会返回 `path`。把它填入 `attachment_path`：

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

其中 `upload_xxx.pdf` 是文件提交接口响应里的 `path`，不是主机绝对路径；`paper.process` 要求附件为 PDF。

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

真实 Key 不得写入 README、脚本、TOML 示例或截图。

---

## 5. 在 Codex 里使用 Mat-AI

### 5.1 方式 A：Codex 调用 7 个 MCP Server

这是当前仓库直接支持的项目级 Codex 接入方式。

开始前先确认三件事：模型服务已就绪；服务栈已启动；`check_mcp_stack.py` 能看到 7 个 Server、44 个工具。Codex 的 MCP 配置只需要 `.codex/config.toml`，不需要把配置写成 `.jsonl`，也不需要真实令牌出现在仓库中。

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

已有 Codex 会话修改 `.codex/config.toml` 后需退出，并在仓库根目录重新启动 Codex，以重新发现 MCP Server。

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
列出当前可见的 MCP Server 和工具，确认是否为 7 个 Server、44 个工具。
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

### 5.3 方式 B：在 Codex 中调用完整的 Mat-AI

当前项目的 7 个 MCP Server 只提供工具层，不包括完整 Agent 的 `MaterialsAgent`、Job Store、Worker 和 Review 流程。要让 Codex 用上完整 Agent，有两种做法。

#### 方案 1：Codex 通过终端调用 REST

Codex 可以运行 shell 命令，因此可以直接提交 Job：

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "分析这份图谱，提取曲线、峰值和可靠性",
    "attachment_path": "upload_xxx.png",
    "session_id": "codex-demo",
    "answer_mode": "auto"
  }'
```

完整顺序是：先提交文件取得 `path`，再提交 `/v1/chat` 取得 `job_id`，最后读取 `GET /v1/jobs/{job_id}`、`GET /v1/jobs/{job_id}/events` 或 `GET /v1/jobs/{job_id}/result`：

```bash
# 1) 提交待分析文件
curl -sS http://127.0.0.1:8090/v1/uploads \
  -F 'file=@/path/to/sample.png'

# 2) 把上一步响应中的 path 填入 attachment_path
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "分析这份图谱，提取曲线、峰值和可靠性",
    "attachment_path": "upload_xxx.png",
    "session_id": "codex-demo",
    "answer_mode": "auto"
  }'

# 3) 读取任务
curl -sS http://127.0.0.1:8090/v1/jobs/JOB_ID/result
curl -N http://127.0.0.1:8090/v1/jobs/JOB_ID/events
```

这条路径复用 Mat-AI 的完整任务和追溯链，但编排仍由 Codex 发起。若在 `api` 或 `dual` 的 `8091` 入口调用，在请求头中携带 `Authorization: Bearer ...`；真实 Key 不得写入 Codex 的 TOML。

#### 方案 2：加一个简单的 MCP bridge（当前仓库没有内置）

如果希望 Codex 像调用其他 MCP 工具一样调用完整 Agent，可以新建一个轻量 MCP Server，只提供一个 `ask_mat_ai` 工具：

```text
Codex
  -> ask_mat_ai(question, attachment_path, answer_mode, session_id)
  -> POST /v1/chat
  -> 轮询 /v1/jobs/{job_id} 或读取 SSE
  -> 返回 Mat-AI 最终结果、Trace 和 Artifact 链接
```

这个 bridge 不复制计算逻辑，只做 HTTP 转发和状态读取。当前仓库尚未注册该 bridge，现有 7 个 MCP Server 仅表示工具层，不等同完整 Agent MCP。

### 5.4 各配置文件管什么

| 文件 | 作用 | 职责边界 |
| --- | --- | --- |
| `.codex/config.toml` | Codex 的 MCP 客户端配置 | 不是 Mat-AI 的业务配置，也不应提交真实令牌 |
| `AGENTS.md` | 项目级 Agent 行为约束 | 提醒优先调用工具、保留 provenance、不得伪造数值 |
| `config.json` | Mat-AI 服务端配置 | 包括模型地址、数据目录、MatCurvs 和检索参数 |
| `*.jsonl` | 训练数据、批任务清单或日志 | 不是 Codex 或 MCP 的配置文件 |

---

## 6. 模块和请求流程

### 6.1 主要模块

| 模块 | 是什么 | 处理什么逻辑 |
| --- | --- | --- |
| `agent/api.py` | API 入口 | 鉴权、文件提交、REST/SSE、Job 提交、Artifact 下载、readiness |
| `agent/request_router.py` | 快路由 | 根据附件类型、公式和问题语义给出资源队列提示；不打开图片、不调用模型 |
| `agent/job_store.py` | 持久化 Job | `queued → running → succeeded/failed/cancelled/needs_review`、幂等、重试、心跳和取消 |
| `agent/worker.py` | 资源 Worker | 按 `cpu/model/vision/gpu` 领取 Job，执行 Agent、工具、PDF、MatCurvs 或维护任务 |
| `agent/agent_service.py` | 常驻 Agent 服务 | 在 CPU Worker 中复用 Agent 和工具环境，减少重复导入与加载 |
| `agent/core.py` | Agent 编排 | 有界规划、工具选择、调用、证据校验、限制过滤和答案组织 |
| `agent/tool_registry.py` | 工具注册表 | 读取 `deploy/mcp_registry.json`，懒加载 44 个工具，路由 HTTP MCP 或进程内调用 |
| `agent/contracts.py`、`agent/tool_contracts.py` | 公共数据结构 | 坐标空间、单位、状态、置信度、超时、重试、错误归一化和 provenance |
| `agent/chart_analyzer.py`、`agent/analyzers/` | 图型规则 | 区分 XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/显微图并调用对应分析器 |
| `agent/paper_processor.py` | 论文处理 | PDF 正文、Figure/panel、曲线、结构化摘要、配方草稿和 ZIP 打包 |
| `agent/artifacts.py` | Artifact 管理 | 用户隔离、内容寻址、SHA-256、配额和下载 |
| `agent/trace_store.py` | Trace | 记录工具、参数摘要、尝试次数、耗时、状态、输入/输出哈希和错误 |
| `agent/review_store.py` | Review | 保存人工复核项和 `accept/reject/request_changes` 决策 |
| `mcp_servers/` | MCP Server 实现 | 将同一批工具以 stdio 和 Streamable HTTP 暴露 |
| `matcurvs_patch/` | 曲线提取链路 | 轴/图例/前景/实例路由、Plottracer、候选分离、标定和降级 |
| `web/` | 前端页面 | Studio、Chat、工具实验室、任务轮询和结果展示 |
| `deploy/` | 部署文件 | MCP 注册表、Compose、镜像、依赖和模型文件清单 |
| `scripts/` | 运行和验收入口 | 启停、健康检查、索引、模型校验、训练和安全检查 |

### 6.2 一次请求怎么走到 SSE

把 vLLM/对话模型、SSE、Worker、任务策略、MCP 和工具放在同一条线上，实际顺序是：

```text
[1] 模型服务（已支持的 llama-server/Ollama，或未来适配后的 vLLM）
      只负责文本规划、知识组织或由具体视觉工具调用的判断；
      不负责队列、重试、权限和最终证据。

[2] 入口：Studio / Chat / CLI / REST / 自动化脚本
      提交附件 -> 提交 agent.chat、paper.process 或 tool.run。

[3] FastAPI + Request Router + SQLite Job Store
      API 只做参数校验、鉴权、文件提交和 Job 创建；
      request_router.py 根据后缀、关键词和 answer_mode 给出保守的资源类提示；
      Job Store 立即持久化，返回 job_id，后续由 Worker 异步完成。

[4] 四类 Worker
      cpu/model/vision/gpu 各自领取匹配队列；
      Worker 维护心跳、租约、重试、超时和取消，并调用常驻 Agent 执行上下文。

[5] Agent Core + 任务策略（代码实现）
      Agent Core 做权威路由和有限步数规划；
      任务策略由 request_router、core、chart_analyzer/analyzers 与领域先验共同实现，
      选择确定性快路径、工具顺序、提示约束和证据校验规则。

[6] Tool Registry + MCP + Tools
      Tool Registry 读取 deploy/mcp_registry.json；
      优先经 Streamable HTTP MCP 调用 7 个常驻 Server 的 44 个工具，
      或按部署策略回退到 inprocess 同一实现；工具只产证据和数值。

[7] 返回格式、调用记录和产物
      工具输出统一为 ToolEnvelope；Agent Core 检查坐标、单位、状态和警告；
      Trace/Review/Artifact 落盘，答案只引用已返回证据。

[8] SSE 与轮询
      GET /v1/jobs/{id}/events 以 status、result、done 事件推送；
      SSE 断线时前端改用 GET /v1/jobs/{id} 轮询，最终状态以 SQLite 为准。
```

这张图解释了为什么只启动对话模型并不等于启动完整系统：模型服务是推理后端，Worker 和 Job Store 才是可靠执行层；Codex 通过 `.codex/config.toml` 直连 MCP 时，只使用第 [6] 层及以下，不会经过第 [3]–[5] 层的完整 Agent 流程。

### 6.3 一次图片请求怎么处理

```text
POST /v1/chat + attachment_path
  -> agent/api.py 保存文件记录并调用 request_router.py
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

### 6.4 一次 PDF 请求怎么处理

```text
POST /v1/papers/process 或页面提交 PDF
  -> paper.process
  -> PDF 正文/页码解析
  -> Figure caption 定位与 panel 切分
  -> 按 panel 进行图型识别、曲线提取或视觉降级
  -> 结构化摘要、实验条件、配方草稿与可靠性标记
  -> artifact：paper.json、paper.md、图表、曲线表、paper_bundle.zip
```

扫描件、复杂跨栏 Figure、缺少 caption 或图表不可解析时，结果会保持 `partial` 或 `degraded`，而不是补写不存在的数值。

### 6.5 材料问答和计算怎么走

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

当当前问题明确要求“典型/示例/示意/模板”形式的 XPS、XRD 或 EELS 图时，
Agent Core 会生成带“非实测数据”标识的示意 PNG 并注册为 Artifact。即使消息
中误带了附件，只要没有明确要求分析该附件，也按示意模板处理；要求分析上传
图谱、曲线或峰位时，则优先走实测分析。若同时明确要求附件分析和典型示意图，
两类产物分别标注来源，模板不参与实测定量。示例图只展示常见坐标轴和峰形，
不用于物相鉴定、价态判断或定量分析。

### 6.6 Task Skill 文档在代码里对应哪里

仓库根目录的 [`SKILLS.md`](../SKILLS.md) 是任务分类和“任务 → 工具”对照；它给使用者和代码 Agent 看，不是运行时插件，不存在由该文件动态装载的独立 Skill Engine，也不会让模型绕过工具直接给数值。六类任务和七个 MCP Server 的对应关系见第 0.2 节；具体落点如下：

| 落点 | 作用 |
| --- | --- |
| `AGENTS.md` | 约束 Codex 等代码 Agent 在本仓库里的行为；不是运行时计算模块 |
| `SKILLS.md` | 列出六类任务、工具顺序、限制，以及怎么接成 Codex Skill 目录 |
| `agent/request_router.py` | 对附件类型、化学式、XRD 等做保守的队列提示；不打开文件、不调用模型 |
| `agent/core.py` | `answer_mode`、确定性快路径、规划提示、选工具、检查证据和限定答案 |
| `agent/chart_analyzer.py`、`agent/analyzers/` | 图型识别和 XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/显微图领域规则 |
| `matcurvs_patch/characterization_priors.py` | XPS/EIS 等表征先验，供曲线工具和 Agent 共用 |
| `mcp_servers/` | 把 Skill 选中的能力包装成可追踪的 Tool；Skill 本身不做计算 |

所以新增“处理某类图表或材料问题”的 Skill 时，要写清触发条件、能用的工具、必需参数、证据检查、失败时的降级路径和不能下的结论；数值不能写死在 Skill 里。

### 6.7 资源类与状态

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

`request_id` 用来防止重复提交或冲突；重复提交同一个任务时沿用原来的请求 ID。

---

## 7. MCP 工具层

### 7.1 7 个 Server 分别是做什么的

| Server | 端口 | 工具数 | 能做什么 |
| --- | ---: | ---: | --- |
| `materials-calc` | `8103` | 13 | pymatgen/ASE、Pint、XRD、图像和曲线计算 |
| `materials-document` | `8104` | 10 | PDF、Figure/panel、论文摘要和批处理 |
| `matcurvs` | `8105` | 6 | 曲线提取、精提取、计数、共识计数、CV 计数和图型分类 |
| `materials-literature` | `8106` | 2 | 本地混合检索和在线检索 |
| `materials-property` | `8107` | 3 | 性质预测、Materials Project 查询/筛选、材料对比 |
| `materials-structure` | `8108` | 3 | 成分解析、材料解析、化学计量可行性 |
| `materials-eln` | `8109` | 4 | 实验记录、查询和人工审批 |

工具的真实名称、参数、超时、重试和只读属性以 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

### 7.2 通信方式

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

`materials-literature` 和 `matcurvs` 默认是共享常驻服务，避免多个 Worker 重复加载模型。想限制哪些服务不回退到进程内，可设置：

```bash
export MATERIAL_AGENT_SHARED_ONLY_SERVERS=materials-literature,matcurvs
```

### 7.3 MatCurvs 和 matcurvs_patch 怎么配合

两者是同一个曲线工具栈的两层，职责不同：

```text
matcurvs_repo/                 外部上游源码 checkout；不提交到主仓库
  └─ 提供上游 MatCurvs/MatDeplot 代码，按固定提交复现
matcurvs_patch/                本项目公开的生产适配层
  ├─ runtime_paths.py          安全解析外部源码路径和 import 路径
  ├─ lite_engine/curve_tracer  轻量轨迹与候选基础能力
  ├─ plottracer_adapter        常驻 Plottracer、坐标/轴/图例适配
  ├─ ink_router/evidence_rank  候选轨迹选择和证据融合
  ├─ curve_count_cv            传统视觉计数与图型分类信号
  ├─ characterization_priors   XRD/XPS/EIS 等领域先验
  └─ upstream/*.patch          两个上游训练稳定性 diff；不改写成上游源码
mcp_servers/matcurvs_tool.py  面向 Agent 和 Codex 的 MCP 工具入口（6 个工具）
scripts/plottracer_service.py 和 scripts/ocr_calibration_service.py
                               可选的常驻 OCR/Plottracer 服务
```

一次曲线请求的实际顺序是：

```text
extract_curves / extract_curves_precision
  -> matcurvs_tool 校验参数、图型与坐标空间
  -> matcurvs_patch 选择轻量/前景/Plottracer/视觉路由
  -> 可选调用 matcurvs_repo 的上游阶段或通过适配器调用常驻服务
  -> PaddleOCR/RapidOCR 做轴标定，失败时直接降级
  -> ToolEnvelope 输出坐标、峰位、置信度、warnings、caveat
  -> JSON/CSV/XLSX/overlay 写入 Artifact
```

复现说明：在仓库根目录执行以下命令准备外部代码。外部代码不复制进 `matcurvs_patch/`，权重或 raw 数据不进入 Git：

```bash
git clone https://github.com/yinliang420/matcurvs.git matcurvs_repo
git -C matcurvs_repo checkout ee46694a364c769cc604b2dfaf0858319d91dee0
```

当前 `official_hybrid_enabled=false`，原因是完整官方 checkpoint 和 raw40k 数据没有随 code-only 上游公开。项目仍可通过 `matcurvs_patch` 的替代链路进行曲线提取，但任何数字都必须附带 `coordinate_space`、`status`、`confidence` 和 `caveat`，并明确它不是官方 checkpoint 结果。

#### 权重为何不随源码仓库提供

1. 源码与权重分离：`.gitignore` 排除了 `models/`、`training_runs/`、`matcurvs_repo/` 和模型后缀，避免权重进入 Git 历史。
2. 公开上游 MatCurvs 仓库是 code-only，没有提供论文使用的完整 foreground/subfigure checkpoint 与 raw40k 数据；相关文件登记在 `deploy/model_assets.manifest.json` 的 `not_bundled` 中。
3. 项目使用的 8 个模型文件统一放在 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)，安装位置见 [模型资产说明](MODEL_ASSETS_CN.md)。第三方权重仍受各自许可和引用要求约束。

因此当前源码仓库可以复现适配层、工具接口、轻量/OpenCV/Plottracer 降级路径和验证规则；完整视觉能力需要下载对应模型，并让 `config.json` 指向实际文件。缺少官方 checkpoint 时，不得承诺复现论文官方精度。

### 7.4 降级、重试和通信速查

这部分用于排障；完整规则、状态字段和参数来源见[降级、重试和通信怎么工作](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。最关键的一点：`max_attempts` / `max_tries` 是**总尝试次数**，不是“首次之外再试几次”。

| 控制层 | 仓库默认/示例值 | 重试条件 | 失败后检查字段 |
| --- | --- | --- | --- |
| 对话模型 | `agent.max_tries=3`、`retry_backoff_sec=1` | 超时、连接失败、暂不可用等瞬时错误；指数退避，单次约封顶 30s | 作业错误码 `model_unavailable`；确定性工具仍可用 |
| 单工具调用 | 模型/只读类一般 2 次；确定性工具一般 1 次 | ToolPolicy 只对声明可重试的 `model_failure`；写工具非幂等不自动重放 | Trace 的 `attempt`、`max_attempts`、`retry_reason`、`fallback_tool` |
| Worker 作业 | 图谱/视觉/PDF 类示例 2 次；`agent.chat` 为 1 次 | 仅该 operation 明确列出的错误类（如 `timeout`、`model_unavailable`），且未超过总截止时间 | Job 的 `attempt_count/max_attempts` 和 `retry_scheduled` 事件 |
| MatCurvs 子进程 | `matcurvs.timeout_sec=300`、`max_tries=3`、`backoff_sec=2` | 上游 `run_chart.py` 子进程超时、OOM、CUDA error、连接重置或被 kill | `source`、`attempts`、`degradation_reasons`，随后按登记的替代链继续 |

网页任务传输的默认策略：SSE 连接超时 6s、空闲超时 45s，并推送 `answer_delta/status/result/done`。连续中断或 `*.tunnelmole.net` 公网域名时改用状态轮询，轮询间隔 1s，单个请求超时 15s，连续瞬态失败达到 24 次后停止等待。增量读取使用事件游标，不会反复拉取旧事件；新一次执行从 `sequence=1` 开始，界面会清空上一轮未完成文本。`401/403/404` 是凭证、权限或任务不存在错误，不重试，也不在无记录情况下切换传输。后台 Job 不因浏览器断开而取消。

MCP 传输由 `MATERIAL_AGENT_TOOL_TRANSPORT` 控制：`local_stack.sh` 默认使用 `auto`，先走 `8103-8109` 的 Streamable HTTP；失败时只有只读且不在 `MATERIAL_AGENT_SHARED_ONLY_SERVERS` 的 Server 才能回退 `inprocess`。`materials-literature` 与 `matcurvs` 默认共享常驻，避免每个 Worker 重复加载模型。`mcp_http` 强制 HTTP 不降级，`inprocess` 仅用于本地脚本和测试。

现场排查按以下顺序进行。进程存活或页面报错均不足以单独确定根因：

1. `./scripts/local_stack.sh status`：进程是否启动；
2. `./scripts/local_stack.sh diagnose`：一次检查 API、模型、Worker、GPU、MCP、隧道、Job 与近期工具耗时；
3. `curl -fsS http://127.0.0.1:8090/ready`：能力是 `ok`、`degraded` 还是 `unavailable`；
4. 浏览器 Network：本机普通域名看 `/v1/jobs/{id}/events`，隧道或 SSE 失败时看 `/v1/jobs/{id}?include_result=false` 轮询；
5. `GET /v1/jobs/{job_id}`：看 `attempt_count/max_attempts`、`error_code` 和状态；
6. `GET /v1/traces/{trace_id}`：看工具层每次尝试、fallback 和耗时；
7. 最终结果：同时看 `status`、`source`、`fallback`、`degradation_reasons`、`coordinate_space`、`review_required` 和 `caveat`。**Job `succeeded` 不等于科研结果 `ok`**。

---

## 8. 常驻服务、日志和数据放哪

常驻服务的目的是避免每个请求重复启动 Python、加载 OCR 或加载 Plottracer：

```text
data/logs/               各服务日志
data/runtime/            PID、Unix socket、部署模式、GPU 完整性报告
data/jobs/               SQLite Job 和事件
data/artifacts/          可下载产物
data/uploads/            用户文件（接口名保持不变）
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

## 9. 常见问题和排查

| 现象 | 常见原因 | 处理 |
| --- | --- | --- |
| `connection refused` | 服务栈未启动，或模型/API 端口不对 | 运行 `local_stack.sh status`，检查对应日志 |
| `share_studio.sh` 报 `.venv/bin/python: No such file` | clone 后尚未创建 `.venv`，或当前机器使用外部 Python 环境 | 新版脚本会自动解析可用解释器；仍失败时先执行 `export MATERIAL_AGENT_PYTHON=/path/to/python`，再运行 `./scripts/share_studio.sh status` 和 `share` |
| `/ready` 显示 `chat=unavailable` | llama-server/Ollama 没启动或 `base_url` 错误 | 先检查 8080 或 11434，再重启或修正 `config.json` |
| 配置 `backend: "vllm"` 后启动失败 | 当前仓库未内置 vLLM backend | 使用已支持的 `llama-server`/Ollama，或完成 2.3 节的适配与回归后再启用 |
| `/ready` 显示 `vision=degraded` | 视觉模型、OCR、Plottracer 或 GPU 完整性未通过 | 检查 `verify_model_assets.py`、隔离环境和 GPU 探针 |
| HTTP 401 | 正处于 `api/dual` 鉴权模式但请求未带正确 Key | 携带 `Authorization: Bearer ...` 或 `X-API-Key` |
| Codex 看不到工具 | 不在项目根目录、`.codex/config.toml` 未加载或 MCP 未启动 | 在根目录运行 `check_mcp_stack.py --host 127.0.0.1`，再启动 Codex |
| Codex 只看到工具，不会进入 Mat-AI Job | Codex 的 MCP 配置只连接工具层 | 用 REST 调用 `/v1/chat`，或增加 `ask_mat_ai` MCP bridge |
| stdio MCP 退出 | Python 路径错误、依赖缺失或 stdout 被调试输出污染 | 使用 `$MATERIAL_AGENT_PYTHON`；调试输出不得写入 stdio 协议流 |
| 工具返回 `insufficient_input` | 缺文件、页码、单位、比例尺、化学式或必需参数 | 补齐输入；`pixel` 坐标不作为真实物理量 |
| 工具返回 `degraded` | 模型/权重/OCR/坐标标定不完整 | 查看 `warnings`、`caveat`、`provenance` 和 `review_required` |
| PDF 结果 `partial` | 扫描件、无 caption、复杂 Figure 或解析失败 | 下载 JSON/CSV/XLSX 复核，必要时指定 `page`、`figure_label`、`requested_family` |
| GPU 相关任务失败或服务异常 | 显存不足、显存完整性故障或模型未加载 | 停 GPU 服务，运行 `check_gpu_memory_integrity.py`；未通过前用 `CUDA_VISIBLE_DEVICES=''` |
| 409 / 任务冲突 | `request_id`、幂等键或重复任务冲突 | 查询已有 Job；更换 ID 后重新提交新任务 |

---

## 10. 安全和使用限制

- 不要把 `config.json`、`security.env`、API Key、模型权重、用户文件或数据库提交到 Git、写进 README、截图或命令历史；
- MCP 8103-8109 默认只监听 `127.0.0.1`；外部访问必须经过 `api/dual` 模式、鉴权代理或受控隧道；
- `confidence` 和规则质量分不是统计正确率，不要写成“准确率”；
- `pixel`、`normalized_manual`、`x_real_y_pixel`、`real` 要原样保留，不能把像素 y 轴说成绝对强度；
- 本地文献是静态快照，默认不联网；只有明确调用在线检索工具时才访问开放来源；
- 缺少官方 MatCurvs 权重时，不能说当前替代链路复现了官方精度；
- GPU 进程在跑不代表显存健康，完整性检查失败时必须降级或换节点。

详细规则见 [图谱和曲线的计算规则](MATERIALS_ANALYSIS_CONTRACT.md)、[工具返回格式、重试和调用记录](TOOL_CONTRACTS_AND_TRACING.md)、[代码、模型和数据来源](PROVENANCE.md) 和 [模型准备与校验](MODEL_ASSETS_CN.md)。

---

## 11. 最少要执行的验收步骤

每个部署环境完成后，按顺序执行：

```bash
export MATERIAL_AGENT_PYTHON="${MATERIAL_AGENT_PYTHON:-$PWD/.venv/bin/python}"

# 1. API 与服务栈
curl -fsS http://127.0.0.1:8090/ready
./scripts/local_stack.sh status
if [[ "$(cat data/runtime/stack.mode)" == "dual" ]]; then
  "$MATERIAL_AGENT_PYTHON" scripts/check_api_consistency.py --summary
fi

# 2. 7 个 MCP Server / 44 个工具
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1

# 3. Agent、配置、依赖与模型服务
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py

# 4. 完整 Agent 确定性任务
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic --json

# 5. 选择一张图谱并通过 /v1/chat 或 Studio 分析
```

完成后再启动 Codex：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --no-auth --output .codex/config.toml
codex
```

在 Codex 里先列出工具，再调一个确定性工具和一个图片工具。如果工具调用正确，但回答里出现了工具没有给出的数值，先检查 Harness 的工具回传和提示约束，不要去改科学计算实现。

---

## 12. 其他文档

- [系统架构](ARCHITECTURE.md)
- [图谱和曲线的计算规则](MATERIALS_ANALYSIS_CONTRACT.md)
- [工具返回格式、重试和调用记录](TOOL_CONTRACTS_AND_TRACING.md)
- [降级、重试和通信怎么工作](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)
- [Agent 工具注册表](AGENT_TOOL_REGISTRY.md)
- [MatCurvs 适配模块](../matcurvs_patch/README.md)
- [MatCurvs 适配、优化和评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)
- [模型准备与校验](MODEL_ASSETS_CN.md)
- [MCP 配置示例](mcp-config.example.toml)
- [配置示例](../config.example.json)
