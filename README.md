# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)

Mat-AI 是一个面向材料科研的多模态 Agent 工作台，用来分析图谱、论文 PDF 和材料计算任务，并把每一步证据、限制和可下载产物保留下来。

它覆盖材料问答、XRD/Raman/XPS/EIS/电化学/UV-Vis/显微图分析、PDF 图表与曲线提取、CIF 与材料性质计算、Materials Project 查询、本地文献检索和实验记录。核心原则是：

> **确定性工具优先，模型按需参与；结果必须带来源、坐标空间、置信度、能力边界和复核状态。**

Mat-AI 不把“调用一次大模型”当作科研分析。能由公式、数据库、文件解析或视觉追踪完成的步骤优先交给确定性工具；模型用于任务规划、语义判断和结果组织；证据不足时明确返回 `degraded`、`needs_review` 或 `insufficient_input`。

> 帮助文档：[操作与 Harness 接入](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md) · [架构说明](docs/ARCHITECTURE.md) · [工具契约](docs/TOOL_CONTRACTS_AND_TRACING.md) · [模型资产与发布](docs/MODEL_ASSETS_AND_RELEASE_CN.md) · [MatCurvs 改动与收益](docs/MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)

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

## 架构

![Mat-AI 彩色架构图](docs/assets/architecture.svg)

一次任务的主链路如下：

```text
浏览器 Studio / CLI / Codex Harness
  -> FastAPI（REST、SSE、鉴权、上传）
  -> SQLite Job Store（任务、事件、重试、取消）
  -> 资源 Worker（cpu / model / vision / gpu）
  -> Agent Core 与 Request Router
  -> 7 个 MCP Server / 41 个工具
  -> 确定性计算库、视觉模型、OCR/Plottracer、文献索引、可选外部数据源
  -> Trace / Provenance / Review / Artifact
```

### Agent、Workflow、Tool、MCP、Skill、Artifact 的关系

| 概念 | 在 Mat-AI 中的职责 | 位置示例 |
| --- | --- | --- |
| Agent | 理解请求、选择路径、调用工具、组织有证据的答案 | `agent/core.py`、`agent/request_router.py` |
| Workflow | 固定顺序的可复用多步骤流程，例如 PDF → Figure → panel → 曲线 → 分析 | `agent/paper_processor.py`、`mcp_servers/document_tool.py` |
| Tool | 可单独调用、可校验输入的原子能力 | `mcp_servers/`、`matcurvs_patch/` |
| MCP Server | 用统一协议暴露一组 Tool 的服务边界 | `deploy/mcp_registry.json`、端口 `8103-8109` |
| Skill | 面向某类任务的路由策略、先验规则、提示模板和操作说明；不等同于计算结果 | `agent/request_router.py`、分析器先验、文档与提示模板 |
| Artifact | 可下载的结果文件及其来源，例如 JSON、CSV、XLSX、PNG、ZIP | `agent/artifacts.py`、`data/artifacts/` |
| Trace | 记录工具、参数、状态、耗时、错误和证据，用于复核与排障 | `agent/trace_store.py` |

`Skill` 在本项目中不是“绕过工具直接给答案”的模型权限。它可以描述何时走确定性快路径、何时需要模型、如何校验结果；真正的数值仍由 Tool 产生。

### 7 个 MCP Server / 41 个工具

| MCP Server | 端口 | 工具数 | 能力 |
| --- | ---: | ---: | --- |
| `materials-literature` | `8106` | 2 | 本地文献混合检索、显式在线开放文献检索 |
| `materials-property` | `8107` | 3 | 性质预测、Materials Project 发现/筛选、材料对比 |
| `materials-structure` | `8108` | 3 | 成分解析、材料解析、化学计量可行性筛查 |
| `materials-calc` | `8103` | 13 | pymatgen/ASE、单位/电荷/配方校验、XRD、图像与曲线计算 |
| `materials-document` | `8104` | 10 | PDF 解析、Figure/panel、曲线工作流、论文摘要 |
| `matcurvs` | `8105` | 6 | 曲线提取、精提取、曲线计数、图型分类 |
| `materials-eln` | `8109` | 4 | 实验记录、查询和人工审批 |

完整名称、输入参数、超时、重试和只读属性以 [`deploy/mcp_registry.json`](deploy/mcp_registry.json) 为准；工具说明见 [工具注册表文档](docs/AGENT_TOOL_REGISTRY.md)。

## 快速开始

### 1. 准备环境

要求 Python 3.12+。最小源码环境不需要先下载大模型；缺少模型时相关能力会显式降级。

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

`config.json` 是部署机本机配置，不进入 Git。所有公开配置路径都应保持项目相对路径；机器相关设置使用环境变量覆盖。

### 2. 启动服务

CPU 或最小降级模式：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local

./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

GPU 节点应先通过显存完整性检查，再启动完整视觉链路：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
./scripts/local_stack.sh start local
```

如果完整性检查失败，保持 `CUDA_VISIBLE_DEVICES=''` 或更换健康节点。进程存活不等于 GPU 可安全推理。

### 3. 打开页面

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

`local_stack.sh` 支持三种模式：

| 模式 | `8090` | `8091` | 适用场景 |
| --- | --- | --- | --- |
| `local` | 本机免鉴权 | 不启动 | 本机开发、CLI、同机 Harness |
| `api` | 强制鉴权 | 不启动 | 单一受控入口 |
| `dual` | 仅本机免鉴权 | 强制鉴权 | 本机体验 + 对外受控访问 |

外部访问必须经过鉴权反向代理或 `api/dual` 模式；不要把 `8103-8109` 的 MCP 端口直接暴露到公网。

### 4. 最小验收

```bash
curl -fsS http://127.0.0.1:8090/ready
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
./scripts/local_stack.sh check-http
./scripts/local_stack.sh check-stdio
```

预期：7 个 MCP Server 可初始化，合计发现 41 个工具。模型资产缺失时，业务 API 会报告对应能力为 `unavailable` 或 `degraded`，确定性计算和源码契约测试仍可运行。

## 三种使用方式

### 浏览器 Studio

Studio 负责上传、任务进度、结果卡片和 artifact 下载。长任务通过 SQLite 持久化队列执行；SSE 中断时会切换为短轮询，不会把连接断开误判为任务失败。

### CLI 与 REST

CLI 适合本机开发：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" \
  --answer-mode deterministic \
  --show-trace

"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析上传的图谱，提取曲线、峰值和可靠性" \
  --image /path/to/spectrum.png \
  --answer-mode auto
```

提交异步任务：

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"NaCl 的组成和摩尔质量是什么？","session_id":"demo"}'
```

常用接口：

```text
POST /v1/chat                       提交对话任务
POST /v1/tools/run                  显式调用单个工具
POST /v1/papers/process             论文 PDF 工作流
GET  /v1/jobs/{id}                  查询任务
GET  /v1/jobs/{id}/events           SSE 事件
GET  /v1/artifacts/{id}/download    下载产物
```

### Codex 与其他 Harness

Codex 可以作为 MCP 客户端调用 Mat-AI 的工具；也可以直接通过 REST 调用 Agent。两种方式共用同一份工具实现，不需要复制计算逻辑。

本机 Streamable HTTP MCP：

```bash
mkdir -p .codex
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 \
  --no-auth \
  --output .codex/config.toml
```

然后在仓库根目录启动 Codex。Codex 会读取项目级 `.codex/config.toml`，并能发现 7 个 MCP Server 和 41 个工具。`.codex/` 已被 `.gitignore` 排除，不应提交。

远程受控 MCP：

```bash
export MATERIAL_AGENT_MCP_TOKEN='replace-with-a-secret-token'
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host your-authenticated-host.example.com \
  --output .codex/config.toml
```

仓库根目录的 [`AGENTS.md`](AGENTS.md) 用于约束通用代码 Agent 的工作方式，例如优先调用工具、保留 provenance、不得伪造数值或泄露密钥。

**Codex 不需要 `.jsonl` 配置。** `.jsonl` 只在训练数据、批量任务或日志导出时使用，不是 Agent/MCP 配置文件。Codex 与 Mat-AI 的接入文件是 `.codex/config.toml`（或其他 Harness 自己的 MCP 配置）以及根目录 `AGENTS.md`。

## 模型资产与发布

Git 仓库只保存模型加载代码、配置模板、资产清单和验证脚本。模型权重、训练 checkpoint、训练数据、论文、上传文件、SQLite 数据库和评测缓存都不进入 Git。

统一清单是 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json)，当前包含三个资产分组：

| Profile | 用途 | 典型资产 |
| --- | --- | --- |
| `chat` | 文本规划与问答 | Qwen3-14B GGUF |
| `full_demo` | 完整视觉/图谱演示 | Qwen3-VL、Qwen2.5-VL、Axis/Legend YOLO、前景与实例模型 |
| `rag` | 可选 dense 检索与重排 | Qwen3-Embedding、BGE reranker |

Profile 是资产分组，不是准确率档位。模型缺失、大小不符或哈希不符时，相关能力必须标记为 `unavailable` 或 `degraded`。

```bash
# 检查完整演示资产是否存在
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --json

# 同时验证已登记的单文件 SHA-256
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

# 可选 RAG 资产允许缺失
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

推荐发布方式：公开预训练模型从 Hugging Face 固定 revision 下载；项目 checkpoint 放私有对象存储或版本化 Release 包，并附 `SHA256SUMS`、来源、许可证和降级说明。项目自身 Apache-2.0 许可证不覆盖第三方权重、论文图片或受限 checkpoint。详细规则见 [模型资产与发布说明](docs/MODEL_ASSETS_AND_RELEASE_CN.md)。

## MatCurvs：补丁、收益与负结果

`matcurvs_patch/` 包含两类内容：对上游 MatCurvs 的小范围真实 diff，以及本项目新增的生产适配与确定性规则。上游 MatCurvs 代码是 MIT License，但论文使用的完整 checkpoint 和 raw40k 数据未随 code-only 仓库公开，因此当前 `official_hybrid_enabled=false`，不能宣称复现官方 `45.8%`。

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

### 负结果与公开边界

以下实验没有带来稳定净收益，因此**不随公开仓库分发**：

| 负结果 | 原因 |
| --- | --- |
| `crossing_repair` | 在估计交叉点交换尾段，只在局部样例有效，固定 Hold 子集未形成稳定收益 |
| `trajectory_repair` | 缺口线性补点和平滑容易制造图里不存在的假结构，且指标回退 |
| `centerline_tracer` | 多组中心线路径/实例分配方案未超过锁定基线，未进入生产路径 |

`postprocess.py`、`foreground_engine.py`、`precision_engine.py`、`centerline_model.py` 和 `embedding_model.py` 仍被生产路由或公开工具引用，因此保留；默认行为继续受开关、质量门禁和降级规则约束。报告实验结果时必须同时说明数据、K 策略、缓存状态、checkpoint 和坐标口径。

## 可信性与坐标边界

典型结果同时保留：

- `status`：`ok`、`degraded`、`insufficient_input`、`not_trained` 等；
- `coordinate_space`：坐标是否为真实物理量；
- `confidence` / rule-quality score：规则自检分，不是“正确概率”；
- `warnings`、`caveat`、`review_required`：能力边界和人工复核原因；
- `provenance`、trace、artifact：来源、调用链和可下载文件。

```text
pixel / normalized_manual   只能做形状、候选峰或相对比较
x_real_y_pixel              x 轴已恢复真实物理量，y 仍是像素或相对值
real / x_real_y_real        才允许进入要求双物理轴的定量计算
```

例如，峰高不等于峰面积；XPS 价态面积比需要背景、峰形和灵敏度约束；图谱不能替代 Rietveld 原始输出；Raman `I_D/I_G` 必须说明峰高比还是面积比及其基线、窗口；没有频率轴的 EIS 图不能做电路拟合。

## 已知限制

1. **重合、相切、交叉和长遮挡曲线**仍可能产生身份歧义；自动 K、图例绑定和端点范围需要复核。
2. **y 轴常为像素坐标**，因此很多输出只能是 `x_real_y_pixel`，不能报告绝对强度、面积或元素含量。
3. **PDF 复杂子图、跨栏 Figure、扫描件**仍可能出现 panel 切分或 caption 绑定错误。
4. **本地文献是静态快照**。实时检索只有在用户明确调用在线来源时才发生；通用模型知识必须与本地证据分开标注。
5. **官方 MatCurvs 权重缺失**，当前替代链路的数字不能宣称为官方 checkpoint 结果。
6. **GPU 显存完整性必须单独验证**。探针失败时视觉模型应降级，不能把进程存活当作硬件健康。

## 项目结构

```text
Mat-AI/
├─ agent/                    # API、Worker、Agent Core、路由、契约、存储与分析器
├─ mcp_servers/              # 7 个 MCP Server 和 41 个工具实现
├─ matcurvs_patch/           # 生产适配、规则、模型定义和上游 diff
├─ web/                      # Studio、Chat、工具实验室与前端资源
├─ deploy/                   # MCP 注册表、Compose、Dockerfile、模型资产 manifest
├─ scripts/                  # 启动、验收、索引、训练/评测与发布检查（见 scripts/README.md）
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
