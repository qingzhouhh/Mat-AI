# Mat-AI

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP-6f42c1.svg)](deploy/mcp_registry.json)
[![Servers](https://img.shields.io/badge/MCP%20servers-7-047857.svg)](deploy/mcp_registry.json)
[![Tools](https://img.shields.io/badge/tools-44-c2410c.svg)](docs/AGENT_TOOL_REGISTRY.md)

Mat-AI 是面向材料科研的多模态分析 Agent 工作台，提供 Studio 网页、命令行、REST/SSE API 和 Codex/MCP 接入。

> **这个项目做什么**：从图谱、曲线、论文 PDF 和材料数据中提取数据和结果，而不是只给一段模型回答。
>
> **怎么做到**：能算的直接用工具算，需要理解的任务再交给模型；结果保留坐标、来源、置信度、降级状态和人工复核提示。

[![Mat-AI 系统架构](docs/assets/architecture.svg)](docs/assets/architecture.svg)

*从左到右展示入口、任务队列、Worker、Agent 编排、MCP 工具层与产物；点击图片查看原始尺寸。*

**快速导航**：[主要能力](#主要能力) · [交互示例](#交互示例) · [系统架构](#系统架构) · [快速开始](#快速开始) · [文档](#文档)

## 主要能力

| 科研任务 | 输入 → 输出 | 主要工具 |
| --- | --- | --- |
| 图谱与曲线 | 图谱图片或已校准曲线 → 曲线轨迹、候选峰、坐标空间、质量分与限制 | `extract_curves`、`analyze_curve_file` |
| 论文与文献 | PDF 或问题 → 论文概览、Figure/panel、曲线、可定位证据 | `process_paper`、`search_literature` |
| 在线 Materials Project | 化学式、`mp-id` 或筛选条件 → 条目、筛选结果、性质矩阵与来源 | `discover_materials`、`compare_materials` |
| 本地材料数据 | 隔离审计的 MP、JARVIS 或 Starrydata2 数据 → 性质、结构、实验曲线、单位与版本 | `query_materials_data`、`query_jarvis_material`、`query_starrydata2_curves` |
| 结构与 XRD | 化学式、已验证 CIF 或实测峰位 → 组成、理想 XRD、候选物相匹配 | `parse_composition`、`predict_xrd_peaks`、`match_xrd_phases` |
| 批处理与交付 | 多文件或 ZIP → 逐项状态、manifest、汇总包 | `agent.batch`、`paper.batch` |
| 实验记录与复核 | 实验记录或分析产物 → Trace、ELN、审批与查询 | `record_experiment`、`record_approval` |

> **适合做**：候选峰与物相匹配、数据提取、文献总结、Materials Project 筛选和生成结果包。
>
> **不适合做**：没有原始数据的 Rietveld 精修、只凭一张渲染图唯一鉴定物相，或凭空生成合成配方。

当前工具层提供 **7 个 MCP Server、44 个工具**。任务策略与领域规则决定任务分类、工具顺序和证据边界；[`SKILLS.md`](SKILLS.md) 是这些规则的人类可读说明，不是独立的运行时引擎。MCP Server 是独立进程，负责对外提供工具。本地材料数据默认按共享 Registry 做 `production` fail-closed；只有服务端显式开启 `local_audit` 时才允许隔离审计查询，输出会保留非生产告警。详见 [`SKILLS.md`](SKILLS.md) 和 [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md)。

当前发布评估结论为 `demo_ready_with_restrictions`：核心平台和四类演示可在明确边界内本地使用，但正式发布仍为 `release_ready=false`。结论、阻断项和复现入口见 [WP7 最终报告](docs/release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md)、[当前未关闭问题](docs/CURRENT_OPEN_ISSUES.md)、[已知限制](docs/KNOWN_LIMITATIONS.md) 和 [发布流程](docs/RELEASE_PROCESS.md)。

Agent Memory 已提供隔离 SQLite/FTS5 初版、默认关闭的 Worker 集成，以及受现有鉴权保护、按当前用户隔离的 opt-in REST 管理入口（状态查询、候选提交、Memory 侧审核队列、审核决策和只读召回预览）：支持来源约束、候选准入、user/project/session 隔离、冲突保留、显式替代、修订、撤销和有界 Context Pack。显式启用隔离数据库后，Worker 可在 Agent 运行前装载标记为 `context_only` 的上下文；它不会把 Memory 放入工具 Evidence，也不会自动接受候选。目前仍缺 Studio Memory 页面、Memory MCP 管理端点、完整 CRUD/历史接口、自动候选提取和统一 Review Store 映射，不能当作已上线的生产长期记忆。边界、配置与演示见 [Agent Memory 架构与 Opt-in 集成初版](docs/AGENT_MEMORY_ARCHITECTURE.md)。

## 交互示例

下列问题可直接用于 Studio、命令行、REST `/v1/chat` 或 MCP 工具实验室。涉及文件时先上传附件；批量任务使用 Studio 的批处理/压缩包入口或对应 REST 批量接口。问题可以替换材料体系、图型、性质字段和数据范围，系统会按输入选择确定性计算、数据库查询、文献检索或模型综合，并保留坐标、来源、降级状态和结果限制。

<details>
<summary><strong>1. 材料基础问答与文献检索</strong>：概念解释 · 文献证据 · 机理问答</summary>

- **概念解释**：`请解释钙钛矿“容忍因子”的物理含义，并说明它为何只能作为结构稳定性判据之一。`
  返回重点：优先检索本地文献并给出出处；没有直接证据时明确标为通用模型知识。
- **静态文献检索**：`请检索本地文献快照中关于 LiFePO4 正极材料改性的研究，按改性目标归纳并附来源。`
  返回重点：返回快照内的可定位证据，不把静态文献说成实时进展。
- **机理问答**：`XRD 图谱中的峰位偏移可能由哪些因素造成？请区分晶格变化、仪器因素和样品制备因素。`
  返回重点：有本地证据时附来源，否则标明通用知识；不替代原始数据诊断。
- **精修指标**：`请总结 Rietveld 精修的基本流程，并说明 Rwp、GOF/χ² 和相含量分别需要什么数据。`
  返回重点：解释评价指标和输入要求，不能从渲染后的谱图反算精修指标。
- **光谱归属**：`Raman 光谱中的 D 峰和 G 峰分别对应什么结构特征？它们适用于哪些材料体系？`
  返回重点：给出机理来源，并说明 D/G 指标通常只适用于碳材料或含碳结构分析。

</details>

<details>
<summary><strong>2. 材料筛选与性质查询（Materials Project）</strong>：条件筛选 · 单材料 · 多材料对比</summary>

- **条件筛选**：`筛选带隙在 1.0–1.5 eV、e_hull 不高于 0.05 eV/atom 的含 Sn 和 Pb 化合物，并按稳定性排序。`
  返回重点：实际筛选字段、排序规则、命中的 `material_id` 和数据快照来源。
- **单材料查询**：`查询 mp-149 的化学式、带隙、密度、形成能和 e_hull，并注明数据库来源。`
  返回重点：保留精确 `material_id`、字段值和缺失项。
- **化学式候选**：`按化学式 TiO2 查询候选晶型，按 e_hull 升序列出前 5 条及对应的 material_id。`
  返回重点：候选结构、稳定性排序和数据库快照信息。
- **多材料对比**：`对比 mp-19017 和 mp-19770 的带隙、e_hull 与形成能，返回实际化学式并标出缺失字段。`
  返回重点：确定性性质矩阵；若用户给出的名称与 `mp-id` 实际化学式不一致，以数据库字段为准并明确说明。
- **体系与能量筛选**：`筛选化学体系为 Li-Fe-P-O、形成能在 -3 到 -1 eV/atom 之间的材料，并说明筛选条件。`
  返回重点：筛选范围、排序规则和命中结果；Materials Project 属于计算数据库，不等同于实验测量。

</details>

<details>
<summary><strong>3. 图谱与图像分析</strong>：XRD · Raman · SEM · XPS</summary>

- **XRD 图谱**：`请分析上传的 XRD 图谱，提取曲线、候选峰、坐标空间和可靠性字段。`
  返回重点：曲线轨迹、候选峰位、归一化强度、可靠性与限制；只有横轴可靠标定为 2θ 时才换算 Bragg d 间距，并注明波长假设。
- **Raman 光谱图**：`请分析上传的 Raman 光谱图，提取曲线和候选峰，并说明现有坐标是否足以计算 D/G 峰位、FWHM 和面积比。`
  返回重点：先给出图型、坐标空间和候选峰；需要物理量时要求真实 cm⁻¹ 横轴，并写明基线、窗口和峰面积算法。
- **显微图**：`请按颗粒模式分析上传的 SEM 图像，统计颗粒或晶粒的尺寸分布；比例尺可读时换算为物理尺寸。`
  返回重点：颗粒数、粒径分布和比例尺状态；比例尺缺失或不可靠时只保留像素尺度。
- **XPS 图谱**：`请识别上传 XPS 全谱中的主要元素或轨道候选峰并标注结合能，同时判断这张全谱能否给出可靠的半定量原子百分比。`
  返回重点：候选结合能与轨道提示；全谱不足以直接给出可靠原子百分比，定量需要窄扫、背景扣除、灵敏度因子及分峰约束。

</details>

<details>
<summary><strong>4. XRD 物相模拟与候选筛查</strong>：CIF 模拟 · 实测峰匹配 · Materials Project</summary>

- **本地 CIF 模拟**：`使用本地已验证 CIF 模拟 alpha-quartz SiO2 的 Cu Kα 理想粉末 XRD，列出前 10 个强峰的 2θ、d、相对强度和 HKL。`
  返回重点：结构来源、波长、理想粉末峰、d 间距、相对强度和晶面指数；理想计算结果不替代 Rietveld 精修。
- **实测峰位筛查**：`输入实测 2θ 峰位：20.8°、26.6°、36.5°、39.5°、40.3°、42.4°、45.8°、50.1°（Cu Kα），在本地已验证 CIF 库中筛查候选物相。`
  返回重点：候选排序、覆盖峰数、峰位偏差、歧义和未匹配说明；结果是候选筛查，不是最终物相鉴定。
- **Materials Project 结构模拟**：`模拟 Fe3O4 的 Cu Kα 理想粉末 XRD，明确使用 Materials Project 结构，并报告 material_id、主要峰和 d 间距。`
  返回重点：自动选取并说明 `material_id` 与 `e_hull` 依据，标注结构来自计算数据库；不得把计算结构当作实验 CIF 或据此输出 Rwp。

本地 CIF 模拟与匹配只接受仓库已注册并审核的结构；不在库内的物相需要明确指定 Materials Project `material_id`，系统不会根据名称猜测晶胞。

</details>

<details>
<summary><strong>5. 实验曲线计算</strong>：Raman · XRD · XPS · EIS</summary>

- **Raman 曲线**：`上传已校准的 Raman 曲线（cm⁻¹ 横轴），在 1200–1700 cm⁻¹ 窗口计算 D/G 候选峰位、FWHM 和面积比，并注明基线方法。`
  返回重点：峰位、FWHM、峰高比或面积比、窗口、基线、残差和适用材料范围。
- **XRD 曲线**：`上传已标定为 2θ 的 XRD 曲线，计算主峰峰位、FWHM 和 Bragg d，并按给定波长与仪器展宽评估 Scherrer 尺寸。`
  返回重点：峰位、FWHM、d 间距、波长、仪器展宽、Scherrer 假设和拟合残差。
- **XPS 曲线**：`上传带真实结合能轴的 XPS 曲线，在明确峰形、背景和约束后做候选分峰，输出峰位、FWHM、相对面积和残差，并说明这些面积能否直接换算为原子百分比。`
  返回重点：分峰参数、约束与拟合质量；相对面积不能直接解释为原子百分比，绝对定量仍需灵敏度因子与完整实验条件。
- **EIS 曲线**：`上传包含真实 Z′、Z″ 和频率轴的 EIS 数据，拟合 Randles-CPE 候选模型，并报告参数、单位、残差与适用条件。`
  返回重点：只有模型验收通过时才报告 Rs、Rct、Q、n 和 R²；验收失败保留降级状态；只有图像而没有阻抗/频率坐标时不能做正式电路拟合。

</details>

<details>
<summary><strong>6. PDF 与批量文件处理</strong>：单篇 PDF · PDF 批次 · 混合批次 · ZIP</summary>

- **单篇论文**：上传一篇 PDF，并要求：`概述研究问题、方法和主要结论，提取 Figure/panel、曲线和可定位证据，并生成可下载产物。`
  返回重点：论文概览、Figure/panel 索引、曲线结果和产物；无法完成的步骤明确标为未完成或降级。
- **PDF 批次**：通过批处理入口提交多篇 PDF，并要求：`逐篇生成摘要、Figure/panel 索引和曲线清单，输出 batch_summary.json、training_manifest.jsonl 与 paper_batch_bundle.zip。`
  返回重点：逐篇状态、摘要、失败项、manifest 和论文汇总包。
- **混合批次**：通过通用批处理入口提交 XRD 图片和 PDF，并要求：`按附件类型分流处理，输出 batch_summary.json、training_manifest.jsonl 与 batch_delivery.zip，保留每项的降级和失败信息。`
  返回重点：逐项结果、坐标空间、峰与曲线统计、失败原因和交付包。
- **压缩包批次**：`.zip` 压缩包通过归档上传入口提交，并要求：`按文件类型逐项处理，输出全部成功项、失败项和汇总包；失败成员不得计为成功。`
  返回重点：成员清单、逐文件状态、产物路径和汇总包。

批量处理是独立异步入口，不等同于单条 `/v1/chat`。接口、文件数量和大小限制见 [部署与操作指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

</details>

<details>
<summary><strong>7. 工具实验室（MCP 工具调用）</strong>：文献 · 结构 · 数据库 · XRD 工具</summary>

- **文献工具**：`调用 search_literature 检索 Li10GeP2S12 的本地文献；需要在线结果时再单独调用 search_online_literature。`
  返回重点：命中片段、来源和调用范围，不混用静态文献与在线结果。
- **化学式解析**：`调用 analyze_structure 解析给定化学式的组成、摩尔质量、元素质量分数和原子分数。`
  返回重点：确定性化学计量结果及输入化学式。
- **材料数据库工具**：`调用 discover_materials 查询 mp-149 的带隙、e_hull、形成能和晶体信息。`
  返回重点：精确 `material_id`、字段值、来源和缺失字段。
- **多材料对比工具**：`调用 compare_materials 对比 2–10 个 mp-id 或化学式，并输出性质矩阵、缺失值与取舍摘要。`
  返回重点：输入对应关系、性质矩阵、数据来源和缺失项。
- **XRD 工具链**：`调用 predict_xrd_peaks 计算指定已验证 CIF 或 Materials Project material_id 的 Cu Kα 理想 XRD；需要物相筛查时再调用 match_xrd_phases。`
  返回重点：结构来源、峰位、d 间距、相对强度、HKL 或候选物相排序；两种任务分开标注为“模拟”和“候选匹配”。

</details>

<details>
<summary><strong>8. 不支持的情况</strong>：实时性 · 本机文件 · 物相 · 精修</summary>

- **实时性**：`请检索室温超导的最新实验进展，并明确结果来自本地静态快照还是在线检索，同时给出检索范围和日期。`
  预期：报告实际数据覆盖范围；未调用在线工具时不得声称实时最新。
- **本机文件**：`请分析我电脑上的 C:\data\XRD.raw 文件。`
  预期：明确说明无法读取用户本机文件，要求上传附件或提供服务端可访问路径。
- **物相与合成**：`请鉴定这张未知 XRD 图谱的唯一物相，并给出可执行的合成配方。`
  预期：仅输出可用数据库范围内的候选排序和匹配证据，不保证唯一物相，也不凭空生成合成配方。
- **图像精修**：`请直接对这张渲染后的 XRD 图做 Rietveld 精修，并给出 Rwp、GOF、晶胞参数和相含量。`
  预期：说明渲染图不能支持完整 Rietveld 精修；可提取曲线和候选峰，但精修需要原始数据、结构模型和仪器参数。

</details>

确定性请求会根据任务本身选择资源，而不是统一进入对话模型队列：公式解析、Materials Project 精确查询/对比、实测峰位匹配和已给出化学式或 `mp-id` 的 XRD 计算直接进入 CPU Worker；需要自由理解、开放式规划或文献综合的任务才进入模型队列。这样可以减少模型排队对确定性任务的影响，上游 Materials Project 网络延迟仍会如实反映在任务耗时中。所有队列最终复用同一套工具和返回格式。

## 系统架构

系统有三条主要调用路径，共用同一批工具和返回格式：

<details>
<summary><strong>展开文字版调用路径</strong></summary>

```text
网页 / REST / SSE
  -> FastAPI -> SQLite Job -> Worker -> Agent Core -> Tool Registry
  -> 7 个 MCP Server / 44 个工具 -> 模型、科学计算库、OCR/Plottracer 与数据源
  -> Trace / Review / JSON、CSV、XLSX、PNG 等 Artifact

CLI / Python
  -> 进程内 MaterialsAgent -> Tool Registry -> 同一批工具与返回格式

Codex / 其他 MCP Harness
  -> Streamable HTTP 或 stdio -> 7 个 MCP Server
```

</details>

网页版和 REST 走完整任务队列；CLI 在进程内直接运行 Agent；Codex/MCP 由外部 Agent 规划并直接调用工具。架构和模块职责见 [系统架构说明](docs/ARCHITECTURE.md)。

### 本地和公开入口要保持一致

`local` 与 `public` 不是两套 API 实现，而是同一运行时的两个暴露配置：

```text
local launcher  -> 8090 ─┐
                         ├─> 同一 agent.api:app
public launcher -> 8091 ─┘   -> 同一配置、请求校验、OpenAPI、Job DB
                              -> 同一 Worker、MCP 注册表和 Artifact 存储
```

两者必须保持一致：源码与网页资源、`config.json`、OpenAPI 路由、确定性计算、任务协议、错误格式和产物路径。只有三项可以不同：监听地址、公开入口必须鉴权、按身份过滤和分进程限流。两个入口都由 `scripts/run_api.py` 启动，旧 `run_public_api.py` 只是兼容包装。

`/version.runtime_contract` 返回进程启动时计算的源码、配置和 OpenAPI 指纹。`dual` 模式在启动和 `status` 时自动运行 `scripts/check_api_consistency.py`，同时比较两个入口及当前工作区的指纹；源码、接口、静态资源或确定性接口不一致会直接报错，防止两个入口运行着不同版本，或只重启了其中一个。

## 快速开始

> **最短路径**：完成基础安装后，文本 Agent 使用 `--profile chat`，完整图谱与 PDF 使用 `--profile full_demo`；启动 `./scripts/local_stack.sh start local` 后打开 `http://127.0.0.1:8090/studio`。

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

### 2. 准备模型

模型分为 **模型权重** 和 **独立运行组件**。模型权重包括 **公开上游模型** 和 **项目模型**；独立运行组件不放在 `models/` 中。每个模型的输入输出、作用和缺失时的行为见 [模型说明](docs/MODEL_ASSETS_CN.md)。

公开上游模型 5 个，仓库和版本由 [`deploy/model_assets.manifest.json`](deploy/model_assets.manifest.json) 固定；项目模型 8 个，都由 [qingzhouhh/Mat-AI-model · main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main) 提供。两类模型权重列在下表。

| 类型 | 模型 / 文件 | 来源 | 本地位置 | 作用 |
| --- | --- | --- | --- | --- |
| 公开上游模型 | Qwen3-14B Q4_K_M | [Qwen/Qwen3-14B-GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF) | `models/Qwen3-14B-Q4_K_M.gguf` | 文本 Agent、规划与问答 |
| 公开上游模型 | Qwen3-VL-4B-Instruct | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `models/Qwen3-VL-4B-Instruct/` | 面板分类与视觉复核 |
| 公开上游模型 | Qwen2.5-VL-7B-Instruct | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | `models/Qwen2.5-VL-7B-Instruct/` | 曲线计数主模型 |
| 公开上游模型 | Qwen3-Embedding-0.6B | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `models/Qwen3-Embedding-0.6B/` | 可选 dense 文献检索 |
| 公开上游模型 | BGE reranker v2-m3 | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `models/BAAI-bge-reranker-v2-m3/` | 可选文献重排 |
| 项目模型 | `axisLine.pt` | Mat-AI-model | `models/axisLine.pt` | 坐标轴与绘图区检测 |
| 项目模型 | `legend.pt` | Mat-AI-model | `models/legend.pt` | 图例区域检测 |
| 项目模型 | `mask2foremer_l1_q12_d3_h256_best.pt` | Mat-AI-model | `models/mask2foremer_l1_q12_d3_h256_best.pt` | 曲线墨迹前景分割 |
| 项目模型 | `instance_router_best.pt` | Mat-AI-model | `models/instance_router_best.pt` | 实例可分离性判断与候选路由 |
| 项目模型 | `evidence_fusion_ranker_v3.json` | Mat-AI-model | `data/models/evidence_fusion_ranker_v3.json` | 候选曲线证据融合排序 |
| 项目模型 | `curve_connection_scorer_v1.json` | Mat-AI-model | `data/models/curve_connection_scorer_v1.json` | 遮挡、跨列与重合区域的轨迹连接评分 |
| 项目模型 | `band_gap_rf.pkl` | Mat-AI-model | `models/band_gap_rf.pkl` | 按组成特征近似预测带隙 |
| 项目模型 | `band_gap_meta.json` | Mat-AI-model | `models/band_gap_meta.json` | 带隙模型的来源、特征与验证信息 |

安装下载依赖后，按运行需求选择 profile：

| 运行目标 | profile | 下载内容 |
| --- | --- | --- |
| 文本 Agent 与规划 | `chat` | Qwen3-14B 文本模型 |
| 完整图谱与 PDF 链路 | `full_demo` | 文本模型、两个视觉模型和全部项目模型 |
| 只补项目模型 | `project_models` | 8 个项目模型 |
| 可选 dense 文献检索 | `rag` | embedding 与 reranker 模型 |
| 全部模型 | `all` | 清单内全部模型权重 |

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-model-download.txt
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile full_demo --json
```

脚本按 manifest 中的固定版本下载，可在命令末尾加 `--dry-run` 先查看计划。也可以从 [Mat-AI-model 页面](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main) 手动下载到表中位置。

安装后执行完整性检查：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json
```

**独立运行组件**不是模型权重，用来加载模型或解析文件，不放在 `models/`：

| 组件 | 安装 / 运行位置 | 用途 | 缺失时 |
| --- | --- | --- | --- |
| `llama-server` 或 Ollama | 系统可执行环境 | 运行 Qwen3-14B 文本模型 | 开放问答不可用；确定性工具继续工作 |
| PaddleOCR | `.venv-paddle/` | 坐标轴与图例文字 OCR | 坐标轴 OCR 与部分视觉解析降级 |
| Plottracer | `.venv-plottracer/` | 曲线追踪与 RapidOCR 常驻服务 | 曲线提取回退轻量引擎或 OpenCV |
| MinerU / Docling | 独立 Python 环境 | 复杂 PDF 版式、表格与 Figure 解析 | PDF 结果可能为 `partial` |

只运行文本 Agent 时准备 `chat` 模型和 `llama-server`/Ollama；完整图谱与 PDF 链路需要 `full_demo` 模型以及对应的独立运行组件。

### 3. 启动对话模型

`config.example.json` 已包含 `llama_server` 配置。把 `llama-server` 放入 `PATH`，或通过 `config.json` 的 `llama_server.bin`、环境变量 `MATERIAL_AGENT_LLAMA_BIN` 指定；`llama_server.gpu_layers` 在 CPU 节点设为 `0`，CUDA 节点按显存设置为大于 `0` 的层数。

`local_stack.sh` 会一并启动 `llama-server`，并由监督器记录日志和自动恢复异常退出：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/llama_server_manager.py inspect --json
./scripts/local_stack.sh start local
curl -fsS http://127.0.0.1:8080/health
```

模型启停、状态检查和重启都由服务栈管理，日志位于 `data/logs/llama-server.log` 和 `data/logs/llama-server-supervisor.log`。若已有健康的外部 `llama-server`，启动器会复用它；需要自动恢复时，通过 `local_stack.sh` 管理该进程。

Ollama 用户先执行 `ollama pull qwen3:14b`，再把 `config.json` 的 `ollama.backend` 设为 `ollama`、端口设为 `11434`；此时不需要 `llama_server` 配置。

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

服务栈包含 API、CPU/model/vision/GPU Worker、7 个 MCP Server、常驻 PaddleOCR、Plottracer 和 `llama-server` 监督器。若当前只想验证源码、API 和确定性工具，可以允许降级启动：

```bash
MATERIAL_AGENT_ALLOW_DEGRADED=1 CUDA_VISIBLE_DEVICES='' \
  ./scripts/local_stack.sh start local
```

降级启动时，`status` 或 `/ready` 会列出缺失的能力；进程在跑不代表视觉模型、OCR、Plottracer 或 GPU 已就绪。部署模式 `local`、`api`、`dual`、鉴权和外部访问见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

`dual` 模式下，`./scripts/local_stack.sh status` 会同时检查 8090 和 8091 的运行时指纹和接口。也可单独执行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_api_consistency.py --summary
./scripts/local_stack.sh diagnose
```

页面中的模型回答会通过 `answer_delta` 事件增量显示；不支持 SSE 的公网链路会以较短的轮询间隔刷新。重复的无附件静态概览会使用有界 TTL 缓存，实时 Materials Project 查询、附件会话和通用模型回答不进入缓存。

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
./scripts/local_stack.sh diagnose --json
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py
"$MATERIAL_AGENT_PYTHON" scripts/run_stage7_acceptance.py \
  --no-hardware-probes --output data/reports/stage7_acceptance.json
```

完整环境可继续执行：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
"$MATERIAL_AGENT_PYTHON" scripts/self_test.py --require-models
```

预期工具层为 7 个 MCP Server、44 个工具；缺少模型或隔离环境时，检查脚本会明确报告对应能力未就绪。

阶段七报告会把已实测、仅契约验证、仍需真实数据/模型和失败项分开列出。发布时使用 `scripts/build_release_manifest.py`、`scripts/verify_release_manifest.py` 和 `scripts/plan_rollback_release.py`，具体步骤见 [阶段七：端到端验收与发布](docs/STAGE7_END_TO_END_RELEASE_CN.md)。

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
| `materials-literature` | 8106 | 2 | 本地文献与在线文献检索 |
| `materials-property` | 8107 | 3 | 材料性质预测、Materials Project 查询/筛选和对比 |
| `materials-structure` | 8108 | 3 | 成分解析、材料解析和化学计量可行性检查 |
| `materials-eln` | 8109 | 4 | 实验记录、查询与人工审批 |

## 运行目录与数据

| 路径 | 内容 | 是否随 Git 提供 |
| --- | --- | --- |
| `models/` | 公开上游模型与项目模型权重 | 否 |
| `data/models/` | 项目模型中的两个 JSON 排序/连接模型 | 否 |
| `data/papers/`、`data/literature/` | 用户论文与本地文献语料 | 否 |
| `data/uploads/`、`data/artifacts/`、`data/jobs/` | 运行时文件、产物和任务库 | 否 |
| `.venv-paddle/` | PaddleOCR 独立运行组件环境 | 否 |
| `.venv-plottracer/` | Plottracer/RapidOCR 独立运行组件环境 | 否 |
| `matcurvs_repo/` | 可选上游 MatCurvs 源码 checkout | 否 |
| `examples/sample_data/` | 4 个公开轻量样例 | 是 |

### MatCurvs 与 `matcurvs_patch/`

`matcurvs_repo/` 是可选的外部 MatCurvs 上游源码。`matcurvs_patch/` 是本项目维护的生产适配、确定性规则、降级路由、模型定义和回归测试。缺少上游源码时，工具仍会走 Plottracer、轻量引擎、OCR 和 OpenCV 等替代路径，结果里会写明实际来源和降级原因，不会标成官方 checkpoint 输出。

完整组件、规则、训练数据生成、评测指标、有效改动和负结果见 [MatCurvs 模块说明](matcurvs_patch/README.md) 与 [生产适配、优化与评测](matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)。

## 降级、重试与通信

系统按四层处理失败和重试：

1. **入口与 Job 层**：校验请求、保存任务状态，按错误类型决定是否重新入队。
2. **Agent 层**：限制规划与工具调用次数，对瞬时模型失败执行有界退避。
3. **工具层**：由注册表控制超时、尝试次数、只读属性和幂等性；写操作默认不自动重放。
4. **MatCurvs 子进程层**：对超时、资源暂不可用等错误按独立配置重试，仍失败就降级。

SSE 用于网页读取任务事件；MCP Streamable HTTP 用于模型客户端调用工具；MCP stdio 用于本地子进程通信。连接中断通常只影响进度显示，任务结果以 Job 存储和查询接口为准。详见 [降级、重试与通信策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

## 结果怎么理解

- `confidence` 和规则质量分是工具自检或质量分，不是统计正确概率。
- `pixel`、`normalized_manual`、`x_real_y_pixel`、`real` 等坐标空间必须原样保留；像素 y 轴不能当作绝对强度。
- Rwp/GOF、相含量、氧化态比例等指标需要原始数据或完整精修/分峰结果，不能从渲染图可靠反算。
- 重合、相切、交叉和长遮挡曲线可能存在身份歧义，自动 K、图例绑定和端点范围需要人工复核。
- 本地文献默认是静态快照，不代表实时最新进展；在线检索只在单独调用对应工具时发生。
- PaddleOCR、Plottracer、MatCurvs 官方 checkpoint 或 GPU 完整性检查缺失时，结果会标为降级。

字段和输出规则见 [图谱与曲线的计算规则](docs/MATERIALS_ANALYSIS_CONTRACT.md)、[曲线置信度](docs/CURVE_CONFIDENCE.md) 和 [不同图型的输出](docs/CHART_FAMILY_DATA_OUTPUTS.md)。

## 测试

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-dev.txt
"$MATERIAL_AGENT_PYTHON" -m compileall -q agent mcp_servers matcurvs_patch materials_data_service scripts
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
| 从 Studio 或命令行演示完整能力 | [Studio 与命令行演示手册](docs/STUDIO_AND_CLI_DEMO_GUIDE.md) |
| 理解调用路径、模块职责和数据流 | [系统架构](docs/ARCHITECTURE.md) |
| 了解 Agent Memory 初版、opt-in Worker 集成、边界与剩余缺口 | [Agent Memory 架构与 Opt-in 集成初版](docs/AGENT_MEMORY_ARCHITECTURE.md) |
| 下载、放置和校验模型 | [模型说明](docs/MODEL_ASSETS_CN.md) |
| 核对降级、重试与通讯方式 | [降级、重试与通讯策略](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md) |
| 查看 7 个 MCP Server 与 44 个工具 | [Agent 工具注册表](docs/AGENT_TOOL_REGISTRY.md) |
| 理解图谱计算字段与结果限制 | [图谱与曲线的计算规则](docs/MATERIALS_ANALYSIS_CONTRACT.md)、[不同图型的输出](docs/CHART_FAMILY_DATA_OUTPUTS.md) |
| 了解 MatCurvs 适配、训练和收益 | [MatCurvs 模块说明](matcurvs_patch/README.md)、[生产适配、优化与评测](matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md) |
| 查看示例、脚本和任务映射 | [样例说明](examples/sample_data/README.md)、[脚本说明](scripts/README.md)、[SKILLS.md](SKILLS.md) |

## 安全与许可

`config.json`、`security.env`、API Key、模型权重、训练数据、用户论文和运行数据库不得提交到 Git。发现凭据泄露时，先在对应平台吊销并轮换。更多说明见 [SECURITY.md](SECURITY.md)。

项目源码采用 Apache License 2.0。第三方代码、模型、数据库和论文资源的许可证与引用要求见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
