# Mat-AI 任务分类（Skills）

本文说明 Mat-AI 把材料任务分成哪几类、每类会用哪些工具，以及哪些结论不能直接给出。面向两类读者：

1. 用 Studio、CLI、REST 或 Codex/MCP 的用户：知道某类材料任务会调用什么工具、结果能怎么用。
2. 部署和开发人员：知道这些分类实际落在哪些代码和配置里，扩展时要注意什么。

## 先分清四个概念

| 概念 | 在本项目里是什么 | 位置 |
| --- | --- | --- |
| `AGENTS.md` | 给代码 Agent 看的仓库级说明，Codex 等会把它当项目约定读取 | 仓库根目录 |
| `SKILLS.md` | 给人看的任务分类和“任务 → 工具”对照表，本身不参与运行 | 仓库根目录 |
| 运行时任务策略 | Agent Core 给任务分类、选确定性快路径、限制工具调用和检查证据的代码 | `agent/request_router.py`、`agent/core.py`、`agent/analyzers/`、`matcurvs_patch/characterization_priors.py` |
| MCP Tool | 真正执行计算、解析、检索或文件操作的工具 | `mcp_servers/`、`deploy/mcp_registry.json` |

**要注意**：Mat-AI 运行时不会把 Markdown 当成计算实现。真正产出数值和文件的是 MCP Tool 或确定性 Python 入口；Skill 只负责“什么时候用什么工具、需要什么证据、失败时怎么降级、哪些结论不能下”。

## 六类任务

### 1. 图谱分析

**触发**：提交 XRD、Raman、XPS、FTIR、UV-Vis、EIS、GCD/CV、SEM 等图像，或要求提取曲线、候选峰、坐标和可靠性。

**工具顺序**：

```text
detect_image_type / classify_chart_panel
-> extract_curves
-> analyze_xrd_image / analyze_image / analyze_curve_file（按图型）
-> 读取 coordinate_space、unit、status、review_required、caveat
```

**注意**：

- 只有真实双坐标轴且满足物理规则时才能做绝对定量。
- `x_real_y_pixel` 只能报告 x 轴物理量和 y 相对/像素趋势；不能报告绝对强度、面积或元素含量。
- 没有 CIF/JCPDS 匹配时不能只凭峰位确定物相；渲染出来的 Rietveld 图也不能反推 Rwp/GOF 或相含量。
- 没拿到可靠比例尺的 SEM 只做像素统计；曲线重合、相切和遮挡要保留复核标志。

**对应代码**：`agent/chart_analyzer.py`、`agent/analyzers/`、`mcp_servers/matcurvs_tool.py`、`matcurvs_patch/characterization_priors.py`。

### 2. 论文与 PDF 处理

**触发**：提交论文 PDF，要求摘要、提取 Figure/panel、曲线、实验条件或配方草稿。

**工具顺序**：

```text
process_paper
-> extract_pdf_document / process_pdf_document_figures
-> process_pdf_chart_workflow / extract_pdf_figure_curves
-> 汇总来源页码、panel、坐标空间、限制和 artifact
```

**注意**：

- 找不到 Figure、caption 或曲线时返回 `partial/degraded/unavailable`，不能补图或补数值。
- MinerU、Docling、PyMuPDF 等后端失败时保留 `backend_fallback` 和限制。
- 配方和实验条件只是抽取出来的草稿，需要人工对照原文，不代表已经过实验验证。

**对应代码**：`agent/paper_processor.py`、`mcp_servers/document_tool.py`。

### 3. 材料查询、筛选和对比

**触发**：按 mp-id 或化学式查材料、按带隙/e_hull/元素筛选候选，或比较 2–10 个材料。

**工具顺序**：

```text
resolve_material / parse_composition
-> discover_materials（查询或筛选）
-> compare_materials（比较矩阵）
-> predict_property（仅在已有支持模型时）
```

**注意**：

- Materials Project 查询需要联网，不是本地静态数据；必须保留数据来源、查询条件、单位、缺失值和排序规则。
- 没有训练模型时 `predict_property` 返回 `not_trained`，不能把缺失的预测当结论。
- 带隙、形成能、energy above hull 等字段要带单位和来源；筛选结果不代表材料一定能实验合成。

**对应代码**：`mcp_servers/property.py`、`mcp_servers/structure.py`、`agent/analyzers/`。

### 4. 结构和材料计算

**触发**：化学式/电荷/单位校验、CIF/晶胞构建、XRD 理论峰、XRD 峰位与相卡片匹配、DFT/MD 任务模板。

**工具顺序**：

```text
parse_composition / validate_units / validate_charge
-> analyze_structure / build_crystal
-> predict_xrd_peaks / match_xrd_phases
-> dft_interface / md_interface（仅生成任务模板，不代表已执行计算）
```

**注意**：

- 相匹配置信度低时返回候选或 `needs_review`，不说成唯一物相。
- DFT/MD 接口只生成任务配置，不等于本机已经完成计算。
- 不接受没有单位、电荷不守恒或缺少化学计量依据的数值。

**对应代码**：`mcp_servers/materials_calc.py`、`mcp_servers/structure.py`。

### 5. 文献检索与材料问答

**触发**：询问概念、机理、人物/团队/机构、材料体系或论文证据。

**工具顺序**：

```text
search_literature（默认查 Agent 服务器上的本地静态快照）
-> 检查实体、来源和页码
-> 本地没命中时说明“本地未收录”，或由用户明确要求再调用 search_online_literature
```

**注意**：

- 本地文献是静态快照，不代表实时最新；不能把相近论文硬说成没命中的那个实体。
- 在线检索要单独调用，并保留来源平台、年份、标题、DOI 或链接以及核验状态。
- 模型通用知识要标成未核验，不能说成检索证据。

**对应代码**：`mcp_servers/literature.py`、`agent/core.py`。

### 6. 实验记录与人工复核

**触发**：记录实验、查询实验记录、提交人工审批，或处理 `needs_review` 的图谱/PDF 结果。

**工具顺序**：

```text
search_experiments / get_experiment
-> record_experiment / record_approval（写操作需幂等键）
-> 结构化人工修正进入 Review，不覆盖原始 artifact
```

**注意**：

- 写操作默认不自动重试；只有 `idempotency_key` 和注册表里的幂等标记都满足时才能安全重放。
- 人工审批是单独记录，不替代原始数据；修订会生成新的 revision。
- 不要把未审核的 AI 结论写成已批准的实验事实。

**对应代码**：`mcp_servers/eln.py`、`agent/review_store.py`、`agent/review_revision.py`。

## 6 类任务和 7 个 MCP Server 的关系

Skill 负责“任务分类、工具顺序和证据要求”，MCP Server 负责“独立进程、协议接口和部署”。
两者不是一一对应；7 个 MCP Server 为六类任务提供工具，其中 `materials-calc`
同时用于图谱分析和结构计算，`materials-structure` 也被材料查询流程使用。

| 任务类别 | MCP Server | 对应职责 |
| --- | --- | --- |
| 图谱分析 | `matcurvs`、`materials-calc` | `matcurvs` 提取/计数曲线并分类图型；`materials-calc` 做图型识别、XRD 分析与曲线计算 |
| 论文与 PDF 工作流 | `materials-document` | PDF 正文、Figure/panel、曲线工作流与论文摘要 |
| 材料发现与材料档案 | `materials-property`、`materials-structure` | 材料名称/组成解析、Materials Project 查询/筛选和多材料性质对比 |
| 结构与确定性材料计算 | `materials-structure`、`materials-calc` | 名称/组成解析、电荷/单位校验、晶体/XRD 计算和任务模板 |
| 文献证据与材料问答 | `materials-literature` | 本地静态文献检索与在线文献检索 |
| 实验记录与人工复核 | `materials-eln` | 实验记录、查询、修订与人工审批 |

所以当前保持 **6 类 Skill、7 个 MCP Server、41 个工具**，不需要为了数量对齐再拆出第七类任务。
除六个对应任务领域的 Server 外，同时服务图谱分析和结构计算的 `materials-calc`
是通用计算层，没有多余的服务。要新增 Skill，应是因为出现了新的材料任务类型，
而不是因为多了一个服务进程。

## 外部 Agent 怎么调用

### Codex / 其他 MCP Harness 直接调用工具层

1. 配置 7 个 MCP Server（Streamable HTTP 或 stdio）。
2. 先判断任务属于上面哪一类。
3. 选对应 Tool，先做类型和输入校验，再执行确定性计算或文件解析。
4. 根据 `status`、`coordinate_space`、`source`、`caveat`、`review_required` 组织回答。
5. 工具失败或降级时，保留限制，不越过限制补写数值。

Codex 直接走 MCP 时，由 Codex 自己规划，不经过 Mat-AI 的 SQLite Job、Worker 和 Agent Core。

### 调用完整的 Mat-AI Agent

通过 `POST /v1/chat`、CLI 或 Studio 提交任务，让 Mat-AI 自己完成：

```text
任务理解 -> 确定性快路径 / Skill 策略 -> Tool 调用
-> 证据校验 -> Job/Trace/Review/Artifact -> 带限制的回答
```

## 和 Codex Skill 目录的关系

根目录的 `SKILLS.md` 是项目说明，**不是 Codex 能自动发现的 Skill 包**。如果想把某一类任务做成 Codex 可自动发现的 Skill，需要按 Codex 的目录格式单独维护，例如：

```text
<skill-root>/
└─ materials-chart-analysis/
   ├─ SKILL.md
   └─ references/...
```

`SKILL.md` 里要写清 `name`、`description` 和操作步骤。内容仍要遵守本项目规则：Skill 只负责流程和限制，数值必须来自 Mat-AI 的 Tool，不能把模型生成的值当成计算结果。

## 新增 Skill 至少要写清什么

新增 Skill 之前至少要定好：

1. 触发条件和非触发条件；
2. 允许调用的 Tool 列表与必需参数；
3. 需要的证据（单位、坐标空间、来源、页码、物相匹配等）；
4. 降级路径和 `review_required` 条件；
5. 不能输出的内容；
6. 至少一个固定样例和回归验证方法。

不能按文件名、样本 hash 或单个案例写特判；Skill 也不能绕过 `deploy/mcp_registry.json` 伪造工具结果。
