# Mat-AI Skills

本文件是 Mat-AI 的 **Skill 目录与使用说明**，面向两类读者：

1. 使用 Studio、CLI、REST 或 Codex/MCP 的科研使用者：了解某类材料任务会调用哪些工具，以及哪些结论不能直接输出。
2. 部署者和开发者：了解项目里的 Skill 策略实际落在哪些代码和配置中，怎样安全扩展。

## 先分清四个概念

| 概念 | 本项目中的角色 | 位置 |
| --- | --- | --- |
| `AGENTS.md` | 仓库级行为约束。Codex 等支持该约定的代码 Agent 会把它作为项目说明读取 | 仓库根目录 |
| `SKILLS.md` | 人类可读的 Skill 目录与任务→工具映射。它本身不是运行时加载器 | 仓库根目录 |
| 运行时 Skill 策略 | Agent Core 对任务进行分类、选择确定性快路径、约束工具调用和证据检查的代码逻辑 | `agent/request_router.py`、`agent/core.py`、`agent/analyzers/`、`matcurvs_patch/characterization_priors.py` |
| MCP Tool | 真正执行计算、解析、检索或文件操作的原子能力 | `mcp_servers/`、`deploy/mcp_registry.json` |

**重要边界**：Mat-AI 的运行时不会把 Markdown 文件当作科学计算实现。真正产生数值和文件的是 MCP Tool 或确定性 Python 入口；Skill 只负责“什么时候用什么工具、需要什么证据、失败如何降级、哪些结论不能写”。

## 本项目的六类 Skill

### 1. 图谱分析（Chart Analysis）

**触发**：提交 XRD、Raman、XPS、FTIR、UV-Vis、EIS、GCD/CV、SEM 等图像，或要求提取曲线、候选峰、坐标和可靠性。

**推荐工具顺序**：

```text
detect_image_type / classify_chart_panel
-> extract_curves
-> analyze_xrd_image / analyze_image / analyze_curve_file（按图型）
-> 读取 coordinate_space、unit、status、review_required、caveat
```

**硬边界**：

- 只有真实双坐标轴且满足物理规则时才能做绝对定量。
- `x_real_y_pixel` 只能报告 x 轴物理量和 y 相对/像素趋势；不能报告绝对强度、面积或元素含量。
- 没有 CIF/JCPDS 匹配时不能仅凭峰位确定物相；Rietveld 渲染图不能反算 Rwp/GOF 或相含量。
- 无可靠比例尺的 SEM 只做像素域统计；曲线重合、相切和遮挡需要保留复核标志。

**代码落点**：`agent/chart_analyzer.py`、`agent/analyzers/`、`mcp_servers/matcurvs_tool.py`、`matcurvs_patch/characterization_priors.py`。

### 2. 论文与 PDF 工作流（Paper Workflow）

**触发**：提交论文 PDF，要求摘要、提取 Figure/panel、曲线、实验条件或配方草稿。

**推荐工具顺序**：

```text
process_paper
-> extract_pdf_document / process_pdf_document_figures
-> process_pdf_chart_workflow / extract_pdf_figure_curves
-> 汇总来源页码、panel、坐标空间、限制和 artifact
```

**硬边界**：

- 找不到 Figure、caption 或曲线时返回 `partial/degraded/unavailable`，不能补写图或数值。
- MinerU、Docling、PyMuPDF 等后端失败时保留 `backend_fallback` 和限制。
- 配方和实验条件只是抽取草稿，需人工核对原文，不代表已通过实验验证。

**代码落点**：`agent/paper_processor.py`、`mcp_servers/document_tool.py`。

### 3. 材料发现与材料档案（Material Discovery & Archive）

**触发**：按 mp-id 或化学式查材料、按带隙/e_hull/元素筛选候选，或比较 2–10 个材料。

**推荐工具顺序**：

```text
resolve_material / parse_composition
-> discover_materials（查询或筛选）
-> compare_materials（比较矩阵）
-> predict_property（仅在已有支持模型时）
```

**硬边界**：

- Materials Project 查询是显式联网能力，不是本地静态数据；必须保留数据来源、查询条件、单位、缺失值和排序规则。
- 没有训练模型时 `predict_property` 返回 `not_trained`，不能把缺失预测当作结论。
- 带隙、形成能、energy above hull 等字段必须带单位和来源；筛选结果不是“实验可合成”保证。

**代码落点**：`mcp_servers/property.py`、`mcp_servers/structure.py`、`agent/analyzers/`。

### 4. 结构与确定性材料计算（Structure & Calculation）

**触发**：化学式/电荷/单位校验、CIF/晶胞构建、XRD 理论峰、XRD 峰位与相卡片匹配、DFT/MD 任务模板。

**推荐工具顺序**：

```text
parse_composition / validate_units / validate_charge
-> analyze_structure / build_crystal
-> predict_xrd_peaks / match_xrd_phases
-> dft_interface / md_interface（仅生成任务模板，不代表已执行计算）
```

**硬边界**：

- 相匹配置信度低时返回候选或 `needs_review`，不宣称唯一物相。
- DFT/MD 接口只生成任务契约，不等于本机已经完成计算。
- 不接受无单位、电荷不守恒或缺少化学计量依据的数值。

**代码落点**：`mcp_servers/materials_calc.py`、`mcp_servers/structure.py`。

### 5. 文献证据与材料问答（Literature Evidence）

**触发**：询问概念、机理、人物/团队/机构、材料体系或论文证据。

**推荐工具顺序**：

```text
search_literature（默认查 Agent 服务器本地静态快照）
-> 检查实体、来源和页码
-> 本地未命中时明确“本地未收录”，或由用户显式请求 search_online_literature
```

**硬边界**：

- 本地文献是静态快照，不代表实时最新；不能把相近论文硬归给未命中的实体。
- 在线检索必须显式调用，并保留 provider、年份、标题、DOI/链接和核验状态。
- 通用模型知识必须标为未核验知识，不能伪装成检索证据。

**代码落点**：`mcp_servers/literature.py`、`agent/core.py`。

### 6. 实验记录与人工复核（ELN & Review）

**触发**：记录实验、查询实验记录、提交人工审批，或处理 `needs_review` 的图谱/PDF 结果。

**推荐工具顺序**：

```text
search_experiments / get_experiment
-> record_experiment / record_approval（写操作需幂等键）
-> 结构化人工修正进入 Review，不覆盖原始 artifact
```

**硬边界**：

- 写操作默认不自动重试；只在 `idempotency_key` 和注册表幂等标记都满足时安全重放。
- 人工审批是独立记录，不替代原始数据；修订生成新 revision。
- 不把未审核的 AI 结论写成已批准实验事实。

**代码落点**：`mcp_servers/eln.py`、`agent/review_store.py`、`agent/review_revision.py`。

## 6 类 Skill 与 7 个 MCP Server 的关系

Skill 是“任务分类、工具顺序与证据边界”，MCP Server 是“独立进程、协议接口与部署边界”。
二者不是一一对应关系；当前 7 个 MCP Server 为六类任务提供工具，其中 `materials-calc`
同时服务于图谱分析和结构计算，`materials-structure` 也被材料发现流程复用。

| Skill | MCP Server | 对应职责 |
| --- | --- | --- |
| 图谱分析 | `matcurvs`、`materials-calc` | `matcurvs` 提取/计数曲线并分类图型；`materials-calc` 做图型识别、XRD 分析与曲线计算 |
| 论文与 PDF 工作流 | `materials-document` | PDF 正文、Figure/panel、曲线工作流与论文摘要 |
| 材料发现与材料档案 | `materials-property`、`materials-structure` | 材料名称/组成解析、Materials Project 查询/筛选和多材料性质对比 |
| 结构与确定性材料计算 | `materials-structure`、`materials-calc` | 名称/组成解析、电荷/单位校验、晶体/XRD 计算和任务模板 |
| 文献证据与材料问答 | `materials-literature` | 本地静态文献检索与显式在线文献检索 |
| 实验记录与人工复核 | `materials-eln` | 实验记录、查询、修订与人工审批 |

因此目前保持 **6 类 Skill、7 个 MCP Server、41 个工具**，不需要为了数量一致另造第七类
Skill。除六个直接对应任务领域的 Server 外，跨图谱分析与结构计算的 `materials-calc`
是通用计算层；没有无归属的多余服务。新增 Skill 的依据应是出现了新的科研任务边界，
而不是新增了一个服务进程。

## 外部 Agent 怎样使用这些 Skill

### Codex / 其他 MCP Harness 直接调用工具层

1. 配置 7 个 MCP Server（Streamable HTTP 或 stdio）。
2. 先判断任务属于上面的哪一类 Skill。
3. 选择对应 Tool，先做类型/输入校验，再执行确定性计算或文件解析。
4. 根据 `status`、`coordinate_space`、`source`、`caveat`、`review_required` 组织答案。
5. 工具失败或降级时，保留边界，不跨过边界补写数值。

Codex 直接走 MCP 时，规划者是 Codex 自己，不经过 Mat-AI 的 SQLite Job、Worker 和 Agent Core。

### 调用完整 Mat-AI Agent

通过 `POST /v1/chat`、CLI 或 Studio 提交任务，让 Mat-AI 自己完成：

```text
任务理解 -> 确定性快路径 / Skill 策略 -> Tool 调用
-> 证据校验 -> Job/Trace/Review/Artifact -> 带限制的回答
```

## 与 Codex Skill 目录的关系

根目录的 `SKILLS.md` 是项目说明文件，**不是 Codex 自动发现的 Skill 包**。如果希望把某一类任务做成 Codex 可自动发现的 Skill，应按 Codex 支持的技能目录形式维护独立文件，例如：

```text
<skill-root>/
└─ materials-chart-analysis/
   ├─ SKILL.md
   └─ references/...
```

其中 `SKILL.md` 应包含清晰的 `name`、`description` 和操作步骤。其内容仍应遵守本项目的边界：Skill 负责流程与约束，数值必须来自 Mat-AI 的 Tool，不把模型生成值写成计算结果。

## 新增 Skill 的最低要求

新增一个 Skill 前至少先定义：

1. 触发条件和非触发条件；
2. 允许调用的 Tool 列表与必需参数；
3. 必需证据（单位、坐标空间、来源、页码、物相匹配等）；
4. 降级路径和 `review_required` 条件；
5. 禁止输出项；
6. 至少一个固定样例和回归验证方法。

不要按文件名、样本 hash 或单个案例写特判；也不要让 Skill 绕过 `deploy/mcp_registry.json` 直接伪造工具结果。
