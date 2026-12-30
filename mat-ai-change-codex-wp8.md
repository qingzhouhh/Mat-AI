# WP8 — Mat-AI Demo Productization & Research Workflow

## 0. 任务总目标

你正在处理 Mat-AI 项目。

WP7 已完成，历史验收状态为 `demo_ready_with_restrictions`，但正式 Release 仍未通过。

本次启动 WP8，目标是：

1. 对 WP7 交付结果进行只读复核。
2. 盘点当前代码、Agent、MCP、模型、数据、前端和运行环境。
3. 明确当前 Demo 能力、缺口、风险和依赖关系。
4. 制定 WP8.1–WP8.4 的可执行实施方案。
5. 为后续 Demo 产品化和科研工作流建立明确验收标准。

**本轮只执行 WP8.0，只读审计，不实施任何代码修改。**

最终目标仍然是：

`demo_ready_with_restrictions`

不得将 WP8 的 Demo 目标擅自扩大为正式 Release 或生产部署。

---

# 1. 强制执行边界

## 1.1 本轮允许操作

- 读取代码、配置、文档和测试。
- 查看 Git 状态、HEAD、分支及历史信息。
- 查看当前环境、Python 版本、GPU 状态。
- 查看服务进程、端口和运行状态。
- 执行不改变项目状态的只读检查。
- 执行经过确认不会写入数据、缓存、模型或业务状态的测试。
- 生成 WP8.0 审计报告和后续执行计划。

如果无法确认某条命令是否会改变状态，不执行，记录为 `not_verified`。

## 1.2 禁止操作

未经用户单独明确批准，不得：

- 修改任何源代码、配置、依赖或锁文件。
- 安装、升级、卸载任何 Python 包。
- 下载模型权重或数据集。
- 启动、停止、重启或切换任何服务。
- 修改数据库、ELN、任务记录或模型注册表。
- 修改 MatCurvs 数据、伪标签或训练权重。
- 解锁、修改或重新运行 Holdout。
- 创建正式 Release Manifest。
- 执行部署、回滚或生产环境变更。
- 执行 Git commit、push、merge、rebase、reset、checkout、clean、stash、tag。
- 覆盖、删除或重命名已有报告。

**本轮不得因为发现问题而自行修复。**

发现问题后，只能记录问题、影响、证据和建议。

## 1.3 报告写入策略

首先检查：

`docs/audit/`

检查是否已经存在 WP8.0 审计目录。

建议目录：

`docs/audit/wp8_0_baseline_<timestamp>/`

如果目录已存在：

- 不得覆盖。
- 不得删除。
- 不得自动选择覆盖方案。
- 输出冲突情况并停止报告写入。

如果当前只读沙箱不允许写入报告：

- 不得请求切换到可写模式。
- 将完整报告输出到 Codex 对话。
- 明确说明文件未写入。

---

# 2. WP8.0 — Read-only Baseline Audit

## 2.1 Git 和项目基线

检查：

- Repository root
- Current branch
- HEAD commit
- Working tree status
- Modified files
- Untracked files
- Existing WP7 artifacts
- Existing WP8 artifacts

不得修改 Git 状态。

需要明确区分：

- 当前实际代码状态
- 历史报告描述的状态
- 无法验证的状态

不能把历史报告中的测试结果直接当成当前测试结果。

## 2.2 WP7 验收复核

重点读取：

- `WP7_FINAL_RELEASE_READINESS_REPORT.md`
- `wp7_acceptance.json`

如果文件实际路径不同，先定位并记录真实路径。

复核以下历史指标：

- 四类 Demo 是否 Ready。
- 12 项核心能力。
- 11 项真实实现、1 项 Partial。
- MCP 7 Servers / 44 Tools。
- Live probes 11/11。
- Final regression 6/6。
- Candidate snapshot 73 assets。
- 18 个 blockers。
- Stage8 三个关键 Gate。
- `actual_rollback_verified`
- `clean_rebuild_verified`
- `gpu_integrity_reverified`
- `scientific_accuracy_independently_verified`

必须重新核对这些指标对应的实际代码和测试证据。

不能只读取 JSON 中的 `ok=true` 就认定能力已经通过。

输出：

- 历史报告状态
- 当前复核状态
- 证据文件
- 差异
- 未验证事项

## 2.3 前端和 Demo UI 审计

检查现有前端架构，不要预设技术栈。

重点调查：

1. 页面路由。
2. 主工作台。
3. 文件上传。
4. 科研任务输入。
5. 任务状态展示。
6. Agent 执行过程。
7. MCP 工具调用展示。
8. Trace 展示。
9. Artifact 展示。
10. 结果展示。
11. Human Review。
12. 错误和降级展示。
13. 模型和系统状态。

判断现有页面是否能够支持真实科研任务的完整演示。

输出：

- 页面清单
- 路由清单
- 前端组件结构
- API 对应关系
- 已有能力
- 缺失能力
- UI 改造建议

原则：优先复用现有前端，不重复建设页面架构。

## 2.4 Agent 架构审计

按现有代码检查：

- Intent Recognition
- Planner
- Orchestrator
- Tool Router
- Tool Registry
- MCP Client
- Skill
- Verifier
- State
- Trace
- Retry
- Timeout
- Fallback
- Human Review
- Response Composer

坚持单 Agent Orchestrator 架构。

不得引入 Multi-Agent。

Agent 不负责模型训练调度，主要调用已经优化完成的模型、数据和计算服务。

检查：

- 任务是否可以正确分解。
- 工具是否正确路由。
- 是否存在重复调用。
- 是否有明确的错误处理。
- 是否支持超时、重试和降级。
- 是否记录 Trace。
- 是否能够识别证据不足。
- 是否正确触发 `needs_review`。

确定性计算优先，LLM 只处理需要语义判断的模糊环节。

证据不足时不得编造结论。

## 2.5 MCP Server 和 Tool 审计

逐个检查全部 MCP Server 和 Tool。

建立完整清单：

| 字段 | 内容 |
|---|---|
| server_name | MCP Server |
| tool_name | Tool |
| registration | 是否注册 |
| implementation | 实际实现文件 |
| input_schema | 输入 Schema |
| output_schema | 输出 Schema |
| service_dependency | 依赖服务 |
| model_dependency | 依赖模型 |
| data_dependency | 依赖数据 |
| timeout | 超时机制 |
| retry | 重试机制 |
| trace | Trace 支持 |
| tests | 测试覆盖 |
| live_status | 实际运行状态 |
| risk | 已知风险 |

不要只检查 Tool 注册表。

必须区分：

- 已注册
- 有实现
- 单元测试通过
- 集成测试通过
- Live Probe 通过
- 真实科研任务验证通过

这些状态不能混为一谈。

## 2.6 模型系统审计

检查：

- Model Registry
- Model Manifest
- Model Runtime
- Model Serving
- Model Cache
- Model Health
- Model Weights
- SHA256
- Model Version
- Inference Contract
- Error Handling
- Fallback

对每个模型记录：

- 模型名称
- 实际权重路径
- 文件是否存在
- 文件大小
- SHA256 是否验证
- 输入输出 Schema
- 是否实际执行推理
- 是否通过测试
- 是否具备独立验收证据

重点区分：

`registered`、`loaded`、`inference_verified`、`live_verified`。

MLIP 如果仍然缺少真实权重或物理一致性验证，保持 `requires_live_model`，不得伪造通过状态。

## 2.7 数据系统审计

分别审计：

### MP

主要承担计算材料数据支撑：

- 结构
- 计算性质
- 稳定性
- 电子性质
- 材料实体查询

### JARVIS

作为独立材料计算数据和计算资源入口：

- JDFT-3D
- D3
- CFID
- 相关材料分析资源

不能简单视为 MP 的重复数据库。

### Starrydata2

主要承担实验文献数据和知识证据支撑：

- Paper
- Sample
- Experimental Property
- Curve
- 实验条件
- 文献来源

可作为未来训练候选数据来源，但不能把数据库曲线数量直接等同于训练样本数量。

### MatCurvs

用于图表曲线识别、追踪和数字化任务。

必须遵守现有 L1/L2 治理边界。

不允许将 L2 伪标签作为人工真值。

不允许修改 Holdout。

### 数据分层

分别识别：

- Raw Data
- Structured Data
- Knowledge / Evidence
- Training Dataset
- Evaluation Benchmark

必须核查：

- 来源
- License
- Provenance
- Data Version
- SHA256
- Access Control
- Production Authorization

当前历史状态为三类外部数据源均 `local_only`，生产授权为 0。

本轮必须重新核对，但不得改变任何权限。

不得把计算 DFT 数据和实验数据直接混合比较。

## 2.8 科研能力专项审计

按照以下责任边界检查实际代码。

| 科研任务 | 主要代码 |
|---|---|
| Paper Processing | paper_processor.py、document_tool.py、recipe_extractor.py |
| Figure Extraction | document_tool.py、pdf_panel_geometry.py |
| Paper Curve Extraction | document_tool.py、matcurvs_tool.py、matcurvs_patch/ |
| Graph Recognition | materials_calc.py、matcurvs_tool.py、analyzers/ |
| Curve Tracking | matcurvs_patch/、matcurvs_tool.py、curve_tracking_utils.py |
| Curve Analysis | materials_calc.py、electrochem_metrics.py、analyzers/ |
| Formula Analysis | structure.py、materials_calc.py |
| Material Parsing | structure.py |
| Stoichiometry | materials_calc.py、structure.py |
| Materials DB | property.py、materials_capabilities.py、materials_project.py |
| Crystal Structure | materials_calc.py、xrd_phase_db.py、xrd_phase_match.py |
| Literature | literature.py、retriever.py、semantic_retrieval.py |
| Experiment Records | eln.py |
| Batch Jobs | api.py、job_store.py、worker.py |
| Human Review | review_store.py、review_revision.py、api.py |

特别注意：

- `validate_charge` 在 `materials_calc.py`。
- `structure.py` 负责组成解析、材料解析和组成可行性检查。
- 通用曲线计算主要在 `materials_calc.py` 的 `analyze_curve_file`。
- EIS/GCD 专项计算在 `agent/electrochem_metrics.py`。
- `eln.py` 没有 revision tool。
- 人工修订和不可变版本在 `review_revision.py`。
- Paper 处理还包括 `agent/recipe_extractor.py`。
- Job 系统包含 `agent/api.py`、`agent/job_store.py`、`agent/worker.py`。

不得把历史实验模块描述成当前生产能力。

## 2.9 环境和运行状态审计

只读检查：

- Ubuntu 版本
- Python 版本
- CUDA
- GPU
- Python environments
- Dependency locks
- Package versions
- Package hashes
- Service processes
- Ports
- Agent API
- MCP Servers
- Workers
- llama-server manager

重点核对 WP6.6 历史问题：

- Agent CUDA 环境依赖冲突。
- sse-starlette 锁版本与实际版本不一致。
- Clean rebuild 是否真正验证。
- GPU 完整性是否重新验证。
- 模型权重哈希是否完整。
- 服务是否绑定到正确环境。

不得安装包或重启服务。

---

# 3. WP8.0 输出文件

如果允许写入审计目录，生成以下文件：

## 3.1 WP8_0_BASELINE_AUDIT.md

包括：

- 项目当前基线
- WP7 状态复核
- Git 状态
- 环境状态
- Agent 状态
- MCP 状态
- Model 状态
- Data 状态
- 科研工具链状态
- 风险和证据

## 3.2 WP8_CAPABILITY_MAP.md

完整能力地图：

- Frontend
- Agent
- MCP
- Models
- Data
- Research Tools
- Trace
- Review
- Artifacts
- Jobs
- Runtime

每项标记：

- verified
- partially_verified
- implemented_not_verified
- unavailable
- requires_live_dependency
- not_applicable

## 3.3 WP8_DEMO_FLOW_MAP.md

绘制四类科研 Demo 的实际调用链：

- 输入
- API
- Agent
- MCP
- Model
- Data
- Output
- Trace
- Artifact
- Human Review

必须对应真实代码文件和真实 Tool。

## 3.4 WP8_GAP_ANALYSIS.md

对所有缺口分类：

- P0：阻断 Demo
- P1：影响核心科研流程
- P2：体验或可维护性问题
- P3：后续优化

每个问题必须记录：

- 问题描述
- 证据
- 影响
- 依赖
- 修复建议
- 风险
- 验收标准

## 3.5 WP8_EXECUTION_PLAN.md

制定 WP8.1–WP8.4 的 Codex 可执行计划。

必须具体到：

- 修改哪些文件
- 新增哪些文件
- 哪些 API 需要调整
- 哪些 MCP Tool 需要调整
- 哪些测试需要新增
- 测试命令
- 验收条件
- 人工审批点
- 回退方案

不得凭空假定代码文件和 API。

## 3.6 WP8_0_ACCEPTANCE.json

至少包含：

- audit_completed
- read_only_verified
- wp7_status_verified
- capability_map_complete
- demo_flow_map_complete
- gap_analysis_complete
- execution_plan_complete
- release_ready

其中：

`release_ready` 必须保持 false，WP8.0 完成不能改变正式 Release 状态。

如果任何字段无法验证，使用明确的 `unknown` 或 `not_verified`，不能用 true 代替。

---

# 4. WP8.1 — Demo UX

本阶段只制定计划，本轮不实施。

目标：形成统一科研任务工作台。

候选导航：

1. Research Agent
2. Papers & Literature
3. Figure & Curves
4. Materials Database
5. Scientific Analysis
6. Experiments & ELN
7. Jobs & Artifacts
8. Trace & Review
9. Model & System Status

具体导航必须根据现有前端和能力审计决定。

核心功能：

- 统一任务输入
- 输入文件上传
- 任务参数配置
- Agent 执行过程
- 工具调用过程
- 任务状态
- 结果展示
- Evidence 展示
- Trace 查询
- Artifact 查询
- Human Review
- 错误与降级提示
- 系统状态只读展示

任务状态必须来自后端真实状态：

- pending
- running
- succeeded
- failed
- degraded
- needs_review
- cancelled

结果至少能追溯：

- Input
- Parameters
- Agent Plan
- Tool Calls
- Model Version
- Data Version
- Evidence
- Trace ID
- Artifact
- Error
- Review Status

验收要求：

- 页面路由正确。
- 任务输入校验正确。
- 后端任务状态一致。
- Trace 可查询。
- Artifact 可打开。
- 错误可解释。
- 不泄露内部敏感路径和凭据。
- 原有功能回归通过。

优先复用已有组件和 API。

---

# 5. WP8.2 — 四类科研端到端 Demo

本阶段必须基于真实任务链。

Mock 只能用于单元测试，不允许作为真实 Demo 成功的证据。

## D01：Paper Research

流程：

PDF 输入
→ 文献解析
→ Metadata
→ Material Entity
→ Experimental Conditions
→ Figure / Panel
→ Evidence
→ Research Report

涉及：

- paper_processor.py
- document_tool.py
- recipe_extractor.py
- literature.py
- retriever.py
- semantic_retrieval.py

验收：

- 能处理真实 PDF。
- 文献信息可追溯。
- 材料实体正确。
- 实验条件有来源。
- Figure/Panel 可定位。
- 报告中的结论具有 Evidence。
- 无证据内容明确标记未知。

## D02：Curve Digitization

流程：

PDF
→ Figure
→ Panel
→ Graph Recognition
→ Axis Calibration
→ Curve Tracking
→ Curve Normalization
→ Quantitative Analysis
→ JSON / CSV / Excel

涉及：

- document_tool.py
- pdf_panel_geometry.py
- matcurvs_tool.py
- matcurvs_patch/
- curve_tracking_utils.py
- materials_calc.py

验收：

- 使用真实图表。
- 识别坐标轴和单位。
- 能输出曲线数字化结果。
- 结果可以导出。
- 质量问题能够提示。
- 不将 L2 伪标签视为人工真值。
- 不访问或修改 Holdout。

必须说明当前真正使用的曲线追踪实现，不能把历史实验模型描述为当前在线能力。

## D03：Multi-source Materials Research

流程：

Composition
→ Entity Resolution
→ MP
→ JARVIS
→ Starrydata2
→ Method / Unit / Condition Alignment
→ Evidence Fusion
→ Research Report

验收：

- 材料实体解析正确。
- 来源可追溯。
- 单位一致性检查正确。
- 计算数据和实验数据分开展示。
- 方法和实验条件完整。
- 不存在无依据的数据融合。
- 权限不足时明确拒绝。

## D04：Experiment Assistance

流程：

实验数据输入
→ EIS/GCD Analysis
→ Anomaly Detection
→ Agent Interpretation
→ Evidence
→ Human Review
→ Revision
→ ELN

涉及：

- materials_calc.py
- electrochem_metrics.py
- agent/analyzers/
- eln.py
- review_store.py
- review_revision.py
- agent/api.py

验收：

- 使用真实实验数据。
- 计算指标正确。
- 异常有证据。
- Agent 解释可追溯。
- 人工审核有效。
- Revision 不可变。
- ELN 记录完整。

---

# 6. WP8.3 — 补齐一项 Partial 核心能力

不得预先假设需要补齐哪一项。

先基于 WP8.0 审计确认真正的 Partial Capability。

按以下维度分类：

- Algorithm Gap
- Model Gap
- Data Gap
- Interface Gap
- Agent Gap
- UI Gap
- Scientific Validation Gap
- Engineering Gap

选择一个优先级最高且可以形成独立验收闭环的目标。

实施计划必须包含：

1. 当前实现。
2. 缺失部分。
3. 根因。
4. 最小修复范围。
5. 需要修改的文件。
6. 新增测试。
7. 定量评价指标。
8. 修复前基线。
9. 修复后目标。
10. 回归测试。
11. 回退方案。

优先复用现有模型和数据。

任何模型训练、权重替换、模型下载、外部数据下载都必须单独获得批准。

MLIP 如果没有真实模型权重、真实推理、能量和力输出、物理一致性检查，不得认定完成。

---

# 7. WP8.4 — Demo Final Acceptance

四类 Demo 全部执行真实端到端验收。

每条链记录：

- Demo ID
- Input
- Parameters
- Duration
- Agent Calls
- MCP Calls
- Model Version
- Data Version
- Output
- Evidence
- Trace ID
- Artifact
- Quality
- Error
- Review Status

## 故障场景

必须设计并验证：

1. 损坏或不支持的文件。
2. 未知材料。
3. 数据源不可用。
4. 模型权重缺失。
5. MCP 超时。
6. Tool 执行失败。
7. Agent 执行失败。
8. 数据权限拒绝。
9. 图表质量不足。
10. 人工审核拒绝。

检查：

- 错误是否可解释。
- 是否有 Trace。
- 是否发生正确降级。
- 是否错误地输出成功结果。
- 是否存在错误重试。
- 是否能够恢复任务状态。

不得执行无界压力测试。

## 最终交付文件

- WP8_FINAL_ACCEPTANCE_REPORT.md
- WP8_ACCEPTANCE.json
- WP8_DEMO_GUIDE.md
- WP8_USER_GUIDE.md
- WP8_KNOWN_LIMITATIONS.md
- WP8_TEST_EVIDENCE.json
- WP8_ARTIFACT_INVENTORY.json

最终状态只能选择：

- demo_ready_with_restrictions
- blocked
- release_ready

`release_ready` 不能仅凭 WP8 Demo 通过而自动设置。

---

# 8. 人工审批 Gate

| Gate | 审批内容 |
|---|---|
| G0 | WP8.0 基线审计通过 |
| G1 | WP8.1 UI 改造范围和文件清单 |
| G2 | WP8.1 验收及 WP8.2 Demo 任务定义 |
| G3 | WP8.2 四条科研工作流验收 |
| G4 | WP8.3 Partial Capability 目标和实施方案 |
| G5 | WP8.3 修复结果验收 |
| G6 | WP8.4 最终 Demo 验收 |

每个 Gate 都必须等待用户明确批准。

不得自动进入下一个阶段。

---

# 9. 本轮最终执行指令

现在只执行 WP8.0。

按顺序：

1. 确认仓库和 Git 状态。
2. 定位并读取 WP7 报告。
3. 审计前端。
4. 审计 Agent。
5. 审计 MCP。
6. 审计 Model。
7. 审计 Data。
8. 审计科研任务链。
9. 审计环境和运行状态。
10. 生成能力地图。
11. 生成 Demo 调用链。
12. 生成 Gap Analysis。
13. 制定 WP8.1–WP8.4 详细执行计划。
14. 输出 WP8.0 验收 JSON。

最终必须向用户汇报：

- 当前实际项目状态。
- WP7 历史指标复核结果。
- 12 项核心能力当前状态。
- 四条 Demo 真实调用链。
- 所有 P0/P1 问题。
- WP8.1–WP8.4 文件级执行计划。
- 每阶段验收标准。
- 每阶段人工审批点。
- 当前无法验证的内容。
- 是否存在任何意外写入。

**完成 WP8.0 后立即停止。**

不要实施 WP8.1。

不要修改项目。

不要执行 Git 操作。

等待用户审批。
