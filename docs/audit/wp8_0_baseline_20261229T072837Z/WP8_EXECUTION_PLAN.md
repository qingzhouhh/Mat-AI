# WP8.1–WP8.4 执行计划

生成时间：`2026-12-29T07:32:20Z`

## 1. 计划边界

本计划以 WP8.0 的只读审计结果为依据，仅规划后续阶段，不表示 WP8.1 已启动。

- 当前交付目标仍为 C 路线下的材料智能 Agent 平台，不新增自主 MLIP 训练和在线 Multi-Agent。
- 继续执行 Deterministic first、LLM only for ambiguity、缺少证据返回 `needs_review`。
- 不修改当前 Agent CUDA、PaddleOCR、Plottracer 环境，不安装依赖，不下载模型或数据。
- 不修改 MatCurvs Train、Validation 和锁定 Holdout，不运行 Holdout 评估。
- 不开放 MP、JARVIS、Starrydata2 生产访问；Demo 只能使用已登记的 `local_audit` 数据和明确许可的本地输入。
- 不执行 Git add、commit、push、merge、tag，不创建正式 Release Manifest。
- `release_ready` 在 WP8.1–WP8.4 中始终保持 `false`；Demo 通过不等于正式发布通过。
- 每个 Gate 必须等待用户明确批准，不自动进入下一阶段。

## 2. WP8.1：统一 Demo UX

### 2.1 目标与范围

在现有 `/studio`、`/chat`、`/demo` 基础上增加统一的科研任务工作台，不更换前端框架、不复制新的后端任务系统。现有八个 Studio 能力保留，新增四个顶层入口：

1. `Research Agent`：统一提交问题、上传文件、配置参数并查看任务全过程。
2. `Jobs & Artifacts`：统一查看任务队列、状态、产物和下载入口。
3. `Trace & Review`：按 Trace ID、任务和 Review 状态查询证据与人工复核。
4. `Model & System Status`：只读展示 `/ready`、`/version`、`/v1/diagnostics/readiness`、模型和数据版本摘要。

同时将现有材料库、图谱分析、XRD 模拟、文献检索、曲线计算、工具实验室作为工作台快捷入口，不重写已有业务实现。

### 2.2 文件级改动

| 操作 | 文件 | 计划改动 |
|---|---|---|
| 修改 | `web/studio.html` | 增加四个顶层工作台入口和统一任务区域；保留现有八个 Tab；接入新脚本 |
| 新增 | `web/assets/mat-ai-task-workspace.js` | 实现任务提交、状态轮询/SSE、输入与参数展示、Plan/Tool/Evidence/Trace/Artifact/Review 聚合展示 |
| 修改 | `web/assets/mat-ai-research-readiness.js` | 复用现有质量与复核提示，补充模型版本、数据版本、参数摘要和不可用状态展示 |
| 修改 | `agent/api.py` | 新增只读聚合接口；扩展 `/v1/artifacts` 的可选 `job_id` 过滤；不改变任务状态机 |
| 修改 | `agent/artifacts.py` | `LocalArtifactStore.list()` 支持按 `metadata.job_id` 或 `task.workflow_id` 过滤 |
| 新增 | `agent/tests/test_wp8_workbench_contract.py` | 覆盖聚合接口、所有权校验、字段完整性、脱敏和 artifact 过滤 |
| 修改 | `agent/tests/test_job_stream_frontend.py` | 增加新工作台脚本、SSE/轮询降级和错误提示的契约测试 |

### 2.3 API 调整

优先复用现有接口：

- `GET /ready`、`GET /version`、`GET /v1/diagnostics/readiness`
- `GET /v1/operations`、`GET /v1/mcp/registry`
- `POST /v1/jobs`、`GET /v1/jobs`、`GET /v1/jobs/{job_id}`、`GET /v1/jobs/{job_id}/events`
- `GET /v1/traces/{trace_id}`、`GET /v1/reviews`、`GET /v1/reviews/{review_id}`
- `GET /v1/artifacts`、`GET /v1/artifacts/{artifact_id}`、`GET /v1/artifacts/{artifact_id}/download`

仅新增以下向后兼容改动：

1. `GET /v1/jobs/{job_id}/workbench`
   - 只读聚合 job、result、events、trace、reviews 和 artifacts。
   - 沿用现有身份与任务所有权校验，返回前执行既有敏感信息清理。
   - 不写数据库、不复制 trace、不新建 artifact。
2. `GET /v1/artifacts?job_id=<id>`
   - 仅增加可选过滤参数，现有调用保持不变。

任务状态展示规则：

- `job.status` 以现有 SQLite Job 状态机为准：`queued`、`running`、`needs_review`、`succeeded`、`failed`、`cancelled`；界面将 `queued` 显示为“等待执行”。
- `degraded` 作为独立的结果质量状态展示，由工具证据、降级原因和可用性分流派生，不伪装为新的 Job 状态。
- 任何界面状态不得脱离后端证据单独推断为成功。

### 2.4 验收条件

- `/studio`、`/chat`、`/demo`、`/demo/tools` 无回归。
- 每个任务可追溯 Input、Parameters、Agent Plan、Tool Calls、Model Version、Data Version、Evidence、Trace ID、Artifact、Error、Review Status。
- 后端真实 Job 状态与界面一致；`degraded` 与 Job 状态分离展示。
- Trace 可按 Trace ID 查询，Artifact 可列出并下载，Review 可通过现有接口进入。
- 无权限用户不能读取其他用户任务、Trace、Review 或 Artifact。
- 页面和 API 不泄露本地敏感绝对路径、令牌或内部密钥。
- 新 JS 在 SSE 不可用时回退轮询，错误文案不能显示为 `[object Object]`。

### 2.5 测试命令

在受控测试环境中执行，不重建现有环境：

```bash
PYTHONDONTWRITEBYTECODE=1 "$MATERIAL_AGENT_PYTHON" -m pytest -p no:cacheprovider \
  agent/tests/test_wp8_workbench_contract.py \
  agent/tests/test_job_stream_frontend.py \
  agent/tests/test_stage18_agent_e2e.py
```

### 2.6 人工 Gate

- **G1**：修改前批准 WP8.1 的范围、文件清单和新增只读 API。
- **G2**：WP8.1 验收通过后，批准 WP8.2 的四类 Demo 输入、数据范围和是否启动隔离服务。

## 3. WP8.2：四类科研端到端 Demo

### 3.1 总体要求

四条链路必须调用真实业务实现和真实输入。Mock 只能用于单元测试，不能作为 Demo 通过证据。运行记录必须保存输入指纹、参数、耗时、Agent/MCP 调用、模型与数据版本、输出、Evidence、Trace ID、Artifact、质量状态、Error 和 Review 状态。

### 3.2 文件级改动

| 操作 | 文件 | 计划改动 |
|---|---|---|
| 新增 | `matcurvs_patch/runtime/stage20_wp8_demo_acceptance.py` | 定义 D01–D04 的执行、证据采集、状态判定和报告序列化 |
| 新增 | `scripts/run_stage20_wp8_demo_acceptance.py` | 命令行入口，输出到独立时间戳目录 |
| 新增 | `agent/tests/test_stage20_wp8_demo_acceptance.py` | 验证四类 Demo 规格、禁止 Mock 成功、证据字段和失败状态 |
| 按需修改 | `agent/api.py`、`agent/worker.py` | 仅在真实链路字段缺失时暴露已有元数据，不伪造字段、不改变业务语义 |

输出目录使用：

```text
data/reports/wp8/demo_acceptance_<timestamp>/
```

### 3.3 D01 Paper Research

- 输入：仓库已有真实 PDF `data/papers/P06_Wang2017_STAM_Li-ion结构性能关系.pdf`；不以纯文本 mock 替代 PDF 解析。
- 真实链路：`agent/paper_processor.py` → `mcp_servers/document_tool.py` → `agent/recipe_extractor.py` → `mcp_servers/literature.py` → `agent/retriever.py` / `agent/semantic_retrieval.py` → 报告。
- 验证：PDF 页数、Metadata、材料实体、实验条件来源、Figure/Panel、Evidence 引用；无证据字段标记未知，不补写结论。
- 通过条件：解析、实体、实验条件和 Figure/Panel 均有真实来源和 Trace，不要求所有可选字段都存在。

### 3.4 D02 Curve Digitization

- 输入：上述真实 PDF 中已定位的图表，以及 `examples/sample_data/02_xrd_pattern.png` 作为补充单图回归样本。
- 真实链路：`mcp_servers/document_tool.py` → `mcp_servers/pdf_panel_geometry.py` → `mcp_servers/matcurvs_tool.py` / `matcurvs_patch/` → 坐标恢复与定量分析 → JSON/CSV/XLSX。
- 验证：图型识别、坐标轴和单位、曲线数、`coordinate_space`、降级原因、导出文件 SHA-256；不承诺固定曲线数，除非图像证据充分。
- 质量边界：`legend_binding_unconfirmed` 或低计数置信度必须保留为 `degraded`/`needs_review`；不得把 L2 伪标签称为人工真值。
- 数据边界：不访问、解锁或修改 MatCurvs Holdout。

### 3.5 D03 Multi-source Materials Research

- 输入：`data/external/raw` 中已审计可用的 MP、JARVIS、Starrydata2 本地样本；选择同一实体用于跨源核验。若三源无同一实体，则分别展示各源证据并标记“未完成同实体融合”，不得伪造关联。
- 真实链路：`mcp_servers/structure.py` / `materials_data_tools.py` → 本地 MP/JARVIS/Starrydata2 Adapter → 方法与单位对齐 → Evidence Fusion → 报告。
- 验证：实体解析、来源、版本、单位、计算方法/实验条件、权限等级；计算属性与实验曲线分开展示，不混算。
- 权限边界：仅在 `local_audit` 范围读取；生产权限不足时返回明确拒绝或 `needs_review`，不得自动提升访问等级。

### 3.6 D04 Experiment Assistance

- 输入：优先使用已登记的 Starrydata2 真实实验曲线或用户提供的真实 EIS/GCD 文件并记录来源。若仓库内没有可用的真实 EIS/GCD 数据，G2 必须暂停并要求用户指定输入；不得用合成数据冒充真实实验数据。
- 真实链路：`mcp_servers/materials_calc.py` / `agent/electrochem_metrics.py` / `agent/analyzers/eis.py` / `gcd.py` → 异常与边界检查 → Agent 解释 → Evidence → `agent/review_store.py` / `agent/review_revision.py` → `mcp_servers/eln.py`。
- 隔离要求：Review、Revision、ELN 只写入临时隔离数据库，不写入生产数据库。
- 验证：指标计算、异常证据、Agent 解释来源、人工审核记录、不可变 Revision 和 ELN 记录；拒绝决策不得生成错误的成功修订。

### 3.7 验收条件

- D01–D04 均记录真实输入、真实工具调用、真实产物、Trace 和状态。
- 任一链路缺输入、缺权重、权限不足或质量不足时，正确返回 `needs_review`、`degraded` 或失败，不输出伪成功。
- 四类 Demo 的执行证据与 `local_audit` 权限、模型版本、依赖锁指纹和时间戳绑定。
- 不以契约测试或 Mock 测试替代真实 Demo 通过。

### 3.8 测试命令

```bash
PYTHONDONTWRITEBYTECODE=1 "$MATERIAL_AGENT_PYTHON" -m pytest -p no:cacheprovider \
  agent/tests/test_stage20_wp8_demo_acceptance.py \
  agent/tests/test_stage18_agent_e2e.py

PYTHONDONTWRITEBYTECODE=1 "$MATERIAL_AGENT_PYTHON" \
  scripts/run_stage20_wp8_demo_acceptance.py --json
```

### 3.9 人工 Gate

- **G3**：人工检查四条真实链路及其证据、Trace、Artifact、降级记录后，批准进入 WP8.3。

## 4. WP8.3：补齐 MatCurvs Partial 能力

### 4.1 目标选择

WP8.0 已确认唯一 Partial 核心能力是 MatCurvs。当前代码已有颜色/图例绑定、`binding_confidence`、`legend_binding_unconfirmed` 和 `review_revision.py` 的 `legend_bindings` 修订能力，因此 WP8.3 不重新训练模型，也不引入新权重，而是补齐“图例绑定证据、置信门禁、人工确认、不可变修订”的闭环。

### 4.2 修复前基线

- WP7 的真实 D02 链路可提取 2 条曲线，`coordinate_space=real`，但结果为 `degraded`，原因包含 `legend_binding_unconfirmed`。
- 当前没有独立图像级人工真值 Holdout，不能报告“图例绑定准确率已验收”。
- 无模型训练、无数据下载、无 Holdout 访问。

### 4.3 缺失与根因分类

- **Interface / Agent Gap**：低置信或歧义绑定的证据结构未统一进入任务结果和复核队列。
- **Scientific Validation Gap**：绑定置信度与科学正确性边界需要显式呈现，不能把启发式分数当作准确率。
- **UI Gap**：结果页需要明确哪些曲线使用原始 `curve_n` 标签、哪些有高置信图例证据、哪些需要人工确认。

### 4.4 文件级最小改动

| 操作 | 文件 | 计划改动 |
|---|---|---|
| 修改 | `mcp_servers/matcurvs_tool.py` | 统一输出每条曲线的绑定证据、置信度、歧义候选和 `legend_binding_status`；低置信或歧义时不输出确定性样品标签 |
| 按需修改 | `mcp_servers/curve_tracking_utils.py` | 仅复用或整理现有标签分配/歧义判断，不改变无关追踪算法 |
| 按需修改 | `agent/review_revision.py` | 在现有 `legend_bindings` 上补充必要的证据字段校验；保持 Revision 不可变 |
| 修改 | `web/assets/mat-ai-research-readiness.js` | 展示每条曲线的标签来源、置信度和复核动作；低置信项不显示为已确认 |
| 新增 | `agent/tests/test_matcurvs_wp8_legend_binding.py` | 覆盖高置信直绑、歧义、低置信、无图例、人工修订、拒绝修订和不可变 Revision |
| 新增 | `agent/tests/test_wp8_review_binding.py` | 覆盖从 MatCurvs 结果进入 Review、提交 correction、生成 Revision、查询证据的闭环 |

### 4.5 规则与接口约定

- 每条曲线返回 `curve_index`、`detected_label`、`display_label`、`binding_status`、`binding_confidence`、`binding_evidence`、`ambiguity_reason`。
- `binding_status` 至少区分 `confirmed_direct`、`unconfirmed`、`ambiguous`、`human_confirmed`。
- 只有存在直接可追溯图例证据且达到现有阈值时才可使用 `confirmed_direct`；否则显示 `curve_n` 并保留 `needs_review`。
- 修改后的标签必须通过现有 Review/Revision 流程产生不可变修订，不原地覆盖原始提取结果。
- 置信度只表示绑定证据强弱，界面必须声明其不是科学准确率。

### 4.6 定量目标

不使用未经授权的人工真值，因此列可客观验证的闭环指标：

- `unconfirmed_displayed_as_confirmed = 0`。
- 所有输出曲线均含绑定证据字段。
- 高置信直绑、低置信、歧义三类测试样本的预期状态匹配率为 100%。
- Human Review correction 往返后，原始 Artifact 不变，Revision 指纹可复验。
- 现有 MatCurvs 单元测试、回归门禁和 Stage 18/20 回归测试保持通过。
- 修复后如果证据仍不足，D02 继续返回 `degraded`/`needs_review`，不强行宣称科学精度通过。

### 4.7 测试命令

```bash
PYTHONDONTWRITEBYTECODE=1 "$MATERIAL_AGENT_PYTHON" -m pytest -p no:cacheprovider \
  agent/tests/test_matcurvs_wp8_legend_binding.py \
  agent/tests/test_wp8_review_binding.py \
  agent/tests/test_matcurvs_regression_gate.py \
  agent/tests/test_matcurvs_regressions.py \
  agent/tests/test_review_revision.py
```

### 4.8 人工 Gate

- **G4**：批准 MatCurvs Partial 的上述最小范围、规则和验收指标后，才允许修改代码。
- **G5**：检查修复后真实 D02 证据、复核闭环和回归测试，批准进入 WP8.4。

## 5. WP8.4：Demo 最终验收

### 5.1 文件级改动

| 操作 | 文件 | 计划改动 |
|---|---|---|
| 新增 | `matcurvs_patch/runtime/stage20_wp8_final_acceptance.py` | 汇总真实 Demo、故障场景、证据、Gate 和产物清单 |
| 新增 | `scripts/run_stage20_wp8_final_acceptance.py` | 命令行入口，写入独立时间戳目录 |
| 新增 | `agent/tests/test_stage20_wp8_final_acceptance.py` | 验证状态判定、十类故障场景、禁止伪成功和产物完整性 |

最终报告写入新目录，避免覆盖历史 `docs/release/stage20/wp8/`：

```text
docs/release/stage20/wp8_final_<timestamp>/
```

必须生成：

- `WP8_FINAL_ACCEPTANCE_REPORT.md`
- `WP8_ACCEPTANCE.json`
- `WP8_DEMO_GUIDE.md`
- `WP8_USER_GUIDE.md`
- `WP8_KNOWN_LIMITATIONS.md`
- `WP8_TEST_EVIDENCE.json`
- `WP8_ARTIFACT_INVENTORY.json`

### 5.2 十类故障场景验收

| 场景 | 输入或注入方式 | 必须满足 |
|---|---|---|
| 损坏/不支持文件 | 截断 PDF 或错误扩展名样本 | 明确错误、无伪成功、有 Trace |
| 未知材料 | 不存在或歧义化学式 | `needs_review` 或明确未知，不编造物相 |
| 数据源不可用 | 隔离测试中禁用指定本地源 | 明确不可用与降级，不静默换源 |
| 模型权重缺失 | 指向缺失权重的临时只读配置 | 返回 `requires_live_model`/降级，不假装推理成功 |
| MCP 超时 | 受控超时替身仅用于故障注入 | 有超时错误、可恢复/可重试，不无限重试 |
| Tool 执行失败 | 返回结构化失败 envelope | 状态失败或降级、保留错误码与 Trace |
| Agent 执行失败 | 规划/执行阶段注入异常 | Job 进入失败态并保留错误信息，不悬挂 |
| 数据权限拒绝 | 请求未授权生产等级 | fail-closed，403/权限不足，不读取数据 |
| 图表质量不足 | 空白、模糊或坐标缺失图 | `degraded`/`needs_review`，不给高置信定量结论 |
| 人工审核拒绝 | Review 提交 `reject` | 不生成成功 Revision，状态与证据一致 |

故障注入替身只能用于故障路径测试，不能计入 WP8.2 的真实 Demo 成功证据。

### 5.3 最终验收与状态

每条 Demo 必须记录：Demo ID、Input、Parameters、Duration、Agent Calls、MCP Calls、Model Version、Data Version、Output、Evidence、Trace ID、Artifact、Quality、Error、Review Status。

最终状态只允许：

- `demo_ready_with_restrictions`
- `blocked`
- `release_ready`

由于正式发布门禁、生产数据授权、独立人工真值 Holdout、正式 Release Manifest 和真实回滚仍未完成，预期最终状态为 `demo_ready_with_restrictions` 或 `blocked`；不得因 WP8 Demo 通过而设置 `release_ready=true`。

### 5.4 测试和检查命令

```bash
PYTHONDONTWRITEBYTECODE=1 "$MATERIAL_AGENT_PYTHON" -m pytest -p no:cacheprovider \
  agent/tests/test_stage20_wp8_final_acceptance.py \
  agent/tests/test_stage20_wp8_demo_acceptance.py \
  agent/tests/test_wp8_workbench_contract.py \
  agent/tests/test_matcurvs_wp8_legend_binding.py

PYTHONDONTWRITEBYTECODE=1 "$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
PYTHONDONTWRITEBYTECODE=1 "$MATERIAL_AGENT_PYTHON" scripts/scan_secrets.py
git diff --check
```

### 5.5 人工 Gate

- **G6**：人工验收最终报告、四类 Demo、十类故障场景、产物 SHA-256 和已知限制后关闭 WP8。

## 6. Gate 与暂停规则

| Gate | 审批内容 | 批准前禁止事项 |
|---|---|---|
| G0 | 本 WP8.0 基线、能力地图、调用链、缺口和执行计划 | 启动 WP8.1 |
| G1 | WP8.1 范围和文件清单 | 修改前端/API |
| G2 | WP8.1 验收及 WP8.2 真实输入/隔离运行范围 | 启动 Demo 服务和端到端执行 |
| G3 | D01–D04 验收结果 | 进入 MatCurvs Partial 修复 |
| G4 | WP8.3 目标、方案和指标 | 修改 MatCurvs 或 Review 实现 |
| G5 | MatCurvs 修复和回归结果 | 启动最终验收 |
| G6 | WP8.4 全部交付物 | 关闭 WP8 或讨论正式发布 |

任一 Gate 未获批准时必须停止，不自行进入后续阶段。

## 7. 回退与证据保全

- 每个阶段修改前保存目标文件 SHA-256 和只读差异快照；不使用 `git checkout`、`git reset` 或其他破坏性回退。
- WP8.1 的 API 改动保持向后兼容；回退时只移除新增的聚合路由、可选过滤参数和新前端脚本，保留旧接口。
- WP8.2 只新增验收脚本和报告；回退时不删除已有历史报告，仅撤销新增文件。
- WP8.3 的绑定门禁以保守降级为默认：任何不确定情况保持原始 `curve_n` 和 `needs_review`；回退不得丢失原始提取数据。
- WP8.4 只新增最终验收目录和测试；不得覆盖 `docs/release/stage20/wp8/`、WP6/WP7 报告或历史验收 JSON。
- 任何需要安装、下载、改环境、改模型、改数据权限或启动生产的操作，均先形成单独授权说明并等待用户批准。

## 8. 完成定义

- WP8.0 完成条件：六份基线交付物存在、JSON 可解析、工作区只新增本审计目录、`release_ready=false`、等待 G0。
- WP8.1 完成条件：统一工作台可追溯任务全链路，现有页面和 API 回归通过，G2 已批准。
- WP8.2 完成条件：四类真实链路均有可复验证据，无 Mock 成功证据，G3 已批准。
- WP8.3 完成条件：MatCurvs 图例绑定和复核闭环闭合，未确认标签不冒充确定标签，G5 已批准。
- WP8.4 完成条件：四类 Demo 和十类故障场景验收完成，七份最终交付物和 SHA-256 清单一致，G6 已批准。
