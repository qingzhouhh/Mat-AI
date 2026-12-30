# WP8 Gap Analysis

生成时间：`2026-12-29T07:28:37Z`

## 1. 优先级定义

- **P0**：阻断 WP8 Demo 产品化目标或当前即时演示。
- **P1**：影响核心科研流程、证据可信度或维护安全。
- **P2**：影响体验、可维护性或产品一致性。
- **P3**：后续可扩展能力，不是 WP8 交付前置条件。

## 2. P0

### GAP-001：当前没有运行中的 Agent HTTP API，且项目内标准运行环境缺失

- 证据：当前 `ss`/`ps` 只看到 7 个 MCP stdio 进程，没有 Agent API 监听；项目内 `.venv`、`.venv-paddle`、`.venv-plottracer` 均不存在；Agent 共享环境启用了 `system-site-packages` 且 `sse-starlette=3.7.1` 与锁文件 `3.0.2` 不一致。
- 影响：历史 Demo 与当前代码无法直接通过浏览器端到端复现；环境复现存在漂移风险。
- 依赖：`deploy/environments/runtime-targets.json`、四份锁文件、`scripts/local_stack.sh`、`scripts/bootstrap_runtime_env.py`。
- 修复建议：WP8.1 前先在获批的隔离环境或现有受控服务上完成启动验收；不得直接改共享环境。修复 `sse-starlette` 偏差必须单列审批。
- 风险：改动共享环境可能影响其他进程；启动服务会占用 GPU/端口。
- 验收标准：目标 profile 在隔离或受控环境启动；`/ready` 返回 200；7 个 MCP Server 可发现；关闭后不遗留进程。

### GAP-002：缺少统一 Research Agent 工作台

- 证据：`studio.html` 当前是 8 个分散 Tab；无单任务详情页同时展示 Input、Parameters、Plan、Tool Calls、Model Version、Data Version、Evidence、Trace、Artifact、Error 和 Review Status。
- 影响：四类科研任务可以分别演示，但无法作为一套统一科研产品演示；用户难以判断某个结论经过了哪些步骤。
- 依赖：现有 `/v1/chat`、`/v1/jobs`、`/v1/traces/{id}`、`/v1/reviews`、`/v1/artifacts`、`/ready`、`/version`。
- 修复建议：复用 `studio.html` 和现有 assets，新增统一 Research Agent 入口和单任务详情聚合；不更换前端框架。
- 风险：`studio.html` 已 5394 行，继续堆叠会增加回归风险。
- 验收标准：任一 Job 可从输入进入详情，能看到真实后端状态、工具、证据、Trace、Artifact 和 Review；刷新后状态不丢失。

### GAP-003：MatCurvs 是唯一 Partial 核心能力，图例绑定和计数边界未闭合

- 证据：`wp7_core_capability_acceptance.json` 中 `matcurvs=partially_implemented`；WP7 实图探针曲线计数置信度低；Stage 18 实 Panel 提取 2 条曲线但保留 `legend_binding_unconfirmed`。
- 影响：D02 可展示，但不能把曲线标签、曲线数和数字化结果宣称为完整科研验收。
- 依赖：`mcp_servers/matcurvs_tool.py`、`mcp_servers/curve_tracking_utils.py`、`matcurvs_patch/`、`agent/review_revision.py`、`web/assets/mat-ai-research-readiness.js`。
- 修复建议：WP8.3 优先做“图例绑定证据 + 不确定门禁 + 人工修正闭环”，不训练或下载模型。
- 风险：算法误绑定可能制造错误确定感；必须保持 ambiguity 时 `needs_review`。
- 验收标准：对固定真实样本先记录基线，再验证每个曲线绑定有证据；不能绑定时不输出成功图例；人工修正生成不可变 revision；Holdout 零访问。

## 3. P1

### GAP-004：没有统一 Jobs / Artifacts 管理中心

- 证据：`/v1/jobs`、`/v1/artifacts` 存在；Studio 只在当前任务结果卡显示 Artifact；`/v1/artifacts` 没有 `job_id` 过滤参数。
- 影响：任务无法跨会话管理，产物不能按任务追溯，Demo 只能展示当前页面结果。
- 依赖：`agent/api.py`、`agent/job_store.py`、`LocalArtifactStore`。
- 修复建议：增加只读任务中心和 Artifact 列表；必要时增加 `job_id` 过滤或只读 `GET /v1/jobs/{job_id}/workspace` 聚合接口。
- 风险：越权读取其他用户任务/产物；必须保留现有权限判断。
- 验收标准：可按状态/任务查看 Job、查看产物并下载；未授权用户返回 404/403；不改变已有任务写入语义。

### GAP-005：Trace 展示不统一

- 证据：`/v1/traces/{trace_id}` 和 `trace_store.py` 存在；`chat.html` 支持展开 Trace；`studio.html` 没有统一 Trace 页面。
- 影响：用户无法从主工作区完整查看工具输入/输出摘要、错误、降级原因、模型 Trace 和调用链。
- 依赖：Trace API、`TraceBundleBuilder`、结果中的 `trace_id`。
- 修复建议：增加 Trace 查询视图和任务详情内嵌时间线；敏感字段继续使用摘要/哈希，不展示内部密钥和完整本地路径。
- 风险：Trace 输出可能包含敏感路径或大 payload。
- 验收标准：从任务详情可打开对应 Trace；展示 tool、status、attempt、duration、error、fallback 和模型关联；不存在 Trace 时显示明确原因。

### GAP-006：Human Review 只有内嵌入口，没有独立队列

- 证据：后端 `/v1/reviews`、`/v1/reviews/{id}`、`/v1/reviews/{id}/decision` 完整；`mat-ai-research-readiness.js` 可在结果卡内复核；无 Review 队列页面。
- 影响：用户无法集中发现待复核任务，演示 D04 只能依赖结果卡入口和临时数据库。
- 依赖：Review API、`review_store.py`、`review_revision.py`、Job/Trace 关联。
- 修复建议：新增独立 Review 队列视图，支持按状态/任务筛选、查看证据和进入不可变修订；不扩大写权限。
- 风险：错误操作可能改变评审状态；保留现有两步确认、幂等和 revision。
- 验收标准：待复核/接受/拒绝/请求修改状态可见；决策有审计信息；修订生成新版本且父版本不变。

### GAP-007：7 个 MCP 工具缺少直接测试名引用，静态 Schema 不完整

- 证据：`validate_charge`、`dft_interface`、`md_interface`、`extract_pdf_document_mineru`、`extract_pdf_document_docling`、`get_experiment`、`search_experiments` 未在 `agent/tests/` 中直接出现；静态 registry 未固化每个工具的完整输入/输出 JSON Schema。
- 影响：工具目录、Agent 计划校验和离线发布会依赖运行时 MCP 启动结果，薄弱点可能长期未被覆盖。
- 依赖：`deploy/mcp_registry.json`、`agent/tool_contracts.py`、各 Server 函数签名。
- 修复建议：增加契约/实现一致性测试；对接口型工具明确标注“仅生成任务模板”；对依赖外部服务的工具测试不可用时 fail-closed/degraded。
- 风险：为所有工具增加运行时 Schema 可能改变现有计划提示词；需要兼容性测试。
- 验收标准：44/44 工具至少有 schema 与不可用路径测试；测试明确区分真实执行、接口模板和外部依赖。

### GAP-008：模型资产路径、摘要和许可未满足正式发布准入

- 证据：2 个 RAG 模型缺失；2 个 checkpoint 只通过 `training_runs/` 回退；视觉目录无统一摘要；`models` 指向外部目录；多项许可为 `UNVERIFIED`。
- 影响：Core Demo 可运行，但无法形成可再分发的正式 Release。
- 依赖：`deploy/model_assets.manifest.json`、外部模型目录、许可审查。
- 修复建议：WP8 只做 Demo 边界展示，不擅自移动权重或修改许可；在 WP8.4 报告明确型号、路径、摘要状态和限制。
- 风险：复制/下载权重会增加磁盘和许可风险；WP8 不执行。
- 验收标准：每个 Demo 展示实际使用的模型名和 `core_demo` 准入状态；缺失/回退/未知许可不得显示为 ready。

### GAP-009：外部数据只允许 `local_audit`，生产使用授权未完成

- 证据：Registry `download_enabled=false`；MP、JARVIS、Starrydata2 的生产暴露均未批准；MaterialsDataService 默认 production fail-closed。
- 影响：无法把外部数据描述为生产服务已开放或已授权训练/再分发。
- 依赖：`data/external/registry/stage9_2_3_external_dataset_registry.json`、数据许可和正式批准。
- 修复建议：Demo 始终以 `local_audit` 展示并加边界警示；production 拒绝路径必须作为演示的一部分。
- 风险：把 local_audit 误当 production 会形成发布/合规风险。
- 验收标准：四类 Demo 均不改变访问等级；生产访问请求继续返回明确阻断。

### GAP-010：缺少独立人工真值 Holdout 与科学准确率验收

- 证据：`scientific_accuracy_independently_verified=false`；MatCurvs lock 文件明确 `publication_eligible=false`；Starrydata2 数值曲线不能替代图像级人工真值。
- 影响：Demo 只能声明行为和边界验证，不能声明科学准确率。
- 依赖：独立授权数据、人工标注、多标注一致性和 paper-group 隔离。
- 修复建议：WP8 不创建新 Holdout；在最终报告中持续保留限制，并列出后续独立验收前置条件。
- 风险：把伪标签或模型输出称为人工真值会造成不可接受的科学误导。
- 验收标准：最终状态仍为 `demo_ready_with_restrictions` 或更严格状态，不能标记正式发布科学通过。

### GAP-011：同步工具超时后后台线程不能安全终止

- 证据：`agent/execution/timeout_policy.py` 通过 daemon thread + `join(timeout)` 停止等待，注释明确 Python 不能安全终止线程。
- 影响：超时后工具可能继续运行并占用资源；若写操作未做好幂等，可能存在延迟副作用。
- 依赖：`ToolExecutor`、Job 取消、各写入型工具。
- 修复建议：WP8.2/WP8.4 验证超时后取消、重试、产物和 ELN 的隔离；必要时为长任务增加子进程/服务化隔离，但这可能超出 WP8 最小范围。
- 风险：进程化隔离会增加部署复杂度。
- 验收标准：对 MCP 超时和 Tool 失败故障场景验证无重复业务写入、无错误成功标记、Trace 和 Job 状态正确。

## 4. P2

### GAP-012：`studio.html` 是 5394 行单体页面，页面能力重复

- 证据：`studio.html` 5394 行；另存在 `chat.html`、`demo.html`、`tool_registry.html`；导航与结果渲染逻辑存在多处重复。
- 影响：WP8.1 继续加 UI 会扩大回归面，样式和错误处理难以保持一致。
- 修复建议：本轮不重写框架；在现有文件内按组件/模块拆分可复用 JS，并补充静态/浏览器测试。
- 风险：大规模拆分可能导致功能迁移遗漏。
- 验收标准：新增工作台逻辑有独立模块和测试；旧路由回归通过。

### GAP-013：结果视图未统一展示 Model Version、Data Version 和 Parameters

- 证据：结果卡展示证据和 artifact，状态栏展示部分 Planner/RAG/MCP 状态；未见统一的模型版本、数据版本、输入参数卡。
- 影响：科研结论的可追溯性弱于系统已有的后端数据。
- 修复建议：任务详情从 Job input、Trace、模型 Trace 和数据响应中聚合统一展示；缺失值显示 unknown。
- 风险：从历史结果回填版本字段时需要兼容旧 envelope。
- 验收标准：四类 Demo 的任务详情都有 Model Version、Data Version、Parameters 或明确 `unknown`/`not_applicable`。

### GAP-014：本地二手数据残留文件和转换状态未统一提示

- 证据：`data/external/raw/materials_project/summary.jsonl.interrupted` 存在；MP `download_manifest_expanded.json` 的 `database_version` 为 `None`、`mp_api_version` 为 `unknown`。
- 影响：演示时可能误把转换摘要或中断文件当作完整生产快照。
- 修复建议：数据服务返回数据版本与完整性状态；UI 对 `unknown` 版本显式显示；不删除历史文件。
- 风险：直接清理/修改数据不符合 WP8.0 约束。
- 验收标准：Demo 不在结论中把未固定版本描述为精确版本；数据状态卡显示 `unknown` 或 `pending`。

## 5. P3

### GAP-015：MLIP 和真实 DFT/MD 执行仍是可选扩展

- 证据：`dft_interface`/`md_interface` 只生成任务模板；WP6.6.3 将 MLIP 标记为 `requires_live_model`。
- 影响：不影响当前 Agent Demo，但限制自主计算扩展。
- 修复建议：不纳入 WP8 交付；后续必须单独有真实权重、能量/力输出和物理一致性验收。
- 验收标准：WP8 始终明确 `not_applicable` 或 `requires_live_dependency`。

### GAP-016：可选 RAG 模型缺失

- 证据：`Qwen3-Embedding-0.6B`、`BAAI-bge-reranker-v2-m3` 目录不存在；本地文献仍可走已有静态检索/BM25 路径。
- 影响：不影响基础 Demo，但 dense retrieval/rerank 的 `rag` profile 不能宣称可用。
- 修复建议：后续在获得下载和许可批准后补齐；WP8 不下载。
- 验收标准：UI 明确显示 RAG degraded/optional missing，不把稀疏检索冒充 dense 检索。

## 6. WP8 最优先顺序

1. GAP-002（统一工作台）作为 WP8.1 核心。
2. GAP-003（MatCurvs Partial）作为 WP8.3 唯一闭环修复目标。
3. GAP-001（运行/环境启动）在 WP8.2 前解决，并保留 `sse-starlette` 偏差审批边界。
4. GAP-004/005/006（Jobs/Trace/Review 产品化）与 WP8.1/8.4 一并验收。
5. 模型、数据、科学准确率类解除项不在 WP8 越权处理。
