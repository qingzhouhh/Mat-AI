# WP8.1.1 Research Workbench 设计

- 生成时间：`2026-12-29T08:35:39Z`
- 阶段：`WP8.1.1`（G1 条件授权）
- 范围：Research Workbench 信息架构、只读聚合接口、Artifact 按 Job 过滤方案、现有数据结构核查
- 当前状态：设计完成；未修改业务代码、数据库、配置、模型或服务，未进入 WP8.1.2

## 1. 结论摘要

现有系统已经具备构建只读 Research Workbench 的核心数据：Job、Job Event、Trace、Artifact、Review 和 Review Revision。缺口不在存储能力，而在四件事：

1. 没有一个按 Job 聚合这些数据的只读接口，前端需要多次请求并自行拼接关系。
2. `LocalArtifactStore.list()` 尚不支持 `job_id` 过滤。
3. Trace 与 Review 的读取方法会走会建表或启用 WAL 的连接，不符合工作台 GET 的“真正只读”要求。
4. Job、结果质量和工具降级目前混在多个字段中，页面需要明确区分 Job 生命周期状态、结果质量状态和聚合分区状态。

本设计建议保留 `/studio` 现有八个业务入口，在其上增加统一的“工作台”视图；页面按一个 Job 组织研究过程，把系统、模型和数据源状态作为全局上下文单独加载，不塞入每次 Job 轮询。

## 2. 设计原则

1. **Job 是执行与证据关联的中心，但不是唯一的业务概念。** “Research Task”在前端由 Job 的输入、会话、工作流和结果派生，本轮不新增持久化表。
2. **显式关联优先。** Artifact 只通过 Job 结果引用、`metadata.job_id` 或 `review_id -> review.job_id` 关联；不用 `task_id`、文件名或时间猜测。
3. **全局状态与单任务状态分离。** `/ready`、模型状态和数据源状态属于平台全局上下文，不由某个 Job 拥有，也不在每次 Workbench GET 中触发 7 个 MCP 探测。
4. **只读 GET 不产生副作用。** 数据库不存在时不建库，Artifact 根目录不存在时不建目录，Trace/Review 读取不建表、不切 WAL。
5. **证据不足显式表达。** 子存储不可用、引用缺失、记录损坏或结果被截断时，返回 `partial` 或 `unavailable` 及 warning，不伪造空成功。
6. **不把规则分或模型自检分写成准确率。** `confidence`、readiness level 和质量分保持原语义。
7. **兼容旧接口。** 新增路由和可选过滤参数，不修改 Job 状态机、现有响应结构、MatCurvs 数据和 Holdout。

## 3. 现有系统事实与约束

### 3.1 Job 与 Event

实现位置：`agent/job_store.py`。

- `jobs` 表保存 Job 生命周期、输入、checkpoint、结果、错误和重试信息。
- `job_events` 表按 `event_id` 保存状态事件。
- Job 状态限定为 `queued`、`running`、`needs_review`、`succeeded`、`failed`、`cancelled`。
- Worker 的 `_task_context(job)` 使用 `workflow_id or job_id` 作为 `TaskContext.task_id`。因此 `task_id == job_id` 在存在 `workflow_id` 时不成立，不能作为 Workbench 的 Job 关联规则。
- `job_store.read_connect()` 的目标是只读查询，但数据库不存在时会回退到 `connect()` 并创建 schema。Workbench 需要独立的“只读打开已存在数据库”路径。

### 3.2 Artifact

实现位置：`agent/artifacts.py`、`agent/contracts.py`、`agent/worker.py`。

- Artifact 元数据包含 `artifact_id`、类型、生产者、任务上下文、状态、坐标空间、单位、置信度、caveats、SHA-256、创建时间和路径。
- Worker 注册 Job 输出时已写入 `metadata.job_id`，并把 `artifact_ids` 和精简的 `artifacts` 引用放入 Job 结果。
- 人工修订 Artifact 的 metadata 含 `review_id`、`revision_id` 和父 Artifact，不含 `job_id`；它与 Job 的关系需要通过 Review 的 `job_id` 建立。
- `LocalArtifactStore.list()` 目前只支持 `user_id`、`artifact_type`、`limit`，没有 `job_id`。
- `LocalArtifactStore.__init__()` 会创建 Artifact 根目录，不适合直接用于纯只读 GET。

### 3.3 Trace

实现位置：`agent/trace_store.py`、`agent/worker.py`。

- 工具调用表没有 `job_id` 字段；模型调用表也没有 `job_id`。
- Job 结果通常声明 `trace_id`；批处理结果还声明 `trace_ids`，并在子项中保存各自的 `trace_id`。
- `build_trace_chain()` 按 `step_id` 合并重试，形成步骤级执行链。
- 现有 Trace 查询方法使用 `_connect()`，会创建目录、建表并设置 WAL；Workbench 需要独立只读方法。
- Trace 的 `task_id` 也可能是 `workflow_id`，不能用于反推 Job。

### 3.4 Review 与 Revision

实现位置：`agent/review_store.py`、`agent/review_revision.py`。

- `reviews.job_id` 是直接、可靠的 Job 关联字段；`list_reviews()` 已支持按 `job_id` 过滤。
- Review 状态包括 `pending`、`accepted`、`rejected`、`changes_requested`。
- 修订文件写到 `data/reviews/corrected/<review_id>/<revision_id>/`，包括修订后的 JSON、`revision.json` 和训练记录；父结果保持不变。
- 现有 Review 连接同样会自动建表并启用 WAL，需要额外只读读取路径。
- 当前没有用于 Workbench 的只读 Revision 列表 helper。

### 3.5 API、权限与系统状态

- `agent/api.py` 已有 Job、Artifact、Trace、Review、Readiness、Version 和 MCP Registry 接口。
- `_owned_job()` 对“Job 不存在”和“Job 不属于当前用户”都返回 `job_not_found`，用于避免资源枚举。
- 现有不同列表接口的 admin 语义并不完全一致：`/v1/jobs` 始终按调用者 `user_id`，`/v1/reviews` 对 admin 不加用户过滤，`/v1/artifacts` 始终按调用者 `user_id`。Workbench 不应隐式改变这些旧接口。
- `/ready` 返回最小能力状态；`/v1/diagnostics/readiness` 会探测 MCP、OCR、Plottracer、聊天模型、Worker 和 GPU 状态文件，耗时可能不稳定，应只在工作台系统状态区或人工刷新时调用。
- 数据源注册表位于 `data/external/registry/external_dataset_registry.json`；模型清单位于 `deploy/model_assets.manifest.json`。
- 现有 Manifest 中多个项目模型许可证仍是 `UNVERIFIED`，数据源许可和权限也不能由“文件存在”推导。

## 4. 页面信息架构

### 4.1 导航层

保留 `/studio` 现有导航和八个业务入口，新增一个顶层入口：

```text
工作台（新增，Job 中心）
对话（现有，保留）
MP 材料库（现有）
批量文件（现有）
图谱分析（现有）
XRD 模拟（现有）
文献检索（现有）
曲线计算（现有）
工具实验室（现有）
```

建议“工作台”位于导航首位，但默认入口是否切换为工作台留给 G2 实施确认；`/chat`、`/studio` 和旧面板必须继续可访问。现有业务面板提交 Job 后，保留其内联结果卡，并增加“在工作台打开”链接。

### 4.2 工作台空间布局

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 顶栏：Mat-AI | 服务状态 | GPU 核验 | API/设置                               │
├──────────────┬───────────────────────────────────────────┬───────────────────┤
│ 左侧 Job 栏 │ 主区：当前 Research Task / Job            │ 右侧上下文栏      │
│              │                                           │                   │
│ 搜索与筛选   │ 标题：operation・job_id・状态・进度        │ 模型状态          │
│ 新建任务入口 │ 操作：刷新・取消（现有权限）・下载结果      │ 数据源状态        │
│              │                                           │ 系统能力          │
│ Job 列表     │ Tabs：                                    │ 最近检查时间      │
│ 状态/时间    │ 概览 | Artifacts | Trace | Review | 事件   │ 降级/未授权说明   │
│              │                                           │                   │
│ 分页/过滤    │ 当前 Tab 的只读内容                        │                   │
└──────────────┴───────────────────────────────────────────┴───────────────────┘
```

### 4.3 信息分区

1. **Research Task 概览**：问题/输入摘要、工作流与会话、Job 状态、进度、耗时、重试、错误或降级原因、结果 readiness、下一步建议。
2. **Artifacts**：与当前 Job 显式关联的产物，展示类型、状态、时间、SHA-256、版本/父产物、下载入口和缺失标记。
3. **Trace**：从 Job 结果声明的 Trace ID 加载步骤级执行链，显示工具、尝试次数、降级/回退、耗时、`review_required` 和置信度语义。
4. **Review**：按 `reviews.job_id` 展示待处理和已处理 Review、决定、复核人、备注，以及不可变修订列表。
5. **Events**：按时间顺序展示 Job 状态变化和 checkpoint 摘要；大 payload 只显示摘要。
6. **全局上下文（右侧栏）**：系统能力、模型路径/证据状态、数据源许可与生产准入状态；不改变 Job 数据。

### 4.4 数据加载与刷新

1. 打开页面：加载当前用户的 Job 列表（`GET /v1/jobs`）和全局状态（`/ready`、`/version`、`/v1/mcp/registry`）。
2. 选中 Job：加载 `GET /v1/jobs/{job_id}/workbench`。
3. 运行中 Job：复用 `web/assets/mat-ai-job-stream.js` 的 SSE 优先、轮询降级机制；事件只驱动进度显示，不在每个事件都请求 Workbench。进入终态或用户点击刷新时再请求一次 Workbench。
4. 详细证据：点击 Trace 或 Review 时再请求现有 `/v1/traces/{trace_id}`、`/v1/reviews/{review_id}`；下载仍走 `/v1/artifacts/{artifact_id}/download`。
5. 系统详细诊断：`/v1/diagnostics/readiness` 只在用户展开“系统状态”或手动刷新时请求，不在 Job 轮询中调用。
6. 进度卡和 readiness 卡继续复用 `MatAiResearchReadiness`，不重复实现质量解释逻辑。

## 5. 数据关系与聚合规则

### 5.1 关系图

```text
Research Task（页面派生视图，无新表）
  └─ Job（jobs，生命周期权威）
       ├─ Job Events（job_events，时间线权威）
       ├─ Result（jobs.result_json，结果摘要源）
       │    ├─ trace_id / trace_ids ───────────────► Trace invocations
       │    ├─ artifact_ids / artifacts ───────────► Artifact metadata/blob
       │    └─ review_ids ─────────────────────────► Review
       ├─ Artifact.metadata.job_id ────────────────► Artifact（补充发现）
       └─ Review.job_id
            └─ Review Revision（不可变）
                 └─ corrected artifact.metadata.review_id

平台全局上下文（不属于单个 Job）
  ├─ System Status：/ready、/version、/v1/diagnostics/readiness、MCP Registry
  ├─ Model Status：模型 Manifest、Registry/验证证据
  └─ Data Source Status：External Dataset Registry
```

### 5.2 Job 与 Research Task

- Job 是持久化执行实体。
- “Research Task”是前端呈现层：由 Job 的 `operation`、`input_json`、`session_id`、`workflow_id`、`status`、`result` 派生。
- 若存在 `workflow_id`，页面可以把同一用户、同一 `workflow_id` 的多个 Job 作为同一研究工作流显示，但每个 Job 的 Artifact、Trace 和 Review 仍按本 Job 的显式关系聚合，不能仅凭 `workflow_id` 把其他 Job 的产物算进来。

### 5.3 Artifact 聚合

Workbench 对当前 Job 的 Artifact 采用三步合并：

1. Job 结果中的 `artifact_ids` 与 `artifacts` 引用（显式来源，优先级最高）。
2. Artifact metadata 中 `metadata.job_id == job_id` 且 `task.user_id == job.user_id` 的记录（补充发现）。
3. 当前 Job 的 Review 对应修订：`artifact.metadata.review_id == review.review_id` 或 `review_revision` 清单中的 `artifact_id`。

每个 Artifact 记录 `association_source` 和 `availability`。不得用 `task.task_id`、`task.workflow_id`、文件名或创建时间做兜底猜测。

### 5.4 Trace 聚合

1. 从 Job 结果中只读取结构化字段 `trace_id`、`trace_ids`，以及批处理子项中的 `trace_id`；限制遍历深度和节点数，避免把任意字符串误判为 Trace ID。
2. 对每个 Trace ID，以 `job.user_id` 为固定用户范围查询工具 Trace；不允许用户传入任意 Trace ID 绕过 Job。
3. 若只有模型 Trace、没有工具 Trace，可标记 `model_only`；不能把未授权或不存在伪装成成功。
4. Trace 的 `task_id` 不参与 Job 归属判断。

### 5.5 Review 与 Revision 聚合

1. 直接按 `reviews.job_id == job_id` 查询 Review。
2. Review 的展示包含原结果引用、原因、caveat、当前状态、决定、复核人、备注和修订摘要。
3. 修订通过只读扫描 `data/reviews/corrected/<review_id>/*/revision.json` 或对应 Artifact metadata 发现；损坏的清单进入 warnings。
4. 原始 Artifact 和父文件不被修改；修订作为新 Artifact 展示并保留父 Artifact ID/SHA-256。

### 5.6 状态分层

页面必须同时保留三种不同语义，不能合并成一个“成功”：

| 层级 | 来源 | 示例 | 展示规则 |
| --- | --- | --- | --- |
| Job 状态 | `jobs.status` | `queued`、`running`、`needs_review`、`succeeded`、`failed`、`cancelled` | 只由 Job 状态机决定 |
| 结果质量 | 结果中的 `status`、`outcome_class`、`review_required`、readiness | `degraded`、`needs_review`、`usable_with_limits` | 保留原始语义和理由 |
| 聚合分区 | Workbench 子读取结果 | `ok`、`partial`、`unavailable` | 缺失/截断/子存储异常显式显示 |

## 6. 系统、模型和数据源状态

### 6.1 系统状态

- 基础状态来自 `/ready`、`/version`、`/v1/mcp/registry`。
- 详细诊断来自 `/v1/diagnostics/readiness`，可能较慢，不放入单 Job Workbench 的同步聚合。
- 展示必须带生成时间；`unavailable`、`unknown`、`not_checked` 不得显示为通过。

### 6.2 模型状态

- 可从 `deploy/model_assets.manifest.json`、模型 Registry 的只读解析结果和既有验收证据得到“文件存在/登记/哈希验证/当前加载/推理验证”等分层状态。
- 不因 `models/` 路径存在、服务端口开放或配置文件存在就宣称模型可运行。
- 本轮审计已知 RAG 模型实际文件存在但路径来源未统一；MLIP 权重存在但未完成注册、加载和推理验收。工作台必须分别显示这些状态，不能简单写“已就绪”。
- Workbench 响应不嵌入大模型推理，也不返回权重路径或内部绝对路径。

### 6.3 数据源状态

- 读取 `data/external/registry/external_dataset_registry.json` 的受控摘要，至少区分：
  - `materials_project`：`registry_status=catalogued_not_downloaded`、`license_status=review_required`；
  - `jarvis`：JARVIS-DFT 3D 的许可审查与本地下载状态分开；
  - `starrydata2`：CSV 数据许可与论文图片权利分开，生产授权不得由许可证状态推导。
- 前端只显示来源名称、版本/状态、许可审查状态和生产准入状态；不展示本地绝对路径、原始证据全文或任何密钥。
- 生产访问继续 fail-closed：`access_level` 未明确批准时显示“未授权生产使用”。

## 7. Workbench 只读接口边界

### 7.1 接口职责

`GET /v1/jobs/{job_id}/workbench` 只聚合当前 Job 及其关联证据：

- Job 与 Events；
- 有界结果摘要；
- Artifacts；
- Trace 链摘要；
- Review 与 Revision 摘要。

它不执行：

- Job 创建、取消、重试或状态迁移；
- Artifact 注册、复制或删除；
- Review 决定、修订或训练记录写入；
- 模型加载、推理或下载；
- MCP、OCR、Plottracer、llama-server 探测；
- 训练、Holdout 评估或生产发布。

### 7.2 只读实现要求

实现时不能让 Workbench GET 触发任何隐式写入：

- Jobs：打开已存在 SQLite，使用 `mode=ro` 或 `PRAGMA query_only=ON`；数据库缺失返回可诊断错误，不创建文件。
- Trace：增加不建表、不设 WAL 的只读连接；缺失表按 `unavailable` 处理。
- Review：增加只读连接；不改变现有 Review 写入路径。
- Artifact：增加不创建根目录的只读打开模式；读取 metadata 时不复制 blob。
- Revision：只读读取已有的 `revision.json`，不写训练记录或修正文件。

### 7.3 有界输出与脱敏

- 不直接返回完整 `result_json`、曲线点数组或大 payload；仅返回摘要、计数、引用和警告。
- 建议固定上限（最终值在 G2 实施时确认）：事件 50、Artifact 50、Trace 20、Review 50；每个 Trace 最多 25 个步骤摘要；字符串 500 字符；列表 20 项；遍历深度 4。
- 每个被截断的分区必须给出 `truncated=true` 和 `omitted_count` 或等价字段。
- 输入、错误和 Trace 摘要先使用既有 `sanitize_value()`/`redact_text()`，再对路径字段做 basename/存在性折叠；不得返回 API key、Authorization、Token、Cookie、内部绝对路径、模型权重路径或数据库路径。

## 8. 权限边界

1. 先按现有 `_owned_job()` 语义检查 Job 可见性：不存在和无权访问都返回同一个对外错误，避免枚举。
2. Workbench 的所有子查询固定使用 `job.user_id` 作为所有者范围，即使用户是 admin 也不把关联边界扩大到其他用户的数据。
3. Artifact 下载仍由 `/v1/artifacts/{artifact_id}/download` 做最终鉴权；Workbench 只返回相对下载 URL，不返回本地路径。
4. Trace 不从客户端接收任意 Trace ID；只读取当前 Job 结果声明的 Trace ID。
5. 错误详情、日志和响应不包含堆栈、SQL、绝对路径、密钥或未脱敏的模型/数据源凭证。

## 9. 错误与降级语义

| 场景 | 顶层 HTTP 语义 | 页面表现 |
| --- | --- | --- |
| 未认证 | `401`，`authentication_failed` | 提示重新配置 API Key |
| Job 不存在或无权访问 | `404`，`job_not_found`（统一细节，避免枚举） | 显示任务不可用；不显示“无权限”细节 |
| 请求参数非法 | `422`，`request_validation_failed` | 显示字段校验错误 |
| Job 数据库不可打开 | `503`，`job_store_unavailable` 或现有 `database_unavailable` | 可重试提示 |
| Job 记录 JSON 损坏 | `500` 或保留既有 `job_data_corrupt` 语义 | 显示数据损坏，不伪造结果 |
| Artifact/Trace/Review 子存储不可用 | `200`，对应分区 `status=unavailable` | 其余分区继续展示，侧栏显示 warning |
| 某些引用缺失 | `200`，对应分区 `partial`，返回 missing reference IDs | 列表标注缺失，不补造记录 |
| 输出超过上限 | `200`，`truncated=true` | 显示已截断和“加载更多/查看详情”入口 |

## 10. 非目标与后续边界

本阶段不实现：

- `GET /v1/jobs/{job_id}/workbench` 的业务代码或前端组件；
- Job 取消、重试、重新提交；
- Artifact/Trace/Review 的写接口变更；
- 模型加载、服务启动、环境修复、数据库迁移；
- 新的正式 Release Manifest 或生产授权；
- WP8.1.2 及后续阶段。

上述内容需要在 G2 人工确认后按实施计划拆分执行。
