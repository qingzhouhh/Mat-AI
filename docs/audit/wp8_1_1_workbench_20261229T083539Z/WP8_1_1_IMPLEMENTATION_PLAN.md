# WP8.1.1 Research Workbench 实施计划

- 生成时间：`2026-12-29T08:35:39Z`
- 当前阶段：设计、契约与隔离验证
- 实施前置条件：G2 人工确认
- 本文件描述 G2 后拟实施的方案；本轮没有修改业务实现

## 1. 实施目标

在不改变现有 Job 状态机、Worker、MCP 服务、Artifact 语义和 Review 写入流程的前提下，交付：

1. 真正只读的 `GET /v1/jobs/{job_id}/workbench` 聚合接口；
2. `GET /v1/artifacts?job_id=...` 向后兼容过滤；
3. `/studio` 中的统一 Research Workbench 只读页面；
4. 针对 Job、Artifact、Trace、Review、权限、错误和只读性的自动化测试。

## 2. 设计分解

```text
HTTP 路由（agent/api.py）
  → 所有权校验（复用 _owned_job 语义）
  → WorkbenchReader（agent/workbench.py）
       ├─ Job/Event 读取（agent/job_store.py 只读方法）
       ├─ Result 引用提取与摘要
       ├─ Artifact 聚合（agent/artifacts.py 只读模式）
       ├─ Trace 聚合（agent/trace_store.py 只读方法）
       └─ Review/Revision 聚合（agent/review_store.py、agent/review_revision.py）
  → 有界、脱敏的 v1 JSON 响应
```

`agent/workbench.py` 不负责业务计算，不调用工具，不创建 Job，也不启动服务。它只把已经持久化的证据按显式规则组合成可审计视图。

## 3. 文件修改清单

### 3.1 后端存储与只读能力

| 操作 | 文件 | 计划改动 | 兼容性要求 |
| --- | --- | --- | --- |
| 修改 | `agent/job_store.py` | 增加“只读打开已存在 Job DB”的 helper；增加 Job Event 分页读取（含 total/尾部 limit） | 保留现有 `read_connect()` 和 `job_events()` 默认行为；数据库不存在时不创建 |
| 修改 | `agent/artifacts.py` | 构造器增加 `create_root: bool = True` 或等价只读打开方法；`list()` 增加 keyword-only `job_id`、`review_id` 过滤 | 默认构造保持原目录创建行为；不传过滤参数不改变结果；不创建 Artifact、不修改 metadata |
| 修改 | `agent/trace_store.py` | 增加 `_read_connect()`；增加只读 `get_trace_readonly()`、`get_model_trace_readonly()` 和 chain 读取入口 | 原写入/历史读取方法先保持不动；只读连接不建目录、不建表、不设 WAL |
| 修改 | `agent/review_store.py` | 增加只读打开与 `list_reviews_readonly()` / `get_review_readonly()` | 不改变决定、注册和审核队列写入逻辑；数据库缺失显式 unavailable |
| 修改 | `agent/review_revision.py` | 增加只读 Revision 清单读取；G2 后新建修订时 additive 写入 `metadata.job_id` | 不修改既有修订文件，不修改父 Artifact，不回填历史数据 |
| 新增 | `agent/workbench.py` | 实现纯读取聚合、引用提取、分页、脱敏、摘要和分区降级 | 无写操作；不依赖 FastAPI；可注入临时路径做单元测试 |

### 3.2 API

| 操作 | 文件 | 计划改动 | 兼容性要求 |
| --- | --- | --- | --- |
| 修改 | `agent/api.py` | 新增 `GET /v1/jobs/{job_id}/workbench`；给 `/v1/artifacts` 增加可选 `job_id` 查询参数；配置响应模型/校验 | 不改现有 Job/Review/Trace/Artifact 的路径和既有响应字段；不改变 `_owned_job()` 对旧路由的语义 |
| 新增（可选） | `agent/workbench_contracts.py` | 若响应模型增长到影响可读性，再单独放 Pydantic 响应模型或常量 | 默认优先在 `agent/workbench.py` 内保持轻量；不引入重型依赖 |

API 路由实施要点：

- 新接口先验证调用者和 Job 可见性，再调用 `WorkbenchReader`。
- 使用标准错误 envelope 返回新接口的 404/503；不改旧接口错误 envelope。
- 对 `event_limit`、`artifact_limit`、`trace_limit`、`review_limit` 做服务端范围校验。
- 新接口任何分支都不得调用 `LocalArtifactStore()` 的默认构造、Trace/Review 的 `_connect()` 或 `connect()`。
- `/v1/artifacts` 仅在传入 `job_id` 时启用显式 metadata 过滤，保存旧调用行为。

### 3.3 前端

| 操作 | 文件 | 计划改动 | 兼容性要求 |
| --- | --- | --- | --- |
| 修改 | `web/studio.html` | 增加“工作台”导航和 `panel-workbench`；接入新 CSS/JS；现有 8 个业务 Tab 保留 | 不重写现有表单和请求逻辑；不删除 `/chat` 或旧视图 |
| 新增 | `web/assets/mat-ai-workbench.js` | Job 列表、选中 Job 概览、Artifacts/Trace/Review/Events 分区、全局状态侧栏 | 复用 `MatAIJobStream` 和 `MatAIResearchReadiness`；不重复 SSE/质量解析代码 |
| 新增 | `web/assets/mat-ai-workbench.css` | 工作台三栏布局、状态标签、空/部分/不可用状态 | 不改现有主题变量和旧面板样式 |
| 修改 | `agent/api.py` 静态资源白名单 | 注册新 JS/CSS 为公开静态文件 | HTML 公开不代表 `/v1/*` 免鉴权 |
| 修改（测试） | `agent/tests/test_job_stream_frontend.py` 或新增前端测试文件 | 验证脚本存在、静态路由、安全的文本渲染、状态映射和 SSE 复用契约 | 不启动真实浏览器或服务 |

前端行为：

1. 进入工作台时并行加载 Job 列表和 `/ready`、`/version`；MCP Registry 失败不影响 Job 列表。
2. 选中 Job 后请求 Workbench 聚合；切换 Job 时取消旧请求，防止响应乱序覆盖。
3. 运行中 Job 用现有 `MatAIJobStream` 展示进度；终态触发一次 Workbench 刷新，不每次事件都请求聚合。
4. 点击 Trace/Review 详情再请求现有详情接口；下载通过现有下载接口。
5. 系统详细诊断只在展开侧栏或点击刷新时请求 `/v1/diagnostics/readiness`。
6. 所有服务端字符串用 `textContent` 或既有安全 escape helper 插入，禁止直接拼接 HTML。
7. 页面明确显示 `partial`、`unavailable`、`truncated`、`review_required`，不把部分结果包装成完整成功。

### 3.4 测试文件

| 操作 | 文件 | 覆盖范围 |
| --- | --- | --- |
| 新增 | `agent/tests/test_wp8_workbench_contract.py` | 聚合响应 Schema、关系提取、有界摘要、脱敏、部分存储失败、真实只读行为、所有权/admin 语义、错误映射 |
| 新增 | `agent/tests/test_artifact_job_filter.py` | `job_id` 显式过滤、旧调用兼容、无 metadata 的记录、损坏 metadata、去重和类型过滤组合 |
| 新增 | `agent/tests/test_wp8_workbench_readonly.py` | 缺失 DB/目录不创建；GET 前后数据库与 artifact 目录 SHA-256/文件清单不变 |
| 新增/扩展 | `agent/tests/test_wp8_workbench_frontend.py` | 新静态资源、DOM 安全、分区渲染、SSE 复用、系统状态慢接口不阻塞 Job 详情 |

测试必须使用 `tmp_path`、临时 SQLite、临时 Artifact/Review 根目录和进程内 TestClient；不得连接真实 `data/jobs/agent_jobs.db`、真实 Review DB 或生产 Artifact 目录。

## 4. 核心实现细节

### 4.1 只读连接策略

Jobs：

```text
路径不存在 → JobStoreUnavailable（不创建文件）
路径存在 → sqlite3 URI mode=ro，PRAGMA query_only=ON
JSON 损坏 → 明确记录/现有 JobDataCorrupt 语义
```

Trace / Review：

```text
路径不存在 → 分区 unavailable
路径存在但没有目标表 → 分区 unavailable（缺少 schema，不执行 CREATE TABLE）
正常读取 → SELECT；不 PRAGMA journal_mode=WAL
```

Artifact：

```text
根目录不存在 → 分区 unavailable（不创建）
metadata 文件不存在 → 仅当结果/Job 显式引用时产生 missing 占位
blob 不存在 → metadata_only，不复制、不修复
```

Revision：

```text
目录不存在 → 该 Review 的 revisions=[]
revision.json 损坏 → 跳过并 warning
不调用 materialize_review_corrections()
```

### 4.2 引用提取

`agent/workbench.py` 实现两个保守提取函数：

- `extract_artifact_ids(result)`：只读取 `artifact_ids` 以及 `artifacts[].artifact_id`；去重、保序、限制数量。
- `extract_trace_ids(result)`：只读取结构化 `trace_id`、`trace_ids` 以及批处理 `items[].result.trace_id`；限制深度与节点数，不使用正则扫全 JSON。

`extract_review_ids(result)` 仅用于结果摘要引用计数；真实 Review 列表仍以 `reviews.job_id` 为权威，防止结果内旧引用覆盖数据库状态。

### 4.3 Artifact 优先级与去重

按以下顺序建立候选：

1. Job 结果显式 `artifact_ids` / `artifacts`；
2. `LocalArtifactStore.list(job_id=job_id, user_id=job.user_id)`；
3. 当前 Job 的 Review 对应 Revision Artifact。

同一个 `artifact_id` 只返回一次，保留最早来源：

```text
job_result > metadata_job_id > review_revision
```

若多个来源对同一 ID 的 metadata 有冲突，返回一次并在 `warnings` 中记录 `artifact_metadata_conflict`。

### 4.4 摘要与脱敏

新增统一的 `bounded_workbench_summary()`：

- 先调用 `sanitize_value()` 去除已知密钥和凭证形态文本；
- 深度上限 4、对象键上限 24、数组上限 20、字符串上限 500；
- 对键名含 `path`、`file`、`dir`、`checkpoint`、`model_path`、`database` 的字符串只保留 basename、存在性或类型，不返回绝对路径；
- 移除 `result_json` 中明确的大型数组/点集字段；
- 返回 `truncated` 标记，不能静默截断。

Trace 的 `result_json` 不直接放入 Workbench；只保留 chain 的步骤摘要和错误/回退字段。

### 4.5 状态和计数

- Job 状态只复制 `jobs.status`。
- 结果状态来自 `result_json.status` / `outcome_class`，不做映射覆盖。
- 分区状态由读取完整性决定：完整为 `ok`，截断/缺引用/单项损坏为 `partial`，存储不可用为 `unavailable`。
- `aggregation.complete` 只有在所有分区 `ok` 且没有截断/缺引用时为 `true`。
- 不把 `confidence`、质量分或 readiness level 改写成统计准确率。

## 5. 分步实施顺序（G2 后）

### 步骤 1：冻结测试数据和响应 Schema

1. 将本目录的 Schema 作为契约测试输入；若要变更字段，先修改契约和验收记录。
2. 建立临时 SQLite/Artifact 测试 fixture，覆盖正常、降级、缺失和损坏记录。
3. 先写测试断言，再实现只读方法。

### 步骤 2：Job Store 只读方法

1. 增加只读存在性检查和 Event 分页 helper。
2. 验证缺失 DB 不创建文件、损坏 JSON 不静默通过。
3. 运行 Job Store 和 API 错误处理回归。

### 步骤 3：Artifact/Trace/Review 只读方法

1. 实现不建目录、不建表的读取路径。
2. 给 Artifact `list()` 增加 `job_id`/`review_id` keyword-only 过滤。
3. 给 Revision 增加只读列表 helper。
4. 验证现有写入和注册流程完全不变。

### 步骤 4：实现 Workbench 聚合器

1. 实现 `agent/workbench.py`，不依赖 FastAPI。
2. 先跑纯单元测试：引用提取、合并、截断、redaction、分区降级。
3. 用同一 fixture 生成符合 `WP8_1_1_WORKBENCH_SCHEMA.json` 的响应。

### 步骤 5：接入 API

1. 新增 `GET /v1/jobs/{job_id}/workbench`。
2. 扩展 `GET /v1/artifacts` 的可选 `job_id`。
3. 跑所有权、admin、跨用户、404、422、503、200 partial 和只读回归测试。
4. 不修改现有路由的响应结构。

### 步骤 6：前端工作台

1. 复用 `MatAIJobStream` 和 `MatAIResearchReadiness`。
2. 增加 Workbench 导航、三栏布局和全局状态侧栏。
3. 用 Node VM 或最小测试 harness 验证 URL、状态映射、取消请求和安全文本渲染。
4. 手工验收需另行获得启动服务授权；不把静态 JS 测试冒充端到端验收。

### 步骤 7：收口

1. 运行自动化测试、安全扫描和 `git diff --check`。
2. 生成实施验收报告、SHA-256 清单和未解决问题列表。
3. 保持 `release_ready=false`；不创建正式 Release Manifest。

## 6. 测试方案

### 6.1 单元测试

- Job 读取：存在/缺失/损坏 JSON；Event tail limit 与 total。
- Artifact 过滤：命中、不同 Job、不同用户、类型组合、损坏 metadata、无 metadata、重复 ID。
- Trace：结构化 Trace ID 提取；重试/回退链；无 Trace；不同用户为空；Trace 表缺失。
- Review：按 `job_id` 列表；状态；Revision 清单损坏；父 Artifact 未修改。
- 摘要：深度/数组/字符串上限；密钥脱敏；绝对路径折叠；大型曲线数组被省略。

### 6.2 API 契约测试

- 使用临时 DB/path 和进程内 TestClient，不启动 uvicorn、Worker、MCP 或模型服务。
- 响应符合 `WP8_1_1_WORKBENCH_SCHEMA.json`。
- owner 可读；其他 user 404；admin 可读但子查询仍限于 Job owner；local 遵循 user_id 匹配。
- 不存在的 Job 与无权 Job 返回相同错误。
- Artifact/Trace/Review 子存储分别缺失时，返回 200 + 对应分区 `unavailable`，不返回虚假空成功。
- 超限参数返回 422。
- GET 前后临时数据库、artifact 文件、review revision 文件的 SHA-256 和 mtime 不变。

### 6.3 前端测试

- 新脚本注册和静态资源白名单。
- API 错误码映射：`job_not_found` 显示“任务不可用”；`job_store_unavailable` 可重试。
- 运行中 Job 使用 `MatAIJobStream`，SSE 失败回退轮询。
- `partial`、`unavailable`、`truncated`、`review_required` 有可见标签。
- 详细系统诊断不在 Job 轮询路径触发。
- 服务端字符串使用安全文本节点，不拼 HTML。

### 6.4 回归测试

```bash
python -m pytest -q \
  agent/tests/test_wp8_workbench_contract.py \
  agent/tests/test_artifact_job_filter.py \
  agent/tests/test_wp8_workbench_readonly.py \
  agent/tests/test_wp8_workbench_frontend.py \
  agent/tests/test_api_error_handling.py \
  agent/tests/test_review_revision.py \
  agent/tests/test_job_stream_frontend.py

python scripts/release_security_check.py
python scripts/scan_secrets.py \
  agent web docs/audit \
  --exclude 'agent/tests/*' --fail-on-findings
git diff --check
```

上述命令属于 G2 后的实施验收计划；未获 G2 前不修改业务代码。

## 7. 验收标准

1. `GET /v1/jobs/{job_id}/workbench` 返回对象通过 v1 JSON Schema 校验。
2. Job、Event、Artifact、Trace、Review 的关系完全来自明确来源，不使用 `task_id` 猜测。
3. 缺失 DB/目录、SQLite 表缺失或子存储异常不会创建文件或表；GET 不改变持久化状态。
4. 旧 Job/Artifact/Trace/Review/Review Decision 路径和响应保持兼容。
5. 无权限调用不能区分“Job 不存在”和“Job 属于他人”。
6. 任何响应、日志和错误中都不出现绝对路径、API Key、Token 或原始异常堆栈。
7. 响应有明确上限，超限时显示 `truncated=true`；不返回大型曲线点数组。
8. 前端不重复实现 SSE 和质量解析，不因慢系统探测阻塞 Job 概览。
9. 自动化测试、安全扫描和 `git diff --check` 通过。
10. `release_ready` 仍为 `false`，不创建正式 Release Manifest，不进入 WP8.1.2 以外的未授权阶段。

## 8. 回滚方案

所有改动保持 additive：

1. 移除新路由、可选 `job_id` 参数和工作台前端入口；
2. 删除新增 `agent/workbench.py`、前端工作台资源和新增测试；
3. 保留现有 Job/Artifact/Trace/Review 存储与历史数据不变；
4. 不做数据库 down migration，因为没有新增表或必填列；
5. 若未来为修订 Artifact 写入 `metadata.job_id`，回滚只停止新写入，不修改既有产物。

## 9. G2 需要人工确认的事项

1. 是否接受“Job 中心 + 全局状态分离”的页面架构和安全边界。
2. 是否接受 v1 Schema 的字段、默认/最大 limit 和 `partial/unavailable/truncated` 语义。
3. 是否接受 Artifact `job_id` 仅按显式 metadata 过滤，旧产物不自动回填。
4. 是否授权按上述文件清单实施业务代码；当前仍在 G1/WP8.1.1 暂停点。
