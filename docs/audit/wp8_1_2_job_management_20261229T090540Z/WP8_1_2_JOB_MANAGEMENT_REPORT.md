# WP8.1.2 Job 管理实施与验收报告

- 生成时间：`2026-12-29T09:05:40Z`
- 阶段：WP8.1.2（Job 管理）
- 契约：`materials-agent/job-workbench/v1`
- 结论：本地实现与隔离验收完成，等待人工审核；未进入 WP8.1.3
- 发布状态：`release_ready=false`
- Git：未执行 add、commit、push、merge、rebase、reset、checkout、clean、stash 或 tag

## 1. 本阶段完成内容

新增只读聚合接口：

```http
GET /v1/jobs/{job_id}/workbench
```

接口以一个 Job 为中心，聚合已持久化的 Job、Event、Result 摘要、Artifact、Trace 与 Review/Revision 证据，不执行工具、不创建 Job、不触发 Worker、不访问模型服务。

查询参数及范围与 WP8.1.1 契约一致：

| 参数 | 默认值 | 范围 |
| --- | ---: | --- |
| `event_limit` | 50 | 1–200 |
| `artifact_limit` | 50 | 1–100 |
| `trace_limit` | 20 | 1–50 |
| `review_limit` | 50 | 1–100 |

## 2. 权限与关联边界

- 缺失 Job 和普通用户无权访问的 Job 均返回 `404 job_not_found`，不泄露资源是否存在。
- `admin` 可以查看其他用户的 Job，但 Artifact、Trace、Review 子查询仍固定限定为该 Job 的 `user_id`。
- Artifact 只按以下显式来源关联，优先级为：`job_result` → `metadata.job_id` → `review_revision`。
- Trace ID 只从当前 Job 结果中的结构化 `trace_id` / `trace_ids` 提取，不使用 `task_id` 或 `workflow_id` 猜测 Job。
- Trace 的工具调用按 `job.user_id` 过滤。`model_invocations` 没有独立所有者列，因此 model-only Trace 只有在记录内显式 `user_id` 与 Job 所有者一致时才返回；所有者缺失或不一致时按 `not_found` 处理。
- Review 以 `reviews.job_id` 为主关联；Revision 从 `data/reviews/corrected/<review_id>/*/revision.json` 只读发现。

## 3. 只读与存储保护

新增 `readonly_sqlite_connection()` 作为统一只读入口，避免普通 `mode=ro` 或数据库硬链接引起的源侧 WAL/SHM 状态变化：

1. 先检查热 rollback journal；需要恢复时 fail-closed，返回数据库不可用，不隐式写入。
2. 在临时目录创建私有数据库视图：源与临时目录位于同一支持 reflink 的文件系统时使用写时复制克隆；不支持时使用普通文件副本。
3. 将活跃 WAL 克隆或复制到私有视图旁，使用 `mode=ro` 与 `PRAGMA query_only=ON` 打开私有视图。
4. 采集前后源文件签名；读取期间若源数据库或 WAL 发生变化，则最多重试三次，不能取得稳定快照时返回 `503 job_store_unavailable`。
5. 临时视图使用完立即清理。生产数据所在 XFS 文件系统支持 reflink 时不需要整库物理复制。

验收确认：

- 缺失 Job 数据库不会创建数据库、`-wal` 或 `-shm`。
- 损坏 Job 数据库返回 `503 job_store_unavailable`，源文件不变且不创建 sidecar。
- 正在写入但尚未 checkpoint 的 WAL 数据可被读取。
- GET 前后源数据库、WAL、SHM 的内容哈希不变。
- 缺失 Artifact 根目录、Trace 数据库、Review 数据库和 Revision 目录不会被创建。
- 损坏的持久化 Job JSON 返回 `500 job_data_corrupt`，不返回原始损坏内容。

## 4. 响应摘要与安全处理

- 使用 WP8.1.1 的 `WP8_1_1_WORKBENCH_SCHEMA.json`，根对象及分区禁止额外字段。
- 响应不包含 `user_id`、数据库路径、权重路径、绝对本地路径、API Key、Bearer Token 或异常堆栈。
- 输入、Checkpoint、Event payload 和错误文本先做凭证脱敏，再做 Unix、Windows 与 home 路径折叠。
- Result 只返回白名单元信息、结构化引用 ID 和 `research_readiness` 紧凑摘要；曲线点、像素数组、图像 Base64 和大文本进入 `omitted_fields`。
- 每个分区独立执行数量上限与截断；子存储不可用时对应分区返回 `status=unavailable`，整个接口仍返回 HTTP 200，并设置 `aggregation.complete=false`。
- 缺失引用、损坏 Event、损坏 metadata、截断或无效记录使对应分区标记 `partial`，不伪造完整成功。

## 5. 文件改动

| 操作 | 文件 | 内容 |
| --- | --- | --- |
| 新增 | `agent/sqlite_readonly.py` | 统一严格只读 SQLite 视图、WAL 快照与 reflink/复制回退 |
| 新增 | `agent/workbench.py` | 只读聚合、引用提取、脱敏、路径折叠、截断与分区降级 |
| 修改 | `agent/job_store.py` | 增加 `get_job_readonly()` 与 Event 尾部只读分页 |
| 修改 | `agent/artifacts.py` | 增加 `create_root=False` 只读模式；根目录缺失时 `get()` 不创建目录 |
| 修改 | `agent/trace_store.py` | 增加只读表探测、Trace 与 model Trace 只读查询及所有者校验 |
| 修改 | `agent/review_store.py` | 增加 Review 只读单条与列表查询 |
| 修改 | `agent/review_revision.py` | 增加 Revision manifest 只读扫描 |
| 修改 | `agent/api.py` | 增加 Workbench 路由、查询参数校验、错误映射与标准错误 envelope |
| 新增 | `agent/tests/test_wp8_workbench_contract.py` | Schema、聚合关系、权限、降级、脱敏、截断与 model Trace 收口测试 |
| 新增 | `agent/tests/test_wp8_workbench_readonly.py` | 缺失/损坏数据库、活跃 WAL、无 sidecar 与源文件不变测试 |

既有 Job 生命周期、Worker、Trace 写入、Review 决策和 Artifact 注册行为未改变。未修改 WP8.1.1 历史设计文件与 Schema。

## 6. 验收结果

| 检查 | 结果 |
| --- | --- |
| WP8.1.2 专项测试 | 14 passed |
| 相关 API、Review、前端与可靠性回归 | 84 passed |
| 测试合计 | 98 passed，0 failed |
| `release_security_check.py` | 通过，890 个文件，0 failure |
| `scan_secrets.py` | 通过，0 finding |
| `git diff --check` | 通过 |
| Python 编译检查 | 通过 |
| JSON Schema v1 响应校验 | 通过 |
| 活跃 WAL 只读与源文件不变 | 通过 |
| 缺库/缺目录零创建 | 通过 |

唯一测试提示是 Starlette `TestClient` 对 `anyio.abc.BlockingPortal` 的弃用警告，与 WP8.1.2 实现无关。

## 7. 本阶段未执行与后续边界

- 未启动或重启 API、Worker、MCP、OCR、Plottracer 或 llama-server。
- 未创建或修改共享 Python 环境、依赖、模型路径、模型权重、生产配置或生产数据库。
- 未运行模型推理、训练、GPU 压力测试或 MatCurvs Holdout。
- 未实现 `GET /v1/artifacts?job_id=...` 和 Research Workbench 前端；它们属于 WP8.1.3 及后续阶段。
- 未创建正式 Release Manifest，未进入 WP8.1.3。
- 真实 API 进程、浏览器和 SSE 端到端验收仍需在获得服务启动授权后执行。

## 8. 验收证据

- `WP8_1_2_TEST_REPORT.md`
- `WP8_1_2_TEST_EVIDENCE.json`
- `WP8_1_2_ACCEPTANCE.json`

阶段完成后暂停，等待人工确认 WP8.1.3。
