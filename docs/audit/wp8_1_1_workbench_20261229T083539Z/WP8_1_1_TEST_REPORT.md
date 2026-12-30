# WP8.1.1 隔离测试与契约校验报告

- 生成时间：`2026-12-29T08:35:39Z`
- 测试对象：Research Workbench 设计契约、现有存储关联和只读边界
- 测试环境：既有 Agent CUDA 虚拟环境中的 Python 3.12.4
- 测试性质：临时目录、临时 SQLite、进程内 helper 和 Schema 校验
- 未执行：API/Worker 服务启动、真实端口请求、模型推理、MCP/OCR/Plottracer 调用、生产数据访问测试

## 1. 测试结论

本轮设计与契约验证通过。隔离测试确认：

1. Job → Artifact → Trace → Review → Revision 的关系可以按显式规则稳定建立。
2. `workflow_id` 被 Worker 当作 `TaskContext.task_id` 时，不能把 `task_id` 当作 `job_id`。
3. 现有 `_owned_job()` 对所有者、admin、local 和跨用户访问的语义符合 Workbench 权限设计。
4. Review 修订不会改变父文件；修订 Artifact 目前只能通过 `metadata.review_id` 与 Review/Job 关联。
5. `WP8_1_1_WORKBENCH_SCHEMA.json` 通过 Draft 2020-12 元校验；完整示例响应通过校验；缺少 `job_id` 或 schema 版本错误会被拒绝。
6. 现有摘要脱敏能去除 API Key 和 Bearer Token，但不会去除绝对路径；因此实现时必须增加路径折叠，不能只调用现有 `sanitize_value()`。
7. 现有 Job/Trace/Review 读取和 Artifact 构造都存在“缺失时创建”的副作用风险；Workbench 实现必须使用新增的严格只读 helper。
8. 测试前后，真实 Job 数据库、Review 数据库和 Artifact metadata 树的 SHA-256 均未变化。

## 2. 隔离关系 fixture

在临时目录中创建以下对象：

- 1 个 Job（所有者 `alice`），状态从 `queued` 进入 `running` 再到 `succeeded`；
- 1 个 Artifact，metadata 含 `job_id`；
- 1 个干扰 Artifact，`task_id=workflow_id` 但 metadata 不含 `job_id`；
- 1 条 Trace，包含 2 个步骤、3 次调用、1 次超时重试和 1 次 fallback；
- 1 条按 `job_id` 注册的 Review；
- 1 条不可变 Review Revision 及其 corrected Artifact；
- Job 结果中显式声明 `trace_id`、`artifact_ids` 和 `review_ids`。

验证结果：

| 检查 | 结果 |
| --- | --- |
| Job 生命周期 fixture 完成 | 通过 |
| Job 结果中的 Trace ID 可直接解析 | 通过 |
| Artifact 的 `metadata.job_id` 可精确匹配 | 通过，命中 1 条 |
| 仅有 `task_id=workflow_id`、没有 `metadata.job_id` 的 Artifact 被排除 | 通过 |
| 所有者读取 Trace 返回 3 次调用 | 通过 |
| 其他用户读取同一 Trace 返回 0 条 | 通过 |
| Trace chain 合并为 2 个步骤，首步 2 次尝试并保留 fallback | 通过 |
| Review 可按 `job_id` 查询 | 通过 |
| Revision manifest 可从临时目录只读发现 | 通过 |
| Revision Artifact 的 `review_id` 与 Review 一致 | 通过 |
| Revision Artifact 当前不含 `job_id`（需要经 Review 关联） | 已确认 |
| 父提取文件在修订前后 SHA-256 不变 | 通过 |

## 3. 权限语义验证

使用现有 `_owned_job()` 和临时 Job 数据库验证：

| 调用身份 | 结果 |
| --- | --- |
| 所有者 user | 允许 |
| 其他 user | 404，`job_not_found` |
| admin | 允许读取 Job |
| local 且 `user_id` 相同 | 允许 |
| local 且 `user_id` 不同 | 404，`job_not_found` |

这证明 Workbench 可以复用现有 Job 所有权语义；进入聚合后仍应把 Artifact/Trace/Review 子查询固定到 `job.user_id`，避免 admin 视图隐式越过关联边界。

## 4. 只读风险探测

在临时目录中分别对不存在的 Job DB、Trace DB、Review DB 和 Artifact 根目录调用现有读取/构造入口。结果全部创建了目标文件或目录：

| 现有入口 | 缺失目标时的实际行为 |
| --- | --- |
| `job_store.read_connect()` | 创建 Job DB |
| `ToolTraceStore._connect()` | 创建 Trace DB/目录 |
| `review_store._connect()` | 创建 Review DB/目录 |
| `LocalArtifactStore()` | 创建 Artifact 根目录 |

因此，Workbench 不能直接复用这些默认入口。实施计划中的无创建只读连接、只读 Artifact 模式和只读 Revision 读取是必需项，不是可选优化。

## 5. 脱敏探测

使用现有 `sanitize_value()` 和 `redact_text()` 处理含凭证字段、Bearer 文本和绝对路径的临时对象：

- `api_key` 字段被替换为 `[REDACTED]`；
- Bearer token 被替换；
- 绝对路径保持原样。

这说明通用密钥脱敏可以复用，但 Workbench 还需要专门的路径折叠：把输入、错误、Trace 或 metadata 中的绝对路径转成 basename/存在性标记，或直接省略。

## 6. Schema 正反例校验

使用 `jsonschema` Draft 2020-12 校验：

| 检查 | 结果 |
| --- | --- |
| Schema 自身元校验 | 通过 |
| 完整 v1 示例响应 | 通过 |
| 删除 `job.job_id` | 被拒绝 |
| 把版本改成 `materials-agent/job-workbench/v2` | 被拒绝 |

Schema 文件：`WP8_1_1_WORKBENCH_SCHEMA.json`。

## 7. 现有回归测试

运行范围仅包含使用临时目录、mock 或 Node VM 的现有测试：

```text
agent/tests/test_api_error_handling.py
agent/tests/test_review_revision.py
agent/tests/test_job_stream_frontend.py
agent/tests/test_research_readiness.py
```

结果：

```text
35 passed, 1 warning
```

唯一 warning 是 Starlette TestClient 对 `anyio.abc.BlockingPortal` 的弃用提示，与 WP8.1.1 设计无关。

## 8. 生产数据未变更检查

在隔离测试前后对以下既有本地数据计算只读 SHA-256：

- `data/jobs/agent_jobs.db`；
- `data/reviews/materials_review.db`；
- `data/artifacts` 下的 metadata 文件树。

三者前后 SHA-256 均一致。测试过程中未连接真实 Job/Review 数据库执行业务查询，未调用 Artifact 写路径，未启动任何服务。

## 9. 未覆盖项

以下项目没有在本轮执行，也不能由本报告冒充完成：

- 新 Workbench 路由的实际 HTTP 响应（代码尚未实现）；
- `GET /v1/artifacts?job_id=...` 的实际 API 行为（代码尚未实现）；
- 在真实 API 进程中的鉴权中间件、GZip、SSE 和浏览器渲染；
- 模型状态/数据源状态页面在真实运行环境中的展示；
- 服务启动、模型加载、GPU 推理、训练或 Holdout。

这些属于 G2 人工确认后的实施与验收范围。

## 10. 证据文件

机器可读测试证据见 `WP8_1_1_TEST_EVIDENCE.json`。
