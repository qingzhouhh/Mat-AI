# WP8.1.2 测试报告

- 生成时间：`2026-12-29T09:05:40Z`
- 测试环境：既有 Agent CUDA 虚拟环境中的 Python 3.12.4
- 测试方式：临时目录、临时 SQLite、进程内 FastAPI `TestClient`
- 服务启动：未启动
- 生产数据库写入：未执行
- 网络下载：未执行

## 1. 测试总计

| 测试组 | 结果 |
| --- | ---: |
| WP8.1.2 专项测试 | 14 passed |
| API 错误、Review、前端与 Readiness 回归 | 35 passed |
| 可靠性、SSE、流式交付与 Worker 回归 | 49 passed |
| 合计 | 98 passed, 0 failed |

唯一提示为 Starlette `TestClient` 的 `anyio.abc.BlockingPortal` 弃用警告。

## 2. WP8.1.2 专项覆盖

`agent/tests/test_wp8_workbench_contract.py`：

- 响应满足 WP8.1.1 Draft 2020-12 JSON Schema，且拒绝额外字段。
- Job、Event、Result、Artifact、Trace、Review 与 Revision 按显式关系聚合。
- `task_id` 等于 `workflow_id` 时不会误判为 `job_id`。
- Artifact 关联优先级、缺失引用、损坏 metadata 和其他用户 Artifact 均正确处理。
- Job 输入、结果和 Review 中的 API Key、Bearer Token、绝对路径被脱敏或折叠。
- 曲线点和大型数组被省略，结果摘要记录 `omitted_fields` 和 `truncated`。
- Event 尾部限制、损坏 Event payload、子存储缺失和 `aggregation.complete` 语义正确。
- owner、其他 user、admin 和不存在 Job 的权限语义正确。
- 超范围与错误类型 limit 返回 `422 request_validation_failed`。
- model-only Trace 只接受记录内所有者与 Job 所有者一致的数据。

`agent/tests/test_wp8_workbench_readonly.py`：

- 缺失 Job 数据库返回 `503 job_store_unavailable`，不创建数据库或 sidecar。
- 损坏 Job 数据库返回 `503 job_store_unavailable`，源文件与目录不变。
- 损坏 Job JSON 返回 `500 job_data_corrupt`，不泄露损坏内容。
- 活跃、未 checkpoint 的 WAL 数据可见，且源 DB、WAL、SHM 前后 SHA-256 不变。
- GET 前后 Job、Trace、Review 数据库与 Artifact、Review 文件树保持不变。
- 缺失子存储目录和数据库不会被创建。

## 3. 回归范围

```text
agent/tests/test_api_error_handling.py
agent/tests/test_review_revision.py
agent/tests/test_job_stream_frontend.py
agent/tests/test_research_readiness.py
agent/tests/test_platform_reliability.py
agent/tests/test_sse_events.py
agent/tests/test_streaming_delivery.py
agent/tests/test_worker_contracts.py
```

回归共 84 项通过，确认新增只读方法未破坏现有 Job API、Review Revision、SSE 轮询、Worker 和可靠性行为。

## 4. 只读快照专项探测

在项目 XFS 数据文件系统上对临时 WAL 数据库进行 reflink 只读探测：

- 活跃 WAL 行可见；
- 源 DB、WAL、SHM 前后 SHA-256 一致；
- 临时只读视图目录已清理；
- `data/runtime` 中无遗留 `mat-ai-sqlite-readonly-*` 目录。

生产文件系统支持 reflink；不支持 reflink 时实现回退为私有文件副本，行为仍不触碰源 sidecar。临时私有视图属于读取期间的工作副本，完成后删除；本报告不宣称运行过程完全没有临时文件。

## 5. 安全与静态检查

```text
python scripts/release_security_check.py
python scripts/scan_secrets.py agent web docs/audit \
  --exclude 'agent/tests/*' --fail-on-findings
git diff --check
python -m py_compile <WP8.1.2 changed Python files>
```

结果：

| 检查 | 结果 |
| --- | --- |
| Release 安全检查 | 890 个文件，0 failure |
| Secret 扫描 | 0 finding |
| `git diff --check` | 无输出，通过 |
| Python compile | 无输出，通过 |

## 6. 未执行项目

- 未启动真实 API 或 Worker 进程。
- 未对运行中的 HTTP 服务做端到端请求。
- 未做浏览器页面验收。
- 未调用模型、MCP、OCR、Plottracer 或 GPU。
- 未运行训练或 MatCurvs Holdout。
- 未进入 WP8.1.3。
