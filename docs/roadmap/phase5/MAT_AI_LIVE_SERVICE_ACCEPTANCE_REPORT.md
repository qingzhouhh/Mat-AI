# MAT-AI ROADMAP 1.0 Phase 5 Live 服务只读验收报告

- 生成时间：`2026-12-30T09:04:58Z`
- 状态：`partial_read_only_live_checks_passed`
- 实时服务总体验证：`live_verified=false`
- 发布就绪：`release_ready=false`
- 范围：只读 API、MCP、Worker 运行态、OCR/Plottracer 与 Workbench 协议检查；不创建 Job、不改动业务数据。

## 已验证项

| 检查 | 结果 |
| --- | --- |
| API `/health`、`/ready` | `true` |
| MCP 初始化与工具清单 | `7/7`，`44` 个工具 |
| MCP 安全只读工具调用 | `7/7` |
| Worker 进程与日志绑定 | `true` |
| Workbench 只读 API 与隔离 | `true` |
| llama-server 健康检查 | `true` |
| OCR/Plottracer socket ping | `true` |

## 实时验收结果与剩余门禁

- 常驻 Worker live 执行：`false`。未向现有 Job 数据库提交测试 Job；隔离 Worker 执行证据另见 `MAT_AI_WORKER_ISOLATED_EXECUTION.json`。
- MCP 完整只读调用：`true`；`7/7` 个 Server 已完成安全只读调用。
- Workbench 浏览器 E2E：`false`。当前机器没有可用的本地浏览器或自动化运行时。
- 隔离部署与真实回滚：未获授权且未执行。

## 关键证据

- API health/ready：`True` / `True`，capabilities：`{"chat": "ok", "mcp": "ok", "ocr": "ok", "plottracer": "ok", "vision": "ok"}`。
- MCP 注册表：`7` 个 Server、`44` 个工具。
- ELN SQLite 只读调用前后未变化：`true`；无 WAL/SHM sidecar：`true`。
- Workbench 选中既有 Job：`job_5f8d605fbf3543d8b3ec`；Owner API 成功 `True`；跨用户隔离 `True`；缺失 Job 404 `True`。
- Workbench trace 引用状态：`{}`。
- Worker 队列快照：`{"active_count": 0, "database": "data/jobs/agent_jobs.db", "queued_count": 0, "read_only_connection": true, "running_count": 0, "status_counts": {"cancelled": 69, "failed": 557, "succeeded": 1487}}`。
- 当前部署模式：`local`；全部预期本地进程存活且命令匹配：`true`。

## 边界声明

本次验收没有创建 Job、不可逆修改业务数据库、修改生产配置、下载模型或数据、安装依赖、访问 Holdout、创建 Release Manifest 或执行 Git 写操作。

本次证据独立保存，不覆盖冻结的离线预检文件，也不把 live 检查提升为科学准确性或生产发布批准。

## 结论

只读 live 检查已取得可复核证据，但 Phase 5 全量 live 验收仍未完成。
`live_verified` 与 `release_ready` 必须继续保持 `false`，直到常驻 Worker live 执行、Workbench 浏览器 E2E、隔离部署和真实回滚分别获得授权和证据。
