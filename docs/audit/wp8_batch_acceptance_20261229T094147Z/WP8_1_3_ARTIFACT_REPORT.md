# WP8.1.3 Artifact 查询、关联与安全下载

- Artifact 使用显式 metadata `job_id` / `review_id` 过滤，不以 task_id 猜测 Job 关联。
- 列表和下载按登录用户隔离，管理员仍受 Job 所有者范围约束。
- blob 路径被限制在 Artifact Store 根目录内，缺失、越界或损坏 metadata 不伪造记录。
- 既有 `/studio` 和下载行为保持兼容；新增测试覆盖过滤、去重、权限和只读性。
- 本批次相关回归：107 passed，1 warning。

## 边界

本阶段完成本地与隔离 API 测试，未启动真实 API 服务，因此 live_service_verified=false。
