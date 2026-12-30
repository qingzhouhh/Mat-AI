# WP3 · rollback_validation

- 结论：`needs_review`，可关闭：`false`。
- 审计时间：`2026-12-28T08:59:37+00:00`。
- 验证时间：未提供。
- 当前候选：`rc-20261228T083429Z-f2dc0b77d924` / `3d75c9b14d55b8c248623648965b6094f6c8640cf93c7ebbe4cc76a92224aa14`。
- 上一稳定版本：未提供。
- WP4 真实回滚报告：未提供。

## 当前证据

- Stage 8 回滚状态：`needs_review`。
- Stage 19 回滚审计状态：`audit_complete_actual_rollback_not_verified`，实际回滚已验证：否。
- Stage 19 夹具性质：fixture_only=是，不能作为真实版本切换证据。
- WP4 报告缺失字段：未提供 WP4 报告。

## 阻断项

- 缺少 WP4 在隔离环境执行真实版本回滚的报告。
- 正式 Release Manifest 不存在。
- 缺少可用于回滚的上一稳定版本。
- 尚未存在真实版本切换、恢复和健康检查证据。
- Stage 19 的临时 Git 夹具只验证计划逻辑，不构成真实回滚。

## 关闭条件

- 识别可追溯的上一稳定版本及其 Git Commit、模型 SHA-256、配置和数据 Manifest。
- 在独立目录、独立端口和隔离数据环境部署当前候选版本。
- 执行版本切换、回滚、恢复和 API/MCP 健康检查，保存部署日志、切换日志、Trace ID 和最终版本指纹。
- 生产回滚必须单独授权；未授权时只允许隔离环境验证。
