# WP8.1.4 Trace 查询与调用链展示

- `GET /v1/traces/{trace_id}` 返回工具步骤、重试、fallback、耗时和状态，不重复暴露大段原始结果。
- Trace 与 model trace 均执行所有者隔离；缺失数据库不会被创建或修改。
- 凭证和本地绝对路径在响应中脱敏，缺失 Trace 与其他用户 Trace 统一返回 404。
- 研究 Workbench 可展开完整调用链，并显式显示部分结果与降级原因。
- 相关回归通过：True。

## 边界

测试使用隔离 SQLite，未读取或修改生产 Trace；live_service_verified=false。
