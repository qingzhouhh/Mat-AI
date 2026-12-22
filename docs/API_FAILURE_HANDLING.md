# API 500 与任务轮询故障处理

## 本次实际故障

`job_2f4cc05434fa405186e3` 的任务详情轮询前 9 次返回 `200`，第 10 次
返回裸 `500: {"raw":"Internal Server Error"}`。同一 job 的数据库记录在
故障后仍可读取，`input_json`、`checkpoint_json`、`result_json` 和两条
`job_events` 均不是损坏 JSON。

故障发生时磁盘写满，worker 日志连续出现：

```text
OperationalError: unable to open database file
```

旧实现的读接口虽然只查询 job，但每次 `connect()` 都会：

```text
PRAGMA journal_mode=WAL
CREATE TABLE IF NOT EXISTS ...
ALTER TABLE / UPDATE migration ...
commit
```

因此轮询并非真正只读。磁盘满或数据库暂时锁住时，任何一次轮询都可能
从一次查询变成写事务并失败。鉴权中间件只是继续向上传递该异常，不是根因。

## 处理约定

- `GET /v1/jobs/{id}?include_result=false` 不读取、不解码 `result_json`。
- job 读取、事件读取、列表和计数使用只读连接，不执行建表、迁移和 UPDATE。
- 数据库锁、磁盘暂时不可写等 `sqlite3.OperationalError` 返回 `503`，
  包含 `Retry-After: 1`，可由 GET 安全重试。
- 单条事件 JSON 损坏时只标记该事件的 `payload_json.data_corrupt` 和
  `payload_error`，不使整个 job 详情失败。
- 未知异常返回结构化 `500`，只暴露稳定的 `error_code` 和 `request_id`；
  完整 traceback 仅写服务端日志。
- POST 提交任务默认不自动重试，避免网络超时后创建重复任务。GET 轮询对
  `429/500/502/503/504` 和网络中断做有限次退避重试，保留任务卡片与附件。

结构化错误示例：

```json
{
  "detail": "database_temporarily_unavailable",
  "error_code": "database_unavailable",
  "request_id": "req_...",
  "retryable": true
}
```

未知错误示例：

```json
{
  "detail": "internal_server_error",
  "error_code": "unhandled_exception",
  "request_id": "req_...",
  "retryable": false
}
```

## 运行维护

- API 与 worker 使用独立日志文件；排查时先用 `X-Request-ID` 定位请求。
- 磁盘满后应检查 `df -h`，清理可恢复的旧打包产物，然后重启 API 和
  worker。仅确认进程 PID 存在不代表 worker 的数据库循环仍然健康。
- 不要因为一次 GET 轮询失败清空前端任务、附件或历史消息。
