# WP8.1.1 Research Workbench API Contract

- 契约版本：`materials-agent/job-workbench/v1`
- 生成时间：`2026-12-29T08:35:39Z`
- 状态：设计契约，尚未实现为可调用路由
- 机器可读 Schema：`WP8_1_1_WORKBENCH_SCHEMA.json`

## 1. 新增只读聚合接口

```http
GET /v1/jobs/{job_id}/workbench
```

### 1.1 查询参数

| 参数 | 类型 | 默认值 | 范围 | 说明 |
| --- | --- | ---: | --- | --- |
| `event_limit` | integer | 50 | 1–200 | 返回最近的 Job Event 数量 |
| `artifact_limit` | integer | 50 | 1–100 | 返回的关联 Artifact 数量 |
| `trace_limit` | integer | 20 | 1–50 | 返回的关联 Trace 数量 |
| `review_limit` | integer | 50 | 1–100 | 返回的关联 Review 数量 |

超范围或类型错误返回 `422 request_validation_failed`。每个分区可独立截断，不能因为一个分区达到上限而省略其他分区。

### 1.2 鉴权与所有权

1. 任何调用都必须先通过现有认证中间件。
2. 使用与现有 `_owned_job()` 相同的所有权语义：
   - Job 存在且调用者为所有者：允许。
   - 调用者角色为 `admin`：允许读取 Job。
   - Job 不存在或普通用户无权访问：对外统一返回 `404 job_not_found`，不区分原因。
3. 进入聚合后，Artifact、Trace、Review 子查询固定限定为 `job.user_id`。因此 admin 查看他人 Job 时只能看到该 Job 所属用户的证据，不能通过同一个请求扩展到其他 Job 或其他用户。
4. 响应不包含 `user_id`、绝对文件路径、数据库路径、权重路径、请求头、密钥或原始异常堆栈。
5. Artifact 下载没有嵌入响应；返回相对 URL，实际下载由现有 `/v1/artifacts/{artifact_id}/download` 再次鉴权。

## 2. 响应结构

### 2.1 顶层对象

| 字段 | 类型 | 必有 | 语义 |
| --- | --- | --- | --- |
| `schema_version` | string | 是 | 固定为 `materials-agent/job-workbench/v1` |
| `generated_at` | RFC 3339 string | 是 | 本次只读聚合的 UTC 时间 |
| `job` | object | 是 | Job 生命周期、输入与错误摘要 |
| `result` | object | 是 | Job 结果的有界摘要；无结果时 `available=false` |
| `events` | section | 是 | Job Event 时间线分区 |
| `artifacts` | section | 是 | 关联 Artifact 分区 |
| `traces` | section | 是 | 关联 Trace 分区 |
| `reviews` | section | 是 | 关联 Review / Revision 分区 |
| `aggregation` | object | 是 | 聚合完整性、不可用分区与全局 warning |

所有分区对象至少包含：

```json
{
  "status": "ok | partial | unavailable",
  "items": [],
  "returned": 0,
  "total": 0,
  "limit": 50,
  "truncated": false,
  "warnings": []
}
```

`total` 在无法可靠计数时允许为 `null`。`status=partial` 表示存在截断、缺失引用或单项损坏；`status=unavailable` 表示该子存储无法只读打开，不能返回伪造的空成功。

### 2.2 `job`

```json
{
  "job_id": "job_...",
  "request_id": "req_...",
  "session_id": "session-...",
  "workflow_id": null,
  "operation": "matcurvs.extract",
  "status": "succeeded",
  "progress": 1.0,
  "resource_class": "gpu",
  "priority": 100,
  "attempt_count": 1,
  "max_attempts": 1,
  "cancel_requested": false,
  "created_at": "2026-12-29T08:00:00+00:00",
  "updated_at": "2026-12-29T08:00:12+00:00",
  "started_at": "2026-12-29T08:00:01+00:00",
  "finished_at": "2026-12-29T08:00:12+00:00",
  "heartbeat_at": null,
  "retry_at": null,
  "input": {
    "sha256": "<input_hash>",
    "summary": {},
    "truncated": false
  },
  "checkpoint": {
    "summary": {},
    "truncated": false
  },
  "error": null
}
```

规则：

- `input.sha256` 来自 `jobs.input_hash`；不对原文重新计算或改写。
- `input.summary`、`checkpoint.summary` 先脱敏再按深度、列表数和字符串长度截断。文件路径字段只保留存在性、文件名或类型，不保留绝对路径。
- `error` 在无错误时为 `null`；有错误时为 `{"code", "class", "detail", "retryable"}`，其中 `detail` 经过脱敏和长度限制。
- `job.status` 只取现有状态机值，不创造新的 Job 状态。

### 2.3 `result`

```json
{
  "available": true,
  "status": "degraded",
  "outcome_class": "degraded",
  "review_required": true,
  "summary": "检测到 3 条曲线；坐标轴未完成物理标定。",
  "readiness": {
    "level": "needs_review",
    "label": "需人工复核"
  },
  "counts": {
    "artifact_ids": 3,
    "trace_ids": 1,
    "review_ids": 1
  },
  "artifact_ids": ["..."],
  "trace_ids": ["trace_..."],
  "review_ids": ["review_..."],
  "omitted_fields": ["raw_curves", "full_peak_points"],
  "truncated": true
}
```

规则：

- `available=false` 时，其余可选字段为 `null`、空数组或 `{}`，不能把 `{}` 当作成功结果。
- `counts` 是引用数量，不是领域数量；例如不要推断曲线数、材料数或相含量。
- `readiness` 只做紧凑透传，保留原始 level、label、限制和下一动作；不能把质量分改写成准确率。
- 原始 `result_json` 中的曲线点、长数组和大文本不返回。需要原始内容时，用户通过现有结果接口或 Artifact 下载入口获取。

### 2.4 `events` 单项

```json
{
  "event_id": 12,
  "event_type": "progress",
  "created_at": "2026-12-29T08:00:05+00:00",
  "summary": "解析图谱：识别到 3 条曲线",
  "payload": {
    "stage": "curve_extraction",
    "progress": 0.6
  }
}
```

- 按 `event_id` 升序返回最近 `event_limit` 条，若发生截断，保留事件时间线的尾部并给出 `truncated=true`。
- `payload` 是脱敏、有界摘要；损坏的 `payload_json` 返回 `payload={"data_corrupt": true}` 并记 warning，不让整个接口失败。

### 2.5 `artifacts` 单项

```json
{
  "artifact_id": "d1f93b6dd3226166_f7c2d1c7",
  "artifact_type": "job_output.json",
  "producer": "matcurvs.extract",
  "status": "degraded",
  "created_at": "2026-12-29T08:00:11+00:00",
  "sha256": "d1f93b6d...",
  "size_bytes": 2048,
  "availability": "available",
  "association_source": "job_result",
  "download_url": "/v1/artifacts/d1f93b6dd3226166_f7c2d1c7/download",
  "parent_ids": [],
  "coordinate_space": "pixel",
  "units": {},
  "confidence": null,
  "caveats": ["坐标轴未标定"],
  "review_id": null,
  "revision_id": null
}
```

字段语义：

- `availability`：`available`（metadata 与文件均存在）、`metadata_only`（metadata 存在但文件缺失）、`missing`（被引用但 metadata 缺失）。
- `association_source`：`job_result`、`metadata_job_id`、`review_revision`；按此优先级去重。
- `size_bytes` 只表示文件大小，不是领域信息。
- `download_url` 仅在 `availability=available` 时非空；不返回 `path` 和 `source` 中的本地路径。
- `confidence` 原样返回，若存在其语义仍是模型/规则自检分，不是概率准确率。
- `metadata_only`/`missing` 项仍保留引用 ID 和 warning，便于人工修复 provenance。

### 2.6 `traces` 单项

```json
{
  "trace_id": "trace_...",
  "availability": "available",
  "model_only": false,
  "step_count": 2,
  "invocation_count": 2,
  "latest_status": "degraded",
  "review_required": true,
  "duration_ms": 843.2,
  "steps": [
    {
      "step_id": 1,
      "tool_name": "extract_curves",
      "tool_version": "1.0",
      "status": "degraded",
      "outcome_class": "degraded",
      "attempts": 1,
      "duration_ms": 812.4,
      "retry_reasons": [],
      "fallback_tool": "opencv",
      "review_required": true,
      "confidence": null,
      "truncated": false
    }
  ],
  "steps_truncated": false,
  "detail_url": "/v1/traces/trace_..."
}
```

- `availability`：`available`、`model_only`、`not_found`、`unavailable`。
- Trace ID 只来自当前 Job 结果中的结构化 `trace_id`/`trace_ids`；不从输入文本或任意 metadata 字符串推断。
- 每个 Trace 最多返回 25 个步骤摘要；超过时设置 `steps_truncated=true`，完整内容经 `detail_url` 获取。
- `task_id` 不用于 Job 归属。Trace 查询固定按 `job.user_id` 过滤。

### 2.7 `reviews` 单项

```json
{
  "review_id": "review_...",
  "status": "changes_requested",
  "scope": "job",
  "operation": "matcurvs.extract",
  "display_name": "matcurvs.extract:job_...",
  "panel_id": null,
  "source": "matcurvs.extract",
  "reasons": ["coordinate_space_needs_review"],
  "caveat": "坐标轴未标定",
  "decision": "request_changes",
  "reviewer": "alice",
  "notes": "已校正轴刻度",
  "created_at": "2026-12-29T08:00:12+00:00",
  "updated_at": "2026-12-29T08:05:00+00:00",
  "revisions": [
    {
      "revision_id": "revcorr_...",
      "artifact_id": "a1b2c3d4e5f60708_11223344",
      "created_at": "2026-12-29T08:05:00+00:00",
      "corrected_by": "alice",
      "parent_artifact_id": "d1f93b6dd3226166_f7c2d1c7",
      "parent_sha256": "d1f93b6d...",
      "corrected_sha256": "aa11bb22...",
      "availability": "available",
      "download_url": "/v1/artifacts/a1b2c3d4e5f60708_11223344/download"
    }
  ],
  "detail_url": "/v1/reviews/review_..."
}
```

- Review 以 `reviews.job_id` 为主关联；不以 Review payload 内的模糊字段回推 Job。
- `revisions` 来自 `revision.json` 清单或对应修订 Artifact；本地路径不返回。
- `reviewer`、`notes`、`caveat` 脱敏并截断；若为空使用 `null` 或空字符串，不补写猜测值。

### 2.8 `aggregation`

```json
{
  "complete": true,
  "unavailable_sections": [],
  "warnings": []
}
```

- `complete=true` 仅在没有分区 `partial/unavailable`、没有引用丢失且没有截断时为真。
- `warnings` 是面向页面的稳定机器码/短文案，不包含堆栈或路径。

## 3. 数据来源映射

| 响应分区 | 权威来源 | 查询方式 | 写入行为 |
| --- | --- | --- | --- |
| `job` | `data/jobs/agent_jobs.db` 的 `jobs` | 只读连接；读取 `include_result` 所需字段后自制摘要 | 无 |
| `events` | `job_events` | 只读查询，按 `event_id` 排序 | 无 |
| `result` | `jobs.result_json` | 解析后只保留白名单字段和摘要 | 无 |
| `artifacts` | Job 结果引用、Artifact metadata、Revision 清单 | 只读打开，不创建目录 | 无 |
| `traces` | Job 结果中的 Trace ID + 同库 Trace 表（或配置 Trace 库） | 独立只读连接 | 无 |
| `reviews` | `reviews.job_id` + `data/reviews/corrected/<review_id>/*/revision.json` | 只读查询/只读文件读取 | 无 |

系统状态、模型状态和数据源状态不在本接口内同步探测；页面使用现有 `/ready`、`/version`、`/v1/mcp/registry`，以及显式刷新时的 `/v1/diagnostics/readiness` 和受控只读登记信息。

## 4. 错误语义

建议新接口统一使用现有标准错误 envelope：

```json
{
  "detail": "job_not_found",
  "error_code": "job_not_found",
  "request_id": "req_...",
  "retryable": false
}
```

| HTTP | `error_code` | 触发条件 | `retryable` | 对外细节 |
| ---: | --- | --- | --- | --- |
| 401 | `authentication_failed` | 未提供有效 API Key（public profile） | false | 不暴露 key/身份 |
| 404 | `job_not_found` | Job 不存在或无权访问 | false | 两种原因使用相同输出 |
| 422 | `request_validation_failed` | limit 类型/范围非法 | false | 返回字段级 errors |
| 500 | `job_data_corrupt` | Job `input/checkpoint/result_json` 不是合法 JSON | false | 不返回损坏原文 |
| 503 | `job_store_unavailable` | 配置的 Job 数据库不存在或无法只读打开 | true | 不自动创建数据库 |
| 503 | `database_unavailable` | 现有中间件捕获 SQLite OperationalError | true | 保留既有可重试语义 |

可选子存储失败不改变顶层 200：在 `artifacts`、`traces` 或 `reviews` 分区返回 `status=unavailable` 和 warning，并让 `aggregation.complete=false`。Job 本身无法读取时才返回顶层错误。

## 5. 权限矩阵

| 调用身份 | Job 是本人 | Job 是他人 | Job 不存在 | Artifact/Trace/Review 范围 |
| --- | --- | --- | --- | --- |
| `user` | 允许 | 404 `job_not_found` | 404 `job_not_found` | 固定 `job.user_id` |
| `local` | `user_id` 相同则允许 | 404 `job_not_found` | 404 `job_not_found` | 固定 `job.user_id` |
| `admin` | 允许 | 允许 | 404 `job_not_found` | 仍固定 `job.user_id`，不隐式越界 |

## 6. Artifact `job_id` 过滤契约

### 6.1 扩展现有列表接口

```http
GET /v1/artifacts?job_id=<job_id>&artifact_type=<type>&limit=<n>
```

- `job_id` 是可选查询参数；不传时保持原有行为和返回顺序。
- `artifact_type`、`limit` 保持兼容；`limit` 默认 100，最大 500。
- 响应仍为 `{"artifacts": [...]}`，不改变单项字段。

### 6.2 过滤规则

1. 只返回 `artifact.metadata.job_id == job_id` 的元数据记录。
2. 同时保留现有调用者范围：`GET /v1/artifacts` 的列表查询仍按调用者 `identity.user_id` 过滤；admin 不因传入 `job_id` 自动获得跨用户列表能力。跨用户的 Job 证据由 Workbench 的 Job 所有权链路提供。
3. 不将 `task.task_id == job_id`、`task.workflow_id == job_id`、`session_id` 或文件名作为隐式匹配条件。
4. 没有 `metadata.job_id` 的历史 Artifact 继续出现在不带过滤的列表中；不会被错误归到某个新 Job。Job 结果显式列出的历史 Artifact 则由 Workbench 的 `job_result` 证据路径展示。
5. 结果按 `created_at` 倒序，按 `artifact_id` 去重；损坏或无法解析的 metadata 跳过并记录诊断，不阻断其他记录。

### 6.3 兼容性要求

- 旧客户端不传 `job_id` 时，响应字段、排序、默认 limit 和鉴权语义不变。
- `LocalArtifactStore.list()` 的新参数只能是 keyword-only 可选参数；不得改变构造函数对写路径的默认行为。
- 对未来的新修订 Artifact，允许 additive 地写入 `metadata.job_id`；不得回填或重写历史 Artifact。
- `/v1/artifacts/{artifact_id}` 和下载接口的现有权限语义不在 WP8.1.1 修改。

## 7. 契约验收点

- 返回对象通过 `WP8_1_1_WORKBENCH_SCHEMA.json` 校验。
- 不返回完整曲线点数组、绝对路径、密钥或未脱敏异常。
- 未知 Job、他人 Job、admin 跨用户 Job、局部子存储缺失、截断和损坏 metadata 均有明确结果。
- Job 结果没有 `trace_id` 时，不通过 `task_id` 猜测 Trace。
- Artifact `job_id` 过滤仅匹配显式 metadata，旧调用不回归。
- GET 前后 Job/Review/Trace/Artifact 的数据库、文件列表和 SHA-256 不变。
