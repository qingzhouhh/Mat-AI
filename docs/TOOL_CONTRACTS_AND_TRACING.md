# MCP Tool Contracts, Policies and Tracing

> 读者定位：本文件面向需要核对 41 个工具统一输出、超时、Max Try、降级和 Trace 字段的
> 使用者与运维人员，不是启动教程。启动与验收见
> [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)，逐工具中文说明见
> [Agent 工具注册表](AGENT_TOOL_REGISTRY.md)。

## Communication scope

Communication is not only JSON transport. The runtime now treats it as:

```text
transport + authentication + input schema + output schema
+ timeout + Max Try + error classification + fallback
+ correlation IDs + persistent invocation trace
```

## Uniform tool result

All 41 tools publish the same structured output schema:

```text
ToolResultEnvelope
```

Top-level fields:

| Field | Meaning |
| --- | --- |
| `schema_version` | contract version |
| `tool` | called tool |
| `status` | `ok/degraded/partial/needs_review/error` |
| `outcome_class` | success, degraded, model failure, recognition failure, low confidence, no match, validation failure or internal failure |
| `result` | domain-specific payload |
| `source` | engine or model source |
| `caveat` | accuracy and usage limitation |
| `error` | stable code, class, retryability and detail; populated only for actual failures (`status=error`), not for `needs_review` |
| `confidence` | normalized confidence when available |
| `review_required` | human review flag |
| `fallback` | fallback tool, reason and caveat |
| `attempts` | actual tool attempts |
| `duration_ms` | tool duration |

The envelope is strict (`additionalProperties=false`). The domain `result`
object remains tool-specific because composition, PDF and curve payloads are
not interchangeable.

Runtime discovery:

```text
GET /v1/mcp/registry
```

Every registry entry now includes live `input_schema`, `output_schema` and
`policy`.

## Per-tool policy

`agent/tool_contracts.py` derives and enforces an explicit policy for every
tool:

```text
timeout_seconds
max_attempts
retry_backoff_seconds
retryable_outcomes
read_only
idempotent
```

The HTTP MCP servers enforce tool-specific timeouts from the central registry.
The natural-language Agent applies the same registry policy when selecting
tools and retrying.

Side-effecting tools are attempted once unless:

- the caller supplies an idempotency key; or
- the registry explicitly marks the operation idempotent.

ELN experiment and approval writes support `idempotency_key`. Replaying the
same key and payload returns the existing record; reusing the key with a
different payload returns `idempotency_conflict`.

## Failure strategy

```text
model unavailable / timeout -> bounded retry with another attempt
recognition failed          -> switch algorithm or return structured failure
low confidence              -> no blind retry; needs_review
invalid input/path          -> one attempt; no retry
fallback succeeded          -> degraded with fallback provenance
unknown write outcome       -> no automatic retry without idempotency key
```

Worker completion and tool success are separate concepts. `_evidence_outcome()`
aggregates machine-readable `degradation_reasons` from the envelope, inner
result, `meta`, extraction and PDF panel layers, then exposes them at the job
top level. Examples include `insufficient_cuda_memory`,
`official_checkpoint_missing`, `normalized_coordinates_only` and
`x_axis_calibration_failed`. A job can therefore be `succeeded` at the queue
level while the evidence is explicitly `degraded` and requires review.

## Persistent trace

Every natural-language Agent tool attempt writes to `tool_invocations` in the
job SQLite database:

```text
trace_id, step_id, user/session/task
tool_name, tool_version
attempt, max_attempts, duration_ms
status, outcome_class
error_code, error_class, retryable, retry_reason
fallback_tool, fallback_reason
confidence, review_required
input_hash, output_hash, result_json
```

Query:

```text
GET /v1/traces/{trace_id}
```

`MaterialsAgent.run()` returns `trace_id`. Inputs are stored as hashes; the
trace does not copy raw private documents.

## Readiness

`GET /ready` no longer checks only PID files and static registry data. It opens
all seven Streamable HTTP MCP endpoints, performs MCP initialization and calls
`tools/list`. The response includes per-server readiness and discovered tool
counts.

## Verified

```text
latest full regression: 526 passed (agent/tests)
41/41 tools expose ToolResultEnvelope output schema
41/41 tools expose timeout and Max Try policy
7/7 MCP servers pass initialization and tools/list
structured_content successfully returned by a live MCP call
natural-language trace persisted and queried through /v1/traces/{trace_id}
```

The remaining scale-out limitation is unchanged: SQLite and local files are
for the single-host demo. PostgreSQL/Redis/Object Storage are required for
multi-host deployment.

## Lazy loading and transport selection

The Agent receives a lazy proxy for every registered tool. Planner metadata and
policy are loaded from the registry without importing all eight server modules.
The selected module is imported on first invocation.

Optional transport:

```text
MATERIAL_AGENT_TOOL_TRANSPORT=inprocess
MATERIAL_AGENT_TOOL_TRANSPORT=mcp_http
MATERIAL_AGENT_TOOL_TRANSPORT=auto
```

`auto` tries the Streamable HTTP MCP boundary first and allows in-process
fallback only for lightweight read-only tools. Writes never auto-execute twice.
`materials-literature` and `matcurvs` are shared-only by default
(`MATERIAL_AGENT_SHARED_ONLY_SERVERS`); a failed shared call surfaces as an
error/degradation instead of reloading embedding/reranker/VLM weights in a
worker process.
