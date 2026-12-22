# Single-Host Demo Reliability

## Verification

Run:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/verify_single_host_runtime.py
```

It verifies:

- `/health` and `/ready`;
- CPU and GPU/vision worker presence;
- 7 MCP servers and 41 tools;
- per-operation timeout, total deadline, retry backoff and stale window;
- request-id idempotency;
- retryable transient failure and successful second attempt;
- Max Try exhaustion after exactly three attempts;
- queued/running cancellation;
- upload type constraints;
- image auto-routing and OpenCV degradation;
- unsupported operation rejection.

Latest verification: `status=ok`, `ready=true`, retry recovered at
`attempt_count=2`, Max Try stopped at `attempt_count=3`, seven MCP servers and
41 tools were visible.

## Deadline and retry model

Each operation has one policy record:

```text
timeout_seconds          maximum runtime of one attempt
max_attempts             total attempt budget
retry_backoff_seconds    base delay between attempts
retryable_classes        only these failures may be retried
total_deadline_seconds   wall-clock budget across all attempts
stale_after_seconds      heartbeat lease before crash recovery
```

Representative policies:

| Operation | Attempt timeout | Max Try | Total deadline | Stale window |
| --- | ---: | ---: | ---: | ---: |
| `matcurvs.extract` | 900s | 2 | 1000s | 180s |
| `pdf.chart.workflow` | 1800s | 2 | 1900s | 300s |
| `pdf.document.figures` | 3600s | 2 | 3700s | 300s |
| `document.extract` | 180s | 2 | 400s | 120s |
| `model.instance.embedding.train` | 21600s | 1 | 21600s | 3600s |

Important behavior:

- retry delay is persisted as SQLite `retry_at`; the worker does not sleep and
  block unrelated jobs;
- jitter is bounded to 25% of the base delay, with at most two extra seconds;
- a retry is not scheduled when the total deadline has almost expired;
- the last attempt is capped to the remaining total deadline;
- a stale final attempt becomes failed instead of being requeued beyond
  `max_attempts`;
- `GET /v1/operations` exposes all policy fields;
- job detail exposes heartbeat age, stale threshold, deadline time and
  remaining time.
- All 33 MCP tools now publish a strict `ToolResultEnvelope`; per-tool
  timeout/Max Try policy is exposed by `GET /v1/mcp/registry`.
- Natural-language tool attempts are persisted and queryable through
  `GET /v1/traces/{trace_id}`.
- `/ready` performs a real MCP initialize and `tools/list` handshake against
  all eight HTTP endpoints.

## Single-host constraints

- SQLite is the queue and audit store. Do not share one SQLite file between
  multiple hosts.
- Use one GPU/vision worker for demo workloads.
- Keep uploads and artifacts on local persistent storage.
- Set `MATERIAL_AGENT_API_KEY` before exposing the REST API.
- Keep MCP loopback-only or behind a VPN/authenticated reverse proxy.
- Persist `data`, `training_runs`, and model volumes outside containers.

## Retry constraints

Recommended matrix:

| Failure | Retry | Reason |
| --- | --- | --- |
| timeout | yes, bounded | transient congestion |
| model unavailable | yes, bounded | model may recover |
| CUDA OOM | once only | repeated OOM wastes GPU |
| invalid input/path | no | deterministic |
| unsupported operation | no | deterministic |
| coordinate/range rejection | no | data is not applicable |

Do not multiply retries without a total deadline:

```text
job attempts x agent tool attempts x MatCurvs source attempts
```

The current implementation bounds the outer job retry loop. The inner Agent
tool retry and MatCurvs source retry must still remain bounded independently.
For a MatCurvs job the worst case must be calculated as:

```text
job max attempts
x Agent tool retries
x source extractor retries
```

The outer total deadline is the final cutoff, but callers should still keep
inner retries low to avoid wasting an attempt before useful work starts.

For writes such as ELN records, approvals and experiment submission, require an
idempotency key before allowing a retry.

## Degradation constraints

- Keep `job status` separate from `pipeline status`.
- Record fallback source, model version and caveat.
- Never label a fallback result as official checkpoint reproduction.
- Keep coordinate state `real`, `x_real_y_pixel`, `pixel` or `normalized`.
- Reject physical calculations when coordinates are not suitable.
- Do not use A_union/L2/self-generated trajectories as human instance truth.
- Distinguish retry from degradation. A retry repeats the same work; a
  fallback changes the tool or accuracy contract and must be recorded.

## Communication and observability

- Workers heartbeat every two seconds while a handler is running.
- `heartbeat_stale_after_seconds` comes from the operation policy rather than
  one global 30-second rule.
- `retry_at` shows when a queued retry becomes eligible.
- `deadline_remaining_seconds` is a UI/operations hint, not permission to
  bypass validation.
- Queue completion is audited through `claimed`, `retry_scheduled`,
  `lease_expired`, `completed`, `failed` and `cancelled` events.

## Operational improvements

Before a multi-user deployment:

1. move queue state to PostgreSQL/Redis;
2. move uploads/artifacts to MinIO/S3;
3. cap GPU/vision concurrency;
4. add idempotency keys for all side-effecting tools;
5. add alerts for retry rate, degraded rate and stale jobs;
6. use a distributed lease/visibility timeout when workers run on multiple
   hosts.
