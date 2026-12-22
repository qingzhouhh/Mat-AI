# Reliability and Security

This document describes the four runtime hardening areas added on 2026-12-11:
cancellation/heartbeat/attempt tracking, handler isolation and timeouts,
structured retry/error classification, and API/MCP identity plus quotas.
The 2026-12-20 additions cover shared OCR/Plottracer/VLM admission, secret
redaction, security scanning and dry-run retention planning.

## 1. Cancellation, heartbeat and attempts

`jobs` now records:

```text
attempt_count
max_attempts
timeout_seconds
heartbeat_at
cancel_requested
error_class
```

The worker claims a queued job and increments `attempt_count` exactly once per
claim. While a handler child process is alive, the parent worker:

- updates `heartbeat_at` every 2 seconds;
- checks `cancel_requested` every 250 ms;
- enforces the operation timeout;
- terminates the full child process group on cancellation or timeout.

Stale-job recovery checks every 60 seconds. A stale running job is requeued
only when it was not cancelled; a stale cancellation becomes `cancelled`.

`POST /v1/jobs/{job_id}/cancel` now:

- cancels a queued job immediately;
- marks a running job with `cancel_requested=true` and lets the worker stop
  the child process;
- never changes a terminal job into another terminal state.

## 2. Handler isolation and timeouts

Every handler is executed through `agent.job_runner` in a separate process.
The parent worker remains responsive to heartbeat/cancel checks.

Per-operation policies are defined in `agent/job_store.py`, including bounded
timeouts for extraction, PDF workflows, retrieval builds, pseudo-label mining,
and maintenance jobs. A worker child cannot block the worker loop forever.

| Operation | Timeout | Max attempts |
| --- | ---: | ---: |
| `document.extract` | 180 s | 2 |
| `matcurvs.extract` | 900 s | 2 |
| `pdf.chart.workflow` | 1800 s | 2 |
| `pdf.document.figures` | 3600 s | 2 |
| `literature.search` | 180 s | 2 |
| `retrieval.index.build` | 1800 s | 1 |
| `retrieval.semantic.build` | 3600 s | 2 |
| `pseudo.mn.mine` | 21600 s | 1 |
| `model.finetune` | 21600 s | 1 |

All operator-only handler paths are now resolved through explicit roots:

```text
data/           batch manifests, ingestion, retrieval indexes and pseudo labels
eval/           quality reports
/root/autodl-tmp/matcurvs/   read-only evaluation datasets used by admin jobs
```

User handlers continue to be confined to:

```text
data/uploads/<user_id>/
data/outputs/<user_id>/<task_id>/<job_id>/
```

## 3. Error and retry policy

Failures are normalized to:

```text
input_invalid
not_found
permission_denied
timeout
model_unavailable
internal
```

Only operation policies that explicitly list the class as retryable are
retried. Deterministic input errors are attempted once. Agent tool retry uses
jittered exponential backoff rather than retrying every `status=error`.

This avoids the previous behavior where a missing image or invalid argument
was executed three times. Degraded MatCurvs results remain valid evidence and
are not retried; the MatCurvs internal cascade remains:

```text
official -> Plottracer -> plot-area rescue -> trained foreground
-> lite engine -> OpenCV peaks
```

Document parsing now falls back from Docling to PyMuPDF if the selected Docling
backend fails, preserving the fallback reason in the manifest.

## 4. Identity, MCP authentication and quotas

API and MCP support bearer tokens or `X-API-Key`. Multiple identities can be
configured with:

```text
MATERIAL_AGENT_API_KEYS_JSON
```

When auth is configured, `X-User-Id` cannot override the authenticated user.
When auth is not configured, the service is intended for loopback development
only. A non-loopback MCP bind is refused unless auth is configured or
`--allow-insecure-remote` is explicitly passed.

Implemented limits:

- per-user API request rate;
- per-user active job quota;
- request JSON size;
- upload file size;
- artifact count quota;
- MCP request-body size and session count;
- MCP per-process request rate.
- MCP ASGI request/tool timeout (default 900 seconds).

Example configuration is in `deploy/security.env.example`.

The rate limiter is process-local for the current SQLite single-host MVP. A
multi-replica deployment must move it to Redis or the API gateway.

Artifact blobs remain content-addressed and deduplicated, while artifact IDs
now include a hash of `(sha256, user_id, task_id)`. Identical content used by
different users/tasks therefore has separate metadata and ownership without
duplicating the blob.

## 5. Shared OCR, Plottracer and VLM admission (2026-12-20)

`agent/service_queue.py` provides a cross-process file-lock admission gate for
the shared model services. The default is one slot per service; operators can
change it with environment variables. A caller that cannot acquire a slot
within the configured timeout receives retryable `ServiceQueueTimeout` and the
wait/run timing is recorded. This prevents independent workers from loading or
hammering the same OCR, Plottracer or VLM resource at the same time.

The queue metrics are exposed under `service_queues_24h` in `/metrics` and as
Prometheus series, including event count, slots, P50/P95 wait, P50/P95 run,
timeout rate and error count. A representative 2026-12-20 window after the
validation run showed:

```text
OCR        events=949, wait P50/P95=0.102/251.850 ms, run P50=471.279 ms, timeouts=0
Plottracer events=263, wait P50/P95=0.091/2035.980 ms, run P50=2475.566 ms, timeouts=0
VLM        events=8,   timeouts=0
```

The VLM counter contains eight synthetic error events left in the production
queue database by regression tests run before queue isolation was added; they
are historical test pollution, not model inference failures. `agent/tests/conftest.py`
now points every test to a temporary `MATERIAL_AGENT_SERVICE_QUEUE_ROOT` and
database, so subsequent unit tests cannot write synthetic events into the
runtime metrics. Existing production rows are intentionally not deleted by
this change.

Warm resident model processes are runtime preloading, not curve-result cache
hits. Strict cold Hold90 still verifies an empty trajectory/semantic namespace
for every panel and reports `preexisting_cache_panels=0` and
`trajectory_cache_hits=0`.

## 6. Secret redaction, security scan and retention (2026-12-20)

`agent/secret_safety.py` redacts secrets before trace, error, job-payload and
artifact-metadata persistence. It handles non-placeholder values from the
current environment, `Bearer`/`X-API-Key`/`api_key=` forms, credentials in
URLs, and dictionary values under token/password/secret/authorization keys.
The redactor is a string-boundary safeguard; it leaves ordinary scientific
numbers and provenance fields unchanged.

`scripts/scan_secrets.py` reports only path, line, finding kind and length,
never the secret value. The final scan report is
`data/runtime/secret_scan_report_20261220_final.json`: it contains 6 findings,
made up of 3 intentional fake-value test fixtures, 2 `${...}` environment
references in `deploy/docker-compose.yml`, and 1 real runtime credential in
`data/runtime/security.env` (file mode `600`). The real Materials Project key
must be rotated manually at the provider; it was exposed in earlier chat
history, and this project cannot revoke it. Update the local runtime file after
rotation and do not send the new value in chat or commit it to source control.

Retention is implemented in `agent/retention.py` and
`scripts/maintenance_cleanup.py`. The default is dry-run; the planner applies
a minimum age, can cap by bytes, protects uploads/documents/jobs/reviews/ELN/
papers/training runs, never follows symlinks and rejects paths outside the
project root. Artifact deletion additionally requires both `--artifact-days`
and `--allow-artifact-delete`. The 2026-12-20 dry-run planned about 0.01 GiB
of reproducible cache/runtime cleanup and did not delete artifacts, uploads,
documents or training data. `--apply` has not been executed as part of this
validation.

## Heartbeat in plain language

A heartbeat is a periodic “the worker is still alive and working” timestamp.
Without it, a 30-minute PDF job and a dead worker look identical. Here the
parent worker writes `heartbeat_at` every two seconds while the isolated
handler child runs. Other components can distinguish:

```text
running + fresh heartbeat  = alive
running + stale heartbeat  = worker died or lost
cancel_requested + alive   = cancellation in progress
cancelled                  = stopped and recorded
```

## Remaining production work

The local hardening is now materially stronger, but the following remain
production migration items:

- PostgreSQL-backed job and audit tables;
- Redis/distributed rate limits and queue locks;
- TLS/OIDC at the public gateway;
- per-operation cost buckets and global GPU admission control;
- scheduled retention execution and operational monitoring for artifacts/job logs;
- full dependency-integrity and artifact parent-chain enforcement.
