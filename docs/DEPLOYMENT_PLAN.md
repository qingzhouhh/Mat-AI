# Material AI Agent Deployment Plan

## Status

**Decision recorded on 2026-12-11; implementation intentionally deferred.**

Packaging and deployment should start only after the Agent's tools, model
routing, data boundaries and external interfaces are stable. The current
development deployment remains local Codex + stdio MCP + local llama-server.

Shared task/artifact contracts, safe path resolution, ELN initialization and
the executable readiness check are now implemented. The staged implementation
order is maintained in
[`AGENT_IMPLEMENTATION_ROADMAP.md`](AGENT_IMPLEMENTATION_ROADMAP.md).

Current readiness check:

```text
scripts/check_agent_readiness.py -> ready=true
```

It validates configured paths, Agent/MCP imports, ELN schema initialization,
artifact SHA-256 contract, traversal rejection and llama-server health.

The SQLite durable job state machine is also implemented in
`agent/job_store.py`, including request idempotency and append-only audit
events. The API layer can now be added without inventing another state store.

A local FastAPI surface is now available in `agent/api.py` with health,
readiness, version, job submission, lookup, result and cancellation endpoints.
`agent/worker.py` atomically claims queued jobs; `literature.search` and
`debug.echo` are implemented as the first worker operations.

The worker can run continuously with `python -m agent.worker --poll-seconds 1`.
Operation policies now bound attempt timeout, Max Try, retry backoff, total
deadline and stale recovery. Retry eligibility is persisted in SQLite
`retry_at`, so backoff does not block the worker. A live submit/poll smoke
validated successful retry, Max Try exhaustion and cancellation.

Jobs are assigned CPU/GPU/vision/model resource classes, and separate CPU and
GPU workers can be run concurrently. Document manifest/ingest and retrieval
index rebuilds are now worker operations.

`agent/artifacts.py` now provides a local content-addressed artifact store,
API registration/lookup and an `artifact.register` worker operation. The local
filesystem backend matches the envelope contract and can later be replaced by
MinIO/S3 without changing callers.

The asynchronous worker now also covers the first end-to-end document and
curve operations: `document.extract`, `matcurvs.extract`,
`pdf.chart.workflow` and `pdf.document.figures`. User inputs are confined to
the per-user upload root and job outputs use a per-user, per-task output root.

`scripts/run_mcp_http.py` can launch each allowlisted MCP server over
Streamable HTTP on a local port. The materials-calc HTTP transport was
smoke-tested on `127.0.0.1:8103/mcp`. Authentication remains a reverse-proxy
responsibility before any non-loopback exposure.

The Agent REST API supports optional `MATERIAL_AGENT_API_KEY`; when set,
non-health endpoints require the `X-API-Key` header.

A Docker Compose skeleton now exists under `deploy/`. YAML parsing succeeds,
but the current host has no Docker executable, so no image build or container
startup is claimed. PostgreSQL/Redis/MinIO remain profile-gated placeholders
until application migration is implemented.

## Selected target architecture

The first deployable architecture is a single-host Docker Compose stack:

```text
Web/API users            Codex/MCP users
      |                       |
      v                       v
Agent REST API        Streamable HTTP MCP gateway
      \                       /
       +---- Agent layer ----+
                 |
     +-----------+------------+
     |           |            |
  LLM server  MCP tools   Async job workers
     |           |            |
     +------ GPU/CPU --------+
                 |
       Redis + PostgreSQL + MinIO/S3
```

This is the intended step between the current local prototype and a later
Kubernetes deployment.

## Compose services

Initial service boundaries:

```text
agent-api             orchestration, sessions, job submission
llama-server          text model / planner
vision-service        Qwen-VL curve counting and visual routing
mcp-document          PDF parsing, page retrieval, figure and panel workflow
mcp-matcurvs          Plottracer, foreground fallback, adaptive tracing
mcp-materials-calc    deterministic material calculations
mcp-literature        literature retrieval
mcp-property          material property prediction
mcp-structure         composition and structure tools
redis                 queue, locks and short-lived job state
postgres              jobs, metadata, provenance and audit records
minio                 PDFs, page renders, panels, curves and XLSX artifacts
```

The exact set of MCP containers may be consolidated after profiling, but model
inference must not be loaded independently in every MCP worker.

## Interfaces

### Ordinary application clients

Use an Agent REST API rather than exposing MCP directly:

```text
POST /jobs
GET  /jobs/{job_id}
GET  /jobs/{job_id}/result
GET  /artifacts/{artifact_id}
```

Long PDF and extraction jobs return a job ID and run asynchronously.

### MCP-capable clients

Codex, Claude Code and other MCP clients can connect to remote Streamable HTTP
MCP endpoints:

```text
https://materials.example.com/mcp/document
https://materials.example.com/mcp/matcurvs
https://materials.example.com/mcp/materials-calc
```

Remote MCP must use authentication through a reverse proxy or API gateway.
Initial deployment should prefer internal networking, VPN, Tailscale or SSH
tunnels over direct public exposure.

## Storage and isolation

Read-only mounts:

```text
/models
/data/matcurvs
/data/papers
```

Per-user writable mounts:

```text
/data/uploads/<user_id>/
/data/outputs/<user_id>/
```

The MCP document tool must resolve real paths and reject traversal outside the
configured user root. Tool calls should carry an authenticated `user_id` and
`session_id`.

Persistent metadata should preserve:

- user and session;
- document and image hashes;
- page, figure label and panel ID;
- model/tool versions;
- extraction source and degradation status;
- output artifact hashes;
- timestamps, status and errors.

## GPU and worker policy

- Keep one shared text-model service instead of loading Qwen3 in each MCP.
- Keep one or a small bounded number of Qwen-VL workers.
- Put Plottracer, OCR and YOLO work behind bounded CPU concurrency.
- Use a queue for long-running PDFs, batch papers and pseudo-label mining.
- Cache curve-count and repeated document extractions by content hash.
- Apply timeouts, maximum file sizes and per-user quotas.

## Deployment phases

### Phase 1: current local development

```text
Codex -> stdio MCP -> local llama-server -> local files
```

Status: active.

### Phase 2: single-host team deployment

```text
Agent API / remote MCP -> Docker Compose -> shared GPU host
```

Start only after the Agent interface freeze. This is the planned packaging
target for interview and internal team demonstrations.

### Phase 3: production scale-out

```text
Kubernetes + GPU worker pool + managed database/object storage
```

Not part of the current implementation; pursue only after usage and workload
profiles are measured.

## Packaging prerequisites

Do not start Docker packaging until these items are stable:

1. Final Agent tool list and parameter contracts.
2. Final MatCurvs extraction chain and model selection.
3. Document/curve artifact schema.
4. User/session and output-directory contract.
5. Authentication and internal/external exposure policy.
6. Model and dataset license/provenance review.
7. CPU/GPU memory, concurrency and latency measurements.

## Explicit non-goals for the current phase

- No Kubernetes deployment yet.
- No public unauthenticated MCP endpoint.
- No sharing of the current `/root/autodl-tmp` absolute paths with users.
- No image pinning until model and data requirements are frozen.
