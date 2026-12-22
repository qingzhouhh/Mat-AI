# Agent Implementation Roadmap

This roadmap turns `PROJECT_REPORT.md` and `DEPLOYMENT_PLAN.md` into ordered
implementation steps. Packaging remains deferred until the contracts and
workflows have executable acceptance tests.

## Design boundary

```text
CLI / Codex / REST API / remote MCP
-> one Agent runtime contract
-> planner
-> MCP tool gateway
-> workflow state machine
-> artifacts and ELN
```

Client adapters must not duplicate planner or tool logic. They submit the same
task request and receive the same task/artifact schema.

## Step 1: Shared contracts

Status: implemented.

Files:

```text
agent/contracts.py
scripts/check_agent_readiness.py
```

Implemented:

- `TaskContext`: user, session, task, workflow and request IDs;
- immutable `ArtifactEnvelope` with schema version, producer, status, source,
  parents, units, coordinate space, confidence, caveat, SHA-256 and timestamp;
- safe path resolution constrained to an upload/output root;
- normalization of legacy MCP result dictionaries;
- executable readiness checks for paths, MCP imports, ELN initialization,
  artifact contract, path traversal rejection and llama-server health.

Acceptance command:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_agent_readiness.py
```

Current result: `ready=true`.

## Step 2: Durable task store

Status: SQLite MVP implemented.

Files:

```text
agent/job_store.py
data/jobs/agent_jobs.db
```

Implemented:

- idempotency by `(user_id, request_id)`;
- explicit state transition validation;
- queued/running/needs_review/succeeded/failed/cancelled states;
- JSON input, stage checkpoint and result;
- error code/detail and timestamps;
- append-only job events for audit;
- status and user filters.

Implement a SQLite-backed local task state machine first, with PostgreSQL as
the deployment target:

```text
queued -> running -> needs_review | succeeded | failed | cancelled
```

Minimum fields:

```text
request_id
user_id / session_id / task_id / workflow_id
operation
input JSON and input hash
current step
status
progress
started_at / updated_at / finished_at
error_code / error_detail
artifact IDs
```

PostgreSQL migration and worker resume semantics remain deployment work. A
process restart already retains all state and checkpoints locally.

## Step 3: Async API

Status: local FastAPI surface and durable worker implemented.

Files:

```text
agent/api.py
agent/worker.py
```

Implemented endpoints:

```text
GET  /health
GET  /ready
GET  /version
GET  /metrics
GET  /v1/operations
POST /v1/jobs
GET  /v1/jobs
GET  /v1/jobs/{job_id}
GET  /v1/jobs/{job_id}/result
POST /v1/jobs/{job_id}/cancel
```

Submitting a job is durable and idempotent through the SQLite state store. The
worker atomically claims queued jobs and executes the operations listed under
Step 6. Unsupported operations fail explicitly.

Verified end-to-end:

```text
POST /v1/jobs
-> queued
-> worker claim
-> BM25 + dense + reranker
-> succeeded
-> GET /v1/jobs/{id}/result
```

Use FastAPI:

```text
POST /v1/jobs
GET  /v1/jobs/{job_id}
GET  /v1/jobs/{job_id}/result
POST /v1/jobs/{job_id}/cancel
GET  /health
GET  /ready
GET  /version
GET  /artifacts/{artifact_id}
```

PDF ingestion, batch figures, pseudo-label mining and model training are
asynchronous. Cheap deterministic scalar calculations can remain synchronous.

## Step 4: Artifact store and path isolation

Status: local content-addressed store implemented; MinIO/S3 pending.

Files:

```text
agent/artifacts.py
data/artifacts/
```

Implemented:

- SHA-256 content-addressed blob paths;
- immutable envelope metadata;
- user-root source validation;
- artifact registration through API and worker;
- artifact lookup and listing.

Verified HTTP flow:

```text
POST /v1/artifacts
-> validate source under user upload root
-> copy to data/artifacts/<prefix>/<sha256>.<ext>
-> persist envelope JSON
-> GET /v1/artifacts/{artifact_id}
```

Local:

```text
data/uploads/<user_id>/
data/outputs/<user_id>/<task_id>/
data/eln/materials_agent.db
```

Deployment replacement:

```text
PostgreSQL metadata
MinIO/S3 large artifacts
```

Every tool output that becomes evidence must have an artifact envelope. Raw
paths are never returned outside the authenticated user root.

## Step 5: MCP gateway

Status: stdio MCP active; project servers can now run over local Streamable
HTTP. Authentication reverse proxy and network exposure policy remain pending.

Launcher:

```text
scripts/run_mcp_http.py
```

Allowlisted servers:

```text
literature, property, structure, materials-calc,
matcurvs, document, eln
```

Example:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/run_mcp_http.py \
  --server materials-calc --host 127.0.0.1 --port 8103
```

The server binds to loopback by default. Public exposure must still go through
an authenticated reverse proxy/API gateway.

The reproducible local stack launcher starts the API, both workers and all
allowlisted MCP servers:

```bash
./scripts/local_stack.sh start
./scripts/local_stack.sh status
./scripts/local_stack.sh restart
./scripts/local_stack.sh stop
```

Loopback ports:

```text
8090 agent REST API
8103 materials-calc MCP
8104 document MCP
8105 matcurvs MCP
8106 literature MCP
8107 property MCP
8108 structure MCP
8109 ELN MCP
8080 llama-server (managed separately)
```

An MCP HTTP `GET /mcp` returning `400` is expected because the endpoint uses
the Streamable HTTP protocol; actual clients must send MCP requests rather
than a plain browser GET.

Remote clients use authenticated Streamable HTTP MCP. Initial exposure should
be internal-only through VPN, Tailscale or SSH tunnel. REST remains the normal
application interface.

The gateway must enforce:

- authenticated user/session;
- allowed tool allowlist;
- input size and path limits;
- per-tool timeout;
- rate and concurrency limits;
- audit log with artifact IDs rather than full document contents.

## Step 6: Workers and scheduling

Status: durable workers and local resource-class filtering implemented;
distributed broker/queue pending.

Implemented:

```text
agent/worker.py --poll-seconds 1
```

The worker continuously claims queued jobs and currently handles
`literature.search`, `debug.echo` and `artifact.register`. A live submit/poll
test completed `debug.echo` as `succeeded`.

Jobs now carry `resource_class` (`cpu`, `gpu`, `vision`, `model`) and priority.
Workers can subscribe to selected classes:

```bash
python -m agent.worker --resource-class cpu
python -m agent.worker --resource-class gpu --resource-class vision
```

Additional worker handlers:

```text
document.extract
document.batch.manifest
document.batch.ingest
matcurvs.extract
matcurvs.extract.precision
model.finetune
model.instance.dataset.build
model.instance.embedding.train
model.instance.evaluate
model.union.dataset.build
pdf.chart.workflow
pdf.document.figures
retrieval.index.build
retrieval.semantic.build
quality.attribute
pseudo.mn.mine
```

Input paths for these handlers are resolved against
`data/uploads/<user_id>/`; generated outputs are written under
`data/outputs/<user_id>/<task_id>/<job_id>/`. Absolute host paths and traversal
outside the user root are rejected. This keeps the REST and MCP surfaces on the
same isolation contract.

After a handler completes, worker output files referenced by supported
`*_file`, `*_path`, `file`, `report` and `manifest` fields are copied into the
content-addressed artifact store. The job result includes `artifact_ids` and
full envelopes, so a successful task does not lose evidence provenance.

Worker startup also requeues stale `running` jobs after a configurable lease
timeout (`--stale-after-seconds`, default 3600) and writes a `lease_expired`
event.

Still pending:

- Redis/RQ/Temporal or PostgreSQL-backed queue;
- concurrency limits and fair scheduling;
- distributed heartbeat ownership and cross-replica rate limits.

The local heartbeat, attempt counter, cancellation flag, isolated handler
child, timeout policy, structured error class and retry policy are now
implemented. Redis/PostgreSQL remain the scale-out replacement, not a blocker
for the single-host demo. See
`RELIABILITY_AND_SECURITY.md` and `deploy/security.env.example`.

Model work now uses the staged route in `MODEL_ROUTE_V2.md`. The first
instance dataset build is available at
`data/model_datasets/l1_instance_v1/`.

Use bounded queues by resource class:

```text
gpu-llm       planner and synthesis
gpu-vision    panel classification, VLM count
cpu-document  PDF layout, OCR, curve extraction
cpu-model     YOLO/foreground evaluation
maintenance   index rebuild, pseudo-label mining
```

One shared model process serves many requests; each MCP worker must not load
its own copy of Qwen or YOLO. Long jobs checkpoint after each stage.

## Step 7: Observability

Every task step records:

```text
trace/request/task/workflow/step IDs
tool and version
input hash
output artifact IDs
model/checkpoint hash
status and failure class
retry count
duration and resource usage
confidence and review requirement
```

Failure classes:

```text
input_invalid, not_found, parse, retrieval_miss, panel_routing,
extraction, calibration, constraint, model_unavailable, timeout,
output_validation, internal
```

Do not log raw credentials, full private documents or unredacted prompts.

## Step 8: Docker Compose

Status: skeleton created; Docker runtime is not installed on the development
host, so image build was not executed.

Files:

```text
deploy/Dockerfile.agent
deploy/docker-compose.yml
deploy/requirements-agent.txt
.dockerignore
```

The Compose YAML parses successfully. Services include API, continuous worker,
three HTTP MCP servers and optional PostgreSQL/Redis/MinIO profiles. Current
code still uses SQLite/filesystem until the backend migration is implemented.

Services follow `DEPLOYMENT_PLAN.md`; do not pin images or publish ports until
model/data licenses, GPU requirements and concurrency bounds are measured.

## Acceptance criteria for the interview demo

1. Upload a PDF and receive an asynchronous job ID.
2. Locate a figure by caption/page and split its panels.
3. Extract curves with count, calibration and review status.
4. Reject physical calculations when units/coordinate calibration are absent.
5. Extract a recipe with source spans and validate units/charge.
6. Store the experiment, evidence and artifact hashes in the ELN.
7. Restart the service and resume or query the same task and artifacts.
8. Expose the same tools through local stdio MCP and remote authenticated MCP.
