# Curve Extraction Performance and Result Delivery

## Image-keyed caches

All caches use the image SHA-256 rather than filename:

```text
data/matcurvs_outputs/curve_count_cache.json
data/matcurvs_outputs/calibration_cache.json
data/matcurvs_outputs/semantic_cache.json
data/matcurvs_outputs/trajectory_cache/*.json
```

Cached stages:

- automatic curve count K from the local VLM;
- Axis YOLO + PaddleOCR/RapidOCR coordinate mapping;
- RapidOCR technique, axis-title and legend text.
- Final trajectory, exported files and peak analysis for an exact image,
  K and configuration match.

Changing image content produces a different SHA and cannot reuse stale data.
Trajectory reuse requires the same SHA, K, checkpoints and extraction settings.

## Si 2p benchmark

The same 448x351 image:

| Run | Total extract | Plottracer | Calibration | Semantic OCR |
| --- | ---: | ---: | ---: | ---: |
| first | 46.3s | 20.2s | 12.7s | 2.7s |
| second | 19.8–25.2s | 18.4–19.6s | 0.001s | 0s |
| exact trajectory cache | 2.0s | 0s | reused | reused |

The first repeat no longer reloads the counting model or reruns axis/legend
OCR. An exact trajectory-cache hit skips Plottracer entirely.

## Compact job responses

Full point arrays remain in JSON/CSV/XLSX artifacts, but job results now keep
only curve metadata and statistics. Example live response:

```text
before: 73,734 bytes
after:  13,426 bytes
```

The web client also polls with:

```text
GET /v1/jobs/{job_id}?include_result=false
```

and loads `/v1/jobs/{job_id}/result` only once after completion.

### Worker and artifact deduplication

The worker now avoids duplicating large point arrays and artifact metadata in
its final JSON result:

- tool and Agent results are compacted before JSON normalization, so
  `pixel_points / real_points / x_real_y_pixel_points` are not serialized twice;
- curve compaction removes only point arrays and preserves curve metadata such
  as `panel`, `series`, `label`, `stats`, `confidence`, `csv_file` and `excel_file`;
- job results keep compact artifact references
  (`artifact_id`, `artifact_type`, `producer`, `status`, `sha256`, filename);
  full envelopes remain in the content-addressed artifact store and are served
  by `/v1/artifacts/{artifact_id}`;
- successful jobs use `update_job(..., include_result=False)` so the worker does
  not decode the large `result_json` it just wrote;
- `LocalArtifactStore.count()` gives exact totals without decoding metadata for
  global counts; `/metrics` and user artifact quotas no longer truncate at 500.

Measured locally:

```text
40-artifact saved job replay: 59,567 -> 31,511 bytes (-47.1%)
large tool result serialization order: 4.575 ms -> 0.556 ms
real EIS 2-curve tool run result: about 12.9 KB / 6 compact artifacts
```

## Invalidation

Delete one cache file to rebuild only that stage. The cache schemas are local
and can be safely regenerated.

## Browser and job-delivery optimization

The web client now avoids work that is not needed before the answer is shown:

- initial service check uses `/health` immediately, then updates the MCP count
  from `/ready` in the background;
- job polling starts at 120 ms and backs off through 180/240/300/400/500 ms,
  then caps at 2 s for long work;
- the persistent trace is fetched only when the user expands the trace panel;
- multiple uploads run with bounded concurrency 3 instead of serially;
- PDF previews are loaded only after expanding “预览 PDF”;
- artifact images are loaded through an intersection observer;
- more than four artifacts are collapsed under a “结果文件 N 个” summary;
- `include_result=false` is used for every active poll, and complete result is
  fetched once after a terminal state;
- the chat displays elapsed time, a background progress strip and a cancel
  action while a task is running.

The demo console also uses lightweight polling and parallel startup requests.
All worker processes use a short idle poll (the local stack uses 100 ms). A
benchmark of 100 idle SQLite claims took 0.055 s, so the extra idle overhead is
small on the single-host demo.

Measured on the local stack:

```text
/chat response:   about 5-18 ms
/health response: about 3-5 ms
/ready response:  about 104-158 ms
same-image cached job end-to-end browser-style polling: about 1.8 s
```

The cached job time still includes worker dispatch, MaterialsAgent setup,
registry loading, answer generation and result delivery. The static page and
health endpoint are not the task bottleneck.

## Lazy tool loading and MCP HTTP transport

`agent/tool_registry.py` now creates a `LazyTool` proxy for every registry
entry. Tool names, descriptions, schemas and policies remain visible to the
planner, but a server module is imported only when that tool is selected.

Measured registration cost:

```text
before: eager import of all tools      about 0.59 s
after:  lazy registry registration     below 0.001 s
current registry:                      41 tools
```

The image path still imports its required image modules, so complete Agent cold
start moved from about 1.05 s to 0.94 s. Text and structure requests avoid
loading PDF, OpenCV and MatCurvs modules and benefit more.

Transport selection:

```bash
export MATERIAL_AGENT_TOOL_TRANSPORT=inprocess
export MATERIAL_AGENT_TOOL_TRANSPORT=mcp_http
export MATERIAL_AGENT_TOOL_TRANSPORT=auto
```

The local stack uses `auto`: HTTP MCP first. State-changing tools are never
automatically executed twice. Read-only lightweight tools may fall back to an
in-process call when HTTP is unavailable, but the two shared model servers are
blocked from that fallback by default:

```text
MATERIAL_AGENT_SHARED_ONLY_SERVERS=materials-literature,matcurvs
```

This is deliberate. If `materials-literature` or `matcurvs` is temporarily down,
falling back inside an arbitrary worker would reload embedding/reranker or VLM
weights into another process, consume GPU memory, and make retrieval behavior
depend on which worker handled the request. A shared-server unavailability
should remain a visible error/degradation instead.

Cached image benchmark:

```text
in-process curated tool: about 29 ms
MCP HTTP tool:           about 109 ms
whole cached job:        about 1.8 s in both modes
```

The remaining cached-job latency is worker process setup, `MaterialsAgent`
import and result delivery, not model memory pressure.

## Shared model services and concurrency boundary

The runtime keeps expensive model state in shared resident services instead of
inside each worker:

| Shared service | Resident state | Why it is shared |
| --- | --- | --- |
| `mcp-matcurvs` | MatCurvs VLM/classifier/legend helpers and MatCurvs caches | VLM weights are loaded once and reused across workers |
| `mcp-materials-literature` | BM25 index, Qwen3-Embedding, dense index, BGE reranker, result LRU | Avoid repeated multi-GB model loads and route differences |
| `ocr-paddle` | PaddleOCR Unix-socket process, fixed CPU affinity/threads | Avoid per-request OCR cold start and CPU oversubscription |
| `plottracer` | Plottracer Unix-socket process, fixed CPU affinity/threads | Keep CPU-heavy trajectory tracing off request workers |
| `mcp-materials-document` | PyMuPDF/MinerU/Docling and PDF workflow caches | Long PDF work does not block interactive chat workers |

Shared services provide eight practical benefits:

1. one model load per host instead of one per worker/request;
2. no cold-start penalty on first use by each worker;
3. one place for concurrency limits, queueing and GPU admission checks;
4. consistent model version, precision, warmup and cache invalidation;
5. every worker reports the same `retrieval_mode` and degradation reasons;
6. central failure reporting instead of hidden per-worker fallback;
7. OCR/Plottracer can be pinned to CPU subsets and thread counts;
8. heavy PDF/VLM work can be isolated from the interactive chat worker.

The other side of the tradeoff is that a shared process is a contention point.
The service must keep request concurrency bounded; otherwise many workers can
still submit simultaneous GPU work. The next production step is an explicit
GPU/model semaphore or a separate device/node for VLM, embedding/reranker and
Qwen chat inference.

### Worker isolation and queue priorities

The local stack now runs four resource-specific workers instead of one combined
`gpu/vision/model` process:

```text
agent-worker-cpu     -> cpu
agent-worker-model   -> model
agent-worker-vision  -> vision
agent-worker-gpu     -> gpu
```

`/v1/chat` jobs are submitted with internal priority `200`; `/v1/chat/batch`
jobs use priority `60`. This prevents a long batch or PDF job from monopolizing
the queue ahead of interactive chat. Dedicated workers also ensure that a slow
vision extraction does not block a text query in the same worker process.

### Is concurrency slow only because of hardware?

The direct ceiling is hardware: this host has one 24 GiB GPU shared by the 14B
llama-server, MatCurvs VLM, Qwen3-Embedding and BGE reranker. Host RAM was not
the bottleneck (about 65 GiB used of 755 GiB total during verification). The
important corrections are:

- duplicate model loading and aggressive auto-fallback were scheduling defects
  that amplified the GPU ceiling;
- one combined GPU/vision/model worker caused long PDF jobs to block chat;
- shared services and split workers remove those avoidable effects but cannot
  create more GPU FLOPs or VRAM.

Measured after moving to shared services and restarting the stack:

```text
GPU memory used before restart:  24,116 MiB / 24,576 MiB (about 23.6 / 24 GiB)
GPU memory used after restart:   13,126 MiB / 24,576 MiB (about 12.8 / 24 GiB)
literature cold query, concurrency 1: 0.539 s job / 0.440 s tool
literature cold query, concurrency 2: 0.706 s mean job / 0.391 s mean tool
retrieval mode in both waves: hybrid_full, cache_hit=false
missing-entity chat, end-to-end: 0.81 s
```

The `0.8 s` chat case also confirms that entity-not-found and existing literature
evidence finish without an extra planner pass. True cold VLM curve extraction
remains dominated by VLM inference, OCR and checkpoint processing.

## Persistent Agent service

`agent.chat` and `agent.batch` now run in one reusable child process,
`agent.agent_service`. The parent worker still owns heartbeat, cancellation and
timeouts by monitoring the child over a Unix socket.

Measured cache-hit jobs after the service implementation:

```text
first job: service cold start + cached analysis   about 1.91 s
second job, same live service                     about 0.41 s
persistent service request handling               about 0.20 s
```

The service is restarted after `MATERIAL_AGENT_SERVICE_MAX_REQUESTS` requests
(default 100), on timeout/cancellation, or on a structured failure. If the
persistent service cannot start, the worker falls back to the original
single-use isolated handler process.

## Semantic retrieval and interactive chat latency

The large shared BM25 index is about 46 MB. Parsing it on every query cost about
0.9 s before retrieval even started. The index is now cached by resolved path,
mtime and size in `agent.retriever.load_index_cached`; the literature and
structure MCP processes load it during server warmup.

The literature MCP process also preloads and warms Qwen3-Embedding and the BGE
reranker before opening its HTTP port. This moves the old 7.6–8.0 s first-query
model load out of interactive requests:

```text
cold call inside a fresh process:       7.6–8.0 s
same query, process LRU cache hit:       about 0.4 ms
new query, models/index already loaded:  about 0.29 s
```

The process LRU is capped at 128 complete query results. Its key includes the
normalized query, top-k, index mtime/size and semantic component state. A
changed index cannot reuse a stale result.

Text routing avoids two unnecessary LLM calls in two common cases:

- `NaCl是什么` is recognized as an exact material entity and goes directly to
  `resolve_material`; no planning or answer LLM is called;
- obvious text knowledge questions such as `解释XRD的基本原理` skip the 14B JSON
  planner, call `search_literature` once, then use one answer-model call.

The worker can prewarm its persistent Agent child at startup. Active job
dispatch polling and SSE observation both use 0.1 s intervals instead of adding
up to 0.5 s of delivery delay.

Measured through `/v1/chat` plus the real SSE stream on the local stack:

| Request | End-to-end |
| --- | ---: |
| `NaCl是什么`, first request after restart | 0.92 s |
| `NaCl是什么`, same live service | 0.24 s |
| `解释XRD的基本原理`, warmed hybrid retrieval | 1.82 s |

These measurements include API submission, queue dispatch, tool execution,
result persistence and SSE delivery. They do not include browser rendering.
For first-time curve images, MatCurvs, OCR and checkpoint inference remain the
dominant cost; semantic-query optimization does not change that work.
