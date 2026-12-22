# Chat Answer Modes

The Agent separates deterministic data production from optional user-facing
explanation after an image analysis.

`answer_mode` currently changes the post-image knowledge-expansion policy. It
does not change the numerical extraction, PDF workflow or the bounded text
question planner. Therefore `auto` and `deterministic` can return the same
answer when a request contains no explicit explanation intent. This is expected:
the mode is not a promise to run two different numerical algorithms.

## Modes

### `deterministic`

Use only the structured image/PDF result and the deterministic answer template.

- default for `agent.batch`;
- suitable for training-data generation, experiment records and regression tests;
- never append image-level literature explanation;
- every numeric value remains traceable to a material tool.

### `auto`

Default for interactive chat.

- use the deterministic image/PDF answer first;
- trigger local RAG only for explicit explanation intent such as
  `解释原理`, `为什么`, `实验意义`, `结合知识库` or `扩展`;
- keep the deterministic answer for ordinary requests such as
  `分析一下这个图`.

For `NaCl是什么` or another ordinary text question, `auto` and
`deterministic` use the same bounded planner because neither mode has an image
to post-process. The final result metadata records the selected mode so clients
do not mistake this equality for a routing failure.

Exact material identity questions such as `NaCl是什么` are an exception to the
planner path: they resolve through `resolve_material` in every answer mode, so
composition and local phase evidence are produced without an LLM call.

### `knowledge`

Always request local RAG after deterministic image analysis.

- intended for interactive mechanism and experimental interpretation;
- retrieval query is built from chart labels, technique and task-specific terms;
- LLM synthesis must treat deterministic tool output as the fact source;
- unsupported numeric output causes the expansion to be rejected and the
  deterministic answer is returned.

## API

```json
{
  "message": "分析一下这个图",
  "attachment_path": "upload_example.jpg",
  "answer_mode": "knowledge"
}
```

Batch defaults to deterministic:

```json
{
  "message": "逐个提取附件中的结构化结果",
  "items": [],
  "answer_mode": "deterministic"
}
```

## Result metadata

Expanded chat results include:

```json
{
  "knowledge_expansion": {
    "requested": true,
    "mode": "knowledge",
    "used": true,
    "query": "XRD Rietveld ...",
    "sources": ["local-literature-source.md"]
  }
}
```

The tool evidence contains both:

- `extract_curves` or another deterministic material tool;
- `search_literature` when expansion is requested.

## Image type conflict

An explicit phrase such as `Rietveld`, `XRD`, `Raman`, `XPS` or `显微图` is
recorded as user intent. If it conflicts with a clear visual classification, the
Agent stops before curve or peak extraction and returns `needs_review`:

```json
{
  "route": "blocked_conflict",
  "requested_type": "Rietveld",
  "detected_type": "micrograph",
  "reason": "explicit_intent_conflicts_with_visual_detector"
}
```

This prevents a micrograph from being described as a Rietveld refinement. A
weak visual classification can still be overridden by explicit user intent, but
the override remains marked for review.

## Promotion boundary

Expanded answers are explanation only. They must not:

- replace structured CSV/JSON/XLSX outputs;
- create new phases or numerical labels for training data;
- turn a generic Rietveld explanation into material-specific phase identity;
- report Rwp or other fit metrics when the image lacks the required scale or
  refinement output.

## Progress and layered scheduling (2026-12-15)

Image and PDF requests use the deterministic route before any planner call.
The persistent worker publishes only user-facing stages; elapsed-time
interpolation is not progress. While a long MatCurvs call is running the
parent worker refreshes the lease with `heartbeat_job` and preserves the last
real checkpoint.

Current chat stages are:

```text
accepted -> image_detection -> tool_running
-> curves_started -> curves_preflight -> curve_tracing
-> axis_calibrated -> curve_identity -> curve_export
-> curve_output_ready -> curve_extracted -> analysis_finished
-> answer_formatting -> result_finalizing
```

The browser already consumes `/v1/jobs/{job_id}/events` with `ReadableStream`,
so these checkpoints appear without changing the SSE protocol.

Synchronous MatCurvs code publishes its bounded stages through an optional
`progress_file` under `data/runtime/tool-progress`. The Agent
validates the bridge and tails that file from a short-lived watcher thread.
The tool itself does not write the Agent job database and does not import the
Agent scheduler. Job database writes remain in the Agent/worker boundary.

The planner catalog no longer sends timeout, retry count or `read_only`
metadata to the LLM. Those are execution policies, not semantic tool
descriptions. This reduces the 36-tool planner catalog from about 4,956 to
3,360 characters while keeping the same registry and execution policy.

`/v1/chat` now performs a pure, sub-5-ms resource classification before
enqueueing. Image and PDF deterministic requests enter the `vision` queue,
explicit formula/XRD calculations enter `cpu`, and open-ended or
explanation-oriented requests stay in `model`. The full decision is stored in
`input.route_hint`; MaterialsAgent still performs the authoritative attachment
and image route after claim, so the queue hint cannot broaden tool permission.

The single-host stack now runs four dedicated workers (`cpu`, `model`,
`vision`, `gpu`) and gives interactive `/v1/chat` jobs priority 200 versus 60
for `/v1/chat/batch`. Heavy models are resident in shared MCP/OCR/Plottracer
services, and the worker cannot silently reload `materials-literature` or
`matcurvs` through an in-process fallback. This removes avoidable queue blocking
and duplicate GPU memory use, but the 24 GiB single-GPU compute/VRAM ceiling
still limits true simultaneous inference.
