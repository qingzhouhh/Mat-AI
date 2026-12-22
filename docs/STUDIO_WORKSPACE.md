# Mat-AI Studio

Mat-AI Studio is a task-oriented workspace at `/studio`. The original `/chat`
page remains available for compatibility.

The layout uses a compact left sidebar, a persistent MCP status panel and a
VS Code-like bottom status bar for the Planner model, local RAG algorithm,
MCP/tool counts and current user.

The Studio, classic chat, demo and tool-registry pages share one visual asset:

```text
web/assets/mat-ai-theme.css
web/assets/mat-ai-rich-text.js
```

The theme uses a modern sans-serif UI stack for Chinese answers, a restrained
serif stack only for the Mat-AI brand, an ivory/ink/teal/copper palette, a dark
teal navigation rail and warm assistant cards. The rich-text renderer builds
DOM text nodes rather than interpolating HTML. It emphasizes conclusion labels,
metrics and explicit Markdown bold text, and turns `[来源: ...]` citations into
compact provenance badges.

Interactive jobs stream through:

```text
GET /v1/jobs/{job_id}/events
```

The browser consumes the stream with fetch/ReadableStream so API-key and user
headers remain available. It does not poll job status.

## Entries

| Entry | Purpose | Main route |
| --- | --- | --- |
| Chat | interactive questions, optional local RAG expansion | `/v1/chat` |
| MP 材料库 | deterministic Materials Project screening/profile lookup with 2–10 item comparison | `/v1/tools/run` |
| Batch files | PDF/image/ZIP batch processing and training records | `/v1/chat/batch` |
| Image analysis | selectable chart or micrograph analyzer | `/v1/chat/batch` |
| XRD phase simulation | local CIF catalog and optional Materials Project structure | `/v1/tools/run` |
| Literature | local retrieval; BM25 default, configured embedding/rerank when available | `/v1/tools/run` |
| Curve calculation | deterministic calculations on already digitized JSON/CSV curves | `/v1/tools/run` |
| Tool Lab | dynamic forms for registered MCP tools | `/v1/tools/run` |

There is no standalone artifact inventory page. Batch/image tasks open a
delivery dialog with visualization metrics and download tiles. Chat messages
show an inline analysis card and download controls.

Studio is the browser workspace. It talks to the backend through REST/SSE.
`stdio` is an MCP transport used by local Codex/Claude/CLI processes, not a
separate web page. Remote MCP clients use Streamable HTTP on ports 8103-8109.

## Materials Project workspace

The Materials Project tasks share one **MP 材料库** navigation entry and an
internal two-tab workspace. They reuse the existing `materials-property` MCP
server on port 8107. They do not add port 8110, a new server, or duplicate
backend logic:

- **筛选发现** calls `discover_materials` in screening mode. Users can select
  2–10 returned candidates and call `compare_materials` for a deterministic
  property matrix.
- **材料档案** calls `discover_materials` in lookup mode with either one exact
  `material_id` or one formula. Formula lookup shows the exact-formula
  polymorph list sorted by energy above hull and marks the first row as the
  representative profile.

The former vacancy/defect entry and `plan_defect_study` tool were withdrawn on
2026-12-20. Site enumeration without formation energies, chemical potentials,
charged-cell corrections or transition levels is not a usable defect-study
workflow, so the entry is removed rather than renamed.

Each result card exposes status, provenance, API version, retrieval time,
cache state, units and a JSON download. The UI distinguishes `ok`,
`needs_review`, `partial` and error envelopes instead of flattening them into
the same text summary.

## Batch input

The browser uploads ordinary files through `/v1/uploads`. A ZIP archive is
uploaded through `/v1/uploads/archive`.

Archive constraints:

- `.zip` only;
- at most 50 members;
- the Studio batch entry caps the final submitted batch at 20 files after ZIP
  expansion;
- PDF, PNG, JPG/JPEG, WEBP and TIFF members only;
- member paths are reduced to their basename, preventing ZIP-slip traversal;
- extracted bytes have a bounded total size;
- unsupported members are ignored.

Each uploaded item is passed to `agent.batch` as:

```json
{
  "attachment_path": "batch_x/upload_y.pdf",
  "display_name": "original.pdf"
}
```

## Batch delivery layout

The worker writes one delivery directory under:

```text
data/outputs/<user>/<workflow>/<job>/batch_delivery/
```

It contains:

```text
batch_summary.json
training_manifest.jsonl
01_<file>.json
02_<file>.json
batch_delivery.zip
```

Only three artifacts are registered for the UI:

- delivery bundle;
- batch summary;
- training manifest.

Raw CSV/XLSX/JSON files remain inside the ZIP so the artifact list stays
readable.

## Training record

Each `training_manifest.jsonl` row contains:

- source file and display name;
- job, trace and status;
- chart family and selected tool;
- curve count and curve labels;
- coordinate space and confidence;
- compact per-curve statistics;
- PDF Figure/panel summary when applicable;
- Rietveld reflection and difference information when applicable;
- compact nested `research_readiness` summary across panels/items
  (`level`, counts by level, issues and next actions);
- extraction file path and deterministic summary.

The manifest is a provenance record, not a replacement for the raw curve CSV,
XLSX and JSON files.

## Research readiness and human review

Chat and Studio share `/assets/mat-ai-research-readiness.js`. When a result
contains `materials-research-readiness/v1`, the page prepends one compact card
showing:

- the aggregate rule-based level
  (`usable_with_limits`, `needs_review`, `trend_only`, `insufficient_input`);
- what the result can support and what it must not be used for;
- next actions and unresolved conflict codes;
- per-panel/per-item readiness for PDF and batch deliveries.

The card explicitly states that the level is deterministic triage, not a
calibrated probability or statistical accuracy. The PDF panel table also gains
a readiness column, and batch result rows show a compact status pill.

If the worker registered review items, a collapsible
`人工复核 · N 项` panel appears below the result. Opening it calls
`GET /v1/reviews/{review_id}` and allows a reviewer to accept, request changes
or reject, with optional notes, through
`POST /v1/reviews/{review_id}/decision`. Decisions are append-safe audit
metadata in the review database and never rewrite extraction artifacts.

When corrections are supplied, the same decision endpoint validates them before
recording the decision and calls `agent.review_revision.materialize_review_corrections`.
The UI can edit:

- x-axis mapping (`linear`/`log10`, explicit ticks or slope/intercept);
- 1-based legend bindings and enabled curves;
- per-curve peak positions/intensities;
- confirmed family and material context;
- reviewer notes.

The result is a new immutable artifact under
`data/reviews/corrected/<review_id>/<revision_id>/`, with the parent SHA-256,
correction SHA-256, corrected artifact ID, `training_record.json` and a line in
`data/reviews/training_manifest.jsonl`. The response shows the new revision ID
and first 12 characters of the SHA-256. Repeating the exact same correction is
idempotent. The original extraction JSON/CSV/XLSX is unchanged.

Readiness levels are intentionally not interchangeable:

- `usable_with_limits` still carries family-specific scientific boundaries;
- `needs_review` can be promoted or rejected only through explicit human review;
- `trend_only` is not queued for automatic human review, because the boundary is
  already deterministic (for example pixel-only x axis);
- `insufficient_input` must not be presented as a valid quantitative result.

## Image routing

The image entry exposes an explicit type selector:

- auto: `detect_image_type`;
- curve/Raman/XPS: MatCurvs curve extraction;
- XRD: XRD curve/peak analysis;
- XRD Rietveld: template-specific Sim/Exp/Difference tracer;
- micrograph: OpenCV grain/particle or fiber analysis.

The user-selected type is converted into an explicit instruction. Automatic
detection remains downstream and degraded results must remain marked.

After extraction, `chart_analyzer` attaches a `family_analysis` profile from
`agent/analyzers/` for XRD, Raman, XPS, EIS, GCD, CV, UV-Vis and SEM/TEM. Each
profile states required inputs, measured metrics, refusals, limitations and
research readiness. The old flat result fields are preserved for compatibility.
Local XRD phase matching is available as the separate
`materials-calc:match_xrd_phases` tool; the current built-in catalog contains
only three real CIFs (`NaCl`, `Si`, alpha-`SiO2`), so results are candidate
evidence rather than comprehensive phase identification.

## Literature

Literature search is local. The default path is BM25; when the local embedding
and reranker models are available, the configured path is:

```text
BM25
+ local Qwen embedding
+ RRF
+ BGE reranker
```

Qwen3-14B is not the corpus. It is the synthesis/planner model used in Chat.
Direct literature search in the Studio returns source snippets, scores and the
actual runtime meta (`retrieval_mode`, dense/reranker status, degradation and
cache hit). Online search is not part of the automatic Chat flow; use
`search_online_literature` explicitly in Tool Lab.

## Tool Lab

`/v1/mcp/registry` exposes all registered tools and JSON input schemas.
The browser dynamically creates forms for all 41 tools.

`/v1/tools/run` creates a durable `tool.run` job. The worker:

1. verifies the tool exists;
2. drops caller-supplied `output_dir`;
3. resolves file arguments only inside the current user uploads or document
   manifests;
4. invokes the registered tool via the normal MCP/in-process transport;
5. stores the structured ToolResultEnvelope.

Write tools remain available, so the UI labels read/write capability from the
registry. Important side-effect operations should use idempotency keys.

## Current boundaries

- PDF full-document jobs now expose stages:
  `pdf_parse -> figure_locate -> curve_extraction -> report -> completed`;
- explicit PDF chart-family requests filter captioned figures and extracted
  panels; `Generic` is not counted as a match for a requested family;
- no-match results return `needs_selection` with available/rejected/skipped
  figure evidence instead of relabeling DOS/GCD/EIS as XRD;
- expected panel counts from the caption are compared with extracted panels and
  `panel_count_mismatch` is surfaced for review;
- Figure and panel workers are configurable in the range 1-4;
- a cross-Figure/panel semaphore caps total curve extraction concurrency at 2;
- OCR, Plottracer and VLM calls pass through a cross-process shared-service
  queue (default one slot per service), with wait/run P50/P95 and timeout-rate
  telemetry exposed on `/metrics` and `/metrics/prometheus`;
- Figure location is reused instead of reparsing the same PDF for every Figure;
- `agent.batch` updates item-level progress before and after each file;
- PDF batch throughput still depends on OCR, VLM latency and Plottracer runtime.
- ZIP processing accepts archives but does not recursively accept nested ZIPs.
- The training manifest references review requirements and should not promote
  degraded curves automatically.
- The readiness badge is rule-based triage; it must not be reported as a
  calibrated probability or benchmark accuracy.
- A structured review correction creates a new immutable revision and training
  record; it never overwrites the parent extraction.
- Official MatCurvs checkpoint gaps remain unchanged.
- The image explanation mode is optional; deterministic data production remains
  the default for batch jobs.
