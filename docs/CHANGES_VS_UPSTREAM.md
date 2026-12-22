# Changes Versus Upstream

All direct edits to the official checkout are indexed in
[`UPSTREAM_PATCHES.md`](UPSTREAM_PATCHES.md), with actual diff files under
`matcurvs_patch/upstream/`.

## Official MatCurvs repository

The official MatCurvs checkout is used unchanged as the runtime reference.
This project does not patch official model code or paper configuration when
computing baseline results.

## Project-specific additions

| Addition | Purpose | Baseline impact |
| --- | --- | --- |
| `matcurvs_patch/lite_engine.py` | Weight-free LAB-XY + OpenCV fallback | Alternative only; not official accuracy |
| `matcurvs_patch/postprocess.py` | Curve filtering, segment merge, confidence | Disabled by default for official outputs |
| Qwen3-VL count cache | Replace weak automatic count with VLM count | `21% -> 94%` count exact match on project test |
| `mcp_servers/matcurvs_tool.py` | MCP wrapper and degraded execution chain | No change to official output schema |
| `matcurvs_patch/plottracer_adapter.py` | PDF/image Plottracer adapter | Converts real points back to pixel points and preserves labels |
| `matcurvs_patch/plottracer_adapter.py::plot_area_reference` | Three-point normalized calibration from detected plot area, with `--remove-grid` only on fallback | Recovers 29/29 skipped panels; hybrid LR0.5 39.81% -> 41.33% |
| `matcurvs_patch/plottracer_adapter.py::axis_yolo_reference` | Official Axis YOLO plot box before local plot-area fallback | Rescue improves from 34.02% before Axis/offset work |
| `plottracer_adapter.py::to_top_left_pixel_points` | Bottom-left Plottracer coordinates to top-left raster indices with validated `(-1,-1)` correction | Validation 38.50% -> 45.75%; Axis rescue 29 reaches 50.06% |
| `mcp_servers/matcurvs_tool.py` Axis rescue order | Plottracer auto-axis -> Axis YOLO normalized -> local plot-area + remove-grid | Runtime now follows the official detector before the local fallback |
| `scripts/audit_synthetic_foreground.py` | Data distribution, render metadata and mask-ink audit | Found marker/dash label leakage and full-figure crop mismatch |
| `matcurvs_patch/embedding_model.py` | Experimental centerline + pixel embedding model | Negative prototype; no validated instance gain |
| `matcurvs_patch/official_pipeline.py` | Official-first stage-3 pipeline with local foreground and PaddleOCR bridge | Official modules attempted before Plottracer; quality-gated fallback |
| `scripts/analyze_extraction_failures.py` | Per-panel badcase attribution | Identifies crossing, same-color and partial-trajectory failures |
| `matcurvs_patch/crossing_repair.py` | Conservative curve-tail reassignment at estimated crossings | Negative hold-subset ablation; not used at runtime |
| `matcurvs_patch/trajectory_repair.py` | Experimental gap filling, spike smoothing and quality scoring | Retained for trajectory ablations |
| `mcp_servers/document_tool.py` | Page retrieval, caption binding, panel split, PDF workflow | Adds an auditable non-official PDF fallback |
| `mcp_servers/materials_calc.py::analyze_curve_file` | Deterministic curve-derived calculations | Tool-level calculation never invents data |
| Vector PDF direct Plottracer route | Single vector panel uses page/PDF box instead of rendered PNG | Preserves real vector geometry and axis coordinates |
| Calibration confidence | Tick monotonicity, count and fit residual produce auditable confidence | Low-confidence calibration enters review |
| Adaptive grid removal | Interior rule detection decides `--remove-grid` | Avoids deleting full-width spectra on clean plots |
| Peak fitting | Gaussian/Lorentzian/Pseudo-Voigt local fits | Adds fitted FWHM, area and R²; Scherrer records FWHM source |
| `matcurvs_patch/curve_count_cv.py` | Independent legend-key, long-span trace and hue-cluster K estimate | CV fallback/audit; does not override reliable VLM K |
| Count policies | `interactive`, `lr`, `exact`, `analysis` separate latency, LR and clean-export objectives | `lr` uses Qwen3+CV; `exact` uses dual-VLM conservative consensus |
| `matcurvs_patch/curve_tracer.py` | Graph/KMeans adaptive curve separation | LR0.5 hold improves from 26.67% to 30.74% standalone and hybrid to 39.81% |
| `scripts/mine_l2_pseudolabels.py` | L2 pixel pseudo-label mining with A/B/C gates | 22 A / 10 B accepted in 32-panel pilot |
| `matcurvs_patch/centerline_model.py` | Experimental centerline head | Negative E2/E2c ablations; not used at runtime |
| `scripts/generate_matplot_synthetic.py` | Paper-style charts, corrected axes crop and exact per-line style masks | Legacy and corrected A/B datasets retained |
| `scripts/build_subfigure_yolo_weak_dataset.py` | PDF+axis-YOLO weak panel boxes | 266 pages / 434 boxes for YOLO bootstrap |
| `scripts/preannotate_subfigure_boxes.py` | Qwen3-VL semantic accept/review for weak panel boxes | Produces YOLO prelabels without unconstrained VLM box generation |
| `scripts/train_l1_foreground.py::PersistedSyntheticDataset` | Consume image+polyline pairs or exact per-curve masks | Preserves marker-only/dash gaps during training |
| `scripts/train_official_foreground_adapted.py` | Official foreground engine with public L1 split | Reproducible adapted baseline; blocked by missing base weights |
| `mcp_servers/matcurvs_tool.py::classify_chart_panel` | Local chart/taxonomy classification | Qwen3/Qwen2.5 selectable |
| `mcp_servers/matcurvs_tool.py` count/quality controls | Qwen2.5 primary, Qwen3 verifier, conservative K consensus, SHA-keyed cache, no default K=4 | Automatic-K exact 85.56%; actual extraction LR0.5 47.89% |
| `mcp_servers/document_tool.py::extract_pdf_document_docling` | Docling native PDF fallback | Text, page provenance and picture boxes |
| `mcp_servers/materials_calc.py::validate_units/validate_charge/validate_recipe_record` | Pint/pymatgen deterministic domain checks | Rejects invalid dimensions, charge balance and implausible recipes |
| `mcp_servers/eln.py` | SQLite structured ELN and approval MCP | Records sample/experiment/measurement/artifact provenance |
| `agent/job_store.py` | Idempotent durable job state machine | Queued/running/review/terminal states with checkpoint and audit events |
| `agent/api.py` / `agent/worker.py` | FastAPI and durable worker | End-to-end job submission, claim and result retrieval |
| `agent/semantic_retrieval.py` | Qwen3 dense retrieval and BGE reranking | Adds dense+RRF+rerank to BM25 |
| `scripts/build_document_batch_manifest.py` | Mixed-document batch triage | Hashes, parses, deduplicates and routes PDF/Office/image files |
| `scripts/ingest_document_batch.py` | Batch text extraction | Added 230 Mn papers to the retrieval corpus |

## Compatibility fixes

- Official foreground checkpoint-history validation now assigns the normalized
  CSV-string row back to `current_row` and every history row. Previously both
  calls discarded the return value, so reloaded NaN-bearing checkpoints could
  never satisfy equality.
- Official foreground training now uses CUDA GradScaler and gradient clipping
  to prevent fp16 overflow/NaN after warm-start initialization.
- `postprocess.py` now recognizes official `pixel_points` and `real_points`.
- `postprocess.py` preserves real-coordinate points during segment merge.
- Default monotonicity rejection was disabled so EIS/CV loops are retained.
- Postprocessing is disabled by default for the official pipeline.
- MatCurvs subprocesses prepend the official repository `src/` to
  `PYTHONPATH`, allowing `matdeplot` imports.
- The runtime model directory points to the expanded data disk
  (`/root/autodl-tmp/local-llama/models`); the old system-disk path was stale
  after the checkpoint move.
- `materials_calc` and `matcurvs_tool` now enter MCP stdio mode when launched
  with `python -m`.
- When the released foreground checkpoint is absent, the MCP skips a
  `run_chart.py` attempt that is certain to fail and goes directly to labelled
  alternatives.
- Plottracer CSV coordinate columns are discovered from their axis-title
  headers instead of assuming columns literally named `x` and `y`. This fixes
  successful traces being reported as zero usable curves.
- If Plottracer reports “found only N of M curves”, the adapter retries with
  `-n N`, preserves the N calibrated curves, and marks the result `partial`
  instead of discarding the entire panel.
- MCP extraction results now include full `pixel_points` and `real_points`
  instead of only bounding-box statistics. This is required for downstream
  peak, peak-ratio, Scherrer, and EIS calculations.
- Axis calibration uses the official axis YOLO and official calibration code,
  with a RapidOCR/PP-OCR ONNX adapter running in the isolated Plottracer
  environment. This avoids installing PaddlePaddle into the training venv.
- Extracted curves distinguish `real`, `x_real_y_pixel`, and `pixel`
  coordinate spaces. Material calculations reject incomplete coordinates
  where the requested physical quantity requires both axes.
- Automatic Qwen-VL curve counts are explicitly unconfirmed. Overlapping-cycle
  panels can be undercounted, so auto-K output enters the review queue even
  when extraction and calibration succeed.
- Fitted-spectrum prompts now exclude deconvolution sub-peaks and baselines
  unless they are separately represented in a legend.
- Count failures abstain instead of silently falling back to four curves.
- Plottracer candidates must pass a conservative count/point/coverage quality
  gate before suppressing Axis YOLO fallback.
- Compound figures use released axis YOLO as a plot-panel locator before the
  whitespace fallback; Figure 8 is detected as three panels at confidence
  0.792/0.926/0.919.
- Graph trajectory tracing is selected only when K>=3 and connected components
  recover at least 75% of expected instances; KMeans remains the fallback.
- Plottracer raster pixel coordinates are converted from bottom-left to
  top-left indices before image-ink and mask checks. Raster evaluation uses
  the validation-selected `(-1,-1)` index correction; calibrated physical
  coordinates are not shifted.
- Real coordinates now require at least three monotonic numeric ticks,
  calibration confidence at least 0.60 and no synthetic tick fallback.
- CSV/XLSX separate pixel, normalized and physical coordinates. Normalized
  Plottracer reference points can no longer populate physical `x/y` columns.
- PaddleOCR isolation was repaired by matching PaddlePaddle 3.2.1 with
  PaddleOCR/PaddleX 3.8.0 and avoiding unrelated pipeline imports.
- Axis OCR now uses the downloaded `PP-OCRv5_server` detector/recognizer in the
  isolated Paddle environment. On validation20, x-axis strict coverage rose
  from 12/20 (PP-OCRv6 medium) to 17/20, and x normalised MAE fell from 0.0368
  to 0.0029.
- The Plottracer fallback now keeps its recovered pixel trajectory but runs the
  official Axis YOLO + PaddleOCR calibration on that trajectory before
  returning it to the Agent. PaddleOCR and RapidOCR are compared by strict
  x/y reliability and calibration confidence. A real MCP smoke on
  `6808626c..._2` returned `coordinate_space=real`, x confidence 0.8867 and
  y confidence 0.9170 instead of `normalized_manual`.
- A robust monotonic tick-consensus filter now runs between official OCR tick
  extraction and official linear/log fitting. It rejects chart annotations and
  labels from the other axis that enter the broad official ROI, while retaining
  the official axis detector, calibration fit and strict reliability gate.
  With PP-OCRv5 server, x-axis coverage reaches 20/20 and all three L1
  validation panels that expose numeric y labels reach complete `real`
  coordinates.
- Axis-only audit and calibration imports no longer require the unrelated
  OpenAI-backed full pipeline. The full `matdeplot.pipeline` is imported lazily
  only when `run_official_hybrid` actually runs.
- Added a leakage-safe L2 readiness audit. Excluding the project-test paper
  closure (258 panels), L1 hold closure (22) and L1 validation closure (12)
  leaves 3,525 panels / 7,414 curve summaries across 2,224 papers. The local L2
  release contains only curve range summaries, not full points or masks, so
  the safe pool is eligible for count/classification weak supervision and
  pseudo-label mining, not direct pixel/instance/centerline training.
- Added an optional MinerU 4.4.5 parser in an isolated environment and MCP
  backend. It produces richer Markdown text but no picture boxes and is slower
  than PyMuPDF, so PyMuPDF remains the chart-figure default.
- L2 pseudo-label mining now supports the current foreground model in addition
  to Plottracer and accepts a leakage-safe paper-disjoint candidate manifest.
  On 200 safe panels the foreground miner produced 128 A / 69 B / 3 C, versus
  3 A / 1 B / 96 C for Plottracer.
- The full leakage-safe foreground expansion produced 2,015 A / 1,368 B /
  115 C across 3,498 panels. A plot-crop-corrected one-epoch run using all
  1,706 safe-train A panels reached 21.67% instance LR0.5, while union IoU
  fell from 0.4749 to 0.4716. The L2 checkpoint remains experimental and
  production is unchanged. The three-epoch run peaked at the same 21.67%
  instance LR0.5 and 0.4727 union IoU, then regressed; neither metric beat the
  L1-only control.
- Subfigure YOLO11x remains unpromoted. The official checkpoint is unavailable;
  the one-epoch weak-label smoke reached mAP50 0.00044, and longer 960/640 AMP
  and 640 FP32 attempts hit CUDA device-side assertions. Caption + Axis-YOLO
  routing therefore remains the production panel route.
- Plottracer fallback no longer applies `--remove-grid` after a successful
  Axis YOLO detection. The same-condition hold test showed 38.68% rescue
  LR0.5 without grid removal versus 36.03% with it.
- Candidate-router prediction now selects the probability of each candidate.
  The previous implementation read only row zero from `predict_proba`, forcing
  every panel to the first candidate.
- Panel routers map training Plottracer and runtime Axis YOLO to a shared
  `baseline` role. Without this mapping, the router cannot transfer from
  validation to rescue.
- L2 panels without readable ticks use axis-YOLO plot boxes and three
  normalized manual reference points, producing pixel-only labels explicitly
  marked as non-physical coordinates.

Detailed experiment:

```text
docs/LR05_PUSH_TO_OFFICIAL.md
eval/l1_hybrid_axis_yolo_pixel_offset_hold90_v3.json
```

## Agent workflow additions

```text
extract_pdf_document
-> search_pdf_document
-> find_pdf_figures
-> extract_pdf_figure_curves
-> analyze_curve_file
```

`process_pdf_chart_workflow` wraps this chain and records page hits, caption,
panel IDs, count source, extraction source, calibration state, per-panel result
files, and a review queue.

## External chart-model A/B infrastructure

| Component | Change | Reason |
| --- | --- | --- |
| `scripts/evaluate_panel_zero_shot.py` | Fixed L1 panel-detector benchmark | Measure false splitting and misses on known single panels |
| `scripts/evaluate_legend_mask_ab.py` | Plottracer legend-mask A/B | Exclude same-color legend strokes without changing count |
| Plottracer adapter | Forward native `--mask` boxes | Use the upstream exclusion mechanism instead of deleting pixels |
| Plottracer marker mode | Forward explicit `-m x,y` hints | Legends that contain real marker keys can anchor series identity |
| QA runner | Execute MatCurvs-Reasoning JSONL and score by task/family/level | Turn digitized real curves into an auditable numerical-reasoning evaluation |
| Curve QA tasks | Add y-at-x, range argmax, FWHM, Raman, stacked offset and EIS tasks | Cover the deterministic task taxonomy used by MatCurvs-Reasoning |
| L2 QA calibration | Axis/OCR mapping plus metadata range identity matching | Prevent pseudo-label order from being mistaken for `Line_1/2/3` identity |
| Repair routing | Attach primary/fallback repairs to each failure class | Make attribution actionable without re-running every module |
| Mutual DP | Coordinate-descent K-track occupancy optimization | Benchmark joint exclusivity while allowing shared crossings |
| Source-shape audit | Normalize and fingerprint real/gated curve geometries | Prevent synthetic scaling from multiplying duplicate geometry |
| Mn expansion batch | Ten new PDFs -> 10 A_union panels / 37 curves | Increase independent real source shapes before more synthesis |
| Teacher consensus | Count agreement plus Hungarian IoU across independent teachers | Avoid accepting count-only or self-agreement pseudo labels |
| Correction validator | Validate VLM edits and optional SAM2 masks before review | Keep generated corrections auditable and gated |
| SAM2 refinement | Prompted local mask candidate with identity-overlap gates | Measure whether local refinement preserves curve identity |

Open-source panel detector results are benchmark evidence only:

- FigPanel YOLOv12 returns one near-full-image frame, not composite subpanels.
- MedPMC YOLOv10 splits the known composite example correctly, but false-splits
  45% and misses 40% of single L1 validation panels.

Neither model is used by the production panel router.

Plottracer now consumes Legend YOLO boxes on raster images. The seven legend
development panels improved from 34.52% to 48.81% LR0.5 with no measured
regressions. Vector/PDF calls remain on Plottracer's own plot routing because
its native mask option requires a raster coordinate system.

Deterministic QA runner support is documented in
`docs/QA_AND_TRAJECTORY_CLOSED_LOOP.md`. The manual rigorous set executes
187/188 questions with 76.06% tolerance accuracy. `y_at_x` and range argmax
are exact at 49/49. FWHM exposes a real representation gap between the source
curve used to create QA truth and the released finite L1 polyline.

The Plottracer adapter accepts explicit marker hints, but automatic CV
proposals from Legend YOLO boxes remain disabled. Legend boxes often contain
colored text or arrows rather than marker keys; a false marker forces
Plottracer into an invalid marker mode.

False marker hints now trigger an automatic retry without `-m`, so a bad
automatic hint cannot block extraction. L2 QA calibration also rejects curve
identity matches whose metadata-range error is excessive.

Source diversity audit results and the new Mn expansion batch are documented
in `docs/SOURCE_EXPANSION_STATUS.md`. The training-eligible source pool now has
733 unique normalized shapes, but remains below the 2,000-5,000 prerequisite
for large-scale synthetic expansion.

An independent foreground/LineFormer teacher pilot produced 4 A-consensus
panels, 5 count-only B panels and 1 C panel from 10 candidates. The 0.45 curve
IoU gate rejected five cases where curve counts agreed but trajectories did
not.

Teacher export now uses globally unique `paper_sha__panel_id` keys. After
fixing panel-key collisions, Mn batch 1 produced 0/10 A-consensus panels while
batch 2 produced 6/20 (11 curves). This instability is retained as evidence
that the current two-teacher policy is not ready for bulk relabeling.

SAM2.1 Hiera-Tiny is installed. Its first smoke produced high ink support but
only 0.4258 IoU with the original curve and 0.5802 overlap with other curves;
the validator rejected it. SAM2 is therefore restricted to prompted local
repair candidates with mandatory identity checks.

FTimg benchmark-only support adds a strict checkpoint key adapter. The public
checkpoint mixes old and new SegFormer state-dict names; loading it unchanged
reports 364 missing and 364 unexpected keys. With strict adaptation it reaches
14.33% natural-count LR0.5 and 6.83% forced-K LR0.5 on validation20, below the
current production alternative. It is not promoted.

LineFormer is retained as a benchmark-only rescue candidate. The available
public checkpoint is battery-finetuned, not the original repository weight.
It reaches 34.92% LR0.5 standalone versus Plottracer's 45.75%, but rescues two
dense five-curve panels that Plottracer misses. The oracle combination reaches
50.75%; automatic routing has not yet met the promotion gate.

## Reproduction boundary

The following official checkpoints are unavailable:

- `mask2foremer_q12_d3_h256_best.pt`
- `subfigure_yolo11x_best.pt`

Results produced without them are explicitly labelled `matcurvs_lite`,
`OpenCV`, or another alternative. They must not be presented as a reproduction
of the paper's checkpoint-based result.

## Centerline/LR branch changes

Added on top of the upstream MatCurvs repository:

| Component | Change | Reason |
| --- | --- | --- |
| Centerline model | Independent full-resolution FPN decoder | Previous branch emitted roughly half-resolution logits |
| Centerline loss | Distance-weighted BCE + Dice + soft distance | Suppress paths that run through text/background |
| Centerline target | 2 px polyline heatmap | Match visible stroke width while retaining a thin evaluation path |
| Evaluation | Tolerant F1, strict skeleton F1, symmetric Chamfer | Separate model quality from line-thickness mismatch |
| Trajectory | Centerline pixels + embedding/LAB/spatial KMeans | LR is limited by instance assignment, not union coverage |
| Trajectory repair | Ordered-x interpolation and isolated-spike removal | Recover fragmented paths without changing curve count |
| Data | All 5,900 approved synthetic charts rather than a 500-image subset | Remove the previous partial-data bottleneck |
| Mn gate | Path jump, abrupt-jump and path-length checks | Reject traces connected to text, arrows and guide lines |
| L2 | Training disabled | The 100-panel test set is fully contained in L2 |

New scripts:

```text
scripts/audit_centerline_training_data.py
scripts/evaluate_centerline_tracer.py
scripts/regrade_mn_manifest.py
matcurvs_patch/centerline_tracer.py
```

New Agent operations:

```text
model.centerline.train
model.centerline.evaluate
model.instance.review_queue.build
model.instance.auxiliary.train
model.candidate.router.train
```

Instance correction additions:

- per-curve instance masks with explicit overlap-ignore masks;
- 50-panel active correction queue with colored crossing previews;
- staged centerline/query auxiliary training;
- label-free candidate router with promotion gate;
- router and correction task schemas registered as durable Agent jobs.

The production checkpoint remains unchanged until validation and locked-hold
gates pass.

## 700-shape training optimization

Added after reaching 733 audited source shapes:

| Component | Change | Reason |
| --- | --- | --- |
| Synthetic generator | Repeatable `--extra-pseudo-manifest` source input | Render new Mn geometry without treating A_union curves as instance truth |
| Shape normalization | Panel-level x/y normalization and normalized fingerprints | Combine L1 and pseudo geometry without mixing physical units |
| Per-sample RNG | Replace collision-prone integer mixing with SHA-256 derivation | Prevent every synthetic filename from containing the same image |
| Manifest report | Record L1, Mn and per-manifest source counts | Make synthetic provenance auditable |
| Instance checkpoint selection | Rank `LR -> coverage -> centerline F1 -> purity` | Prevent a pure-but-sparse cluster solution from winning on an LR tie |
| Centerline evaluator | Aggregate optional metrics without assuming `trace_error` exists | Fix a real `KeyError` during validation sweeps |

The full experiment and promotion decisions are in
`docs/TRAINING_OPTIMIZATION_700.md`. Corrected mixed-source exact synthetic
training produced the current best instance/centerline candidate at 34.19%
hold89 LR0.5, up from 31.84%. It is not connected to the production router yet.
The production foreground and hybrid checkpoints remain unchanged.

## Instance router integration attempt

| Component | Change |
| --- | --- |
| Plottracer evaluator | Optional stored pixel trajectories and intrinsic path-quality features |
| Instance evaluation | Per-panel inference-visible foreground/centerline/embedding features |
| Candidate router | Plottracer-vs-instance decision tree with paper-grouped CV |
| Safety guard | Avoid switches with broad Plottracer coverage and weak instance ink |

Validation panel LR0.5 improved from 45.75% to 54.75%, but the locked hold
remained 48.17% panel / 53.69% curve-weighted. The promotion gate failed and
the production route was not changed. See
`docs/INSTANCE_ROUTER_INTEGRATION.md`.

## Overlay ink-support router

Added blind candidate overlays, local VLM judging scripts and a deterministic
ink-support router. The local VLM pilots showed strong candidate-order bias
and were not promoted. The deterministic score:

```text
overlay_ink_precision^2 * overlay_ink_recall
```

passed the locked promotion gate:

```text
panel LR0.5:          48.17% -> 49.28%
curve-weighted LR0.5: 53.69% -> 54.19%
LR0.7:                unchanged
```

The policy has passed the runtime integration gate. See
`docs/VLM_AND_INK_ROUTER.md`.

Runtime wiring is now complete in `matcurvs_patch/ink_router.py`,
`precision_engine.extract_query_embedding` and the MatCurvs fallback path. The
router runs on the same plot box as the baseline, rejects count mismatches,
falls back on any instance error, and re-runs the coordinate calibration gate
before returning curves.

## Natural-language image routing fixes

Three runtime bugs discovered with an uploaded Al 2p spectrum were fixed:

| Component | Change | Impact |
| --- | --- | --- |
| `mcp_servers/materials_calc.py::detect_image_type` | Added coordinate-frame and line-chart detection | Spectra are routed to MatCurvs instead of micrograph statistics |
| `agent/core.py::_detect_image_request` | Accept hyphenated upload directories and explicit attachment paths | `web-chat-user/...` no longer gets truncated to a nonexistent relative path |
| `mcp_servers/matcurvs_tool.py::_cached_curve_count` | Read the CSV cache rather than decoding the JPG as UTF-8 | Automatic-K extraction no longer fails in 0.5 seconds with `UnicodeDecodeError` |
| `agent/core.py` successful image route | Stop ReAct planning after a valid deterministic image result | Prevents duplicate `analyze_image` and irrelevant literature calls |
| `agent/core.py::_image_evidence_answer` | Preserve `x_real_y_pixel` and calibration confidence | Answers no longer incorrectly claim every extracted image is pixel-only |

Regression case:

```text
535x363 Al 2p line chart
detect_image_type -> line_chart
extract_curves -> Plottracer
n_curves=3
coordinate_space=x_real_y_pixel
calibration_confidence=0.5529
```

Tests: `33 passed`.

## PDF figure gate and attachment UX

Observed on a 3.2MB Zn/Sc/Mn/Co/Ni/Cu-BHT paper:

- generic `pdf提取曲线` previously selected Figure 2, a top/side structural
  illustration, and sent four non-chart panels through MatCurvs;
- old Figure 2 text from conversation history was incorrectly parsed as the
  current figure label;
- the browser showed no original filename or PDF preview.

Fixes:

| Component | Change |
| --- | --- |
| `mcp_servers/document_tool.py::_non_chart_caption_reason` | Reject explicit structure/schematic/process captions before panel splitting |
| PDF figure selection | Never execute MatCurvs for a selected figure with zero accepted line panels |
| `agent/core.py::_current_request_text` | Parse figure/page/task only from the current question, not conversation history |
| `/chat` attachment bubble | Show original name, size, image preview or embedded PDF viewer |
| `/v1/uploads` | Return `original_filename` alongside the generated storage filename |

Measured after the fix:

```text
generic PDF scan and candidate selection: 9.7 seconds
explicit Figure 3 with two chart panels: about 188 seconds first run
single Plottracer panel: about 150 seconds
```

The 188-second case is now real chart work rather than four false-positive
structure panels. Tests: `35 passed`.

### P06_Wang antisite migration figure

The P06_Wang review contains:

```text
Figure 2. Li+ transport trajectory in various antisite structures ...
```

All six panels are crystal structures and migration paths. Hough line
detection previously accepted one lattice drawing as a line chart. Caption
gating now recognizes:

```text
antisite structure(s)
transport trajectory
migration pathway
diffusion pathway
schematic drawing
flow chart
illustration of
```

Mixed chart/schematic captions remain eligible when they also contain
explicit chart phrases such as `as a function of`, `curve`,
`voltage profile`, `energy profile` or `diffusivity`.

Verified P06_Wang scan:

```text
Figure 2 excluded
eligible Figure 3: 1 line panel
eligible Figure 5: 4 line panels
runtime: 10.1 seconds
```

## Si 2p coordinate and export contract

The uploaded XPS panel has a real descending binding-energy x-axis and no
numeric y-axis. The previous implementation exposed Plottracer's internal
`-pixel_y` as if it were a physical y coordinate.

Fixes:

| Component | Change |
| --- | --- |
| `matcurvs_tool._summarize_curve_list` | For `x_real_y_pixel`, pair mapped x with positive raster y |
| `matcurvs_tool._image_semantics` | RapidOCR extracts technique, orbital, axis titles and legend labels |
| `matcurvs_tool._write_curve_exports` | Emit JSON, one CSV/XLSX per curve, with explicit pixel and real columns |
| `agent.trace_store` | Large payload truncation remains valid JSON; legacy invalid traces are readable |
| `agent.worker._output_candidates` | Register `*_file` and `*_files` outputs from absolute resolved paths |
| `/chat` | Render downloadable CSV/XLSX/JSON artifact buttons |

Verified semantic output:

```text
technique: XPS Si 2p
labels: Si 2p, nano-Si, Si/C
x: 93.19..105.9 eV
y: positive pixel coordinates
```

Additional coordinate clarification:

- `x_real_y_pixel` no longer populates `real_points` with a mixed pair.
  Mapped x and raster y are stored under `x_real_y_pixel_points`;
  `real_points` is reserved for fully calibrated x/y.
- Calibration exposes `x_tick_range`, separating line extent from labeled
  ticks.
- Stage timings cover Plottracer, calibration, semantic OCR and export.

Measured Si 2p single-image profile:

```text
Plottracer:   15.731s
Calibration:  13.233s
Semantic OCR:  2.662s
Export:        0.119s
Pipeline:     38.542s
```

The official foreground checkpoint is not published. The active route is an
alternative/degraded pipeline, not a full official checkpoint reproduction.

## Cached extraction and compact delivery

- Added image-SHA caches for curve count, axis calibration and semantic OCR.
- Repeated Si 2p extraction dropped from 46.3 seconds to roughly 20–25
  seconds; calibration and semantic OCR both hit cache.
- Job responses retain curve statistics but not full point arrays.
- The web client polls without result JSON and downloads the compact result
  once at completion.
- Full curve points remain in JSON/CSV/XLSX artifacts.

Tests: `41 passed`.

### XPS peak-first answer

For stacked XPS plots the semantic OCR now extracts legend labels in visual
order and maps them to curves by vertical position. A dedicated peak analysis
smooths `-pixel_y`, normalizes each curve independently to 0–1 and reports
binding-energy peaks instead of dumping whole-curve pixel ranges.

Verified Si 2p result:

```text
nano-Si: 99.008 eV main, 102.936 eV shoulder
Si/C:    99.525 eV main, 103.177 eV shoulder
```

The answer omits absolute y intensity because the source y-axis has no numeric
ticks. Full x_real/y_pixel points remain in JSON/CSV/XLSX artifacts. Tests:
`42 passed`.

### Al 2p legend grouping and trajectory cache

- Adjacent right-side OCR labels are grouped into multi-line series names.
- OCR braces are cleaned from formulas (`Al2}O{3}` -> `Al2O3`).
- Low-prominence edge noise is filtered from XPS peak lists.
- Exact image/K/checkpoint/configuration matches can reuse the final
  trajectory and exported files.

Verified generic prompt:

```text
分析一下这个图

XPS Al 2p
LIA: 75.4 eV
Delithiated LIA: 75.487 eV
Al2O3: 73.967 eV
```

Measured first run: 43.0s. Exact trajectory-cache hit: 2.04s.

### Automatic PDF figure selection

`process_pdf_chart_workflow` now ranks eligible line-chart figures using:

- query/caption term overlap;
- BM25 page relevance;
- explicit chart-intent phrases;
- line-panel extraction cost.

The highest-ranked figure is processed automatically when the user does not
specify a figure label. The result includes PDF metadata, selection score,
selection evidence, alternatives and the selected caption.

P06_Wang validation:

```text
selected Figure 3, page 4, score 3.0
alternative Figure 5, page 7
3 curves extracted
runtime 48.6s
```

Tests: `44 passed`.

### ChartAnalyzer and QuestionPlanner

Added `agent/chart_analyzer.py` with:

- family inference for XPS, Raman, XRD, EIS, CV, GCD, Cycling and UV-Vis;
- XRD d-spacing;
- EIS high-frequency intercept;
- electrochemistry extrema/range metrics;
- deterministic `y_at_x`, FWHM, peaks, amplitude, argmax, EIS intercept and
  Raman ID/IG planning.

For `x_real_y_pixel`, `y_at_x` reports positive pixel-y and per-curve relative
intensity separately. The web console renders family-specific peak or metric
panels. Tests: `47 passed`.

### Raman survey support and structured peak table

- Technique inference recognizes `Raman Shift` / `cm^-1`.
- Peak coordinates use generic `peak_position` and `peak_unit`; XPS-specific
  fields are only added for XPS.
- Raman uses a longer smoothing window and a separate significance threshold.
- All significant peaks are retained, not only two shoulders.
- `/chat` renders a compact peak table with series, main peak, additional
  peaks and relative intensity.

Verified VS4 Raman result:

```text
Urchin: 283.703, 399.939, 684.072, 988.868 cm^-1
Octopus: 283.703, 402.522, 516.175, 681.488, 986.285 cm^-1
Flower: 283.703, 402.522, 678.905, 988.868 cm^-1
```

Tests: `43 passed`.

### Automatic PDF panel continuation

After PDF figure selection and curve extraction, each panel now continues into
ChartAnalyzer. Figure 3 voltage profiles are classified as GCD using the
caption, then analyzed for x/y ranges and extrema.

Legend grouping now merges only true text continuation lines. Unit-bearing
labels such as `2.5 nm`, `30nm` and `100 nm` remain separate, while
`Delithiated` + `LIA` can still merge. Calibration failures report tick counts
and explicitly block physical calculations.

PDF image delivery now saves the selected Figure, panel images, curve overlay
images, workflow summary and a ZIP bundle. `data/documents` is an allowed
artifact root for chat/PDF jobs, and image artifacts receive UI thumbnails.

Tests: `51 passed`.

### Top legends and Raman D/G template

- Legend detection uses right-side labels when present, otherwise top legends.
- OCR chemical subscripts are normalized before line-continuation grouping.
- Raman results include D peak, G peak and ID/IG.
- Missing D/G local maxima are recovered from the corresponding Raman band.
- The web analysis card includes a Raman-specific metric line.

Tests: `52 passed`.

### Chart-first conversation layout

- Structured analysis cards are inserted before the assistant text node.
- XPS/Raman/XRD text no longer duplicates all peak rows.
- Raman D/G is suppressed when the x-axis ends below the D/G bands.
- Missing D/G locals are labeled as band maxima rather than strict peaks.

Tests: `53 passed`.

### Compact PDF presentation

- The main answer now keeps only document metadata, selected figure, caption
  summary and a coordinate-quality conclusion.
- Long captions and per-curve technical metrics moved into collapsible HTML.
- Panel cards include a plain-language quality state.
- Artifact buttons use filenames, and image artifacts render thumbnails.

