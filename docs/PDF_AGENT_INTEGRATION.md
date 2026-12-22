# PDF Chart Extraction and Agent Integration

## Two PDF jobs

The project needs two independent PDF products:

1. Text knowledge for RAG and citations.
2. Figure panels and numeric curve data for quantitative reasoning.

They should share a document ID and page/figure provenance, but remain separate
artifacts.

```text
document_id/
├── source.pdf
├── text/
│   ├── document.md
│   └── document.json
├── figures/
├── panels/
├── curves/
└── manifest.json
```

## Existing assets

### Previous PDF RAG path

- `scripts/pdf_to_text.py`
- `scripts/extract_knowledge.py`
- `scripts/build_index.py`
- `mcp_servers/literature.py`

This path answers literature questions and returns source chunks. It does not
extract curves.

### MatCurvs official PDF path

- `scripts/run_document.py`
- `src/matdeplot/document_pipeline.py`

The code implements:

```text
PDF -> MinerU -> subfigure YOLO -> Qwen-VL classification
-> single-chart extraction -> optional judge -> manifest
```

It cannot currently run end-to-end because MinerU is not installed,
`subfigure_yolo11x_best.pt` is missing, and the official foreground checkpoint
is missing.

## Implemented agent tools

```text
extract_pdf_document(pdf_path) -> page text + embedded images + provenance
search_pdf_document(document_json, query) -> ranked pages and snippets
find_pdf_figures(pdf_path, page, query) -> captioned figures + panels
extract_pdf_figure_curves(pdf_path, figure_label, page, K) -> curve points
process_pdf_chart_workflow(pdf_path, query, material_task) -> full chain
count_chart_curves(image_path, model) -> local Qwen-VL curve count
analyze_curve_file(curve_file, task) -> peaks, ratio, Scherrer, EIS
```

The Agent should select panels and tasks; it should not perform pixel work
inside the language model.

The single-call workflow is:

```text
PDF text/images
-> BM25 page retrieval
-> caption-to-figure binding
-> compound-figure panel split
-> OpenCV chart routing
-> Qwen-VL K
-> official stage-3 hybrid with local foreground (quality-gated)
-> Plottracer fallback
-> matcurvs_lite recovery
-> calibrated or pixel-only curve JSON
-> deterministic material calculation
-> review queue for degraded/calibration-missing outputs
```

Every result retains `page`, `caption`, `figure_label`, `panel_id`,
`status`, `source`, `count_source`, `result_file`, and calibration state.
`process_pdf_chart_workflow` writes `review_queue.json` whenever extraction is
degraded or only pixel coordinates are available.

## Verified local PDF example

Input:

```text
Surface Acidity as Descriptor of Catalytic Activity for OER in Li-O2 Battery.pdf
query = XRD patterns
```

Observed flow:

```text
page retrieval -> page 6
caption binding -> Figure 6, Co3O4/CoO XRD patterns
figure split -> 1 line-chart panel
Qwen K explicit = 2 for this diagnostic run
Plottracer -> failed because the embedded crop has no numeric axes
matcurvs_lite -> 2 curves, about 800 points per curve
curve analysis -> 10 pixel-domain candidate peaks
status -> degraded
review_required -> true
```

This proves the orchestration and evidence chain. It does not prove that the
peak positions are calibrated 2-theta values because this particular embedded
XRD image omits numeric x-axis labels. A material calculation that requires
physical units remains blocked until axis OCR produces real-coordinate curves.

A separate Figure 8 panel contains complete numeric axes. Official axis YOLO
plus RapidOCR (PP-OCR ONNX) recovered:

```text
x: 0, 200, 400, 600, 800, 1000
y: 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0
```

Both linear mappings were accepted, and extracted curves were marked
`coordinate_space=real`. If only the x-axis is readable, the system uses
`x_real_y_pixel`; it does not claim a physical y quantity.

Each extracted panel is also written as CSV and XLSX. Partial Plottracer
results are retained with expected/recovered counts and marked for review.
Automatic Qwen-VL K is treated as unconfirmed: highly overlapping cycles can
be undercounted, so Agent-generated auto-K outputs always enter the review
queue even when their coordinates are valid.

Run the demonstration with:

```bash
/root/autodl-tmp/local-llama/venv/bin/python scripts/pdf_chart_workflow_demo.py \
  --pdf 'data/papers/Surface Acidity as Descriptor of Catalytic Activity for Oxygen Evolution Reaction in Li–O₂ Battery.pdf' \
  --query 'XRD patterns' --curve-count 2 --material-task peaks
```

## PDF backends

### Official/high-fidelity backend

Use MinerU and the official subfigure YOLO checkpoint when available.

### Local fallback backend

Use available document parsers in this order:

1. Docling or MinerU for layout and figure extraction;
2. PyMuPDF for embedded images and text;
3. Qwen3-VL or dots.mocr for panel classification/grounding;
4. Plottracer for vector PDF/SVG figures when possible;
5. matcurvs_lite/OpenCV only when the stronger paths fail.

The fallback output must be marked `degraded` and include the active backend.

## Vector PDFs

For vector PDF/SVG charts, avoid rasterizing immediately. PDF path coordinates
often retain the actual plotted lines and are more accurate than a screenshot.
Plottracer can read PDF and SVG directly. This is a high-priority alternative
for scientific papers.

## Single-chart chain

### Official target

```text
axis YOLO -> legend YOLO -> Mask2Former -> count -> KMeans
-> skeleton -> PaddleOCR -> coordinates -> JSON/XLSX
```

### Current alternative

```text
Qwen2.5-VL or Qwen3-VL count
-> Plottracer if usable
-> matcurvs_lite fallback
-> pixel-only/degraded output if calibration is unavailable
```

The current alternative is valid for agent recovery but is not an official
checkpoint reproduction.

## Count model comparison

Same 100 test panels and same prompt:

| Model | Exact count | MAE | Latency | Model VRAM |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-7B | 96.0% | 0.04 | 0.220 s | 15.79 GiB |
| Qwen3-VL-4B | 94.0% | 0.14 | 0.131 s | 8.32 GiB |

Use Qwen2.5-VL when accuracy and official compatibility matter. Use Qwen3-VL
when latency/VRAM matter. Disagreement should trigger abstention or a second
visual check.

## Proposed lite replacements

| Method | Role |
| --- | --- |
| Plottracer | Preferred deterministic fallback and pseudo-label generator |
| ChartParser | Chart-specific learned baseline |
| SegFormer/U-Net | Fast custom foreground training baseline |
| SAM2 | Prompted refinement for overlaps and broken curves |
| PP-Chart2Table/DePlot | Semantic/table fallback for counts, not pixel paths |
| Vector PDF/SVG paths | Preferred source for born-digital figures |

## L1 training structure

Each sample should contain:

- original panel image;
- cropped valid plot region;
- union binary foreground mask;
- per-curve instance masks;
- curve pixel points;
- curve real-coordinate points;
- axis geometry and scale type;
- article ID and panel ID;
- source family.

The first released objective trains only the union mask. Instance masks are
retained for a later instance-aware experiment.

## Risks of training on L1 only

- Only 114 calibration panels and 85 articles are available for fitting.
- Only 252 curves are available before augmentation.
- Polyline annotations are sparse centerlines, while image strokes have width
  and antialiasing.
- A frozen ImageNet encoder may not match chart imagery perfectly.
- Random image splitting leaks article style; article-disjoint splitting is
  mandatory.
- The 90-panel hold is too small for many model-selection cycles.
- Aggressive augmentation can distort line appearance and teach the model the
  augmentation rather than real chart structure.
- Synthetic-only gains may not transfer to low-quality paper crops.

Use synthetic data to teach varied styles, real L1 data to anchor paper
appearance, and L2 only for weak/pseudo-label experiments.

## Agent feature status

Implemented:

- PDF parsing, page retrieval, figure manifest, and embedded-image extraction.
- Caption association, compound-panel split, and line-chart routing.
- Qwen-VL count, Plottracer-first extraction, and lite recovery.
- Full pixel and real-coordinate points in MCP output.
- Peak detection, interval peak ratio, XRD Scherrer calculation, EIS
  intercept, curve summary, and persistence provenance.
- Degraded-status propagation and a human-review queue.

Next:

- Optional PaddleOCR runtime as a second OCR backend; RapidOCR/PP-OCR ONNX is
  already working in an isolated environment.
- FWHM/derivative/area quality checks after calibration.
- Raman ID/IG and CV/GCD task-specific templates.
- Batch paper processing with content-addressed caching.
- Article/DOI-level aggregation and versioned result database.
- Original-vs-extracted plot rendering for review.

## 2026-12-15 PDF family and panel audit update

Detailed audit:
[PDF_PANEL_AND_CHART_FAMILY_AUDIT_20261215.md](PDF_PANEL_AND_CHART_FAMILY_AUDIT_20261215.md).

The PDF workflow now carries the requested chart family from the current user
question (history is not reused as the active target), filters explicitly
non-matching captioned figures, and checks extracted panels again. A request
for XRD on a paper containing only GCD/DOS/EIS now returns
`needs_selection` with `no_matching_figure` or
`no_matching_panel_after_extraction`, plus the actually located figure
families. `Generic` is not treated as a match for an explicitly requested
family.

Additional fixes in this pass:

- body text such as `Figure 1a-b presents ...` is rejected by the caption gate;
- caption panel counts such as `(a)-(h)` are compared with extracted panels;
- light/colored plot backgrounds are classified using dark-ink and axis-rule
  geometry instead of a non-white-pixel-only heuristic;
- Plottracer multi-panel requests use merged CSV on stdout, avoiding path
  failures for labels such as `C/2`; the adapter falls back to direct CLI when
  an older resident service returns an empty CSV;
- Axis YOLO has a CPU fallback and retains calibration provenance when GPU
  detection fails.

This remains the local non-official fallback chain. It must not be described as
a complete reproduction of MinerU + subfigure-YOLO + Mask2Former checkpoints.

