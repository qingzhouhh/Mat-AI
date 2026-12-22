# MatCurvs / MatDeplot Optimization Plan

## Scope

MatCurvs is the released benchmark/data system. MatDeplot is the extraction
pipeline. Model optimization therefore targets:

```text
document routing
-> subfigure detection
-> panel classification
-> axis/legend detection
-> curve counting
-> foreground segmentation
-> instance separation
-> trajectory recovery
-> axis calibration
-> numerical QA and material calculation
```

## Subfigure YOLO

The official subfigure detector is a YOLO11x object detector. It receives a
compound figure or rendered page and emits one bounding box per scientific
panel. It does not segment curves and does not classify chart type.

Current alternatives:

1. axis YOLO plot boxes;
2. caption/image-boundary association;
3. OpenCV whitespace splitting;
4. Docling native layout/picture boxes;
5. Qwen-VL/Grounding DINO routing;
6. a newly trained YOLO11x/s.

The first four are implemented or available. A custom YOLO requires box labels
in YOLO format. L0 cannot provide them because it has no source compound images
or panel-box annotations.

The project includes a weak-label bootstrap builder:

```text
scripts/build_subfigure_yolo_weak_dataset.py
```

It renders PDF pages, uses axis YOLO boxes as weak panel proposals, expands the
boxes, and writes a YOLO dataset. These labels require manual review and must
not be described as official subfigure annotations.

## Why L1 and MiT-B3

The released foreground checkpoint and upstream base weights are not public.
L1 is the only public source with original panel pixels, ordered per-curve
polylines and real coordinates. A MiT-B3 Mask2Former-style model is used because
it matches the official released architecture and checkpoint schema.

The public training recipe specifies:

```text
MiT-B3
hidden=256
12 queries
3 decoder layers
100 epochs
batch=2
image=640
line width=3
real weight=3
real repeat=64
```

The current accessible paper material reports a 182-image real training set;
the dataset split is described elsewhere as 184 in newer/internal notes.
Either way, only 114 real L1 calibration panels are publicly available to this
project. The missing additional real panels and official base weights prohibit
turnkey checkpoint reproduction.

The project split is 94 train / 20 validation, grouped by article. The
90-panel leakage-clean hold is evaluation-only.

## Official-engine adapted training

The repository now contains an adapter:

```text
scripts/train_official_foreground_adapted.py
```

It reuses the official:

- MatDeplot foreground model;
- union-mask soft-IoU criterion;
- optimizer and scheduler implementation;
- official data rasterization and checkpoint format;
- axis/legend-conditioned real mask path.

It replaces only the unavailable private real split and initializes the encoder
from ImageNet MiT-B3. Results must be labeled `official implementation adapted`,
not `official checkpoint reproduction`.

## Synthetic data

`scripts/generate_matplot_synthetic.py` generates persisted paper-style charts
with exact pixel-polyline labels. Current randomization includes:

- 1-6 curves;
- same-color, stacked and mixed styles;
- solid/dashed/dotted/dash-dot lines;
- line+marker and marker-only series;
- fonts, labels, grid and legends;
- JPEG quality and image noise;
- DPI and canvas-size variation.

The first generated set contains 1,000 charts under:

```text
/root/autodl-tmp/matcurvs/synthetic/foreground_v1_1000
```

The 1,000-image set has been generated and all pixel polylines were checked to
fall inside their saved image bounds.

An additional capture-simulation pilot was generated with:

```text
perspective warp
random crop/missing margins
text and arrows over curves
semi-transparent occluders
grayscale conversion
blur, sensor noise and JPEG degradation
```

The geometric transforms are applied to both image and polyline labels;
out-of-bounds points are removed. The pilot contains 100 images / 295 curves /
11,106 points with zero out-of-bounds labels.

This is domain simulation, not proof of real-paper parity. Opaque occlusion
labels remain an approximation because the curve can still be partly visible
through the simulated overlay.

## Qwen-VL responsibilities

Two tasks must remain separate.

### Curve counting

Official script: `predict_qwen25_counts.py`.

Local measured results on 100 project-test panels:

| Model | Count exact | MAE | K + lite final exact | K + lite final MAE |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-7B | 96% | 0.04 | **80%** | **0.26** |
| Qwen3-VL-4B | 94% | 0.14 | 75% | 0.32 |

Qwen2.5-VL is the quality-first counter but uses about 15.8 GiB and is slower.
Qwen3-VL is the VRAM/latency-first choice.

### Chart classification

The official document pipeline uses `QwenPanelClassifier` with hosted
Qwen-VL-Max to produce `chart_type` and taxonomy. This is not the same script as
the curve counter. The local Agent now exposes `classify_chart_panel` for the
same responsibility, with Qwen3/Qwen2.5 selectable.

## Docling

Docling 2.157.0 is installed in an isolated environment:

```text
/root/autodl-tmp/docling-venv
```

Native mode has been verified on a real PDF page and returns:

- page text;
- picture bounding boxes;
- embedded page pictures;
- reading/provenance structures.

The layout model download is currently blocked by network access. Until the
model is available, Docling is exposed as optional `docling_native`, not as the
default parser.

Installation location:

```text
/root/autodl-tmp/docling-venv
```

The native backend is exposed as `extract_pdf_document_docling` and can be
selected by the document workflow.

## Agent integration

The Agent embeds the workflow responsibilities, not the released L0/L1/L2 files
as databases:

```text
L0 responsibility:
  page -> figure routing -> panel/sample classification

L1 responsibility:
  offline manual evaluation and alternative foreground training

L2 responsibility:
  MatDeplot extraction -> QA/calculation -> optional pseudo-labels
```

Runtime tools now include:

- `extract_pdf_document_docling`;
- `find_pdf_figures`;
- `process_pdf_chart_workflow`;
- `classify_chart_panel`;
- `count_chart_curves`;
- `extract_curves`;
- `analyze_curve_file`.

## Next validation order

1. Complete official-engine adapted foreground training.
2. Evaluate it with the existing fixed 90-panel hold protocol.
3. Compare against adaptive graph/KMeans hybrid.
4. Only promote a new checkpoint if hold results improve.
5. Build and manually review a real subfigure YOLO dataset before training
   YOLO11x/s.
6. Add centerline/embedding only after a larger A-grade real/pseudo-label pool.

## Current execution status

- Official foreground data contract: verified.
- Official foreground engine smoke: completed, but without the unavailable
  official base weights it remains at the all-foreground solution.
- Adapted official-engine run: stopped after epoch 1 with
  `pred_fg_ratio=1.0`; not a usable checkpoint.
- Synthetic Matplotlib set: 1,000 images generated.
- Expanded synthetic inventory: 3,000 clean charts and 1,100
  capture-simulation charts generated.
- Synthetic audit: legacy charts used full-figure crops and continuous labels
  for marker-only/dashed curves. Corrected axes-crop exact-style masks have
  about 98.1% mask-ink support.
- Corrected-data A/B: equal validation LR0.5, hold standalone 25.13% versus
  24.67% for legacy data; production 26.67% remains selected.
- Warm-start synthetic run: validation IoU improved to 0.508, but the
  Plottracer-first hybrid hold result was 39.35% versus the existing 39.81%;
  candidate not promoted.
- Hungarian and normalized embedding/centerline prototypes did not improve
  instance LR; both are negative results.
- Crossing-aware tail reassignment and gap/spike repair did not improve the
  16-panel crossing subset and are not connected to runtime.
- A 30-panel Mn round-2 foreground fine-tune reached only 32.83% validation
  LR0.5 after threshold tuning, versus 35.50% for the production checkpoint.
  The candidate was retained as a negative result and the hold was not opened.
- DeepLabV3+/MiT-B3 reached IoU 0.406 and 11.8% oracle-K LR0.5 after three
  epochs, below the active Mask2Former alternative.
- Balanced official warm-start reached real IoU 0.507 after three useful
  epochs, but five-panel official hybrid remained at only 10% LR0.5.
- Plot-area normalized Plottracer rescue plus detected-area `--remove-grid`
  recovered 29/29 skipped hold panels and raised the hybrid LR0.5 from 39.81%
  to 41.33%. LR0.6 and LR0.7 are 27.17% and 11.30%.
- Official-first stage-3 hybrid is implemented with official axis/legend,
  official v4 separation/calibration/output and a local foreground checkpoint.
  A five-panel smoke gave exact K but 0% LR0.5 because local foreground
  compatibility caused an excessive foreground fraction. A 0.08 gate prevents
  promotion and falls back to Plottracer.
- Official-engine warm-start from the selected local checkpoint now exists;
  the metric-history contract and fp16 stability bugs were fixed. A one-epoch
  smoke reached real validation IoU 0.434; three epochs reached IoU 0.511 and
  finite logits. Official hybrid five-panel LR0.5 improved from 0% to 10%, but
  still does not beat the 41.33% alternative chain.
- Docling native: installed and smoke-tested.
- Qwen local chart classification: implemented and verified.
- Subfigure weak dataset: 266 PDF pages / 434 axis-derived panel boxes.
- YOLO11x: base weights downloaded; one-epoch training/validation pipeline
  completed. The weak-label checkpoint is not promoted.
