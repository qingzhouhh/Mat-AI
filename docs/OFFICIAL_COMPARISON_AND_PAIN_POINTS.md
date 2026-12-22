# Official MatCurvs Comparison and Current Pain Points

## Official pipeline

The public paper pipeline has two entry forms:

```text
chart image
-> axis YOLO11x
-> legend YOLO11x
-> foreground model
-> Qwen curve count
-> LAB-XY KMeans separation
-> per-curve skeleton/polyline
-> axis OCR and calibration
-> extraction.json + XLSX
```

```text
PDF
-> document/layout parsing
-> subfigure YOLO11x
-> Qwen-VL-Max panel classification
-> line-chart panels
-> single-panel pipeline
-> optional Qwen-VL-Max judge
```

The foreground experiment selected in the paper is `v11_raw40k`. Its public
recipe is approximately:

```text
MiT-B3
12 queries
3 decoder layers
hidden=256
100 epochs
batch=2
640 px
line width=3
real_weight=3
real_repeat=64
about 182-184 real training panels plus synthetic data
target corpus size 40k
```

The released benchmark reference for foreground/LR evaluation is 45.8% LR0.5.

The official foreground and subfigure checkpoints are not part of the public
download:

```text
mask2foremer_q12_d3_h256_best.pt
subfigure_yolo11x_best.pt
```

Therefore an exact official checkpoint reproduction is impossible with the
public assets alone.

## Our current pipeline

```text
PDF
-> PyMuPDF / optional Docling
-> caption-figure binding and axis-YOLO panel routing
-> local Qwen3-VL panel classification and curve count
-> Plottracer-first extraction
-> local foreground checkpoint + adaptive graph/KMeans fallback
-> matcurvs_lite / OpenCV degradation path
-> official Axis YOLO + PaddleOCR PP-OCRv5 server
-> robust monotonic tick consensus
-> RapidOCR comparison/fallback
-> JSON/CSV/XLSX and material calculations
```

The PaddleOCR change affects calibration only. It does not replace the missing
official foreground, subfigure or legend checkpoints and does not turn the
alternative trajectory route into an official checkpoint reproduction.

Current fixed 90-panel result:

| Metric | Official reference | Current alternative |
| --- | ---: | ---: |
| LR0.5 panel-mean | 45.8% | **48.17%** |
| LR0.5 curve-weighted | 45.8% | **53.69%** |
| LR0.6 panel-mean | 35.5% | **31.78%** |
| LR0.7 panel-mean | 11.8% | **15.41%** |
| Official checkpoint | unavailable | no |
| Count exact on project 100 test | not directly comparable | 96% Qwen2.5-VL / 94% Qwen3-VL |

The result must remain labelled as an alternative hybrid, not an official
reproduction. It combines Plottracer, official-Axis-YOLO normalized rescue,
raster pixel-index correction and the local adaptive fallback.

## Main pain points

### 1. Foreground success is not instance success

The current 12 query masks were exported and scored individually on the fixed
20-panel article-disjoint validation split. At thresholds 0.3/0.4/0.5:

```text
query union IoU: 0.566 / 0.559 / 0.549
query oracle LR0.5: 0.300 / 0.350 / 0.350
per-panel instance LR is usually exactly 0 or 1
13-14 of 20 panels have no query matching any curve above IoU 0.5
```

The contact sheets show that many queries produce nearly identical masks. The
objectness ranking is also repeatedly `q11`, then `q4`, then `q6`. The network
learned a foreground union, not one query per curve.

This explains why:

- increasing union-mask synthetic data improved validation IoU;
- the end-to-end hybrid did not improve;
- Hungarian fine-tuning only helped marginally in the earlier short run.

### 2. Separation remains the dominant error

Same-color, stacked and crossing curves cannot be distinguished by LAB color
clustering alone. The adaptive graph tracer helps, but it still recovers only
about 34.26% LR0.5 when used as the foreground-only path with the newer
checkpoint.

### 3. Training data is small and derivative

The public L1 set has 114 calibration panels and a 90-panel evaluation hold.
Our article-disjoint split is 94 train / 20 validation. The 4,100 synthetic
images improve rendering diversity, but originate from only 203 real curve
shapes. They do not create 4,100 independent material-chart concepts.

The private 40k official corpus and initial checkpoint are unavailable. Adding
more copies of the same union masks is not equivalent to reproducing it.

### 4. Compound-panel routing is bootstrap-quality

The official subfigure YOLO checkpoint is unavailable. Axis-YOLO-derived weak
boxes provide 266 pages and 434 candidates, but they are not human panel GT.
Qwen3-VL semantic preannotation removes obvious non-chart candidates and
creates review labels; it does not provide precise box coordinates.

### 5. Count and trajectory are different tasks

Qwen-VL counts curves reasonably well, but K correct does not mean the pixels
are assigned to the correct K tracks. Count accuracy cannot substitute for
instance or trajectory accuracy.

### 6. Axis calibration is a separate failure domain

Curves may be extracted correctly while axis OCR is missing or wrong. Results
carry `real`, `x_real_y_pixel`, or `pixel` coordinate state, and physical
calculations must reject incomplete coordinates. Compound figures, dense tick
labels, legends and annotations increase this error rate.

The 90-panel Plottracer evaluation initially skipped 29 panels because the L1
annotation had no axis geometry and two additional panels were rejected as
grid-like. A plot-area detector with three normalized reference points initially
recovered 25 of those 29 panels. A focused 8-panel experiment then showed that
Plottracer `--remove-grid` raised fallback LR0.5 from 8.33% to 20.83%, so the
fallback was rerun for all 29 panels:

```text
rescued panels: 29/29
rescued standalone LR0.5: 34.02%
rescued standalone LR0.7: 14.66%
resulting Plottracer-first hybrid LR0.5: 41.33%
```

This exceeds the previous 39.81% hybrid by 1.52 points without changing the
foreground model. On the 25 panels that also succeeded before, LR0.5 moved
from 33.73% to 29.80%; overall gain therefore comes from recovering the four
previously missing panels, while LR0.7 improves from 8.80% to 14.66%. Rescued
curves are explicitly pixel-only/normalized and cannot enter physical
calculations until axis ticks are recovered.

### 7. Simulation has a visibility gap

The first capture-simulation set hid curves under overlays while retaining
their labels. The v3 set fixes hard occlusion by removing covered points, but
soft text/arrow occlusion and partial transparency still need a visibility
mask.

### 8. Agent records are newer than model evaluation

Curve extraction is now callable through MCP, but recipe extraction, source
spans, validators and the ELN must be evaluated separately. LLM extraction is
not automatically a trustworthy experimental record.

## Next implementation plan

### P0: freeze the comparison

- Keep the existing 39.81% checkpoint as production.
- Keep the 90-panel hold locked.
- Use only the 94/20 split for model iteration.
- Record every run with checkpoint, data, epoch, `LR0.5/0.6/0.7`, IoU and
  failure taxonomy.

### P1: force query instance divergence

Implemented diagnostic:

```text
scripts/diagnose_query_instances.py
```

The next training run now consumes persisted synthetic per-curve masks in
addition to L1:

```text
scripts/train_l1_instance.py --synthetic-dir ...
```

First Hungarian/synthetic result:

```text
initial checkpoint: selected 2026-12-10 local foreground model
train samples: 376 real repeats + 1,500 synthetic
epochs completed before stopping: 2
training instance loss: 0.764 -> 0.709
validation instance LR0.5: 21.67% -> 21.67%
validation union IoU: 0.451 -> 0.456
```

A second run added direct pairwise-query diversity regularization. The
diversity penalty fell from 0.106 to 0.007, but validation instance LR0.5
again remained 21.67%. A five-panel diagnostic still showed mostly identical
union-like masks; only objectness began to vary.

Candidate checkpoints are retained as negative ablations and not promoted.

Acceptance gate:

- validation instance LR0.5 must improve by at least 5 points;
- query union IoU must not drop by more than 2 points;
- distinct queries must have materially different masks and objectness;
- only then open the 90-panel hold.

### P2: trajectory recovery

If Hungarian produces useful instance seeds, add:

- centerline/heatmap supervision;
- instance-aware path tracing;
- crossing continuity and ordering constraints;
- SAM2 only for selected low-confidence local repairs.

Centerline head-only was previously a negative result (`3.98%` F1), so it
should not be repeated unchanged. It needs instance seeds, higher-resolution
features and a larger A-grade real/pseudo-label set.

Given the repeated Hungarian negative result, the next model experiment should
be an explicit instance representation rather than another identical loss
weight sweep:

```text
shared encoder
-> union foreground head
-> centerline heatmap head
-> pixel embedding head
-> embedding pull/push loss from per-curve polyline masks
-> trajectory clustering/path recovery
```

This follows the proven bottleneck: the current query masks contain the right
foreground but not instance identity.

### Pixel-embedding prototype result

A project-specific `EmbeddingCenterlineMask2Former` was added with:

```text
frozen MiT-B3 encoder
-> existing pixel decoder
-> union mask head
-> centerline heatmap head
-> L2-normalized 8-D pixel embedding head
-> per-instance pull / inter-instance push loss
```

Two variants were tested:

| Variant | Validation embedding LR0.5 | Observation |
| --- | ---: | --- |
| jointly train decoder + new heads | 0.0% | second epoch union loss destabilized from 0.27 to 0.65 |
| train only centerline + embedding heads | 0.0% | embedding loss learned, but real validation clustering remained unusable |

Neither checkpoint is promoted. The result shows that the frozen mask features
do not provide a linearly separable instance identity, and adding a small head
to them is insufficient.

The next viable embedding experiment must provide an independently trained
feature branch, not another head on the same frozen decoder:

```text
image encoder / FPN
-> separate embedding decoder
-> per-curve contrastive supervision
-> foreground + centerline auxiliary losses
```

Before spending another long training run, prioritize two lower-risk routes:

- infer missing plot axes so Plottracer can run on panels currently skipped;
- improve trajectory tracing for the 31 panels where Plottracer fails.

The official-separation sweep after three warm-start epochs peaked at `30.75%`
validation LR0.5 and did not beat the active alternative. Local-foreground
official hybrid is therefore disabled by default; exact official checkpoints
remain the only automatic official-first path.

## Model-method priority after the experiments

| Priority | Method | Evidence | Decision |
| --- | --- | --- | --- |
| 1 | plot-area normalized Plottracer rescue + remove-grid | 29/29 skipped panels recovered; hybrid 39.81% -> 41.33% | integrated |
| 2 | trajectory continuity and multi-track constraints | existing adaptive tracer is the strongest local fallback | continue |
| 3 | separate embedding decoder/branch | head-only and query-head approaches both failed | next controlled model experiment |
| 4 | stronger chart-specific encoder / SegFormer-style parser | needed to escape union-feature bottleneck | evaluate FTimg/ChartParser architecture |
| 5 | SAM2 prompted repair | useful locally, not an automatic curve separator | selective runtime tool |
| 6 | more Hungarian query loss sweeps | instance and diversity ablations both flat | stop |
| 7 | more union foreground synthetic data | corrected data did not beat production | stop scaling |

The model work should now use a new representation branch or a new pretrained
backbone. Additional loss weights on the same decoder are not justified by the
experiments.

### P3: panel detector

- Finish Qwen3-VL preannotation on the remaining PDF pages.
- Manually review a stratified subset of compound figures.
- Fine-tune YOLO11x or YOLO11s from COCO weights.
- Report it as a project-trained subfigure detector, not the unpublished
  official checkpoint.

### P4: Agent data plane

- Docling/GROBID layout extraction.
- Formula/precursor/amount/temperature/time/atmosphere extraction with source
  spans.
- Pint/pymatgen/unit/charge validation.
- ELN records, artifact hashes and approval checkpoints.
- Curve extraction results linked back to paper, page, figure and caption.

The model target is not to beat every official number immediately. The target
is to establish a reproducible alternative baseline, isolate which stage
blocks improvement, and show a scientific Agent with auditable evidence and
quality gates.
