# Module A/B Evaluation

## Decision rule

Keep a module only when it improves the fixed evaluation set or removes a
clear reliability failure. Do not promote a component based only on a newer
package version, heavier model or larger download.

## Coordinate OCR

Validation20, official Axis YOLO plus strict x/y reliability gates:

| Backend | x-real | full-real | x normalized MAE |
| --- | ---: | ---: | ---: |
| RapidOCR | 16/20 | 0/20 | 0.00306 |
| Official Paddle PP-OCRv5, raw ticks | 17/20 | 1/20 | 0.00290 |
| Paddle PP-OCRv5 + robust filter | 20/20 | 3/20 | 0.00268 |
| Two-backend selector | **20/20** | **3/20** | **0.00265** |

The selector chose PaddleOCR on 14 panels and RapidOCR on 6 panels. On the 16
panels where both returned an x mapping, each backend was more accurate on 8.
PaddleOCR's advantage is coverage and 0.9178 mean x confidence, not universal
per-panel superiority.

Decision:

```text
PaddleOCR PP-OCRv5 primary
-> robust monotonic tick filter
-> RapidOCR comparison
-> strict highest-reliability mapping
```

Output:

```text
eval/router/real_coord_calibration_hybrid_val20.json
eval/router/real_coord_calibration_paddle_v5_official_raw_val20.json
```

## PDF parser

Five real PDFs, full document, isolated parsers:

| Backend | Mean time | Text chars/page | Captions/doc | Pictures/doc | BBoxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyMuPDF | **1.96 s** | 4,952 | 19.8 | 6.2 | **31** |
| Docling native | 91.76 s | 4,946 | 19.8 | 7.2 | **36** |
| MinerU basic | 28.83 s | **6,076** | 19.4 | 20.0 | 0 |

MinerU produced the richest Markdown, including headings, formulas and better
section structure. Its Markdown interface did not provide picture bounding
boxes, and the extra image references include equation/other document assets,
so the picture count is not equivalent to chart count. Docling had the most
picture boxes but was prohibitively slower and added little text coverage.

Decision:

- PyMuPDF remains the default chart-PDF parser because it supplies fast text,
  embedded-image boxes and caption coordinates.
- MinerU is available as optional `extract_pdf_document_mineru` and
  `pdf_backend="mineru"` for formula/prose-heavy retrieval.
- Figure crops still use PyMuPDF boxes; MinerU must not be presented as a
  subfigure detector.

Artifacts:

```text
eval/document_parser_bench_pymupdf_docling.json
eval/document_parser_bench_mineru5.json
```

## Subfigure detection

The official `subfigure_yolo11x_best.pt` checkpoint remains unavailable. The
paper-disjoint weak-label set contains 157 train pages / 109 validation pages.

A one-epoch YOLO11x smoke completed with mAP50 `0.00044`. Longer runs at 960px,
640px+AMP and 640px+FP32 all terminated with CUDA device-side assertions in
Ultralytics target assignment or gradient clipping. These failures are retained
as environment/toolchain blockers, not as evidence for or against the official
architecture.

Decision:

- Do not replace caption + Axis-YOLO panel routing with the weak-label model.
- Revisit only after a human-reviewed panel-box hold set and a stable isolated
  YOLO/Torch environment exist.

### Open-source panel detector zero-shot check

The 20 locked development panels in the L1 validation split are already
single panels. This is therefore the first gate for a panel detector: it must
not split one plot into several boxes, and it must not miss the only plot.

| Detector | Boxes/image | False split | Miss | One box | Mean max area |
| --- | ---: | ---: | ---: | ---: | ---: |
| FigPanel YOLOv12 `v4.pt` | 1.00 | 0/20 | 0/20 | 20/20 | 98.21% |
| MedPMC multi-figure YOLOv10 | 1.40 | 9/20 | 8/20 | 3/20 | 14.50% |

FigPanel's perfect single-panel number is not a pass for panel splitting:
its box covers 98.21% of the whole image, and on the known three-panel
Figure 8 it returned one box around the entire composite figure. It behaves
as a full-figure crop detector here, not as a subfigure splitter.

MedPMC correctly returned three boxes on Figure 8 (confidence 0.968-0.971),
but its 45% false-split rate and 40% miss rate on single panels make it unsafe
as an unconditional panel router. A composite-only gate is not available, so
promoting it would trade one documented success for frequent regressions.

Decision:

- Keep caption routing plus official Axis YOLO as the production panel path.
- Keep both open-source models as benchmark-only baselines.
- Do not use a composite success example to override the single-panel result.

Artifacts:

```text
eval/router/figpanel_l1_val20_single_panel.json
eval/router/medpmc_l1_val20_single_panel.json
eval/router/figpanel_l1_val20_previews/
eval/router/medpmc_l1_val20_previews/
scripts/evaluate_panel_zero_shot.py
```

### Legend-aware Plottracer exclusion

Protocol:

- fixed L1 validation20 annotations;
- inject the annotation curve count into both arms so count errors do not
  confound the result;
- run the same automatic-axis, Axis-YOLO and plot-area fallback chain;
- use a 120-second timeout;
- evaluate only panels where Legend YOLO returned a box.

The first 35-second run hit 20/20 end-to-end timeouts and is retained only as
an invalid infrastructure result. It is not an accuracy measurement.

Valid seven-panel A/B:

| Variant | Mean LR0.5 | Errors | Regressions |
| --- | ---: | ---: | ---: |
| Baseline | 34.52% | 0 | - |
| Plottracer native legend mask | **48.81%** | 0 | 0 |

One panel changed from LR0.5 0 to 1.0; the other six were unchanged. Both
automatic-axis and Axis-YOLO-normalized routes show the same pattern, so the
gain is not specific to one calibration path.

The same seven-panel test was also run through the local foreground fallback.
Its baseline and masked LR0.5 were both 21.43%; one masked run failed. The
mask is therefore enabled only for Plottracer, not for the foreground model.

Decision:

- Enable `use_legend_mask` by default for raster Plottracer calls.
- Detect Legend YOLO once per panel and send all boxes to every fallback
  attempt through Plottracer's upstream `--mask` option.
- Keep the checkpoint, confidence and enable flag in configuration.
- Record legend-mask status, boxes and errors in extraction metadata.

Artifacts:

```text
eval/router/legend_mask_ab_val20_with_legend_t120.json
eval/router/foreground_legend_mask_ab_val20_with_legend.json
eval/router/legend_mask_ab_val20.json
scripts/evaluate_legend_mask_ab.py
scripts/evaluate_foreground_legend_mask_ab.py
```

## Existing classifier, count and trajectory choices

Existing fixed comparisons remain valid:

- Qwen2.5-VL-7B count exact 96%, MAE 0.04, preferred for quality.
- Qwen3-VL-4B count exact 94%, MAE 0.14, preferred for VRAM/latency.
- Interactive count policy has actual extraction LR0.5 49.19%.
- Conservative exact-K consensus has exact K 85.56% and LR0.5 47.89%.
- Production alternative hybrid: panel LR0.5 48.17%, curve-weighted 53.69%.
- Official-style local foreground/hybrid reached only 10% LR0.5 on the
  five-panel comparison, versus 48.17% production hold LR0.5.
- Foreground + LAB-XY KMeans reached 26.67% hold LR0.5; adaptive graph tracing
  reached 30.74% standalone and Plottracer-first hybrid reached 48.17%.

No new evidence justifies replacing these production choices.

### FTimg SegFormer-B2 external baseline

The public FTimg checkpoint uses a mixed SegFormer state-dict naming schema:
new-style transformer blocks plus old-style patch embedding and final norm
names. Loading it without adaptation produced 364 missing and 364 unexpected
keys, so that smoke is not an accuracy result.

`scripts/evaluate_ftimg_lr.py` applies a checked, reversible key adapter and
loads the checkpoint strictly. Validation20 results:

| Postprocess mode | LR0.5 | Mean IoU | Mean inference |
| --- | ---: | ---: | ---: |
| FTimg natural count | 14.33% | 0.2726 | 0.25 s |
| FTimg forced annotation K | 6.83% | 0.2404 | 0.25 s |

This is well below the current alternative hybrid (`48.17%` panel LR0.5,
`53.69%` curve-weighted). The external model is fast and the multi-head design
is still useful as an architecture reference, but this checkpoint is not a
drop-in replacement for the current production parser.

Artifacts:

```text
eval/router/ftimg_val20_adapted.json
eval/router/ftimg_smoke1_adapted.json
scripts/evaluate_ftimg_lr.py
```

### LineFormer external instance baseline

Google Drive access to the original repository checkpoint is unavailable from
this host. The run uses the public battery-finetuned LineFormer checkpoint
from Hugging Face, so it is explicitly not the original `iter_3000` model.

Environment:

```text
Python 3.11
PyTorch 2.1.0+cu121
MMCV 1.7.2
MMDetection 2.28.2
```

Validation20:

| Postprocess mode | LR0.5 | Mean IoU | Mean inference |
| --- | ---: | ---: | ---: |
| Natural detections | 34.92% | 0.4812 | 0.13 s |
| Top annotation K | 34.92% | 0.4422 | 0.13 s |

The standalone result is below Plottracer validation20 LR0.5 `45.75%`.
However, LineFormer is complementary on two dense five-curve panels:

| Panel | Plottracer LR0.5 | LineFormer LR0.5 |
| --- | ---: | ---: |
| `f15d13e68..._1` | 0.00 | 0.60 |
| `f15d13e68..._2` | 0.40 | 0.80 |

An oracle per-panel choice between Plottracer and LineFormer reaches `50.75%`,
so the model is worth retaining as an optional rescue candidate. It is not
safe to replace Plottracer: LineFormer loses on several single-curve and
three-curve panels.

Decision:

- Keep LineFormer benchmark-only for now.
- Evaluate it later through the existing candidate router, only when
  Plottracer quality is weak.
- Do not call the battery checkpoint a reproduction of the official
  LineFormer result.

Artifacts:

```text
eval/router/lineformer_val20.json
eval/router/lineformer_smoke1.json
scripts/evaluate_lineformer_lr.py
```

## L2 pseudo-label and short training experiment

Protocol:

- all candidates come from the 3,525-panel leakage-safe manifest;
- test, L1 hold and L1 validation paper closures are excluded;
- all splits are by source paper;
- A/B/C gates use exact K, ink coverage, x monotonicity and jump constraints.

Plottracer pilot:

| Engine | Panels | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| Plottracer, 25 s timeout | 100 | 3 | 1 | 96 |

Most Plottracer failures were timeouts, including all sampled XPS and Raman
panels. Plottracer is rejected as the main L2 production miner.

Current foreground-model miner:

| Engine | Panels | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| Foreground model, pilot | 40 | 27 | 12 | 1 |
| Foreground model, expanded | 200 | 128 | 69 | 3 |
| Foreground model, full safe pool | 3,498 | **2,015** | **1,368** | **115** |

Full safe-pool family distribution:

| Family | A | B | C |
| --- | ---: | ---: | ---: |
| XRD | 558 | 655 | 40 |
| XPS | 676 | 300 | 31 |
| Raman | 367 | 158 | 22 |
| EIS | 251 | 171 | 11 |
| generic | 105 | 51 | 9 |
| XAFS | 52 | 27 | 2 |
| GCD | 4 | 4 | 0 |
| Cycling | 2 | 2 | 0 |

Safe split: 2,985 train / 513 validation panels. The 1,706 A-grade training
panels contain 3,201 curves and are assigned by source paper. Final mined
source-paper overlap with project test is zero.

Visual contact-sheet review shows useful main trajectories, but B correctly
contains many EIS vertical jumps, near-text traces, fitted components and
incomplete paths. A labels still require sampling review before large-scale
instance training.

An early 111-panel experiment used full panel images and was therefore not
distribution-matched to runtime plot crops. It is retained only as a rejected
data-format ablation, not as evidence for L2 quality.

The corrected experiment used all 1,706 A-grade safe-train panels and saved
plot crops with translated trajectories:

| Training mixture | Instance LR0.5 | Union IoU |
| --- | ---: | ---: |
| L1 only control | 20.00% | **0.4749** |
| L1 + 1,706 L2-A | **21.67%** | 0.4716 |

The first epoch did not improve union IoU and remained far below the +5-point
instance gate. The three-epoch run is:

| Epoch | Instance LR0.5 | Union IoU |
| --- | ---: | ---: |
| 1 | **21.67%** | 0.4718 |
| 2 | **21.67%** | 0.4727 |
| 3 | 20.00% | 0.4746 |

Even after maximum safe L2 expansion, neither instance LR nor union IoU beats
the L1-only control. The checkpoint is recorded in
`training_runs/l2_all_A1706_instance_3e` but is not promoted.

Decision:

- Keep the current production checkpoint.
- L2 foreground mining is viable for building a larger research set.
- B labels remain union-only; A labels remain auxiliary instance candidates.
- The next scale target is at least 1,000 reviewed A panels, not another
  single-digit or low-hundreds run.
