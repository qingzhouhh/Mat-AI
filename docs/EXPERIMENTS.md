# Experiment Log

## Objective

The project first reproduces the MatCurvs/MatDeplot extraction baseline, then
separates errors by pipeline stage, and only then applies targeted training or
model replacement.

## Evaluation splits

- L1 calibration split: 114 panels, used only for training/model selection.
- L1 leakage-clean hold: 90 panels, evaluation-only.
- Project test set: 100 panels, 205 annotated curves, 385 deterministic
  numerical questions.

## Current verified checks

### Agent and MCP

- material-agent self-test: 12 passed, 0 failed.
- MCP stdio process discovery and calls succeeded for literature, property,
  and structure tools.
- llama-server health endpoint: OK on `127.0.0.1:8080`.
- Qwen3-14B agent client returned a valid response.

### Vision alternatives

- Qwen2.5-VL-7B curve count on a single-curve XRD smoke image: `K=2`.
- Qwen3-VL-4B same image: `K=1`.
- Qwen3-VL-4B on all 100 project test images:
  - exact curve-count accuracy: `94.0%`;
  - curve-count MAE: `0.14`;
  - measured throughput: about `0.131 s/image` after model load.
- Qwen2.5-VL-7B on the same 100 images and prompt:
  - exact curve-count accuracy: `96.0%`;
  - curve-count MAE: `0.04`;
  - measured throughput: about `0.220 s/image` after model load;
  - peak allocated VRAM: about `15.79 GiB`.

Qwen2.5-VL is the stronger and officially compatible local count baseline.
Qwen3-VL is faster and uses about half the model VRAM. Count disagreement can
be used as an abstention or escalation signal.

### PDF Agent end-to-end smoke test

Input:

- `Surface Acidity as Descriptor of Catalytic Activity for OER in Li-O2 Battery.pdf`
- query: `XRD patterns`
- explicit K for this isolated test: `2`

Observed:

| Stage | Result |
| --- | --- |
| page retrieval | page 6 |
| caption binding | Figure 6, Co3O4/CoO XRD patterns |
| figure source | embedded raster |
| panel split/routing | 1 line-chart panel |
| Plottracer | failed: no numeric y-axis ticks |
| fallback | `matcurvs_lite` |
| curves | 2 |
| points | 811 and 806 |
| downstream peak scan | 10 pixel-domain candidates |
| final status | degraded |
| review queue | required |

The run took about 28 seconds including document/image materialization and the
failed Plottracer attempt. It validates page/caption/panel/curve provenance and
the fail-closed coordinate rule. It does not validate physical XRD peak
positions because only pixel coordinates were available.

The same extraction path was checked through real MCP stdio discovery:
`materials-document` exposes all five document/chart tools.

### Numeric-axis calibration and multi-panel routing

The same paper's Figure 8 has three vertically stacked line panels with
different axes. This exposed the difference between “curve extracted” and
“physical quantity available”.

| Panel | Result |
| --- | --- |
| (a) Co3O4 charge/discharge | Plottracer found 8/10, retried at K=8 and preserved 8 real-coordinate curves |
| (b) CoO charge/discharge | Plottracer recovered 10 real-coordinate curves |
| (c) cycling voltage | Plottracer found 8/10, retried at K=8 and preserved 8 real-coordinate curves |

For panel (a), official axis YOLO plus RapidOCR recovered:

- x ticks: `0, 200, 400, 600, 800, 1000`;
- y ticks: `2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0`;
- both mappings: linear and non-synthetic.

Panel (b) Plottracer output spans approximately:

- x: `10.53` to `1000.44`;
- y: `2.976` to `4.293`.

All three final panel exports are in the `data/documents/<paper>/curves/p6_f8/`
directory. Each panel has a JSON wrapper, a CSV, and an XLSX. Panels (a) and
(c) remain in the review queue because they recovered only 8 of the requested
10 curves, even though their coordinates are calibrated.

An automatic-count Agent run exposed a separate failure mode: Qwen3-VL
returned K=6 for the overlapping 1–10-cycle panel (a), K=10 for panel (b),
and K=4 for the four-series panel (c). Plottracer then produced internally
consistent but under-covered results for panel (a). Automatic K is therefore
always marked `automatic_curve_count_unconfirmed` and enters the review queue,
even when extraction and calibration succeed.

The partial-count retry was added because discarding eight correctly traced
curves merely because two were missing is worse for an evidence-oriented Agent.
Partial output remains `degraded`, keeps the expected/recovered counts, and
enters the review queue.

This is the first verified end-to-end path from a paper PDF to real-coordinate
curves. Failures in panels (a)/(c) remain explicit rather than being replaced
with the successful panel's values.

- `matcurvs_lite` on all 100 project test images:
  - exact curve-count accuracy: `21.0%`;
  - curve-count MAE: `1.73`;
  - runtime: about `0.055 s/image`.
- Qwen3-VL count supplied to `matcurvs_lite` separation on all 100 images:
  - final exact curve-count accuracy: `76.0%`;
  - final curve-count MAE: `0.33`;
  - runtime: about `0.032 s/image` excluding Qwen counting.

This isolates a second bottleneck: Qwen3 identifies the correct K on 94% of
images, but LAB-XY clustering and component filtering reduce final curve-count
accuracy to 76%. XPS (`67.9%`) and EIS (`69.2%`) are the weakest families.
- Plottracer on a real four-curve Raman panel:
  - automatic y-axis OCR failed because the axis was `A.U.`;
  - with explicit calibration points it recovered four labelled curves;
  - output: 1,676 data rows;
  - the preview preserved the narrow peak and excluded the dashed annotation.

### L1 leakage-clean hold (90 panels)

These are alternative-engine baselines, not official checkpoint reproduction.

| Method | Panels counted | LR0.5 on valid panels | Coverage-adjusted LR0.5 | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: |
| `matcurvs_lite`, oracle K | 90 | 16.6% | 16.6% | 0.253 |
| Plottracer, annotation axis geometry | 59 | 46.3% | 30.4% | 0.441 |
| Plottracer-first hybrid with lite fallback | 90 | - | 37.4% | 0.377 |

Plottracer skipped 31 panels because 29 L1 annotation files do not include
`axis_detection` and two charts were rejected as grid-like. Consequently the
46.3% valid-panel result is not comparable to the official 45.8% headline
without accounting for coverage. Plottracer also used the ground-truth curve
count as an oracle setting for this test.

The hybrid strategy selects Plottracer on 59 panels and `matcurvs_lite` on 31
failed panels. It improves coverage-adjusted LR0.5 from 16.6% to 37.4% without
training a new model. LR0.6 is 23.7% and LR0.7 is 7.3% on the same hold.

### First L1 foreground training run

Configuration:

- 94 training panels / 20 validation panels, split by article;
- 90 hold panels excluded from training, augmentation, threshold tuning, and
  checkpoint selection;
- MiT-B3 ImageNet encoder frozen;
- batch 2, 640 px, 25-epoch budget;
- BCE + Dice + soft IoU.

Epoch 2 selected checkpoint, evaluated once at the fixed pipeline threshold
0.25 on the 90-panel hold:

| Metric | Result |
| --- | ---: |
| exact curve count, oracle K | 97.8% |
| LR0.5 | 26.1% |
| LR0.6 | 17.4% |
| LR0.7 | 5.0% |
| mean matched IoU | 0.290 |
| evaluation latency | 15.9 s / 90 panels |

This beats `matcurvs_lite` (16.6% LR0.5) but does not beat the
Plottracer-first hybrid (37.4%). With the default threshold/spatial setting,
replacing the hybrid's lite fallback with the trained model reaches only
37.44%, which is not a meaningful improvement.

Training became numerically unstable after epoch 2: precision fell while
recall rose toward 1.0, i.e. the query branch learned to label most plot pixels
as foreground. The first 25-epoch run was therefore stopped rather than
reporting later collapsed epochs. A second auxiliary-head/warmup attempt also
drifted when the learning rate increased. A low-LR continuation from the
verified epoch-2 checkpoint is recorded separately after validation.

Validation-only tuning of foreground threshold and KMeans spatial weight chose
`threshold=0.4`, `spatial_weight=1.0`. Final hold results:

| Method | LR0.5 | LR0.6 | LR0.7 | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: |
| trained foreground, oracle K | 26.67% | 18.70% | 5.56% | 0.307 |
| Plottracer-first + lite fallback | 37.35% | 23.70% | 7.3% | 0.377 |
| Plottracer-first + trained fallback | **38.61%** | **25.83%** | **9.91%** | - |

The useful deployment is therefore:

```text
use Plottracer when it succeeds
use the trained foreground model only on Plottracer failure
use lite/OpenCV only if the trained fallback also fails
```

The low-LR continuation reached 33.8% validation LR0.5 but only 25.0% hold
LR0.5. The 20-panel validation split is too small to make its apparent gain
reliable, so the initial epoch-2 checkpoint remains selected.

No official MatCurvs foreground/checkpoint metric is available yet. Results
from Plottracer, OpenCV, SAM2, or a newly trained foreground model must be
reported as alternatives, not as paper reproduction.

The Qwen3-VL count result is cached at
`data/matcurvs_qwen3_counts.csv` and is used by the fallback chain. This is a
component-level optimization, not evidence that pixel extraction has reached
the paper's LR0.5 result.

### Foreground versus separation failure decomposition

The 90-panel hold was decomposed using the selected foreground checkpoint and
the fixed `threshold=0.4`, `spatial_weight=1.0`:

| Check | Result |
| --- | ---: |
| foreground union IoU | 0.517 |
| foreground precision | 0.706 |
| foreground recall | 0.661 |
| panels with foreground recall < 0.5 | 15 / 90 |
| panels with foreground precision < 0.5 | 12 / 90 |
| no predicted curve cluster | 2 / 90 |
| predicted curve count equals GT count | 88 / 90 |
| exact count but LR0.5 = 0 | 49 / 88 |
| exact count and LR0.5 > 0 | 39 / 88 |

The two complete misses are a noisy grayscale Raman trace and a two-curve
thin-line chart. Their maximum foreground probabilities are only 0.008 and
0.005, so threshold tuning cannot recover them.

Most remaining failures are not “foreground not found”. They are:

- KMeans mixing several same-color or vertically stacked curves;
- marker-only trajectories being split or lost;
- skeleton generation producing fragments or shifted centerlines;
- multi-panel axes and secondary y-axes being ignored by separation.

Consequently, the next optimization priority is instance separation, not
another long run of the same union-mask objective.

### Existing YOLO reuse test

The local model directory contains `axisLine.pt` and `legend.pt`; the official
`subfigure_yolo11x_best.pt` is missing.

Running the available axis YOLO on the compound Figure 8 render produced
exactly three plot boxes with confidence `0.792`, `0.926`, and `0.919`, matching
panels (a), (b), and (c). This indicates axis YOLO can serve as a semantic
plot-panel detector for ordinary axis-based figures, with whitespace splitting
only as fallback.

Axis/legend YOLO outputs boxes, not curve pixels, so they cannot replace the
Mask2Former/U-Net foreground stage.

### Query-instance audit before changing the model

Before adding Hungarian supervision, the existing 12 query masks were audited
directly on the 90-panel hold:

| Query check | Result |
| --- | ---: |
| average number of non-empty queries | 11.73 / 12 |
| mean pairwise IoU between non-empty queries | **0.9984** |
| mean best-query IoU against GT curves | 0.334 |
| panels where every GT curve has some query IoU >= 0.5 | 17 / 90 |

The 12 queries are almost identical. The current inference path therefore
cannot obtain instance separation merely by exposing query masks instead of
merging them into one union. A semantic query-instance loss is still worth
trying, but it is a training change, not a quick inference-only improvement.

### Adaptive graph/KMeans trajectory tracer

A training-free tracer was evaluated on the article-disjoint validation split.
The adaptive rule is:

```text
if K >= 3 and skeleton connected components recover >= ceil(0.75 * K):
    trace each component as an ordered graph path
else:
    retain LAB-XY KMeans
```

The fixed foreground threshold is 0.3.

| Split | KMeans LR0.5 | Adaptive LR0.5 | Adaptive route counts |
| --- | ---: | ---: | --- |
| 20-panel validation | 35.5% | **50.17%** | 6 graph, 14 KMeans |
| 90-panel hold | 26.67% | **30.74%** | 21 graph, 69 KMeans |

The validation-to-hold drop is large because the validation split has only 20
panels, but the direction is consistent: graph tracing improves cases where
the foreground naturally contains multiple separable components, while KMeans
remains better for single/two-curve and merged components.

With Plottracer kept as the first path:

| Fallback after 59 Plottracer successes | Overall LR0.5 | LR0.6 | LR0.7 |
| --- | ---: | ---: | ---: |
| lite | 37.35% | 23.70% | 7.3% |
| trained foreground + KMeans | 38.61% | 25.83% | 9.91% |
| trained foreground + adaptive tracer | **39.81%** | **26.30%** | 9.17% |

The adaptive tracer exceeds the lite fallback by 2.46 points and the previous
KMeans fallback by 1.20 points at LR0.5. LR0.6 also improves; LR0.7 is 0.74
points below the KMeans fallback, so both routes remain available for future
quality-based selection.

### Hungarian query-instance fine-tune

A low-LR continuation from the selected union checkpoint added one-to-one
Hungarian matching between 12 queries and L1 curve instances, query mask
Dice/BCE, auxiliary union loss and query objectness. Training stopped after 3
epochs because validation instance LR did not improve beyond epoch 1.

| Query metric | Initial checkpoint | Hungarian checkpoint |
| --- | ---: | ---: |
| validation instance LR0.5 | 20.00% | 21.67% |
| hold instance LR0.5 | 12.22% | 13.33% |
| hold mean best-query IoU | 0.185 | 0.193 |
| mean pairwise query IoU | 0.9984 | 0.9667 |

The queries therefore began to diverge, but not enough to form stable
instances. Hungarian supervision alone is not competitive with the adaptive
graph/KMeans tracer on the current 94 training panels. It is retained as an
experimental checkpoint, not used by the Agent runtime.

### E2 centerline-head ablation

Centerline targets were generated directly from the ordered L1 polylines,
without skeletonizing derived masks:

```text
ordered polyline -> interpolated 1px line -> Gaussian heatmap
```

Two variants were tested on the same 94/20 article-disjoint split:

| Variant | Trainable modules | Best validation centerline F1 | Mean Chamfer |
| --- | --- | ---: | ---: |
| E2 head-only | centerline head only | 3.98% | 17.56 px |
| E2b decoder+head | FPN/decoder + centerline head, encoder frozen | 4.89% | 18.18 px |

E2b used a 320x320 centerline feature map, positive-weighted BCE and Dice.
A validation threshold sweep from 0.03 to 0.50 did not materially rescue the
prediction; the best F1 remained below 5%.

No hold evaluation was run because the validation gate was not met. The
centerline checkpoints are retained as negative ablations but are not connected
to runtime. The next centerline attempt needs higher-resolution frozen features,
more real data, or joint centerline+embedding supervision rather than a longer
head-only run.

### L2 pseudo-label mining and E2c

L2 chart panels frequently have axes and curves but no readable tick labels.
Automatic Plottracer OCR therefore failed often. A pixel-only calibration path
was added:

```text
axis YOLO plot box
-> three normalized reference points (0,0), (1,0), (0,1)
-> Plottracer pixel trajectories
```

This produces normalized pixel labels, not physical coordinates. A pilot across
XRD/XPS/Raman/EIS produced:

| Grade | Count | Use |
| --- | ---: | --- |
| A | 22 | eligible for centerline/instance experiments |
| B | 10 | union/foreground only |
| C | 0 | discarded |

Train/validation assignment is by `source_paper_sha`; the pilot has 20 A + 6 B
training panels and 2 A + 4 B validation panels. No L1 hold article overlaps.

E2c added only the 20 training A-level centerlines to the 94 L1 panels and reran
the decoder+centerline low-LR experiment:

| Experiment | Validation centerline F1 |
| --- | ---: |
| E2b, L1 only | 4.89% |
| E2c, L1 + 20 L2 A labels | 3.82% |

The small pseudo-label addition did not improve the gate and was not used.
This confirms that 20 extra panels are insufficient; the next instance-level
training run should require materially more A-level labels, not just a few.

### Expanded clean-synthetic foreground run

The selected 2026-12-10 checkpoint was warm-started on 94 L1 training panels
plus 3,000 persisted clean synthetic charts. The encoder remained frozen. Four
epochs were run, with epoch 3 selected by validation:

```text
run: training_runs/l1_foreground_synth_v2
best validation IoU: 0.5084
best validation F1: 0.6741
hold standalone LR0.5: 22.17%
hold adaptive foreground-only LR0.5: 34.26%
Plottracer-first + adaptive fallback LR0.5: 39.35%
```

The existing checkpoint remains better for deployment:

```text
hold standalone LR0.5: 26.67%
hold adaptive foreground-only LR0.5: 30.74%
Plottracer-first + adaptive fallback LR0.5: 39.81%
```

The new model improves adaptive foreground-only tracing by 3.52 points but
loses 0.46 points in the end-to-end hybrid. It is retained as an ablation and
must not replace the production checkpoint. This negative transfer confirms
that more union-mask synthetic data is not the primary bottleneck.

### Query-instance diagnostic and Hungarian transfer

The selected production checkpoint was diagnosed on the fixed 20-panel
validation split by exporting all 12 query masks independently:

| Threshold | Query union IoU | Query-oracle LR0.5 | Panels with nonzero instance match |
| --- | ---: | ---: | ---: |
| 0.3 | 0.566 | 30.0% | 6/20 |
| 0.4 | 0.559 | 35.0% | 7/20 |
| 0.5 | 0.549 | 35.0% | 7/20 |

Most query masks are visually identical foreground unions. Objectness ranking
repeatedly starts with `q11`, `q4`, `q6`. This is not an instance code.

Hungarian training with 1,500 persisted synthetic charts and direct query
diversity regularization was run as two controlled short ablations:

| Variant | Validation instance LR0.5 | Validation union IoU |
| --- | ---: | ---: |
| Production checkpoint | 21.67% | - |
| Hungarian + synthetic | 21.67% | 45.1% -> 45.6% |
| Hungarian + diversity loss | 21.67% | 45.4% |

The diversity penalty fell from 0.106 to 0.007, and objectness scores started
to diverge, but the masks remained union-like and instance accuracy did not
improve. Neither checkpoint is promoted.

The next model change must be an explicit instance representation, such as
pixel embeddings plus centerline/path constraints. Repeating Hungarian loss
weight sweeps or adding more union synthetic images is not justified.

### Embedding + centerline prototype

An 8-dimensional L2-normalized embedding head and a centerline head were added
to the local model. The first joint run used batch 2, 640 px, normalized
embeddings, pull/push loss and 1,000 corrected synthetic charts with exact
masks.

Results:

| Variant | Validation embedding LR0.5 | Failure |
| --- | ---: | --- |
| joint decoder + heads | 0.0% | union loss destabilized on epoch 2 |
| frozen base, heads only | 0.0% | pull/push optimized but embeddings did not separate real curves |

The head-only run avoided union collapse but still produced no usable
validation trajectory clustering. The current frozen mask features are
therefore not sufficient for instance separation.

Required next design:

```text
dedicated embedding decoder/branch
larger instance-label corpus
separate foreground validation gate
```

This remains a negative prototype, not a runtime model.

### Independent embedding decoder

A separate FPN embedding decoder was trained on frozen foreground features.
Overlap pixels were excluded and each curve contributed at most 512 sampled
pixels.

Three epochs:

| Epoch | Embedding LR0.5 |
| --- | ---: |
| 1 | 0.0% |
| 2 | 1.0% |
| 3 | 0.0% |

Embedding loss continued to fall, but real validation did not improve. The
checkpoint is not promoted. The next step is more high-quality Mn/L2 instance
data and real-domain adaptation, not another decoder-only smoke run.

### Alternative decoder/backbone comparison

A DeepLabV3+ decoder with MiT-B3 encoder was initialized from the local
Mask2Former encoder and trained with the encoder frozen:

```text
real repeats: 2
synthetic exact charts: 500
image size: 640
epochs: 3
```

| Epoch | Binary IoU | Oracle-K LR0.5 |
| --- | ---: | ---: |
| 1 | 0.382 | 2.0% |
| 2 | 0.392 | 3.5% |
| 3 | 0.406 | 11.8% |

The model is stable and improving, but remains below the Mask2Former/adaptive
alternative. It is not promoted.

### Mn pseudo-trajectory foreground pilot

Five Mn PDFs produced six `A_union` panels, three B and one C. A two-epoch
warm-start with the A_union panels reached validation LR0.5 30.5% then 28.0%,
below the existing local alternatives. No hold run was opened and the
checkpoint was not promoted.

### Balanced official warm-start, five-epoch budget

A second official warm-start increased real repeats from 2 to 4:

| Epoch | Real IoU | Real pred fg ratio |
| --- | ---: | ---: |
| 0 | 0.4931 | 0.0374 |
| 1 | 0.4829 | 0.0352 |
| 2 | 0.5066 | 0.0414 |
| 3 | 0.5053 | 0.0372 |

Epoch 2 was best. Training was stopped after epoch 3 because the validation
metric plateaued. The official hybrid on five panels still produced only 10%
LR0.5 with exact K, so foreground improvement did not translate to the final
curve assignment.

### Plot-area normalized Plottracer fallback

The original Plottracer evaluation skipped 29 L1 hold panels because the
annotation had no axis geometry. A fallback now detects the plot rectangle and
supplies normalized reference points `(0,0)`, `(1,0)`, `(0,1)`.

Results on the 29 previously skipped panels:

| Result | Count |
| --- | ---: |
| Recovered with exact K | 25 |
| Remaining errors | 4 |
| Rescued LR0.5 | 33.73% |

Combining the 59 original Plottracer successes, 25 rescued panels and adaptive
fallback for the remaining 6 gives:

| Hybrid | LR0.5 | LR0.6 | LR0.7 |
| --- | ---: | ---: | ---: |
| Previous Plottracer-first hybrid | 39.81% | 26.30% | 9.17% |
| With normalized Plottracer rescue | **41.22%** | **26.70%** | **9.94%** |

The rescued coordinate space is normalized pixel, not real units. Runtime
results are marked degraded and require review before any physical
calculation.

Reproduce the combined metric with:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/combine_l1_hybrid.py \
  --plottracer eval/l1_plottracer_90.json \
  --rescue eval/l1_plottracer_missing_axis_fallback.json \
  --adaptive eval/l1_tracer_adaptive_hold90_full.json \
  --output eval/l1_hybrid_axis_fallback_hold90.json
```

### Detected-area remove-grid fallback

A deterministic eight-panel pilot compared preprocessing inside the fallback:

| Variant | LR0.5 | LR0.6 | LR0.7 |
| --- | ---: | ---: | ---: |
| Base plot-area fallback | 8.33% | 0.00% | 0.00% |
| `--remove-grid` | **20.83%** | 12.50% | 8.33% |
| CLAHE | 14.58% | 8.33% | 0.00% |
| CLAHE + `--remove-grid` | 14.58% | 8.33% | 4.17% |

Grid removal was integrated only for detected-plot-area fallback; CLAHE was
not used. A full rerun on all 29 previously skipped panels completed without
errors:

| Metric | Old rescue, 25 successful panels | New rescue, 29 panels |
| --- | ---: | ---: |
| Panel coverage | 25/29 | **29/29** |
| Exact curve count | 100% of successful | **100%** |
| LR0.5 | 33.73% | **34.02%** |
| LR0.6 | 17.80% | **21.38%** |
| LR0.7 | 8.80% | **14.66%** |

On the same 25 panels, LR0.5 was 29.80%, LR0.6 was 17.47% and LR0.7 was
11.00%. Thus the integrated fallback trades some mid-IoU matches on previously
successful panels for coverage and materially better high-IoU trajectories.

| Hybrid | LR0.5 | LR0.6 | LR0.7 | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: |
| Previous rescue | 41.22% | 26.70% | 9.94% | 0.4093 |
| Remove-grid rescue | **41.33%** | **27.17%** | **11.30%** | **0.4101** |

Artifacts:

```text
eval/axis_fallback_variants_val8.json
eval/l1_plottracer_missing_axis_remove_grid.json
eval/l1_hybrid_axis_remove_grid_hold90.json
```

### Crossing-aware trajectory postprocessing

A conservative tail-reassignment experiment was evaluated on the 16 panels
classified as `crossing_instance_assignment`. At each estimated intersection,
curve tails were swapped only when tangent and endpoint continuity improved by
at least a fixed margin. A generic gap/spike repair variant was evaluated on
the same predictions.

| Variant | LR0.5 | LR0.6 | LR0.7 | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: |
| Plottracer baseline | **16.35%** | **8.02%** | **1.25%** | **0.2917** |
| Gap/spike repair | 14.27% | 8.02% | 0.00% | 0.2906 |
| Crossing tail reassignment | 14.27% | 5.94% | 1.25% | 0.2764 |
| Crossing + gap/spike | 15.31% | 5.94% | 0.00% | 0.2756 |

This is a negative result. The production baseline is retained. The failure is
not merely an identity swap after a clean intersection: candidates are often
missing, mixed with annotation strokes, or already merged before postprocessing.
The next response must come from instance-level supervision or stronger source
data, not another trajectory swap heuristic.

Artifacts:

```text
eval/l1_crossing_repair_hold16.json
eval/l1_crossing_predictions.json
eval/cache/crossing_repair/
```

### Mn round-2 foreground fine-tune

The completed Mn mining run produced 32 panels: 30 `A_union`, one B and one C.
A three-epoch foreground warm-start used:

```text
94 L1 calibration panels x 8 real repeats
1,000 corrected exact synthetic charts
30 A_union panels x 4 pseudo repeats
production checkpoint initialization
encoder frozen; FPN/decoder/head trained
lr 2e-5, batch 2, image 640
```

| Epoch | Train loss | IoU | F1 | Validation oracle LR0.5 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.2523 | **0.4976** | **0.6646** | **31.50%** |
| 2 | 0.2102 | 0.4910 | 0.6586 | 30.50% |
| 3 | 0.1962 | 0.4475 | 0.6183 | 31.50% |

Early stopping selected epoch 1. A validation threshold sweep on the same
20 article-disjoint panels found the candidate maximum at threshold 0.6:

```text
candidate LR0.5        32.83%
candidate mean IoU     0.3420
production LR0.5       35.50%
production mean IoU    0.3575
```

The candidate is a negative result and was not evaluated on the locked
90-panel hold. The cause is consistent with previous analysis: Mn labels are
model-derived union trajectories, not independent instance supervision. They
change the real domain mix but do not provide the curve-identity signal that
the current failure modes need.

Agent job:

```text
job_beaa7f0b20884467a839
```

Verified result artifacts:

```text
97472c21aea0afc0_323619ee  metrics.csv
01551686be1cfeed_b90f4617  best checkpoint
```

The training operation is now reproducible through `model.finetune`; it does
not require a hand-written shell command.

### Manifest-backed centerline + embedding run

The persistent instance dataset was used for a five-epoch early-stopped
centerline + embedding run. Best purity was 83.69% at epoch 2, but initial
embedding LR0.5 remained 0%, centerline F1 18.16%, and foreground IoU only
0.063 because the foreground head over-predicted almost every pixel.

Threshold calibration separated the branches:

```text
threshold 0.5: embedding LR0.5 34.17%, foreground IoU 0.545
threshold 0.7: embedding LR0.5 39.17%, foreground IoU 0.430
```

One-time hold evaluation at threshold 0.7 produced LR0.5 30.11%, purity
86.43%, foreground IoU 0.404, and instance coverage 0.425. This does not beat
production and is not promoted. The centerline branch remains rejected.

A subsequent v2 dataset corrected degenerate and truncated crops. The same
checkpoint improved to 32.34% on the corrected 89-panel hold. A fresh v2
retrain reached 32.17% validation and 31.84% hold, with purity 89.50%,
centerline F1 19.78%, and instance coverage 47.66%. It remains a research
candidate and is not promoted.

Embedding + LAB + spatial feature fusion reached 38.17% on the 20-panel
validation split but only 29.85% on the 89-panel hold. The validation gain was
therefore rejected as hyperparameter overfitting; the fusion weights were not
integrated.

Query-only inference corrected an evaluation error where the aux head
over-predicted foreground. With `model.eval()`, v2 hold query-only reached
30.75% LR0.5. A Tversky precision-aware decoder fine-tune did not improve the
stable result and collapsed centerline F1 to 1.9%. Train-derived foreground
fraction calibration raised hold foreground precision to 66.3% but reduced
LR0.5 to 28.1%, so it remains a precision-first review candidate only.

An independent precision decoder was then trained with all other branches
frozen. It preserved centerline F1 at 19.78%, but after four epochs foreground
IoU was only 44.5% and LR0.5 reached 34.67% on validation. Implied foreground
precision remained below the query baseline, so no hold evaluation or
promotion was performed.

Adding 30 Mn A_union panels as union-only real-domain data slightly raised
precision-decoder validation LR to 37.17%, but foreground IoU fell to 42.0%.
The pseudo-data branch was rejected. The seeded-hysteresis precision profile
was retained as a separate Agent tool: it reached 66.6% hold foreground
precision with 28.35% LR0.5 and is explicitly marked for review.

## Planned comparison table

| Method | Curve count accuracy | LR0.5 | LR0.6 | LR0.7 | Inst-F1 | DTW | P90 coordinate error | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official paper | pending | 45.8% | 35.5% | 11.8% | 0.942 | pending | pending | 1.5 s |
| OpenCV fallback | pending | pending | pending | pending | pending | pending | pending | pending |
| Plottracer | pending | pending | pending | pending | pending | pending | pending | pending |
| Retrained foreground | pending | pending | pending | pending | pending | pending | pending | pending |
| SAM2 refinement | pending | pending | pending | pending | pending | pending | pending | pending |

## Stage diagnostics

Every run should record:

- axis detection method and success;
- legend detection success;
- foreground fraction and fallback activation;
- requested curve count and count provider;
- separation cluster count and area filtering;
- calibration method and synthetic-tick status;
- abstention count;
- per-curve pixel and real-coordinate points;
- runtime and model/source versions.

## L2 contamination audit

The project 100-panel test set was compared against L2 using image filename,
panel stem, file SHA-256 and source-paper metadata:

```text
direct image overlap:             100 / 100
content SHA overlap:              100 / 100
source papers represented:        100
L2 paper-closure panels:          258
same-paper sibling panels:        158
```

L2 is therefore excluded from the current training route. It may be used later
only as a separately reported research experiment after excluding the test
paper closure, never as an input to the locked hold or project-test claims.

## Mn structural quality gate

An image-level visual audit found that Plottracer could connect a real curve to
annotation text and a dashed guide. The previous Mn gate accepted it as
`A_union` because it checked monotonicity, span, ink and point count but not
path discontinuities.

The gate now also checks:

```text
maximum y jump / image height
number of jumps above 0.15 image height
path length / x span
minimum points per curve
minimum x span / image width
```

Re-grading the first 32 Mn rows reduced accepted panels from 30 to 14 and
accepted curves from 133 to 52. The rejected set remains available for review,
but is not used for centerline training.

## High-resolution centerline branch

The corrected training mixture contains:

```text
94 L1 training panels
2,799 plot-crop-consistent exact/capture synthetic panels
14 structurally valid Mn A_union panels
```

The high-resolution decoder improved the model-internal validation centerline
F1 from 9.63% after epoch 1 to 13.49% after epoch 2, but Chamfer remained
23.91 px at the fixed 0.5 threshold. The production gate was not met.

Trajectory experiments separated two roles:

| Method | Validation LR0.5 | Hold LR0.5 |
| --- | ---: | ---: |
| centerline pixels as identity seeds | 15.00% | not opened |
| foreground as identity seeds + centerline refinement | **36.50%** | **23.31%** |
| foreground fusion substituted into every official axis-rescue panel | - | **37.50%** |
| current Axis YOLO + raster-index hybrid | - | **48.17% panel / 53.69% curve-weighted** |

The validation gain did not transfer to hold. The centerline checkpoint is
therefore retained as a research artifact only and is not promoted.

## Full corrected-data foreground ablation

The new exact synthetic generator was audited for crop semantics and resumable
randomness. The final `foreground_v4_exact_5000_seed2026_v2` set contains:

```text
5,000 panels
14,920 curve instances
557,989 ordered points
14,920 exact masks
zero non-finite points
```

Three foreground experiments were run from the production checkpoint:

| Training mixture | Objective | Val LR0.5 | Val IoU | Decision |
| --- | --- | ---: | ---: | --- |
| v4 exact 1,000 | query-first, aux 0.05, LR 2e-6 | 28.00% | 47.68% | reject |
| same + 1 continuation epoch | query-first, LR 1e-6 | 27.83% | 47.83% | reject |
| all 7,799 corrected synthetic, 1 epoch | query-first, aux 0.05, LR 5e-7 | 23.83% | 42.53% | reject |
| all synthetic + Mn, aux-heavy, LR 2e-5 | legacy aux-heavy objective | 3.00% | 4.53% | stopped, collapsed |

The full-data result remains below the production candidate. Synthetic volume
is therefore not the limiting factor. The production hybrid is now:

```text
Plottracer-first + Axis YOLO normalized rescue + adaptive fallback
hold panel-mean LR0.5 = 48.17%
hold curve-weighted LR0.5 = 53.69%
```

No candidate checkpoint was promoted.

## Overlap-ignore instances and staged auxiliary training

Generated `l1_instance_v3_overlap_ignore`:

| Split | Panels | Curves | Ignored overlap pixels |
| --- | ---: | ---: | ---: |
| train | 94 | 207 | 16,257 |
| val | 20 | 45 | 5,089 |
| hold | 89 | 201 | 18,935 |

Each panel has per-curve masks, centerlines, and an explicit ignore mask at
mask intersections. A 50-task active-correction queue was generated at:

```text
data/annotation_queues/l1_instance_review_v1/
```

Panels are ranked by overlap ratio, curve count and overlap pixels; each task
contains a colored instance overlay and a yellow crossing region.

Staged model results:

| Stage | Val LR0.5 | Val union IoU | Val centerline F1 | Chamfer |
| --- | ---: | ---: | ---: | ---: |
| centerline-only auxiliary | 10.00% | 23.41% | **76.50%** | **3.30 px** |
| query-only Hungarian from embedding-v2 | 15.00% | 23.19% | 79.01% | 2.54 px |

The centerline auxiliary branch passes its own quality gate. Query Hungarian
still destabilizes the query mask head even after freeze separation, so stage
2 is rejected. The centerline checkpoint remains an auxiliary candidate, not a
production foreground replacement.

## Candidate router v1

The first router was trained on the 20-panel validation candidate table using
label-free features: candidate rank, predicted count, error status, axis source
and centerline quality. It did not use LR or GT as inference inputs.

On hold it selected exactly:

```text
Plottracer 59
axis rescue 29
adaptive     2
centerline   0
```

Router and production both reached LR0.5 41.33%, gain 0. The promotion gate
correctly failed. The router output is at `eval/candidate_router_v1.json`.

An attempted 94-panel Plottracer candidate expansion encountered per-image
subprocess timeouts. Partial chunk results were excluded rather than mixed into
router training. Adaptive and combined-centerline train candidates completed,
but a router without a complete Plottracer column is not accepted. Router v1
therefore remains a validation-only pilot until the candidate table is complete.

Mn expansion reached 70 unique panels, 37 A_union panels and 194 accepted
curves before the latest training pass paused it for GPU availability.

## Combined embedding + full-resolution centerline

The stable embedding-v2 query/embedding decoder and the stage-1 full-resolution
centerline decoder were merged into:

```text
training_runs/combined_embedding_centerline_stage1.pt
```

At fixed threshold 0.3 and embedding-only instance features:

| Split | LR0.5 | LR0.6 | LR0.7 | Centerline F1 | Chamfer |
| --- | ---: | ---: | ---: | ---: | ---: |
| train 94 | 50.41% | 25.21% | 10.37% | 58.23% | 6.20 px |
| val 20 | 32.50% | 7.83% | 0.0% | 59.22% | 6.21 px |
| hold 89 | 31.59% | 17.98% | 8.33% | 60.24% | 8.69 px |

This is a sound centerline auxiliary branch but does not beat the production
hybrid. It remains a candidate component for routing and local repair.

## Official Axis YOLO rescue

The offline Plottracer evaluator now runs the released Axis YOLO before the
local plot-area fallback. On the same 29 panels:

| Rescue | LR0.5 | Mean matched IoU |
| --- | ---: | ---: |
| old plot area + remove-grid | 34.02% | 0.3594 |
| Axis YOLO, no grid removal, before index correction | 38.68% | 0.3970 |
| Axis YOLO + validated raster index correction | **50.06%** | **0.4294** |
| Axis YOLO + remove-grid | 36.03% | 0.3864 |

Validation exposed a systematic Plottracer raster offset. A 5×5 index-shift
grid uniquely selected `(-1,-1)`, raising validation LR0.5 from 38.50% to
45.75%. The factory's raster convention confirms a bottom-left pixel-centre
origin; calibrated physical coordinates are not shifted.

The final combined 90-panel result is:

```text
panel-mean LR0.5 48.17% / LR0.6 31.78% / LR0.7 15.41%
```

Curve-weighted aggregation over 203 GT curves gives:

```text
LR0.5 53.69% / LR0.6 34.98% / LR0.7 19.21%
```

The released README states `LR_0.5 on n=90` but does not publish its
aggregation implementation. Both panel-mean and curve-weighted values are
therefore retained. Output:

```text
eval/l1_hybrid_axis_yolo_pixel_offset_hold90_v3.json
```

Smoothing/postprocess sweep was also tested. Median, moving-average,
Savitzky-Golay and Hampel variants did not improve LR0.5; most reduced it, so
none were promoted.

Step-best foreground reached only 17.82% on rescue-29 and did not beat the
existing candidate set on any panel. It is rejected. Candidate routing still
fails promotion: the corrected panel router reduced rescue LR0.5 from 36.18%
to 33.82%, so the no-switch baseline remains active.

