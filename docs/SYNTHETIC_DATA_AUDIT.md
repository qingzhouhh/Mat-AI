# Synthetic Foreground Data Audit

## Why this audit exists

Adding 3,000 union-mask synthetic charts improved validation foreground IoU to
0.508, but the end-to-end Plottracer-first hybrid fell from 39.81% to 39.35%.
That is negative transfer. The data was audited before changing the model
objective.

Audit tool:

```text
scripts/audit_synthetic_foreground.py
eval/synthetic_foreground_audit_v2.json
eval/foreground_v3_exact_1000_audit.json
```

## Defects found

### 1. Full figure instead of plot crop

Real L1 training and runtime inference crop to the axis plot rectangle. The old
synthetic set trained on the whole Matplotlib figure, including title, tick
labels, legends outside the axes and large margins.

Distribution evidence at 640 px:

| Source | Foreground fraction |
| --- | ---: |
| Real L1 | 0.0463 |
| Old synthetic v2 | 0.0284 |
| Corrected axes-crop synthetic | 0.0415 |

This was a direct train/inference domain mismatch.

### 2. Continuous labels for marker-only and dashed curves

The old annotation stored only ordered points. The loader connected every pair
with a continuous three-pixel polyline.

About 20% of charts were marker-only. Dashed, dotted and dash-dot curves were
also labelled as if they were solid. A marker-only 500-image sample had:

```text
annotated midpoint ink support: 0.376
```

In other words, most connecting segments were labelled foreground although no
visible curve existed there.

### 3. No per-line visual metadata

Old annotations had zero counts of `render` metadata. The loader could not
reproduce:

- line style and dash gaps;
- marker-only trajectories;
- marker shape and size;
- exact rendered line width.

### 4. Possibly invisible marker-only curves

The old marker style sampled from `[None, o, s, ^, D]`. A curve could therefore
have `linestyle=None` and `marker=None`, producing no visible curve while the
annotation still contained a labelled polyline.

### 5. Real data was underweighted

The expanded run used 376 real samples and 3,000 synthetic samples. Only about
11% of sampled examples were real. The official recipe explicitly uses a real
repeat of 64 and a real weight of 3.

Increasing synthetic volume without preserving a real-data floor shifts the
effective training distribution toward clean synthetic plots.

### 6. Source diversity is not equivalent to image count

The synthetic set has thousands of transformed images but originates from 203
real L1 curve shapes in the 94-panel training split. Image count is not the
same as independent material-chart information.

## Corrected generator

The generator now provides:

- plot-crop images matching the runtime input domain (`--full-chart` remains
  available for visual demos);
- per-line color, marker, line style, line width and marker size metadata;
- marker-only curves forced to a visible marker;
- a separate exact binary mask rendered by Matplotlib for every curve;
- exact style masks after perspective and cropping transforms;
- hard occlusion removed from masks and point labels.

Audit of 500 corrected images:

```text
annotations with render metadata: 1,489 lines
images with a visible line: 500/500
exact-mask ink support: 0.981
foreground fraction: 0.0415
no annotation point outside image bounds
no invisible line candidate
```

## Corrected datasets

```text
foreground_v3_exact_1000_seed42/
foreground_v3_exact_1000/
capture_exact_v1_300/
```

These are not replacements for real data. They are corrected simulation data
for controlled pretraining/fine-tuning.

## Training corrections

Training loaders now:

- load one exact mask per curve when `mask_path` exists;
- preserve marker-only/dash gaps instead of rasterizing continuous polylines;
- filter synthetic annotations with zero remaining curves;
- use the same article-disjoint L1 split and locked 90-panel hold.

The next ablation keeps the image count, optimizer, learning rate, seed and
real repeats fixed:

```text
A: selected checkpoint + old synthetic v1 1,000
B: selected checkpoint + exact synthetic v3 1,000
```

Only the data crop and mask semantics change. A model improvement is accepted
only if the same 20-panel validation split improves and the 90-panel hold does
not regress.

## Controlled A/B result

| Model | Best validation LR0.5 | Validation IoU | Hold standalone LR0.5 | Hold adaptive LR0.5 |
| --- | ---: | ---: | ---: | ---: |
| Production checkpoint | 31.5% | - | 26.67% | 30.74% |
| Warm start + old v1 | 32.17% | 0.4906 | 24.67% | not run |
| Warm start + exact v3 | **32.17%** | 0.4906 | **25.13%** | **30.80%** |
| Exact v3 + 4x more real repeats | 32.17% | 0.4836 | not run | not run |

The corrected data improves the hold result relative to the old synthetic data
by about 0.46 points, but it still does not beat the production checkpoint.
Increasing real repeats also does not improve validation.

Conclusion:

- the old synthetic data had real correctness and domain mismatches;
- fixing them removes negative transfer, but does not solve the model target;
- foreground union training is saturated;
- the next gain must come from an instance representation or a different
  pretrained base, not another round of foreground image count increases.
