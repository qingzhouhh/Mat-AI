# LR0.5 Push Toward the Official Reference

## Evaluation contract

The official paper reference is LR0.5 45.8%. The active production result
before this experiment was 41.33% on the 90-panel hold split.

This experiment keeps the following controls:

- candidate parameters are selected from train/validation only;
- the 89/90-panel hold split is used for final acceptance;
- curve count remains oracle/exact in the candidate comparison;
- L2 is not used for training;
- an oracle route is diagnostic only and is never reported as a deployable
  accuracy.

## Axis YOLO rescue

The previous offline rescue adapter skipped panels without annotation axis
geometry and used `detect_plot_area` plus `--remove-grid` as the normalized
fallback. For those panels the new evaluator runs official Axis YOLO first and
uses the detected plot box before the local plot-area detector. The production
runtime has one additional first attempt: Plottracer's own automatic axes.

Patch:

```text
scripts/evaluate_l1_plottracer.py
```

The adapter now supports:

```text
--detect-missing-axes
--force-detected-axes
--split-json / --split-key
--stride
--resume
```

Hold results on the same 29 missing-axis panels:

| Rescue candidate | LR0.5 | Mean matched IoU |
| --- | ---: | ---: |
| old plot-area + remove-grid | 34.02% | 0.3594 |
| Axis YOLO, no grid removal | **38.68%** | **0.3970** |
| Axis YOLO + remove-grid | 36.03% | 0.3864 |
| local adaptive foreground | 29.31% | 0.3436 |
| combined centerline | 24.54% | 0.3033 |
| step-best foreground | 17.82% | 0.2735 |

Axis YOLO was selected on all 29 panels. Compared with the old rescue it was
better on 7, equal on 19 and worse on 3. The result establishes that automatic
axis detection is useful, while unconditional grid removal loses about 2.64
rescue points.

Before correcting the raster coordinate convention, the Axis YOLO candidate
gave:

```text
panel-mean LR0.5      42.83%
curve-weighted LR0.5  45.81%
```

## Raster pixel-index correction

Plottracer documents raster positions with a bottom-left pixel centre at
`(0.5, 0.5)`. Evaluation and MatCurvs annotations use top-left array indices.
The adapter therefore applies a raster-only `(-1, -1)` index correction before
rasterization. `real_points` and calibrated data coordinates are unchanged.

The correction was selected on validation:

| Split / subset | Before | After |
| --- | ---: | ---: |
| validation 20 LR0.5 | 38.50% | **45.75%** |
| Axis rescue 29 LR0.5 | 38.68% | **50.06%** |
| original Plottracer success subset, hold 59 | 46.33% | **48.87%** |

The factory documents a `0.5` pixel-centre origin; the final index mapping was
validated empirically because the rasterizer rounds calibrated continuous
coordinates to integer array indices. A 5×5 shift grid on validation selected
`(-1, -1)` uniquely; the same transform improved the independent hold split.

## Final hold result

The final 90-panel hybrid is:

```text
panel-mean LR0.5      48.17%
panel-mean LR0.6      31.78%
panel-mean LR0.7      15.41%
curve-weighted LR0.5  53.69%
curve-weighted LR0.6  34.98%
curve-weighted LR0.7  19.21%
mean matched IoU      0.4367
```

Both aggregations exceed the released 45.8% reference. The released README does
not publish the aggregation implementation, so both remain explicit. This is
still an alternative extraction chain, not a reproduction of the unreleased
official checkpoints. Curve count remains oracle K in this comparison.

Combined output:

```text
eval/l1_hybrid_axis_yolo_pixel_offset_hold90_v3.json
```

## Candidate complementarity

The per-panel best among old rescue, Axis YOLO, adaptive foreground and the
combined centerline has a diagnostic hold ceiling of:

```text
46.94% LR0.5
```

This exceeds 45.8%, but the number uses ground-truth LR to choose a candidate.
It is therefore a routing upper bound, not a result that can be deployed.

The practical requirement is a label-free selector. It must recover about
12.5 additional rescue points relative to the Axis YOLO candidate. Candidate
router v1 failed this promotion gate and remains diagnostic only.

The corrected router also fixed two implementation bugs:

1. `predict_proba` selected only candidate row zero, forcing the first
   candidate for every panel;
2. training Plottracer baseline and hold Axis YOLO baseline were not mapped to
   a shared `baseline` role.

After both fixes, a panel-level baseline-vs-alternative router still selected
too many centerline fallbacks and reduced fallback LR0.5 from 36.18% to 33.82%.
A probability-margin sweep selected the no-switch policy on validation. The
router remains disabled.

## Rejected model directions

### Step-best official-IoU foreground

Checkpoint:

```text
training_runs/l1_foreground_official_iou_headonly_stepbest_v1/
mask2foremer_l1_q12_d3_h256_best.pt
```

Validation LR0.5:

```text
33.00%
```

Rescue-29 LR0.5:

```text
17.82%
```

It did not beat the existing candidate set on any rescue panel. It is removed
from the candidate pool.

### Official fixed TTA

The fixed 512/768/1024 + flip configuration reached validation LR0.5 19.25%,
below the non-TTA candidates. It is rejected.

### Combined centerline feature grid

The best validation combination remained 32.5% LR0.5, with no improvement over
the production candidate. Centerline remains useful as one fallback candidate
for a small number of panels, not as a replacement foreground model.

### Trajectory smoothing

Median, moving-average, Savitzky-Golay and Hampel cleanup were evaluated over
cached validation trajectories. The best Hampel variant kept LR0.5 at 43.5%
under the experimental rasterizer and changed mean IoU by only about 0.0005.
Most variants reduced LR0.5. Smoothing was rejected.

## Decision

The deployed production candidate is:

```text
Plottracer on successfully detected panels
-> Axis YOLO + normalized Plottracer on rescue panels
-> raster bottom-left to top-left index correction
-> adaptive fallback only when automatic tracing is unavailable
```

The candidate router remains disabled. The Axis/coordinate path was promoted
because it passed validation and the independent hold promotion gate.
