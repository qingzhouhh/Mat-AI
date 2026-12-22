# Model Route V2

Superseding update (2026-12-12): the active centerline/LR route, leakage
policy, full-data mixture and promotion gates are now maintained in
`docs/CENTERLINE_LR_PLAN.md`. L2 is disabled in production training because
all 100 project-test images are contained in L2. A separate leakage-safe
weak-supervision experiment is scoped in `docs/L2_TRAINING_READINESS.md`.

## Objective

Move MatCurvs from foreground-union learning to instance-aware curve
representation without repeating the failed strategy of adding synthetic union
masks or short decoder-only fine-tunes.

The production hybrid remains an alternative while this model route is
evaluated:

```text
Plottracer-first + Axis YOLO normalized rescue + adaptive fallback
panel-mean LR0.5 = 48.17%
curve-weighted LR0.5 = 53.69%
```

The rescue keeps grid lines after a successful Axis YOLO detection; grid
removal is used only when Axis YOLO is unavailable. Raster Plottracer points
receive the validated `(-1, -1)` pixel-index correction; calibrated physical
coordinates are unchanged.

## Current instance dataset

Agent operation:

```text
model.instance.dataset.build
```

Generated dataset:

```text
data/model_datasets/l1_instance_v1/
```

Contents per curve:

```text
manual L1 polyline
3 px visible instance mask
1 px centerline
crop coordinates
source paper/image/annotation
curve count
LAB color signature
```

Split audit:

| Split | Panels | Curves | Papers | Rejects |
| --- | ---: | ---: | ---: | ---: |
| train | 93 | 203 | 67 | 1 |
| val | 20 | 45 | 17 | 0 |
| hold | 88 | 199 | 70 | 2 |

Paper overlap:

```text
train/val  = 0
train/hold = 0
val/hold   = 0
```

The one train and two hold rejects failed minimum point/span or visible-mask
gates. They remain recorded in each manifest.

## Stage A: centerline + embedding representation

Model:

```text
frozen MiT-B3 shared encoder
-> foreground decoder
-> centerline decoder/head
-> independent 16-D normalized embedding decoder
```

Training should be at least 10 epochs, not the previous three-epoch smoke.
Use:

```text
real L1 instance repeats: 4-8
corrected exact synthetic: 500-1000
overlap pixels excluded from embedding pull/push
max 512 pixels per curve per update
```

Metrics before final LR:

```text
centerline F1 / Chamfer
embedding cluster purity
embedding NMI
per-instance cluster recall
foreground union IoU
```

Gates:

```text
embedding purity >= 0.70
centerline F1 >= 0.30
foreground IoU not below production by more than 0.02
```

If these fail, do not spend time on Hungarian query training.

## Stage B: query instance supervision

Use:

```text
12 queries
Hungarian matching against per-curve masks
matched-query BCE + Dice
unmatched-query no-object loss
optional query diversity constraint
```

The current L1 dataset is sufficient for a small pilot, but not for a final
model. Target additional data:

```text
A_instance panels: 50-100
total independent curve instances: 150-300
```

The candidate must beat the production foreground instance/adaptive path on
the fixed 20-panel validation set before opening the hold.

## Stage C: trajectory recovery

Only after Stage A/B has useful instance purity:

```text
embedding seeds
-> multi-track path search
-> monotonic/curvature constraints
-> mutual exclusion
-> crossing continuity
-> marker-only association
```

Trajectory repair should not be used to compensate for a wrong union mask.
The prior crossing-tail experiment was negative for this reason.

## Stage D: chain integration

The final router must compare candidates per panel:

```text
official
Plottracer
axis-normalized rescue
instance model
SAM2 local refinement
```

Selection score:

```text
curve count agreement
centerline continuity
instance separation
axis calibration residual
foreground/ink consistency
```

The production checkpoint is replaced only when the complete hybrid improves
on validation and then on the locked hold.

## Agent operations

```text
model.instance.dataset.build
model.instance.embedding.train
model.finetune
```

Both run as durable jobs with heartbeat, timeout, cancellation and artifact
registration. The dataset builder currently completed as:

```text
job_403b70e4b4ef4178b195
```

Artifacts include the dataset report and train/val/hold manifests.

The manifest-backed embedding trainer is exposed as
`model.instance.embedding.train`. It validates centerline F1, embedding
cluster purity and embedding LR at every epoch and selects checkpoints by
`(purity, LR)`.

## Stop rules

Stop a model branch when:

- embedding purity does not improve for three epochs;
- training loss falls while validation purity/LR falls;
- foreground IoU falls by more than 0.02;
- only self-generated union pseudo-labels are being added;
- the candidate does not beat production on validation.

Do not open the hold to rescue a failing validation branch.

## First manifest-backed embedding run

Run:

```text
training_runs/l1_instance_embedding_manifest_v3_10e
job_85eff423ba5d4a7e9de6
```

Configuration:

```text
93 train panels x 4
20 validation panels
500 corrected synthetic charts
frozen encoder
independent 16-D embedding decoder
max 10 epochs, min 4, patience 3
```

Training stopped after epoch 5. Best representation epoch was epoch 2:

```text
embedding purity     0.837
embedding LR0.5      0.0 at threshold 0.25
centerline F1        0.182
foreground IoU       0.063
foreground recall    0.9999
instance coverage    0.921
```

The foreground head was severely over-predicting. A threshold calibration
showed the difference between representation and foreground quality:

| Threshold | Embedding LR0.5 | Purity | Foreground IoU | Coverage |
| --- | ---: | ---: | ---: | ---: |
| 0.25 | 0.0% | 84.8% | 0.063 | 0.921 |
| 0.50 | 34.17% | 89.9% | 0.545 | 0.661 |
| 0.70 | 39.17% | 89.9% | 0.430 | 0.461 |

Validation improvement was real but threshold-sensitive. A one-time evaluation
of the embedding branch on the 88-panel manifest hold produced:

```text
LR0.5                 30.11%
embedding purity      86.43%
centerline F1         17.30%
foreground IoU        0.404
instance coverage     0.425
```

This does not beat the production adaptive foreground hold result around
30.74%, so the embedding branch is retained as a research candidate and not
deployed. The centerline branch is rejected for trajectory use.

The next refinement should separate foreground precision from instance
representation:

1. train a high-precision foreground/centerline branch without the synthetic
   foreground distribution dominating;
2. use embedding seeds only after a foreground precision gate;
3. add more A_instance panels before query Hungarian training;
4. optionally unfreeze the last encoder stage only after the data gate passes.

Artifacts:

```text
560e3db2158a435d_2b54c257  embedding metrics.csv
5f1e14918b86b5a3_fd57bd31  embedding_best.pt
9b3bd13738829a98_4a4172e8  one-time hold evaluation
```

## Dataset crop correction and v2 retrain

An instance audit found two hold annotations with curve coordinates extending
beyond the detected axis crop. One degenerate crop was only two pixels wide.
The builder now expands every crop to include the full finite polyline bounds
before rasterization.

Corrected dataset:

```text
data/model_datasets/l1_instance_v2/
job_15b623549144494eb220
train: 94 panels / 207 curves / 68 papers
val:   20 panels / 45 curves / 17 papers
hold:  89 panels / 201 curves / 71 papers
scale anomalies after correction: 0
```

The same checkpoint, evaluated on v2 at threshold 0.7, produced:

```text
v2 validation LR0.5   32.17%
v2 hold LR0.5         32.34%
hold purity           87.64%
foreground IoU        0.407
instance coverage     0.421
```

Validation and hold were unusually consistent, confirming that the corrected
manifest is better behaved. A fresh five-epoch v2 retrain produced:

```text
best epoch             3
validation LR0.5       32.17%
purity                 89.50%
centerline F1          19.78%
foreground IoU         0.433
instance coverage      0.477
v2 hold LR0.5          31.84%
hold purity            87.53%
```

The retrained candidate did not improve hold over the earlier embedding
candidate. It is retained as research evidence, not production.

Artifacts:

```text
0583472d4bc0ed5d_adcb0083  v2 dataset report
61511c118c87d2ea_df934dd6  v2 train manifest
8fc924f6f1b7021d_dc0c0a29  v2 val manifest
be71c65e659cada2_f31c1618  v2 hold manifest
fbf3fb5d8c19f89b_7db4fc10  v2 retrain metrics
655d0b86b4267ced_b21146fa  v2 retrain checkpoint
c54d0c8ca3dcc917_8e3bf258  v2 one-time hold evaluation
```

## Embedding/color/spatial fusion experiment

Validation-only feature fusion showed apparent gains:

```text
embedding + LAB + spatial @ threshold 0.60  LR0.5 38.17%
embedding + LAB           @ threshold 0.70  LR0.5 38.17%
embedding only            @ threshold 0.70  LR0.5 32.17%
```

The fixed fusion choice was then evaluated once on the 89-panel hold:

```text
embedding + LAB + spatial @ 0.60           LR0.5 29.85%
```

The validation gain did not generalize. This demonstrates that a 20-panel
validation split is too small for a multi-parameter fusion search and that
feature-fusion weights must be frozen from a larger inner-validation set.
The fusion candidate is retained as a negative result and is not integrated.

Artifacts:

```text
8d7b1826cfb209c7_1b6d59a8  fusion validation sweep
f29bfb47eb6d117c_d9258871  fusion hold evaluation
```

## Query-first and precision-aware refinement

A foreground-head audit found that the auxiliary head was responsible for
massive over-prediction. Query-only foreground was substantially more stable:

```text
v2 validation query @0.50:
foreground IoU 0.548, recall 0.703

v2 hold query @0.50:
foreground IoU 0.525, recall 0.670
embedding LR0.5 30.75%
purity 87.47%
instance coverage 60.41%
```

The embedding candidate now only ties the production adaptive path rather than
beating it.

A Tversky precision-aware run trained the decoder with `alpha=0.7`,
`beta=0.3`, query-first union loss and a small aux weight. It did not pass:

```text
validation LR after stable eval  ~39%
centerline F1                    ~1.9%
foreground precision             declined
```

Training the shared decoder broke the centerline branch. The checkpoint is not
promoted.

Finally, a train-derived foreground-fraction calibration was evaluated:

```text
validation precision 70.3%, recall 74.2%, IoU 54.9%, LR 36.5%
hold precision       66.3%, recall 72.8%, IoU 51.6%, LR 28.1%
```

This is useful as a precision-first review candidate, but not as the main
extractor. The current conclusion is that precision and trajectory LR cannot
both be improved by more union fine-tuning on the existing data.

Agent evaluation operation:

```text
model.instance.evaluate
```

It now enforces `model.eval()`, so encoder BatchNorm statistics are stable and
reported metrics are reproducible.

Jobs:

```text
job_a4f7a20e40394a0f8719  v2 retrain
job_c9865f7672634652bb10  precision-aware negative run
job_06ef22b5f2bf4580a560  stable validation evaluation
job_1b7df910875046b386bf  stable hold evaluation
```

## Independent precision decoder

To remove task interference, a dedicated precision decoder was added to the
instance model. The encoder, query/centerline/embedding branches were frozen;
only the precision decoder was trained with union BCE/Dice and Tversky
`(alpha=0.7, beta=0.3)`.

Four epochs:

| Epoch | Foreground IoU | Recall | LR0.5 | Centerline F1 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.443 | 0.611 | 21.0% | 19.78% |
| 2 | 0.454 | 0.585 | 28.83% | 19.78% |
| 3 | 0.455 | 0.597 | 32.33% | 19.78% |
| 4 | 0.445 | 0.558 | 34.67% | 19.78% |

Decoupling prevented centerline degradation, but foreground IoU and implied
precision remained below the query baseline. The candidate was not evaluated
on hold and is not promoted.

Job:

```text
job_41397558f30e4ac5a3da
```

Artifacts:

```text
acbb13b378353519_bfebf719  independent precision metrics
2eefeb34e4bce4f4_67a2a0cb  independent precision checkpoint
```

## Mn union-only precision data

The 30 A_union panels were converted into a union-only real-domain set:

```text
data/model_datasets/mn_union_v1c
panels 30, curves 127
mask files use a globally unique panel directory
```

It is valid for foreground/centerline weak supervision only. It is explicitly
not instance identity truth.

An independent precision decoder was trained on L1 + synthetic + Mn union:

```text
validation LR0.5       37.17%
foreground IoU         0.420
foreground recall      0.493
centerline F1          0.198 preserved
```

The extra Mn data slightly raised LR but reduced foreground IoU and precision.
The candidate was rejected without hold evaluation.

## Runtime precision mode

The validated seeded-hysteresis profile is now available as:

```text
matcurvs.extract.precision
MCP tool: extract_curves_precision
```

It combines:

```text
high-confidence query seeds
-> low-threshold connected growth
-> embedding + LAB + spatial clustering
-> precision-first trajectory output
```

Hold characteristics:

```text
foreground precision  66.6%
foreground recall     76.3%
foreground IoU        54.7%
curve LR0.5           28.35%
```

The tool is marked degraded and requires review. It is intended for
precision-first candidate generation, not as a replacement for the main
Plottracer-first hybrid.
