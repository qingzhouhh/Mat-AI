# Centerline and LR Improvement Plan

Updated: 2026-12-12

## Why foreground-only training plateaued

LR0.5 is a curve-level metric. A panel contributes a successful curve only
when instance separation and trajectory reconstruction produce a curve whose
pixel mask has IoU at least 0.5 with the corresponding manual curve. Higher
foreground-union IoU therefore does not guarantee a higher LR.

The previous failure decomposition showed:

```text
88 / 90 panels recovered the correct curve count
49 / 88 correctly counted panels still had LR0.5 = 0
```

The bottleneck is therefore instance assignment and trajectory continuity,
not only foreground coverage.

## Data policy

The locked evaluation assets are:

```text
L1 train: 94 panels
L1 validation: 20 panels
L1 leakage-clean hold: 89 panels
project test: 100 panels
```

The 100 project test images are all present in L2. L2 also contains 158
sibling panels from the same 100 source papers. L2 is disabled in the current
production training route because:

1. it overlaps the project test set directly;
2. even after excluding those 258 panels, L2 remains an official benchmark
   layer and its labels are model-generated;
3. L2 labels were produced by MatDeplot plus an LLM judge, so training on them
   would partly distill the system being evaluated.

The leakage-safe candidate pool is documented in
`docs/L2_TRAINING_READINESS.md`: after excluding the project-test, L1 hold and
L1 validation paper closures, 3,525 panels remain for a separate research
experiment. No L2 path is enabled in production training until the promotion
gates pass, and an L2-trained result must never be mixed into L1 hold or
project-test claims.

The current centerline training sources are:

```text
94 L1 manual panels, repeated to preserve a real-data floor
7,799 corrected exact/capture synthetic charts
14 structurally valid Mn A_union real-PDF panels
```

The hard `capture_simulation_v2_500` set is excluded because its annotations
retain hidden trajectories under opaque occluders. Legacy `foreground_v1/v2`
are also excluded from centerline training because they use full-figure image
coordinates rather than the plot-crop space used at inference. Both remain
available for controlled ablation and hard evaluation.

Additional Mn data is generated from the 234-PDF corpus with:

```text
PDF SHA-256 deduplication
panel image SHA-256 deduplication
paper-disjoint provenance
A_union quality gate
no secret or project-test documents
```

## High-resolution centerline

The previous centerline head consumed the mask-decoder feature map and emitted
logits at roughly half the network input resolution. It also used a one-pixel
target and a single BCE+Dice objective.

The new branch is independent from the foreground mask decoder:

```text
frozen MiT-B3 encoder
-> four-level FPN centerline decoder
-> 2x + 2x learned upsampling
-> full-resolution one-channel centerline logits
```

Training targets use a 2 px polyline rasterized into a lightly blurred heatmap.
The objective is:

```text
distance-weighted BCE
+ Dice
+ soft distance-to-centerline penalty
```

Only the new decoder is trained. Foreground weights and the shared encoder
remain unchanged, preventing the centerline objective from damaging the
production foreground model.

Evaluation reports:

```text
2 px tolerant centerline precision / recall / F1
strict skeleton-overlap F1
symmetric Chamfer distance
```

Skeletonization is applied to both prediction and target before curve-level
scoring because the production tracer consumes a thin path, not the width of
the rendered stroke.

## LR recovery

Centerline probability is not itself a curve instance. The next stage is:

```text
high-resolution centerline
-> embedding/LAB/spatial assignment
-> one ordered path per curve
-> continuity and crossing repair
-> coordinate calibration and export
```

The centerline branch is admitted to this stage only if validation reaches:

```text
centerline F1 >= 0.30 at 2 px tolerance
centerline Chamfer <= 3 px
no foreground degradation
```

The trajectory candidate is then compared with the production hybrid on the
same 20 validation panels and oracle curve count. A checkpoint is not promoted
unless validation improves. The 89-panel hold is opened once after validation
selection.

## Data expansion

New synthetic data uses a new random seed and does not duplicate existing
annotations:

```text
foreground_v4_exact_5000_seed2026_v2
```

The exact set carries one visible mask per curve. It was regenerated with an
independent seed per image after a resume audit found that a shared RNG could
repeat combinations. The new directory has 5,000 annotations, 14,920 curve
instances, 557,989 points, all exact masks present and zero non-finite points.

Combined corrected synthetic totals:

```text
7,800 annotation files
23,192 curve instances
867,162 ordered points
21,692 exact curve masks
```

More synthetic copies from the same 203 source curve shapes do not replace
real-paper diversity, so the real-data floor and paper-level split remain
mandatory.

## Promotion gate

A candidate must record:

```text
data manifests and source hashes
centerline metrics
foreground precision / recall / IoU
instance purity
validation LR0.5 / LR0.6 / LR0.7
one-time hold result after selection
checkpoint SHA-256
```

The production checkpoint remains:

```text
training_runs/l1_foreground_20261210/
mask2foremer_l1_q12_d3_h256_best.pt
```

until every gate passes.
