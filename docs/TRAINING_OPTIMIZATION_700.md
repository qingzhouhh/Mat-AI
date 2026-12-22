# Source Expansion to 700 and Training Optimization

Date: 2026-12-13

## Outcome

The source-shape prerequisite is complete:

```text
audited training-eligible unique shapes: 733
explicit 700-shape gate:                 passed
duplicate shape rate:                    0.95%
```

Training optimization then exposed and fixed a synthetic-data RNG collision.
After regeneration, the best useful model result is:

```text
corrected mixed-source exact synthetic + instance/centerline fine-tune
validation LR0.5:       40.17%
locked hold89 LR0.5:    34.19%
previous v2 hold LR0.5: 31.84%
hold gain:              +2.35 percentage points
```

This candidate improves the instance branch. It does not automatically improve
the production hybrid because 88/90 panels use Plottracer or Axis YOLO rescue;
only two panels route to the adaptive foreground/model fallback.

## Leakage policy

The following remained excluded:

- L1 validation20 from training;
- L1 leakage-clean hold90/89 from training and epoch selection;
- project test100 images;
- every paper in the test/hold/validation closures;
- L2 training.

The project test100 is fully contained in L2 and cannot be mixed into training
and later reported as a clean result.

## Synthetic RNG collision and correction

The first mixed-source generator used:

```python
(seed << 32) ^ (
    int.from_bytes(f"sample:{index}:{seed}".encode(), "big") % (2**63)
)
```

The changing `index` occupied high bits that were removed by the modulo. For
every `1..N`, the resulting RNG seed was identical. The generator therefore
created byte-identical images while filenames and annotations suggested
diversity.

Evidence:

```text
000001.jpg ... 000005.jpg: identical SHA-256
audit unique_images:       1 / 100
audit unique_shapes:       2 / 100
```

The generator now derives each sample seed from a SHA-256 digest:

```python
sha256(f"sample:{index}:{seed}").digest()
```

All experiments trained on the collided data are invalidated:

```text
training_runs/l1_foreground_mix725_s20261216_2e
training_runs/embedding_mix725_v1_3e
training_runs/embedding_mix725_lrcoverage_1e
training_runs/l1_foreground_mix725_hard300_1e
```

They remain on disk only as negative audit evidence and must not be cited as
source-diversity experiments.

## Valid mixed-source synthetic data

New generator option:

```text
--extra-pseudo-manifest PATH
```

The generator normalizes each A_union panel, sorts curves by x, rejects
non-finite/degenerate curves, fingerprints normalized shapes, and renders exact
per-curve masks.

Corrected clean dataset:

```text
data/synthetic/foreground_v5_mn733_mix793_seed20261217_v2
charts:             793
unique image bytes: 793
curve instances:    2329
L1 shapes:          203
Mn shapes:          522
usable shapes:      725
```

Style/count audit:

```text
same_color 142 / stacked 166 / mixed 170 / normal 153 / markers 162
curve counts 1-6: 157 / 175 / 200 / 128 / 88 / 45
exact mask ink support: 99.85%
```

Corrected hard-capture dataset:

```text
data/synthetic/foreground_v5_mn733_hard300_seed20261218_v2
charts:             300
unique image bytes: 300
curve instances:    829
```

The eight-shape difference from the 733 audit total is explicit: the renderer
requires at least eight finite points and a non-degenerate x/y span.

## Foreground reference: real Mn A_union

This run predates the mixed-source generator and remains valid:

```text
training_runs/l1_foreground_mn533_2e
L1 real:         94 panels x 4
L1 synthetic:    912 in-memory charts
Mn A_union:      119 panels / 533 curves, one pass
lr/epochs:       1e-6 / 2
```

| Model | Val IoU | Val F1 | Val LR0.5 |
| --- | ---: | ---: | ---: |
| production | 0.5017 | 0.6681 | - |
| epoch 1 | **0.5224** | **0.6862** | **43.33%** |
| epoch 2 | 0.5204 | 0.6846 | 43.33% |

Initialization was verified:

```text
encoder tensors equal to production: 572 / 572
changed decoder/head tensors:        105
non-finite tensors:                  0
```

Locked hold90:

```text
foreground trajectory LR0.5: 26.11%
adaptive tracer LR0.5:       29.76%
production adaptive LR0.5:   30.74%
```

Alternative hybrid remained:

```text
panel-mean LR0.5: 48.17%
curve-weighted:   53.69%
```

Decision: **reject**.

## Valid mixed-source foreground A/B

Both runs started from production, froze the encoder, and used the same 94/20
split. The sample budget was held near the Mn533 run.

### Clean mixed geometry only

```text
training_runs/l1_foreground_mix725_v2_2e
L1 real:      376
synthetic:    793
total:        1169 samples/epoch
```

| Epoch | Val IoU | Val F1 | Val LR0.5 |
| --- | ---: | ---: | ---: |
| 1 | 0.5101 | 0.6756 | 28.33% |
| 2 | 0.4906 | 0.6582 | 35.83% |

### Clean mixed geometry + Mn real panels

```text
training_runs/l1_foreground_mix725_v2_pseudo119_2e
L1 real:      376
synthetic:    793
Mn real:      119
total:        1288 samples/epoch
```

| Epoch | Val IoU | Val F1 | Val LR0.5 |
| --- | ---: | ---: | ---: |
| 1 | 0.5092 | 0.6748 | 35.00% |
| 2 | 0.4857 | 0.6538 | 35.00% |

Decision: **reject both**. New A_union geometry and its rendered derivatives
reduce validation trajectory quality relative to the L1-only mixture.

## L1-only hard-capture augmentation

This experiment kept only manually sourced L1 geometry:

```text
training_runs/l1_foreground_l1hard300_pseudo119_1e
L1 real:      376
hard synthetic: 299 usable charts
Mn real:      119
total:        794 samples
```

Result:

```text
Val IoU:    0.5181
Val F1:     0.6826
Val LR0.5:  40.83%
```

Decision: **reject**. It is stable and above production IoU, but below the
existing Mn533 validation candidate.

## Instance/centerline: valid mixed geometry

The corrected mixed-source exact synthetic set was evaluated in the instance
branch:

```text
training_runs/embedding_mix725_v2_1e
```

Validation:

```text
LR0.5:       40.17%
coverage:    60.17%
centerline:  24.38%
purity:      89.59%
```

Locked hold89:

```text
purity:      87.88%
LR0.5:       34.19%
centerline:  25.82%
coverage:    54.24%
foreground:  49.32%
```

This improves the previous v2 hold by 2.35 points. A_union geometry still must
remain weak supervision, not real instance identity; the gain comes from using
it only as exact synthetic geometry in the representation branch.

Decision: **promote as the current best model-level instance/centerline
candidate for routed integration**.

## Instance/centerline: L1-only exact synthetic

This was the conservative control for the mixed-source run.

```text
data/synthetic/foreground_v5_l1_exact793_seed20261219
charts: 793
source shapes: 203 manual L1 train shapes

training_runs/embedding_l1exact793_1e
initialization: l1_instance_embedding_v2_6e
real samples:   94 panels x 4
synthetic:      793
encoder:        frozen
lr:             5e-6
epochs:         1
```

Validation:

| Metric | Previous v2 | L1 exact793 |
| --- | ---: | ---: |
| LR0.5 | 32.17% | **40.17%** |
| purity | 89.50% | **89.83%** |
| coverage | 47.66% | **59.82%** |
| centerline F1 | 19.78% | **23.21%** |
| foreground IoU | 43.31% | **51.69%** |

Locked hold89:

| Metric | Previous v2 | L1 exact793 |
| --- | ---: | ---: |
| LR0.5 | 31.84% | **32.60%** |
| purity | 87.53% | 87.58% |
| coverage | - | 53.98% |
| centerline F1 | 19.78% | **24.46%** |
| foreground IoU | 40.70% | **49.32%** |

Decision: **keep as a conservative fallback candidate**. It improves the old
hold by 0.76 points but is below the corrected mixed-source candidate.

## Checkpoint selection correction

Instance checkpoint selection now ranks:

```text
validation LR0.5
-> instance pixel coverage
-> centerline F1
-> embedding purity
```

This prevents a pure but sparse clustering solution from winning an LR tie.
The rule was chosen from the final extraction objective, not from hold.

## Centerline tracer audit

The centerline-first tracer still fails integration:

```text
most low-threshold validation runs: centerline produced too few pixels
best validation LR0.5:              1.67%
```

The model-level centerline F1 is substantially higher, so the remaining defect
is crop/warp/threshold/seed integration. The evaluator previously crashed when
only some panels had optional `trace_error`; aggregation now intersects numeric
keys and records `trace_errors`.

Decision: **do not route through the centerline tracer yet**.

## Production decision

The production foreground and hybrid checkpoints remain unchanged:

```text
foreground:
training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt

hybrid:
panel-mean LR0.5 48.17%
curve-weighted LR0.5 53.69%
```

The new mixed-source instance candidate should be integrated only through a
panel-level candidate router with a validation-derived selector. It must not
replace Plottracer globally.

That integration was subsequently attempted using inference-visible path,
foreground, centerline and embedding features. Validation improved from
45.75% to 54.75%, but the locked hold remained 48.17% panel / 53.69%
curve-weighted, so the router was not promoted. See
`docs/INSTANCE_ROUTER_INTEGRATION.md`.

## Next training priorities

1. Manually annotate 50-100 Mn `A_instance` panels.
2. Keep A_union data for union/centerline only.
3. Integrate `embedding_mix725_v2_1e` as a routed candidate.
4. Fix centerline crop/warp/seed integration.
5. Do not add more synthetic volume until instance labels improve.

## Reproduction commands

Generate the selected mixed-source exact synthetic:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/generate_matplot_synthetic.py \
  --output data/synthetic/foreground_v5_mn733_mix793_seed20261217_v2 \
  --count 793 --seed 20261217 \
  --extra-pseudo-manifest data/pseudo_labels/mn_round2_20_gatev2/manifest.jsonl \
  --extra-pseudo-manifest data/pseudo_labels/mn_round3_gatev2_58_regraded/manifest.jsonl \
  --extra-pseudo-manifest data/pseudo_labels/mn_priority_expand10/manifest.jsonl \
  --extra-pseudo-manifest data/pseudo_labels/mn_priority_expand20/manifest.jsonl \
  --extra-pseudo-manifest data/pseudo_labels/mn_priority_expand30/manifest.jsonl \
  --extra-pseudo-manifest data/pseudo_labels/mn_priority_fast_to700/manifest.jsonl \
  --extra-pseudo-manifest data/pseudo_labels/mn_priority_expand_smoke1/manifest.jsonl
```

Train:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/train_l1_embedding.py \
  --init-checkpoint training_runs/l1_instance_embedding_v2_6e/embedding_best.pt \
  --output training_runs/embedding_mix725_v2_1e \
  --train-manifest data/model_datasets/l1_instance_v3_overlap_ignore/train_manifest.json \
  --val-manifest data/model_datasets/l1_instance_v3_overlap_ignore/val_manifest.json \
  --synthetic-dir data/synthetic/foreground_v5_mn733_mix793_seed20261217_v2 \
  --epochs 1 --batch-size 2 --image-size 640 --workers 4 \
  --real-repeats 4 --embedding-dim 16 \
  --embedding-weight 0.5 --centerline-weight 0.5 --margin 1.5 \
  --lr 5e-6 --freeze-base --independent-decoder \
  --val-threshold 0.7 --patience 3 --min-epochs 1 --seed 20261216
```

Evaluate the locked hold once:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/evaluate_instance_checkpoint.py \
  --checkpoint training_runs/embedding_mix725_v2_1e/embedding_best.pt \
  --manifest data/model_datasets/l1_instance_v3_overlap_ignore/hold_manifest.json \
  --output eval/embedding_mix725_v2_hold89.json \
  --threshold 0.7 --foreground-mode query
```

## Artifact checksums

```text
bec89b5da0976d1bb3599c662262fca09522ffe8589e05e2c5bd78c686990795  foreground Mn533
1bb9d3ccc96a868281ae0d73b3591ed06851a1b119a2c0c480d32dde911d6115  clean mixed foreground
3e87ca3882e0df367124f289020e739658b49f02e87e554dcc7fb8f27e6e01dc  mixed + Mn foreground
82e455a70d2118176122e591b044e3c380a363f29d4fe06ca5d6d8f85479b16e  hard300 foreground
dad188399c458ddd5a37f122fbc6ee253d1c8329f83c6dba318d98c81ee8dba2  selected L1exact instance checkpoint
0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd  selected mixed-source instance checkpoint
```
