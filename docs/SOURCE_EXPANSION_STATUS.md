# Source Trajectory Expansion Status

## Goal

Synthetic volume should not increase until the number of independent source
curve shapes increases. Otherwise appearance transforms repeat the same peak,
crossing and stacking geometry.

## New Mn batch

Ten previously unhandled PDFs were selected from the leakage-safe Mn corpus:

```text
routed panels: 27
A_union:       10
B:             14
C:              3
A_union curves: 37
```

The A_union panels were converted to:

```text
data/model_datasets/mn_union_priority_expand10_v1
panels: 10
curves: 37
rejects: 0
```

These labels are valid for union/foreground/centerline weak supervision. They
are not instance identity truth.

## Training-eligible source diversity

Audit:

```text
scripts/audit_source_curve_diversity.py
eval/source_curve_diversity_train_20261213.json
```

Current training-eligible source curves:

| Source | Curves | Unique normalized shapes |
| --- | ---: | ---: |
| L1 train split | 207 | 207 |
| Mn round 2 A_union | 52 | 52 |
| Mn round 3 A_union | 188 | 188 |
| Mn new batch A_union | 37 | 37 |
| Mn second batch A_union | 89 | 89 |
| Mn third batch A_union | 59 | 58 |
| Mn fast multi-figure batch | 107 | 107 |
| Mn smoke A_union | 1 | 1 |
| Combined | 740 | **733** |

Duplicate shape rate is about 0.95%.

This is a substantial increase beyond the 203 L1 shapes used by the original
synthetic generator, but remains below the planned 2,000-5,000 source-shape
threshold for large-scale 50k/100k synthesis.

### Mixed-source synthetic pilot

The synthetic generator now accepts repeated
`--extra-pseudo-manifest` inputs. Pseudo curves are normalized at panel level,
deduplicated by a normalized shape fingerprint, and used only as foreground
geometry. Their A_union labels are not promoted to instance truth.

The first mixed-source pilot generated:

```text
output:              data/synthetic/foreground_v5_mn733_mix793_seed20261217_v2
synthetic charts:    793
L1 source shapes:    203
Mn source shapes:    522
usable source total: 725
```

The eight-shape difference from the 733 audit total is caused by the renderer
requiring a non-degenerate x/y span and at least eight finite points. Those
shapes cannot be rendered as standalone curves and are excluded explicitly.

The first generation attempt was invalid: all indices produced the same RNG
seed, hence byte-identical images. The per-sample seed now uses a SHA-256
digest. The corrected clean set has 793/793 unique image hashes and 2,329 curve
instances. See `docs/TRAINING_OPTIMIZATION_700.md`.

The corresponding foreground-only training A/B and the instance/centerline
experiment are recorded in
`docs/TRAINING_OPTIMIZATION_700.md`. Neither foreground union mixture was
promoted. In the instance branch, corrected mixed geometry produced the current
best candidate: hold89 LR0.5 34.19% versus 31.84% previously. A_union curves
remain weak geometry supervision, not real instance truth.

## Next expansion gate

Continue mining new PDFs in batches while checking:

- PDF and image SHA deduplication;
- paper-level exclusion of test/hold/validation closures;
- A/B/C continuity and ink gates;
- source-shape uniqueness after each batch;
- no promotion of A_union labels to instance/centerline truth.

Start a 5k-10k synthetic pilot only after the source pool reaches a materially
larger target or after the new source shapes demonstrably improve validation.

The second 20-PDF batch completed all planned PDFs. Two papers correctly
produced no routed line panels. The remaining 18 papers produced 38 routed
panels:

```text
A_union: 20 panels / 89 curves
B:       17
C:       1
total:  170 routed curves
```

The complete A_union set was converted to:

```text
data/model_datasets/mn_union_priority_expand20_v1
panels: 20
curves: 89
```

The next 30-PDF batch completed:

```text
routed panels:  37
A_union:        20 panels / 59 curves
B:              16
C:               1
```

Dataset:

```text
data/model_datasets/mn_union_priority_expand30_v1
panels: 20
curves: 59
```

To reach 700 efficiently, a multi-figure batch was added with up to three
figures per PDF. It checkpointed after seven PDFs:

```text
routed panels:  33
A_union:        19 panels / 107 curves
B:              14
unique shapes:  107
```

Dataset:

```text
data/model_datasets/mn_union_priority_fast_to700_partial_v1
panels: 19
curves: 107
```

## Independent teacher consensus pilot

LineFormer and the current foreground tracer were run as independent teachers
on ten L2 A-grade panels.

Consensus gates:

```text
curve count exact across teachers
and matched curve IoU >= 0.45
```

Result:

| Grade | Panels |
| --- | ---: |
| A consensus | 4 |
| B count-only | 5 |
| C | 1 |

Four consensus curves were produced. Count agreement alone is insufficient:
five panels had identical counts but minimum trajectory IoU below 0.45.

The teacher path is implemented but not yet a large label-production run:

- LineFormer is a battery-finetuned external checkpoint, not an official
  MatCurvs teacher;
- one LineFormer panel returned no trajectory;
- consensus labels still require real-axis calibration and paper-level
  leakage gates before training.

Artifacts:

```text
data/teachers/lineformer_l2_pilot10/summary.json
data/teachers/consensus_foreground_lineformer_pilot10/summary.json
scripts/extract_lineformer_panels.py
scripts/build_teacher_consensus.py
```

After production Axis/OCR calibration, only one of the four A-consensus panels
reached full real x/y; three reached x-real only. The one full-real Raman panel
executed all five scaled QA questions and passed four:

```text
y_at_x:             pass
argmax_in_range:    pass
FWHM:               pass
Raman I-D/I-G:      pass
Raman top peaks:    fail
overall:            4/5
```

This is encouraging but statistically tiny and must not be used to claim a
teacher-model improvement.

Artifact:

```text
eval/matcurvs_reasoning_teacher_consensus_pilot.json
```

Expanding the independent-teacher comparison to all 27 A-grade pilot panels:

| Grade | Panels |
| --- | ---: |
| A consensus | 8 |
| B count-only | 18 |
| C | 1 |

The eight consensus panels contain 14 curves. Again, count agreement alone was
insufficient: 18 panels had matching counts but failed the trajectory-IoU
gate.

After axis/OCR calibration, only one of the eight A-consensus panels reached
full real x/y; six reached x-real only and one remained uncalibrated. The
teacher lock improves pseudo-label precision but does not solve coordinate
calibration.

Manual inspection of x-only examples shows that most source panels omit
numeric y tick labels entirely (for example, they retain only
`Intensity (a.u.)`). This is not recoverable by improving OCR. Calibration
metadata now distinguishes `tick_labels_absent_or_outside_detected_axis` from
ticks that were detected but failed filtering/scale inference.

Artifacts:

```text
data/teachers/lineformer_l2_pilot40/summary.json
data/teachers/consensus_foreground_lineformer_pilot40/summary.json
```

### Real Mn teacher-consensus results

A first Mn run exposed a key-collision bug: `panel_id` (`p2_f1_1`) is only
unique inside one PDF, so files from different papers overwrote one another.
The teacher interface now uses the global key:

```text
paper_sha__panel_id
```

After rerunning with unique keys:

| Batch | Panels | A consensus | B count-only | C | Consensus curves |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mn batch 1 | 10 | 0 | 6 | 4 | 0 |
| Mn batch 2 | 20 | 6 | 11 | 3 | 11 |
| Mn batch 3 partial | 12 | 0 | 9 | 3 | 0 |

The large batch-to-batch difference shows that two-teacher agreement is not
yet a stable label-production policy. LineFormer remains benchmark-only.

Artifacts:

```text
data/teachers/consensus_mn_expand10_v3/summary.json
data/teachers/consensus_mn_expand20_v1/summary.json
scripts/export_pseudo_teacher.py
```
