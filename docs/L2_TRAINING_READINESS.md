# L2 Training Readiness

## Question

Can MatCurvs-L2 support additional training after excluding the locked project
test set, and would that improve the current extraction pipeline?

## Release audit

Local L2 contents:

```text
3,817 panels
8,026 curve summary rows
2,344 source papers
```

The local `metadata_curves.jsonl` fields are:

```text
curve_id, panel_id, label, n_points
x_min, x_max, y_min, y_max
```

It does not contain `pixel_points`, `real_points`, per-curve masks or axis
ticks. The README describes real-coordinate sequences, but the downloaded
release only provides range summaries. Therefore the current local copy cannot
directly supervise foreground, instance, centerline, trajectory or calibration
models.

## Leakage-safe pool

The project test set is not only a 100-image overlap:

```text
direct stem matches:          100 / 100
direct content-SHA matches:   100 / 100
test source papers:           100
test paper-closure panels:    258
same-paper sibling panels:    158
```

The L1 guard splits also intersect L2:

```text
L1 hold direct matches:       16 panels / 13 papers
L1 hold paper closure:        22 panels
L1 validation direct matches:  7 panels / 7 papers
L1 validation closure:        12 panels
```

After excluding the project-test, L1 hold and L1 validation paper closures:

| Item | Count |
| --- | ---: |
| Safe panels | **3,525** |
| Curve summaries | **7,414** |
| Safe source papers | **2,224** |
| Proposed paper-disjoint train | **3,008 panels / 1,872 papers** |
| Proposed paper-disjoint validation | **517 panels / 352 papers** |

Safe family distribution:

| Family | Panels |
| --- | ---: |
| XRD | 1,266 |
| XPS | 1,015 |
| Raman | 550 |
| EIS | 435 |
| generic | 166 |
| XAFS | 81 |
| GCD | 8 |
| Cycling | 4 |

The generated manifest is:

```text
data/model_datasets/l2_safe_candidates_v1.jsonl
```

The full audit is:

```text
eval/l2_training_readiness.json
```

## What L2 can train

Safe direct uses:

- curve-count weak supervision from `n_curves`;
- chart-family classification from `chart_family`;
- pseudo-label mining after paper-closure exclusion;
- separately reported real-coordinate and numerical-QA evaluation.

After the same exclusion, `mr_set_scaled.jsonl` retains 13,604 questions over
3,525 panels and `mr_set_rigorous.jsonl` retains 90 questions over 24 panels.

Unsafe or unsupported uses:

- direct foreground or instance segmentation from summary metadata;
- direct centerline or polyline training;
- direct axis-calibration training;
- mixing L2 into L1 hold or project-test claims.

## Expected effect on extraction

The safe pool is large enough to matter, but more images do not automatically
mean higher LR0.5:

```text
foreground union is already saturated
instance assignment and trajectory recovery are the dominant errors
L2 summary metadata does not contain per-curve identity geometry
```

Pseudo-label mining can create geometry, but those labels come from the current
MatDeplot/Plottracer chain plus a judge. Training directly on them risks
distilling current errors. The earlier 32-panel pilot produced 22 A and 10 B
labels; adding only 20 A labels reduced centerline validation F1 from 4.89% to
3.82%. That pilot is too small to rule in or rule out the direction.

## Promotion experiment

L2 should remain disabled in the production training operation until an
experiment passes all gates:

1. Mine at least 1,000 A-grade and 1,000 B-grade labels from the safe pool.
2. Split by source paper using the 3,008/517 manifest, never by image.
3. Use B labels only for union/foreground auxiliary training.
4. Use A labels only for centerline/embedding/instance auxiliary training.
5. Keep L1 train/validation unchanged and the 90-panel hold locked.
6. Require at least +5 LR0.5 points on L1 validation and no more than a
   2-point union-IoU regression before opening the hold.
7. Report an L2-trained result as a separate research result, not as an
   official-checkpoint reproduction.

Until that experiment exists, the honest answer is: L2 can be used safely for
weak supervision or pseudo-label mining, but no production-level end-to-end
gain over the current pipeline has been demonstrated.

## Pilot update

Plottracer with a 25-second timeout produced only 3 A / 1 B / 96 C on 100 safe
panels; 96 were timeouts. This path is rejected as the primary L2 miner.

The current foreground model produced 128 A / 69 B / 3 C on 200 safe panels.
Contact-sheet review found useful trajectories, with B correctly capturing EIS
jumps, text-adjacent traces and incomplete fitted components.

The full safe expansion produced:

```text
3,498 panels with usable curve summaries
2,015 A
1,368 B
115 C
2,985 safe train / 513 safe validation panels
1,706 A-grade safe-train panels / 3,201 curves
test source-paper overlap: 0
```

The A-grade training data became a plot-crop dataset after coordinate translation,
matching runtime inference rather than training on full panel images.

An earlier 111-panel run trained on full panels rather than runtime plot crops
and is retained only as a rejected data-format ablation.

The corrected one-epoch experiment used all 1,706 A-grade safe-train panels:

| Mixture | Instance LR0.5 | Union IoU |
| --- | ---: | ---: |
| L1 only | 20.00% | 0.4749 |
| L1 + 1,706 L2-A | **21.67%** | 0.4716 |

The first epoch does not improve union IoU and remains far below the +5-point
production gate. The three-epoch run peaked at 21.67% instance LR0.5 and
0.4727 union IoU at epoch 2, then returned to 20.00% at epoch 3. It does not
beat the L1-only control and is recorded under
`training_runs/l2_all_A1706_instance_3e`.
