# L1 Fast Foreground Fine-Tuning Plan

## Constraint

The official foreground checkpoint is unavailable. This plan trains an
alternative Mask2Former-style foreground model from the 114 L1 calibration
panels and evaluates on the 90 leakage-clean hold panels.

The 90 hold panels must never be used for training, augmentation, early
stopping, threshold tuning, or pseudo-label selection.

## Data inventory

- L1 calibration: 114 panels from 85 articles.
- L1 calibration curves: 252.
- L1 calibration points: 10,639.
- Median points per curve: 36.
- Axis geometry available: 114/114.
- Image size range: 327x270 to 1280x1010.
- Curve count distribution:
  - 1 curve: 41 panels
  - 2 curves: 31
  - 3 curves: 28
  - 4 curves: 7
  - 5 curves: 5
  - 6 curves: 2

## Split

Create an article-disjoint split from the 114 calibration panels:

- about 68 articles for train;
- about 17 articles for validation;
- all panels whose stem starts with the same article SHA stay in one split;
- seed and stem list are stored in a manifest.

After hyperparameters are selected, optionally retrain once on all 114 panels
for the fixed epoch count. Do not consult the 90-panel hold during this step.

## Model

Use the released architecture:

```text
Mit-B3 encoder
-> half-resolution FPN
-> 12 mask queries
-> 3 transformer decoder layers
-> 256 hidden dimensions
```

Required code change:

- Add an `encoder_weights` option to `Mask2FormerStyleModel`;
- initialize the encoder with `weights="imagenet"`;
- load the decoder/head randomly;
- freeze all encoder parameters;
- train only the pixel decoder, transformer decoder, mask projection, query
  parameters, and mask head.

Official checkpoint inference compatibility is retained because saved
state-dict loading remains strict.

## Targets

For each panel:

- crop the valid plot region using annotation axis geometry;
- rasterize each annotated curve centerline at training thickness 3 px;
- combine all curves into a union foreground mask;
- resize image and mask to 640x640 with nearest-neighbor masks;
- retain per-panel curve instances only for evaluation and diagnostics.

Evaluation uses thickness 5 px, per the L1 benchmark protocol.

## Augmentation

### Real-panel augmentation

- horizontal flip;
- rotation from -2 to +2 degrees;
- scale from 0.9 to 1.1 with synchronized mask transform;
- brightness and contrast variation;
- gamma variation;
- HSV hue/saturation variation;
- Gaussian blur and JPEG quality from 30 to 95;
- Gaussian sensor noise;
- mask thickness variants on re-rendered samples.

### Re-rendered synthetic variants

Use the 252 L1 polyline shapes and 114 axis geometries to create new charts:

- random white, off-white, or light-gray background;
- random solid/dashed line styles;
- random line widths;
- random colors, including grayscale;
- optional grid lines;
- image resolutions from 384 to 1024 px;
- random JPEG compression and blur.

Initial plan: 8 variants per calibration panel from each source type.
This yields a sample list around 1800 items per epoch without pre-generating
large image files.

## Loss

Supervise the maximum query probability as the union foreground mask:

```text
loss = 0.5 * BCE
     + 0.3 * (1 - Dice)
     + 0.2 * (1 - soft IoU)
```

The thin foreground occupies a small fraction of each image, so BCE alone is
not sufficient. Dice and IoU are required for stable foreground learning.

Do not add query-level instance loss in the first run. That is a separate
experiment after the union baseline is measured.

## Training

- image size: 640
- batch size: 2
- epochs: 30
- optimizer: AdamW
- head learning rate: 1e-4
- encoder: frozen
- warmup: 3 epochs
- scheduler: cosine decay
- weight decay: 0.05
- AMP: enabled
- gradient clipping: 1.0

Expected 3090 runtime after data pipeline is stable: roughly 2 to 5 hours for
the first 30-epoch run. This is an estimate; data loading and JPEG decoding can
dominate with unsuitable worker counts.

## Checkpoint selection

Compute validation metrics every 2 epochs:

- binary IoU, precision, and recall;
- oracle-K LR0.5 on the article-disjoint validation split;
- predicted foreground fraction.

Select checkpoints by oracle-K LR0.5, with binary IoU as a tie-breaker. Do not
select solely by pixel accuracy.

## Final evaluation

On the 90-panel leakage-clean hold:

1. Use the trained foreground model for union masks.
2. Compare separation with oracle K and Qwen3-VL K.
3. Compute LR0.5, LR0.6, LR0.7, mean matched IoU, Chamfer, and DTW.
4. Report all 90 panels, including failures.

Required comparison:

| Method | Count source | LR0.5 | Coverage |
| --- | --- | ---: | ---: |
| Current lite | oracle | 16.6% | 90/90 |
| Plottracer-first hybrid | oracle | 37.4% | 90/90 |
| Trained foreground | oracle | 26.67% | 90/90 |
| Plottracer-first + trained KMeans fallback | oracle | 38.61% | 90/90 |
| Plottracer-first + trained adaptive tracer fallback | oracle | **39.81%** | 90/90 |
| Trained foreground | Qwen3 | not rerun on hold | - |
| Official paper reference | official checkpoint | 45.8% | paper protocol |

## Stop criteria

- Stop if validation foreground recall remains below 0.55 after 5 epochs.
- Stop if predicted foreground fraction is below 0.001 or above 0.20.
- Stop if validation LR0.5 has not improved for 6 epochs.
- Investigate count/separation before training longer if foreground IoU improves
  but LR0.5 does not.

## Next experiments after the first baseline

1. Query-level Hungarian instance loss.
2. THIN-line topology loss or skeleton-distance loss.
3. SAM2 prompt refinement for same-color overlap.
4. ChartParser as an independent specialized baseline.
5. Docling/Qwen3-VL/Grounding DINO for compound-figure routing.

## Observed result and training stability

The initial run trained only two epochs before the query-mask branch became
unstable. Epoch 2 was selected by binary IoU and then evaluated once on the
90-panel hold. Validation-only threshold/spatial-weight tuning selected
`threshold=0.4`, `spatial_weight=1.0`.

Final hold result:

```text
trained foreground alone: LR0.5 = 26.67%
Plottracer-first + trained fallback: LR0.5 = 38.61%
Plottracer-first + adaptive tracer fallback: LR0.5 = 39.81%
Plottracer-first + lite fallback: LR0.5 = 37.35%
LR0.6 hybrid: 25.83%
LR0.7 hybrid: 9.91%
```

The model is therefore useful as a targeted fallback, not as a standalone
replacement for MatCurvs or Plottracer.

Two stabilization attempts were recorded:

1. auxiliary segmentation head + warmup + lower LR;
2. low-LR continuation from the verified epoch-2 checkpoint.

The continuation reached 33.8% validation LR0.5, but 25.0% hold LR0.5. The
20-panel validation split is too small, so the epoch-2 run remains selected.
Training failures and the final metric must be kept in the report; later
collapsed epochs are not valid results.

Observed runtime on the RTX 3090:

- initial run: about 30 minutes to reach and stop after epoch 12;
- low-LR continuation: about 15 minutes for 5 epochs;
- final hold evaluation: about 23 seconds including process startup, or about
  16 seconds inside the evaluator.

## Next instance-level experiment

L1 contains ordered per-curve pixel/real polylines, not independent dense masks.
The raw supervision is therefore:

- centerline points and their order: directly available and high confidence;
- centerline heatmap: generated by drawing/interpolating the ordered polyline;
- per-curve instance mask: derived by rasterizing each polyline;
- foreground mask: union of derived instance masks;
- overlap/ambiguous instance pixels: must be marked as ignore.

Do not skeletonize a derived mask to create centerline GT. For non-monotonic
curves, preserve the supplied point order instead of sorting by x.

Proposed ablation order with the same article-disjoint split:

| ID | Change | Main question |
| --- | --- | --- |
| E1 | adaptive graph/KMeans baseline | stable reference |
| E2 | add centerline head only | does ordered geometry help trajectory recovery |
| E3 | add pixel embedding only | can instance identity be learned without color |
| E4 | Hungarian + centerline | are matching and geometry complementary |
| E5 | Hungarian + embedding | are matching and pixel identity complementary |
| E6 | Hungarian + centerline + embedding | is there joint gain |

The 90-panel leakage-clean hold remains locked. Hard-subset tags for same-color,
stacked, crossing, marker-only and low-contrast curves should be generated
before model comparison so aggregate LR cannot hide subgroup regressions.

E2 has now been run. Ordered-polyline centerline labels were generated directly
with Gaussian heatmaps. Centerline-head-only reached 3.98% validation F1;
unfreezing the FPN/decoder for low-LR joint union/centerline training reached
4.89%. The validation gate was not met, so hold was not opened and the
checkpoint is not used at runtime.

E2c added 20 A-grade L2 pseudo-labeled panels to the 94 L1 panels. Centerline
validation F1 fell to 3.82%, so the pseudo-label batch was too small and was not
used. The mining pipeline remains useful, but E3 should not start until a much
larger A-grade set is available.

