# Axis Geometry, Calibration and Remaining Failures

## Does the official pipeline require annotation axis geometry?

No. The official runtime detects axes from the chart image:

```text
MatDeplotPipeline.extract
-> detect_axes_with_fallback
-> axis YOLO11
-> if invalid: CV+Hough candidates + hosted VLM selection
-> foreground/separation
-> PaddleOCR tick reading
-> calibration
```

`axis_detection` in L1 annotation is useful to our offline evaluator, but it is
not a required input to official inference.

The earlier `missing_axis_geometry` failures were therefore a limitation of our
Plottracer evaluation adapter, not an official pipeline dependency. The runtime
adapter now detects a plot rectangle and supplies three normalized reference
points when automatic axis OCR is unavailable.

## Official-first runtime order

The chart runtime now attempts:

```text
1. official run_chart.py, if the official foreground checkpoint exists
2. official stage-3 modules with a local foreground checkpoint:
   axis YOLO -> legend YOLO -> local foreground -> official v4 separation
   -> official calibration with PaddleOCR -> official output schema
3. Plottracer with automatic or normalized plot-area calibration
4. local adaptive foreground / lite / OpenCV degradation
```

A five-panel smoke run of step 2 detected axes with official axis YOLO and
matched K exactly, but the local foreground checkpoint produced a foreground
fraction around 0.11 in the official preprocessing path. That caused official
v4 separation to lock onto the wrong connected region and gave LR0.5 of zero.

Therefore an official-hybrid quality gate now checks:

- recovered K equals requested K;
- foreground fraction is at most 0.08;
- every curve has at least eight points.

If the gate fails, the pipeline falls back to Plottracer and records the
official-hybrid failure reason. This preserves official modules as the primary
attempt without silently serving bad local-foreground output.

## Official-engine warm start

The official training adapter now accepts `--init-checkpoint`, so the missing
official base weights can be replaced by the selected local checkpoint instead
of cold-starting from ImageNet.

A one-epoch warm-start smoke loaded 94 real panels, 950 synthetic train images
and 20 real validation panels. The first attempt exposed two official
metric-history normalization bugs:

```text
Checkpoint current_row must match the final history row exactly
```

The validator called `_row_to_csv_strings(...)` without assigning its return
value for both `current_row` and each history row. After fixing both assignments,
`last.pt` and `best.pt` load and pass strict history validation.

The re-run completed schema validation but still produced `pred_fg_ratio=0`
and validation IoU `0` after one epoch. It is a contract-valid smoke only, not a
usable model; longer warm-start training and loss diagnostics are still needed.

After the AMP stability patch and three warm-start epochs:

```text
real foreground IoU: 0.5106
real F1: 0.676
real pred_fg_ratio: 0.0419
real GT fg ratio: 0.0325
```

The foreground model improved substantially. The five-panel official hybrid,
however, reached only 10% LR0.5 despite exact K. Official-axis and foreground
quality are now usable, but official v4 separation still does not match the
evolving foreground representation well enough for production. The
Plottracer-first 41.33% hybrid remains the active alternative.

A cached 20-panel separation grid over threshold, spatial weight, minimum
cluster area and dilation reached a best validation LR0.5 of only `30.75%`
at:

```text
threshold=0.4
spatial_weight=0.25
min_cluster_area=100
dilation_kernel=3
```

This is still below the active alternative. `official_hybrid_enabled` is
therefore false by default. A true official checkpoint still takes priority;
the local foreground hybrid remains available for controlled experiments.

## Official calibration behavior

Official axis detection returns:

```text
x_axis_line
y_axis_line
plot_box
method and fallback diagnostics
```

Calibration then:

1. crops axis/tick regions;
2. runs PaddleOCR;
3. requires at least two numeric ticks per axis;
4. fits pixel-to-value mapping;
5. if too few ticks are detected, generates six equidistant ticks and marks
   `synthetic_ticks_used=true`;
6. if calibration still fails, keeps `pixel_points` and leaves `real_points`
   empty.

Synthetic ticks provide a consistent pixel-derived scale but do not recover
physical units. Official document judging is fail-closed when calibrated
curves are unavailable.

## Our calibration chain

```text
document panel
-> Plottracer automatic axis
-> on failure: detect_plot_area
-> three normalized points (0,0), (1,0), (0,1)
-> Plottracer pixel curves
-> matcurvs_tool/document_tool mark degraded
-> optional axis YOLO + RapidOCR/PP-OCR ONNX calibration
```

PaddleOCR is installed in an isolated environment:

```text
/root/autodl-tmp/mat-ai/envs/paddleocr
PaddleOCR 3.8.0
PaddlePaddle 3.3.1
```

The official-first hybrid invokes official `calibrate_axes` inside that
environment, so PaddleOCR is primary. RapidOCR/PP-OCR ONNX remains a fallback
when the isolated Paddle subprocess fails.

The plot-area rescue plus detected-plot-area `--remove-grid` recovered all 29
hold panels skipped by the offline evaluator. The global hybrid reached 41.33%
LR0.5 and 11.30% LR0.7. Those curves are normalized pixel data unless a later
OCR step reads real ticks.

## Remaining axis/extraction failures

- the 29 recovered fallback panels average 34.02% LR0.5, below the 46.33%
  average of the original 59 Plottracer panels;
- grid-like charts can be rejected before tracing;
- OCR may read legends, annotations or non-numeric text as ticks;
- y-axis calibration is less reliable than x-axis in some plots;
- synthetic tick calibration must never be reported as physical coordinates;
- color-based Plottracer still struggles with same-color and crossing tracks;
- panel routing remains weak because the official subfigure checkpoint is not
  public.

## Pixel embedding failures

The first embedding prototypes failed for identifiable reasons:

1. Jointly training the existing union decoder, centerline head, embedding head
   and pull/push loss was unstable; union loss rose from 0.27 to 0.65.
2. A frozen head-only version optimized pull/push but produced 0% real
   validation LR0.5. The frozen mask features are foreground-aware, not
   instance-aware.
3. Sampling all foreground pixels mixed axes, grid, legend, text and overlap
   pixels into instance loss.
4. L1 provides ordered centerlines and derived visible masks, not dense
   ambiguity annotations at crossings.
5. Only 94 real training panels provide instance diversity; synthetic masks
   help but originate from 203 curve shapes.
6. The evaluator uses oracle K and KMeans directly on every foreground pixel,
   so a few stray pixels can dominate a cluster.

Required fixes before another embedding run:

- train a dedicated embedding decoder instead of adding a head to frozen mask
  features;
- exclude grid, axes, legend, text, background and ambiguous overlap pixels;
- sample a balanced, bounded number of pixels per curve;
- keep union/foreground loss on the established branch and avoid destabilizing
  it;
- validate embedding cluster purity before end-to-end LR;
- pretrain on exact synthetic masks, then fine-tune on high-quality real
  centerlines;
- require a validation gate before opening the 90-panel hold.

An independent FPN embedding decoder was subsequently implemented with:

```text
frozen mask/foreground branch
-> independent encoder-feature FPN
-> 16-D normalized embedding
-> exclusive-pixel filtering
-> max 512 balanced pixels per curve
-> centerline head
```

The embedding loss decreased steadily across three epochs, but validation
embedding LR0.5 peaked at only 1%. The branch is stable but still not
domain-general. The problem is now data/feature transfer rather than loss
optimization alone.
