# VLM Candidate Comparison and Ink-Support Router

Date: 2026-12-13

## Goal

Determine whether a second candidate can improve the production hybrid without
using GT at inference.

Inputs:

```text
Plottracer or Axis-rescue curves
instance candidate curves
source image
```

The router must decide per panel:

```text
keep production candidate
or
switch to instance
```

## Overlay generation

`scripts/build_candidate_overlays.py` creates:

- full source image;
- Plottracer overlay;
- instance overlay;
- plot-area source crop;
- plot-area candidate crops;
- A/B blind comparison images;
- curve-count and intrinsic-quality metadata.

GT quality is stored under `evaluation_only` and is never placed in the image
or VLM prompt.

## VLM comparison experiments

### Qwen3-VL-4B

Tested:

```text
horizontal source/A/B composite
2x2 source+A / source+B composite
```

Result:

```text
first layout: 16/20 tie
second layout: 18/20 tie
```

It missed visually obvious missing-peak errors and was rejected.

### Qwen2.5-VL-7B

Tested:

- multi-image input;
- A/B order swap;
- plot-area crop;
- independent single-candidate audit.

Direct multi-image comparison found some useful positives, but showed strong
position bias toward the second candidate. Dual-order intersection filtered
most false positives but still failed to improve hold90.

Single-candidate audit returned `quality=0` for all validation panels and was
rejected.

Decision:

```text
VLM tooling retained for review and future stronger models
VLM vote not enabled in production
```

Artifacts are under:

```text
eval/vlm_router/
```

## Deployable ink-support signal

For each plot-area overlay:

```text
source ink:
dark source pixels or colored source pixels

candidate prediction:
colored curve pixels in the generated overlay

precision:
fraction of candidate pixels within 2 px of source ink

recall:
fraction of source ink within 2 px of candidate curve pixels

score:
precision^2 * recall
```

The square on precision penalizes candidates that draw arbitrary lines through
empty space. Recall rewards candidates that preserve additional visible peaks.

This signal detected the hard XRD example:

| Candidate | Precision | Recall | Score |
| --- | ---: | ---: | ---: |
| Plottracer | 0.727 | 0.308 | 0.163 |
| instance | **0.970** | **0.498** | **0.469** |

## Router policy

Validation-only threshold selection:

```text
minimum instance ink precision: 0.45
selected score margin:          0.27
```

The threshold maximizes validation LR and, across tied LR thresholds, prefers
the best switch precision and then the lowest safe threshold.

Promotion requirements:

```text
panel LR0.5 increases
curve-weighted LR0.5 does not decrease
```

## Validation result

| Route | Panel LR0.5 | Curve-weighted LR0.5 |
| --- | ---: | ---: |
| production | 45.75% | 46.67% |
| ink router | **50.75%** | **48.89%** |

Panels that improved or stayed unchanged were switched conservatively.

## Locked hold90 result

| Metric | Production | Ink router | Gain |
| --- | ---: | ---: | ---: |
| panel LR0.5 | 48.17% | **49.28%** | **+1.11 pt** |
| curve-weighted LR0.5 | 53.69% | **54.19%** | **+0.49 pt** |
| panel LR0.6 | 31.78% | **32.89%** | **+1.11 pt** |
| curve-weighted LR0.6 | 34.98% | **35.47%** | **+0.49 pt** |
| panel LR0.7 | 15.41% | 15.41% | 0 |
| curve-weighted LR0.7 | 19.21% | 19.21% | 0 |

Switched panel:

```text
image_id:
f0cbf4cad5556bb67a8665a6f6e8c450a31fffeaa7809255446ed327da790b88_1

Plottracer LR0.5: 0
instance LR0.5:   1
```

Final source counts:

```text
Plottracer 58
Axis rescue 29
adaptive 2
instance 1
```

Promotion gate: **passed**.

## Runtime integration

The router is now integrated into the MatCurvs fallback path:

```text
Plottracer or Axis-normalized candidate
-> run query/embedding instance candidate on the same plot box
-> require instance curve count == requested K
-> compute runtime ink precision/recall
-> switch only above score margin 0.27 and precision 0.45
-> rerun Axis/OCR calibration on selected curves
```

New runtime modules:

```text
matcurvs_patch/ink_router.py
matcurvs_patch/precision_engine.py::extract_query_embedding
```

Configuration:

```text
instance_router_enabled
instance_router_checkpoint
instance_router_foreground_threshold
instance_router_score_margin
instance_router_min_precision
```

The production config enables the router. Any instance-loading, count,
embedding or scoring error records an error and keeps the baseline candidate.
The selected curves still pass through the normal coordinate gate and remain
`pixel`/`degraded` unless full x/y calibration succeeds.

Runtime smoke on the selected hold panel:

```text
baseline score: 0.152
instance score: 0.509
selected:       instance
source:         plottracer+instance_router
coordinate:     pixel
```

The selected instance curves must not enter material calculations unless the
coordinate gate passes.

## Artifacts

```text
scripts/build_candidate_overlays.py
scripts/judge_candidate_overlays.py
scripts/judge_candidate_single_overlays.py
scripts/evaluate_ink_support_router.py
scripts/combine_vlm_instance_router.py

eval/router/ink_support_router_mix725_v2_hold90.json
```
