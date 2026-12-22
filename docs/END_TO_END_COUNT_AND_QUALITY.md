# End-to-End Count and Quality Gate

## Why this layer matters

The oracle-K extraction result is:

```text
panel-mean LR0.5      48.17%
curve-weighted LR0.5  53.69%
```

The Agent must infer K from the chart. A wrong K invalidates curve assignment
even when the extractor itself is strong. This document separates oracle-K
quality from automatic-K pipeline quality.

## Count prompts

The first prompt counted all visible traces. It over-counted fitted spectra
such as XPS deconvolution panels: dashed component peaks and cumulative fits
were counted even though the manual MatCurvs labels contain only measured
envelopes.

The revised prompt excludes, unless independently represented in a legend:

- dashed/dotted deconvolution components;
- fitted sub-peaks;
- cumulative fits;
- baseline/reference curves;
- phase labels, arrows and shaded guides.

## L1 hold-90 results

| Counter | Exact K | Bias |
| --- | ---: | --- |
| Qwen3 v1 prompt | 73.33% | strongly over-counts |
| Qwen2.5 v1 prompt | 81.11% | mostly over-counts |
| Qwen3 revised prompt | 81.11% | improved |
| Qwen2.5 revised prompt | 80.00% | one fewer exact panel |
| consensus = agree, else min(K25,K3) | **85.56%** | conservative under-count bias |

Qwen2.5 remains the primary model. Qwen3 is the verifier and also the
fallback when Qwen2.5 cannot load due to GPU memory pressure.

On the 24 GB demo GPU, the local Qwen3-14B llama-server occupies roughly
9 GiB, while Qwen2.5-VL-7B needs about 15.8 GiB. The client therefore performs
a free-VRAM preflight:

- batch/high-accuracy mode: stop llama-server and use Qwen2.5;
- interactive Agent mode: Qwen2.5 preflight fails fast and Qwen3 is used;
- no silent CPU offload or long OOM stall.

## Extraction under automatic K

Two measurements are retained:

1. **Conservative replay**: a count mismatch contributes LR=0.
2. **Actual replay**: the mismatched panels are extracted again using the
   predicted K.

| Automatic-K policy | Exact K | Conservative LR0.5 | Actual extraction LR0.5 |
| --- | ---: | ---: | ---: |
| Qwen3 v1 | 73.33% | 39.50% | not opened |
| Qwen2.5 v1 | 81.11% | 44.00% | not opened |
| consensus v1 | 82.22% | 44.37% | 47.89% |
| consensus v2 prompt | **85.56%** | 43.48% | **47.89%** |

The v2 prompt improves K accuracy but shifts errors toward harder panels.
Actual extraction still recovers curves on some K-mismatched panels, so the
conservative replay is a lower bound rather than the practical result.

Artifacts:

```text
data/matcurvs_l1_hold_qwen25_counts_v2.csv
data/matcurvs_l1_hold_qwen3_counts_v2.csv
data/matcurvs_l1_hold_count_consensus_v2.csv
eval/router/count_gated_hold_consensus_v2_actual.json
```

## Runtime changes

- curve-count cache lookup accepts both file stem and image SHA-256;
- Qwen2.5 is the default count model and Qwen3 the verifier/fallback;
- count failure no longer invents `K=4`;
- auto-K output always enters review;
- ambiguous OpenCV panels are reclassified with Qwen3 instead of dropping all
  non-`line_chart` results;
- an on-demand `count_chart_curves_consensus` tool is registered;
- Plottracer auto-axis output now passes a conservative quality gate:
  exact requested K, at least 8 points per curve and at least 10% image-width
  x coverage. Failed automatic-axis output proceeds to Axis YOLO.

Verified integration:

```text
real XRD PDF, explicit K=2
-> OpenCV high-confidence panel route
-> Plottracer
-> quality passed: 2/2 curves, 634/633 points, x spans 632 px
-> pixel correction [-1,-1]
```

## Remaining count work

The biggest remaining accuracy gap is K, not pixel extraction.

### Third independent CV signal

Implemented `cv_legend_long_span_hue`:

```text
Axis YOLO plot box
-> legend-key row detection
-> long-span connected traces
-> chromatic hue clusters
```

Validation findings:

| Signal | Validation exact K | Hold exact K |
| --- | ---: | ---: |
| CV standalone | 55.0% | 50.0% |
| Qwen2.5/Qwen3 consensus | 85.6% | 85.6% |

The CV signal is therefore not allowed to override a reliable VLM result.
The hold fusion test did not increase the 85.56% exact-K consensus; its value
is traceable independent evidence, arbitration only when it supports one VLM,
and fallback when both VLMs fail.
Runtime policy:

- both VLMs agree: use their K;
- VLMs disagree and high-confidence CV supports one candidate: prefer that
  supported candidate;
- otherwise use the smaller VLM K and review;
- both VLMs fail: use CV as explicit `cv_fallback`.

The CV evidence is always returned, making count failures attributable to
legend detection, trace merging or color-cluster ambiguity.

## Count policies

The workflow now exposes an explicit `count_policy`:

| Policy | Behavior | Intended metric |
| --- | --- | --- |
| `interactive` | Qwen3-VL, Qwen2.5 fallback, CV audit/fallback | latency |
| `lr` | Qwen3-VL + CV audit; Qwen2.5 only on failure | maximize curve recovery |
| `exact` | dual VLM + CV; supported CV or smaller K | exact K / clean export |
| `analysis` | same counting as exact; downstream gates still apply | material calculations |

This avoids pretending that one K policy is simultaneously best for Exact K,
LR0.5 and clean material-series export.

Negative K−1 experiment on validation:

```text
Qwen3 K       LR0.5 = 45.75%
forced K−1    LR0.5 = 40.26%
```

Global subtraction is rejected. Under-counting is substantially more harmful
to LR than mild over-counting, while over-counting is still harmful to clean
export and therefore remains review-gated.

The tested LR policies were:

```text
Qwen3 + CV audit                    LR0.5 = 49.19%
Qwen2.5/Qwen3 max-K                LR0.5 = 48.26%
Qwen2.5/Qwen3 conservative min-K   LR0.5 = 47.89%
```

Therefore `lr` uses the empirically better Qwen3 path rather than max-K.
