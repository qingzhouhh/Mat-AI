# QA and Trajectory Closed Loop

## Deterministic curve QA

`analyze_curve_file` now accepts both extracted curve JSON/CSV and native L1
annotation JSON. Curves can be selected by `curve_label`, which avoids relying
on unstable list order.

Supported reasoning tasks:

```text
y_at_x
argmax_in_range
y_amplitude
fwhm_main_peak
raman_top3_peaks
raman_id_ig_ratio
stacked_intensity_offset
eis_intercept
eis_high_freq_intercept
```

The existing peak, peak-ratio, Scherrer and summary operations remain.

`scripts/evaluate_matcurvs_reasoning.py` runs a MatCurvs-Reasoning JSONL file,
records each deterministic result, applies per-task relative tolerance and
reports accuracy by task, family and level.

Manual L1 rigorous run:

```text
questions:       188
executed:        187
passed:          143
accuracy:        76.06%
execution rate:  99.47%
```

Task results:

| Task | Passed | Accuracy |
| --- | ---: | ---: |
| y_at_x | 49/49 | 100% |
| argmax_in_range | 49/49 | 100% |
| Raman top peaks | 9/10 | 90% |
| Raman I-D/I-G | 6/8 | 75% |
| stacked offset | 17/23 | 73.91% |
| FWHM main peak | 12/48 | 25% |
| y amplitude | 1/1 | 100% |

The FWHM gap is not hidden by loosening tolerance. The QA ground truth was
generated from the source curve at higher sampling fidelity, while L1 only
stores a finite manual polyline. A fitted width on that polyline differs
materially for narrow peaks. The runner exposes this representation gap
instead of pretending exact agreement.

Artifact:

```text
eval/matcurvs_reasoning_manual_rigorous.json
```

## L2 calibrated prediction pilot

Pseudo-label trajectories do not automatically carry physical coordinates.
`scripts/calibrate_pseudo_label_qa.py` maps gated pixel trajectories through
the production Axis YOLO + Paddle/RapidOCR calibration path and writes a QA
prediction manifest.

The converter also performs range-based Hungarian identity matching against
L2 `metadata_curves.jsonl`. This is required because pseudo-label curve order
is not the same as `Line_1/Line_2/Line_3`. Curves whose identity ranges remain
too different are rejected by the QA runner with `identity range match
rejected`.

Twenty A-grade safe panels:

| Calibration state | Panels |
| --- | ---: |
| fully real x/y | 7 |
| x-real, y-pixel | 11 |
| uncalibrated | 2 |

The seven full-real panels contain 29 scaled QA questions:

```text
executed:       17
passed:         11
execution rate: 58.62%
accuracy:       37.93%
```

Task accuracy:

| Task | Passed | Accuracy |
| --- | ---: | ---: |
| range argmax | 4/7 | 57.14% |
| y-at-x | 3/7 | 42.86% |
| EIS high-frequency intercept | 2/6 | 33.33% |
| Raman I-D/I-G | 1/1 | 100% |
| Raman top peaks | 0/1 | 0% |
| FWHM | 1/5 | 20% |
| amplitude | 0/2 | 0% |

This is a deliberately honest upstream baseline. It shows that the dominant
gap is calibration and curve identity, not the execution engine: 13 of 20
panels could not support complete physical x/y questions, and one
high-confidence axis mapping still had a gross x-range mismatch.

Artifacts:

```text
data/reasoning/l2_pilot40_calibrated/summary.json
data/reasoning/l2_pilot40_calibrated/prediction_manifest.json
eval/matcurvs_reasoning_l2_pilot20.json
```

## PDF QA smoke

A real Figure 8 PDF run completed:

```text
page retrieval
-> Figure 8 selection
-> three panels
-> curve extraction
-> y_at_x
```

One panel produced a real-coordinate answer (`2.6275 V` at cycle 2). The other
two panels explicitly rejected the same query because their x-ranges were
capacity, not cycle number. This is the intended behavior: a query must not
be silently applied to an incompatible panel axis.

Artifact:

```text
eval/pdf_to_qa_smoke.json
```

## PDF-to-QA path

`process_pdf_chart_workflow` now accepts `analysis_args`, passed to every
selected deterministic curve analysis. This supports:

```text
PDF
-> figure retrieval
-> panel extraction
-> curve extraction and real calibration
-> analysis_args
-> deterministic answer
```

Example:

```json
{
  "material_task": "y_at_x",
  "analysis_args": {
    "curve_label": "Line_2",
    "x_query": 32.5
  }
}
```

Predictions can be scored independently with:

```bash
python scripts/evaluate_matcurvs_reasoning.py \
  --source predictions \
  --prediction-root /path/to/panel-results \
  --questions /path/to/mr_set_scaled.jsonl \
  --output eval/reasoning_predictions.json
```

Pixel or normalized curves are rejected for physical calculations by the
existing coordinate gate.

## Multi-track mutual exclusion

The current adaptive `dp_traces` performs sequential path recovery followed by
hard suppression around each selected path. This is pixel-exclusive, but it is
not a joint multi-track optimizer and can swap identities at crossings.

The next implementation should use:

```text
foreground probability + centerline heatmap + pixel embedding
-> column graph with slope and curvature edges
-> K-path min-cost max-flow
-> one visible pixel capacity outside crossing zones
-> shared capacity inside explicitly detected crossing zones
-> marker hints as identity anchors
-> crossing tail reassignment by tangent continuity
```

Crossing zones need special treatment: two physical curves may legitimately
share an intersection pixel. Forcing one owner there is worse than allowing
shared occupancy while constraining approach and departure tangents.

Promotion requires improvement on the fixed validation20 and then one locked
hold evaluation. The earlier crossing-tail-only repair was negative:

```text
base LR0.5:             16.35%
crossing repair:        14.27%
crossing + gap repair:  15.31%
```

It remains disabled.

### Mutual-exclusion DP implementation result

`mutual_dp_traces` now:

- initializes K paths with sequential DP;
- re-optimizes each path while the other K-1 paths remain fixed;
- adds an occupancy penalty away from crossings;
- reduces that penalty where foreground evidence is strong, allowing a
  crossing to be shared;
- accepts a re-optimized path only when its joint emission/occupancy cost
  improves without a large foreground-probability loss.

Validation20 A/B:

| Tracer | LR0.5 | Mean IoU | Time/panel |
| --- | ---: | ---: | ---: |
| Sequential DP | 21.00% | 0.3404 | 1.78 s |
| Mutual-exclusion DP | **22.00%** | 0.3398 | 5.00 s |
| Components | 21.83% | 0.3974 | 0.03 s |
| Hybrid components + DP | **26.00%** | 0.3770 | 0.31 s |

Mutual DP rescued one curve on a dense five-curve panel where sequential DP
returned no LR0.5 match. It is still below the faster hybrid and has higher
path overlap/cost. The implementation remains benchmark-only and is not
promoted.

Artifacts:

```text
eval/mutual_tracks_val20.json
eval/mutual_tracks_final_val20.json
```

The result confirms that occupancy alone is insufficient. A future joint
optimizer must also use centerline direction, instance embeddings and marker
identity constraints.

## Marker hints

The Plottracer adapter now supports Plottracer's native repeated `-m x,y`
marker mode. Marker hints are mutually exclusive with `-n` and are converted
to bottom-left coordinates.

An experimental CV helper can propose colored marker-key centers inside
Legend YOLO boxes, but it is disabled by default. Validation showed that
Legend YOLO boxes frequently contain colored text, arrows or annotation
triangles rather than actual marker keys. A false hint causes Plottracer to
fail with “found no marker near ...”.

The adapter now detects that specific failure and retries the same raster
without `-m`, using normal `-n` tracing. A real validation panel with colored
text falsely proposed as markers returned two curves after this fallback and
recorded `marker_hint_fallback=true`. This makes explicit/experimental marker
hints fail-safe while preserving normal extraction.

Safe rollout order:

1. vector PDF/SVG: use Plottracer's native marker extraction;
2. interactive/manual mode: accept selected marker-key coordinates;
3. raster automation: train a small legend-key marker detector on programmatic
   synthetic legend crops and require count agreement with K;
4. enable only if marker-hint A/B improves the legend subset without count or
   quality-gate regressions.

## LLM-assisted instance correction

An LLM may pre-correct instance labels, but should not directly author final
pixel truth. A safe review loop is:

```text
overlay + curve IDs + overlap map
-> VLM proposes structured edits
   split / merge / delete / relabel / crossing-tail swap
-> SAM2 refines a local mask from box or point prompts
-> deterministic checks
   count, continuity, ink support, jump, axis range, overlap
-> human approves high-impact or low-consensus edits
-> corrected mask is added to the next training manifest
```

The VLM output must include a reason, affected curve IDs, confidence and a
localized region. SAM2 creates the pixels; validators decide whether the edit
is admissible.

`scripts/validate_instance_correction.py` now checks the structured edit
against the review task: allowed operation, known curve IDs, confidence,
local bbox and optional SAM2 mask dimensions/ink support. Every accepted edit
is still marked `human_review_required=true`.

Qwen3-VL-4B correction pilot:

```text
tasks:                 5
JSON parse errors:     0
proposed operations:   0
validator result:      no-change proposals accepted
```

The model judged the first five high-overlap overlays as acceptable rather
than emitting unsupported edits. This does not prove label correctness; it
shows the proposal/validator interface is working without hallucinated
operations. SAM2-assisted positive examples still need to be injected to test
actual split/merge/refinement behavior.

SAM2.1 Hiera-Tiny code and checkpoint are now installed and load successfully.
The first prompted refinement produced:

```text
SAM2 score:                 0.6445
mask ink support:           0.9386
IoU with original mask:     0.4258
overlap with other curves:  0.5802
validator decision:         rejected
reason:                     refined_mask_captures_other_curves
```

This is a useful negative result: on closely overlapping black/red curves,
SAM2 segmented much of the union rather than a single curve. The correction
validator now requires refined masks to preserve at least 0.20 IoU with the
original curve and limits other-curve capture to 0.35. SAM2 remains a
low-confidence local repair tool, not an automatic instance separator.

## Why synthetic geometry needs source diversity first

The current corrected synthetic set has thousands of images but originates
from 203 L1 curve shapes. Transformations add appearance diversity, not new
peak arrangements, crossings or material-spectrum geometry.

More images from the same source shapes therefore:

- improve clean foreground IoU while leaving instance identity unchanged;
- over-weight Matplotlib rendering conventions;
- duplicate crossing and overlap patterns;
- can teach occlusion artifacts instead of real hidden curves if visibility
  labels are imperfect;
- do not solve the main failure, which is assigning pixels to curves.

The right sequence is:

```text
expand from 203 to 2,000-5,000 high-quality source trajectories
-> generate a 5k-10k pilot
-> mix with a real-data floor
-> verify union and representation gains
-> only then scale clean/hard synthetic volume
```
