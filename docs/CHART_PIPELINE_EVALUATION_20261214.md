# Chart Pipeline Evaluation — 2026-12-14

> Historical evaluation snapshot. Current runtime (2026-12-20) has 7 MCP servers / 41 tools;
> the evaluation below was run earlier with 34 tools;
> see [HOLD90_COLD_EVAL_20261215.md](HOLD90_COLD_EVAL_20261215.md) for the
> latest strict cold-cache regression and [CURRENT_DOCUMENTATION_INDEX.md](CURRENT_DOCUMENTATION_INDEX.md)
> for current documents.

## Scope

The evaluation exercised real local images through the current cold extraction
path, not only cached JSON. It covered stacked XPS, ordinary XRD, XRD with a
JCPDS reference card, Raman, micrograph routing and simulated-XRD safeguards.

## End-to-end curve extraction

| Sample | Cold time | Family | Curves | Peak result | Contract |
| --- | ---: | --- | ---: | --- | --- |
| Sn 3d XPS | 36.2 s | XPS | 1 | 2 peaks; d doublet spacing 8.435 eV | pass |
| Al 2p XPS | 33.9 s | XPS | 3 | LIA / Delithiated LIA / Al₂O₃, one peak each | pass |
| Si 2p XPS | 32.2 s | XPS | 2 | 4 peaks, two per sample | pass |
| Co₂(OH)₃Cl XRD + JCPDS | 53.8 s | XRD | 2 sample curves | 11 candidate peaks; JCPDS remains reference | pass |
| CuO XRD | 37.9 s | XRD | 2 | 10 + 11 candidate peaks | pass |
| VS₄ Raman | 30.1 s | Raman | 4 | 4 / 2 / 5 / 2 peaks, all labels bound | pass |

The Si 2p job was then repeated with the same source fingerprint:

```text
first cold extraction: 32.222 s
second cached extraction: 0.056 s
third cached extraction: 0.054 s
```

All six examples generated an overlay image. Peak positions remain candidate
envelope maxima, not fitted peak components.

## Additional routing and guard checks

```text
synthetic micrograph -> micrograph
edge contours = 12
mean perimeter = 489.5 px
```

Simulated XRD checks:

```text
SiO2 without phase -> phase_selection_required, no peaks
SiO2 alpha-quartz -> 22 ideal reflections
LiCoO2 unsupported by local CIF catalog -> no fabricated peaks
```

## Issues found by this evaluation

The cold-path audit found regressions that cached examples had hidden:

- an Axis-YOLO box cropped the upper Al 2p trace;
- Raman used only one color binding and dropped the other row labels;
- the top 22% of the Raman plot was incorrectly removed before tracing;
- XRD sharp peaks were lost by the XPS nearest-path tracer;
- generic XRD was limited to four peaks and used an over-high weak-peak
  threshold.

The final implementation uses full plot frames for color tracing, per-family
tracing modes, complete Raman row fallback, XRD peak tracing, and a lower
candidate threshold for weak XRD peaks.

## Software checks

```text
pytest: 253 passed, 21 subtests passed
tool matrix: 20 passed, 0 failed, 14 heavy/write skipped
runtime at evaluation time: 7 MCP servers, 34 tools ready
```

## Current Agent entrypoint on the locked hold-90

The earlier 48.17% / 53.69% hybrid score used annotation-derived axes on 59
panels and Axis YOLO rescue on the remaining missing-axis panels. That is a
useful component benchmark, but it is not the complete path a live image takes
through Agent. On 2026-12-14 the current `extract_curves` handler was therefore
run on the same locked 90-panel hold split:

- oracle K, with 203 annotated curves;
- current Plottracer, axis selection, instance-router attempt and
  XPS/XRD/Raman postprocessing;
- a new empty `MATCURVS_CACHE_ROOT` namespace, so no previous semantic or
  trajectory result could enter the score;
- `pixel_only=true` for the LR run. This skips physical-axis OCR, which does
  not change pixel trajectories; coordinate calibration is not measured by
  LR and must be reported separately;
- the original 5 px raster thickness and Hungarian IoU matching used by the
  earlier hold benchmark.

The final score is 47.89% panel-mean LR0.5 and 53.20% curve-weighted LR0.5,
with Exact K 90/90 and zero panel errors.

| Metric | Historical hybrid | Current Agent entrypoint | Delta |
| --- | ---: | ---: | ---: |
| Panel-mean LR0.5 | 48.17% | **47.89%** | -0.28 pt |
| Curve-weighted LR0.5 | 53.69% | **53.20%** | -0.49 pt |
| Panel-mean LR0.6 | 31.78% | **32.43%** | +0.65 pt |
| Curve-weighted LR0.6 | 34.98% | **35.47%** | +0.49 pt |
| Panel-mean LR0.7 | 15.41% | 14.20% | -1.20 pt |
| Mean matched IoU | 0.4367 | 0.4248 | -0.0119 |

The current run is fully automatic and is therefore the more defensible
deployment result. The remaining 0.28-point panel difference is within the
expected cost of replacing 59 annotation-derived axes with live automatic-axis
selection.

### Integration issues found and fixed by this run

1. Axis YOLO used CUDA after the resident Qwen, literature and MatCurvs
   services had occupied the 24 GB demo GPU. CUDA allocation failed and the
   extraction silently fell back to the weaker local plot-area box. The
   Agent adapter now retries the same Axis YOLO checkpoint on CPU after a GPU
   failure. The final run used the CPU branch on 55 panels.
2. XPS/XRD/Raman refinement can replace a curve list after the initial
   Plottracer quality gate. On seven panels that refinement changed the
   requested K without a second gate. Refinement is now accepted only when
   its curve count still equals the requested count; otherwise the complete
   refinement is rejected and the quality-gated Plottracer list is restored.
   The final run has Exact K 90/90.
3. Four simultaneous extractors caused three apparent Plottracer timeouts
   through CPU/GPU contention. Those three panels were rerun once with the
   production-equivalent serial concurrency and replaced by ID in the merged
   result. No panel was replaced based on score.

### Remaining operating limit

During this 90-panel run, the configured instance router attempted to allocate
a separate model on GPU for every image and failed because the old resident
MatCurvs service plus the other services occupied about 22 GB of 24 GB. It
therefore selected `baseline` on every panel. The score above measures the
Plottracer/Axis/family-postprocessing path, not an active instance-router
path.

The stale MatCurvs MCP process was restarted after the benchmark and released
about 10 GB of GPU memory. A post-restart API smoke then completed the
instance-router evaluation and selected `baseline` by score for that panel.
This confirms the router is operational after memory cleanup, but the full
90-panel result has not been re-run with router candidates enabled on every
panel. Production should keep explicit model residency/unloading or a
memory-aware router gate; otherwise gateway memory pressure can silently turn
the router into a failed-baseline attempt.

This run closes the oracle-K geometry question. Automatic curve counting must
still be reported separately because a count error changes curve identity even
when trajectory geometry is unchanged.
