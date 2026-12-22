# Instance Candidate Router Integration

Date: 2026-12-13

## Candidate

The routed candidate is:

```text
checkpoint:
training_runs/embedding_mix725_v2_1e/embedding_best.pt

hold89 LR0.5:       34.19%
centerline F1:      25.82%
foreground IoU:     49.32%
```

The candidate is better than the previous instance branch, but its standalone
LR is below the production hybrid. It is useful only if a router can identify
the panels where Plottracer is worse.

## Oracle upper bound

A diagnostic gate using ground-truth mean IoU, purity and coverage found:

```text
production: 48.17% panel / 53.69% curve-weighted
oracle gate: 49.28% panel / 54.19% curve-weighted
switch count: 1
```

This is not deployable: those features require GT masks. The artifact is
explicitly marked:

```text
deployable: false
invalid_for_runtime: true
```

Artifact:

```text
eval/router/instance_gate_router_mix725_v2_hold90.json
```

It is retained only as an upper-bound diagnostic.

## Deployable quality features

The deployable router uses no GT masks:

Plottracer:

```text
predicted curve count
minimum x-span
maximum y jump
maximum path-length ratio
bounding-box fraction
axis source/confidence
```

Instance candidate:

```text
predicted curve count
foreground fraction
centerline mean probability
centerline high-probability fraction
embedding silhouette
cluster size balance
```

Plottracer output now optionally stores:

```text
self_quality
pixel polylines
```

Instance evaluation now optionally stores:

```text
inference_features
panel_rows
```

## Validation result

Training used only the fixed validation20 Plottracer/instance candidate table.
Paper-grouped CV selected the threshold and a conservative large-bbox guard.

| Route | Panel LR0.5 | Curve-weighted LR0.5 | Instance switches |
| --- | ---: | ---: | ---: |
| Plottracer validation | 45.75% | 46.67% | 0 |
| Routed validation | **54.75%** | **57.78%** | 3 |

The three validation switches all improved trajectory recovery. The learned
tree primarily used:

```text
Plottracer minimum x-span
Plottracer bounding-box fraction
```

The large-bbox guard rejects a switch when Plottracer covers a broad box and
the instance candidate has weak foreground ink.

## Locked hold result

| Route | Panel LR0.5 | LR0.6 | LR0.7 | Curve-weighted LR0.5 |
| --- | ---: | ---: | ---: | ---: |
| production | **48.17%** | **31.78%** | **15.41%** | **53.69%** |
| routed | **48.17%** | **31.78%** | **15.41%** | **53.69%** |

Hold source counts:

```text
production:
Plottracer 59 / Axis rescue 29 / adaptive 2

router:
Plottracer 58 / Axis rescue 29 / adaptive 2 / instance 1
```

The one switched hold panel scored zero under both candidates. Therefore the
promotion gate fails:

```text
panel LR gain:             0
curve-weighted LR gain:    0
passed:                    false
```

Artifacts:

```text
eval/router/deployable_instance_router_guarded_hold90.json
training_runs/deployable_instance_router_guarded.joblib
```

## Why validation did not transfer

The validation improvements came from Plottracer traces with unusually small
x-span or bounding-box coverage. The same path-quality signature appeared only
once in hold, where the instance candidate also failed.

Plottracer can still produce a smooth, full-span path that passes every
intrinsic path-quality check yet follows the wrong visible curve or an
annotation stroke. The hard axis-YOLO example traces a clean line but misses a
large early peak in the GT.

Intrinsic path continuity alone therefore cannot select the correct candidate
for all failures. A visual candidate judge or more real candidate-selection
labels are required.

## Rejected intermediate router

The original generic candidate router was not used for promotion because:

- its default population treated the 59 Plottracer successes as the full hold;
- it selected 57 adaptive rows and reduced LR to 32.49%;
- its centerline features were computed against GT masks and are not
  deployable.

That artifact remains negative evidence only:

```text
eval/router/candidate_router_instance_mix725_v2_hold90.json
```

## Production decision

No production route is changed.

```text
panel-mean LR0.5:      48.17%
curve-weighted LR0.5:  53.69%
```

The next viable selector is not another threshold on union metrics. It should
use:

```text
VLM visual comparison of baseline/instance overlays
+ path continuity
+ count agreement
+ axis calibration status
```

or train the selector on additional real failure labels.

That next selector was implemented as an overlay-ink score. The selected
policy improves hold90 panel LR0.5 from 48.17% to 49.28% and curve-weighted
LR0.5 from 53.69% to 54.19%. See `docs/VLM_AND_INK_ROUTER.md`.
