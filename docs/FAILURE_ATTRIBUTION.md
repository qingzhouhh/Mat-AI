# Extraction Failure Attribution

## Tool

```text
scripts/analyze_extraction_failures.py
eval/l1_failure_attribution_hold90.json
eval/l1_failure_attribution_hold90.csv
```

The analyzer combines each panel's chosen extraction source with:

- GT curve count and LR0.5;
- axis geometry availability;
- estimated polyline crossings;
- mean LAB color distance between GT curves;
- image contrast and sharpness;
- curve under/over-segmentation state.

## Current 90-panel attribution

```text
crossing instance assignment: 16 panels, mean LR0.5 0.091
wrong instance assignment:    28 panels, mean LR0.5 0.065
same-color assignment:         3 panels, mean LR0.5 0.222
partial trajectory:           43 panels, mean LR0.5 0.773
```

No current panel is classified as empty extraction or gross count failure in
the selected hybrid; curve count is not the dominant error.

The worst cases are mostly two- to five-curve plots with one or more estimated
crossings. This supports prioritizing:

1. instance assignment through crossings;
2. trajectory continuity through intersections;
3. same-color embedding separation;
4. local line recovery for partial trajectories.

The report should be regenerated after every model or tracer change, and the
fixed 90-panel IDs must remain unchanged.

## Repair routing

Each failure now carries a primary route, fallback routes and whether the
first repair is deterministic:

| Failure | Primary route |
| --- | --- |
| crossing instance assignment | joint multi-track optimization |
| same-color assignment | independent embedding re-separation |
| wrong instance assignment | curve identity review with marker/LLM assistance |
| partial trajectory | gap/spike repair, then axis/OCR and local SAM2 |

Current hold90 routes:

```text
joint_multitrack:        17
embedding_reseparation:   3
curve_identity_review:   27
gap_spike_repair:        43
```

This route report is evidence for prioritization, not a claim that the
non-deterministic repairs have already been executed.
