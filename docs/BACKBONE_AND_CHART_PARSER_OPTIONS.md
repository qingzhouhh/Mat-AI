# Backbone and Chart Parser Roles

## Backbone

A backbone is the image feature extractor, for example:

- MiT-B3, currently used by the official/local foreground model;
- SegFormer-B2/B3/B5;
- ConvNeXt-S/B;
- DINOv2-style self-supervised ViT.

The backbone does not decide curve instances by itself. It changes the quality
of features available to foreground, centerline, embedding and trajectory
heads. Replacing MiT-B3 only makes sense after a controlled comparison with
union IoU, instance LR and latency held on the same split.

## Chart parser

A chart parser is a task-specific structured model/pipeline rather than a
generic chat VLM. It may output:

- panel and plot bounds;
- axis/legend boxes;
- foreground line probabilities;
- centerline heatmaps;
- per-pixel instance IDs;
- ordered curve trajectories;
- ticks and calibrated values.

Relevant families:

| Type | Example role |
| --- | --- |
| `FTimg`-style parser | foreground + centerline + instance ID + ordered points |
| MatDeplot | official axis/legend/foreground/separation/calibration pipeline |
| ChartParser | chart decomposition and key-element extraction reference |
| DePlot / ChartTable | semantic chart-to-table or numeric QA, not pixel tracing |
| SAM2 | prompted local mask repair |

The parser is where curve-specific prior belongs. The Agent should call the
parser and verify its output, not ask Qwen to invent pixel coordinates.

## Recommended next comparison

```text
MiT-B3 + separate embedding decoder (current project branch)
vs
SegFormer-B2/B3 + same multi-head outputs
vs
FTimg-style architecture reference
```

Metrics:

- union foreground IoU;
- centerline F1/Chamfer;
- embedding cluster purity;
- instance LR0.5;
- trajectory fragmentation and crossing errors;
- GPU memory and latency.
