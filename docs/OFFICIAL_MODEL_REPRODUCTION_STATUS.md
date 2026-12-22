# Official Model Reproduction Status

## Paper reference

The public paper reports foreground/trajectory LR0.5 around 45.8%. This is not
directly available as a released end-to-end checkpoint reproduction.

## Four official model roles

| Model | Public status | Local status |
| --- | --- | --- |
| Axis YOLO11 | public | reproduced and used |
| Legend YOLO11 | public | reproduced and used |
| Mask2Former foreground q12/d3/h256 | unavailable | alternative warm-start only |
| Subfigure YOLO11x | unavailable | weak-label training smoke only |

## Foreground model

Official foreground recipe:

```text
MiT-B3, 12 queries, 3 decoder layers, hidden 256
100 epochs, batch2, 640px
real repeat 64, real weight 3
about 182-184 real panels plus private synthetic corpus
```

The private base/selected checkpoint is not released. Local work:

- fixed official metrics-history serializer bugs;
- fixed fp16 NaN with GradScaler and clipping;
- warm-started from the active local checkpoint;
- three useful epochs reached real IoU 0.5106 and F1 0.6761;
- balanced five-epoch budget plateaued at IoU 0.5066;
- five-panel official hybrid remained at 10% LR0.5;
- cached official v4 separation grid peaked at 30.75% on 20 validation panels.

The foreground model is making progress, but not enough to replace the active
alternative. The local official hybrid is disabled by default.

## Subfigure model

The official subfigure checkpoint is unavailable. A weak-label bootstrap was
built from PDF pages and axis-YOLO proposals:

```text
266 pages, 434 boxes, 157 train / 109 val
```

Qwen3-VL semantic preannotation has been tested. A 20-page pilot accepted 28
panels, including 10 line charts and 18 scatter plots, while retaining 15
review items.

The one-epoch weak-label YOLO11x smoke proves the training code runs, but mAP
is negligible because labels are axis-derived weak boxes, not human subfigure
GT. More Qwen preannotation and human box correction are required before a
meaningful baseline comparison.

## Current baseline decision

The active alternative hybrid now uses official Axis YOLO for rescue:

```text
59 panels: Plottracer
29 panels: Axis YOLO plot box + normalized Plottracer (keep grid)
 2 panels: adaptive foreground fallback
```

Offline hold metrics:

```text
panel-mean LR0.5      48.17%
curve-weighted LR0.5  53.69%
```

The released README does not publish its aggregation implementation, so both
are reported. Both exceed the 45.8% reference. This remains an alternative
extraction chain and not a reproduction of the unreleased official
checkpoints. The comparison uses oracle curve count.

It is not a single model and not the official checkpoint baseline.
