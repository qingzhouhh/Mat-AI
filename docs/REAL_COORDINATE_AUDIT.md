# Real-Coordinate Output Audit

## Question

Can the current system output real coordinates with the same guarantees as the
official MatCurvs chain?

## Dataset caveat

L1 contains both manual pixel polylines and a `real` field. The released
`axis_range` metadata is often a normalized 0--100 range, so L1 is suitable for
calibration coverage/consistency checks but not always for absolute physical
unit MAE. L2 and the L2 reasoning Q-bank are the downstream real-coordinate
benchmark.

## Calibration coverage

Using manual L1 pixel polylines as calibration input isolates OCR/axis errors
from curve extraction.

Validation 20, strict gate (`>=3` ticks, monotonic, confidence `>=0.60`, no
synthetic ticks):

| Backend | x-real panels | full-real panels | pixel-only |
| --- | ---: | ---: | ---: |
| RapidOCR/PP-OCR ONNX | 16/20 | 0/20 | 4/20 |
| PaddleOCR 3.8 / PP-OCRv6 medium | 12/20 | 1/20 | 8/20 |
| PaddleOCR 3.8 / PP-OCRv5 server | 17/20 | 1/20 | 3/20 |
| PP-OCRv5 server + robust tick filter | **20/20** | **3/20** | **0/20** |

The robust-filter run exports x physical coordinates on all 20 panels. Its
x normalised MAE is 0.00268 (median 0.00130), slightly better than RapidOCR's
0.00306 mean. The comparison output is:

```text
eval/router/real_coord_calibration_paddle_production_val20_strict.json
```

The y-axis remains the limiting axis, but for a different reason than the raw
OCR score suggests. Most L1 panels visibly have no numeric y tick labels. Only
three panels expose enough y candidates for strict full-axis calibration, and
the robust filter recovers all three. It removes chart annotations and labels
from the other axis that official calibration's broad ROI can ingest. For
example, one spectrum's true y ticks are `1.0, 0.8, 0.6, 0.2, 0.0`; the
official OCR stage also captured `4000` from the x axis, which made the entire
y mapping fail. The robust consensus rejects that one outlier and restores
`real` coordinates.

Synthetic placeholders remain present only in blocked diagnostics and are not
serialized as physical ticks.

## Plottracer automatic axes

Validation20:

```text
valid real-auto-axis panels: 4/20
other panels: automatic tick OCR failed
```

The only reliable conclusion is that Plottracer auto-axis is not a stable source
of full real coordinates on this chart distribution.

## PaddleOCR environment

The isolated environment was repaired:

```text
PaddlePaddle 3.3.1 -> 3.2.1
PaddleOCR/PaddleX 3.8.0
PP-OCRv5_server_det + PP-OCRv5_server_rec
```

The previous PIR/oneDNN `ConvertPirAttribute2RuntimeAttribute` failure is gone.
`calibrate_axis_ocr.py` now bypasses unrelated `matdeplot.__init__` imports so
OpenAI/pipeline dependencies are not required inside the Paddle environment.
PP-OCRv5 server weights are cached under:

```text
/root/autodl-tmp/mat-ai/cache/paddlex
```

The model choice and cache are in `config.json`, so MCP does not depend on
manually exported environment variables.

The production modification stays on top of official calibration:

```text
official Axis YOLO
-> official ROI + PaddleOCR tick extraction
-> robust monotonic consensus filter
-> official linear/log mapping and strict quality gate
```

The filter only changes the tick subset. It does not invent ticks and cannot
turn an uncalibrated or synthetic-only axis into a real axis.

## End-to-end official-stage smoke

The official axis/legend/separation/output stages were run with the local
foreground replacement on panel `6808626c..._2`:

```text
official hybrid status: ok
calibration: real, no synthetic ticks
x robust ticks:  6
y robust ticks:  5
curve points:    217
x range:        533.65 .. 3964.07 cm^-1
y range:        0.0169 .. 0.9233
```

Output:

```text
data/matcurvs_outputs/official_hybrid_realcoord_v5_smoke/
```

This proves the official stage chain can emit physical coordinates with the
new OCR configuration. It does not promote the local official hybrid to the
default extraction path: the released foreground checkpoint is unavailable,
and the five-panel official-hybrid comparison remains at 10% LR0.5. The
production alternative hybrid remains separate.

The Plottracer fallback now applies the same official Axis YOLO + PaddleOCR
calibration to its pixel trajectory. A live HTTP MCP call on the same panel
returned:

```text
status: degraded (foreground checkpoint unavailable)
source: plottracer
coordinate_space: real
ocr_backend: PaddleOCR/PP-OCRv5
x confidence: 0.8867
y confidence: 0.9170
synthetic ticks: false
```

This preserves the production trajectory route while preventing normalized
Plottracer coordinates from being exposed as physical data.

## Coordinate contract fix

Real coordinates are emitted only under strict calibration gates. The supported
states are:

| State | x | y |
| --- | --- | --- |
| `real` | physical | physical |
| `x_real_y_pixel` | physical | pixel/derived |
| `normalized_manual` / `normalized_pixel` | normalized | normalized |
| `pixel` | pixel | pixel |

CSV/XLSX now separate:

```text
pixel_x,pixel_y
normalized_x,normalized_y
x,y
coordinate_space
```

Normalized Plottracer reference coordinates are no longer copied into physical
`x/y` columns. Physical calculations such as Scherrer reject normalized/pixel
curves.

## Current decision

The output contract is now safe, but full-real coverage is not yet sufficient
to call the output equivalent to the official real-coordinate chain.

Next acceptance target:

```text
L2 y_at_x / argmax / FWHM QA with extracted real coordinates
```

Until that passes, Agent material calculations must be task-gated:

```text
x_real_y_pixel -> x-position tasks only
normalized/pixel -> shape review only
real -> full material calculations
```

## Semantic y-tick recovery (2026-12-17)

The fast path and full OCR/Axis fallback now share the same semantic left-axis
calibration helper (`_calibrate_y_from_semantic_ticks`).  This closes a route
inconsistency where a Raman panel visibly showed y labels `1000–9000 a.u.` but
returned `x_real_y_pixel` when the full OCR path ran.

The strict gate is unchanged for y recovery:

- at least three complete numeric ticks;
- monotonic direction and linear residual <= 0.01;
- confidence >= 0.60;
- no synthetic ticks;
- incomplete OCR text may only be restored when an existing OCR box matches a
  known missing-digit pattern (for example `0000`/`0001` -> `5000`/`1000`).

When the gate passes, exported points include `y_real` and the coordinate space
becomes `real`.  The outer caveat is generated from the final coordinate space,
so a recovered y axis no longer emits the old “y remains pixel” sentence.

Smoke result on the Raman panel with `1000–9000` y ticks:

```text
coordinate_space: real
x_tick_range: [500, 2000]
y_tick_range: [1000, 9000]
y_direction: decreasing
real_points: 414
```

This increases y-coordinate availability only when the image supplies enough
numeric evidence; it does not turn arbitrary relative-intensity plots into
physical y-axis data.
