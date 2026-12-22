# Persistent PaddleOCR Calibration Service

## Why

The cold Raman benchmark spent about 13.3 seconds in axis calibration because
`PaddleOCRCalibrationBridge` started a fresh Paddle environment and reloaded
OCR models for every image. The OCR inference itself is much shorter.

## Runtime

`scripts/ocr_calibration_service.py` runs in the isolated Paddle environment
and listens on:

```text
data/runtime/ocr-paddle.sock
```

The service:

1. loads PaddleOCR once;
2. accepts one JSON request per Unix-socket connection;
3. receives the image as base64 PNG plus detected axis geometry;
4. supports both generic `ocr` for titles/legends and the same robust
   calibration functions as
   `scripts/calibrate_axis_ocr.py`;
5. returns the existing calibration JSON contract.

The socket is local-only and mode `0600`. Request size and response size are
bounded. The service runs on CPU by default.

`PaddleOCRCalibrationBridge` skips the legacy RapidOCR second candidate when
PaddleOCR already returns a reliable x mapping. RapidOCR runs only when
PaddleOCR fails or the mapping is not reliable.

Semantic OCR for axis titles, legends and material labels now uses the same
persistent service. The old RapidOCR subprocess remains only as a fallback.
This removes the final one-shot OCR startup from a normal cold image request.

## Fallback

`PaddleOCRCalibrationBridge` tries the persistent socket first. If the socket
is absent, times out or returns an error, it runs the previous isolated OCR
script. If that also fails, the MatCurvs tool continues through its existing
axis and extraction fallback chain.

## Start and stop

```bash
./scripts/local_stack.sh start
./scripts/local_stack.sh status
./scripts/local_stack.sh stop
```

The PID and log are:

```text
data/runtime/pids/ocr-paddle.pid
data/logs/ocr-paddle.log
```

## Measured warm request

On the held-out Raman image:

```text
old one-shot calibration: 13.255 s
persistent service, run 1:  0.479 s
persistent service, run 2:  0.186 s
```

The first measured persistent request was already warm because the model load
happened during service startup. Calibration tick positions and values matched
the previous subprocess result.
