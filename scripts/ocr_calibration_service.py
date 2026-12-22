#!/usr/bin/env python3
"""Persistent PaddleOCR calibration service on a local Unix socket."""
from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import socketserver
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _decode_image(value: str):
    import cv2
    import numpy as np

    raw = base64.b64decode(value, validate=True)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid_image")
    return image


class OCRCalibrationService:
    def __init__(self, args) -> None:
        from calibrate_axis_ocr import _create_ocr

        self.args = args
        self.started_at = time.time()
        self.ocr = _create_ocr(
            args.det_model or None,
            args.rec_model or None,
            args.device,
        )

    def handle(self, request: dict) -> dict:
        task = str(request.get("task") or "")
        if task == "ping":
            return {
                "request_id": request.get("request_id"),
                "service": "ocr-paddle",
                "ready": True,
                "pid": os.getpid(),
                "started_at": self.started_at,
            }
        from calibrate_axis_ocr import calibrate_axis_payload

        image_value = str(request.get("image_b64") or "")
        if not image_value:
            raise ValueError("missing_image")
        if len(image_value) > 16 * 1024 * 1024:
            raise ValueError("image_too_large")
        image = _decode_image(image_value)
        if task == "ocr":
            results = self.ocr.predict(image)
            first = results[0] if results else {}
            polygons = (
                first.get("rec_polys")
                or first.get("dt_polys")
                or []
            )
            boxes = [
                [
                    [float(point[0]), float(point[1])]
                    for point in polygon
                ]
                for polygon in polygons
            ]
            return {
                "request_id": request.get("request_id"),
                "backend": "PaddleOCR/PP-OCRv5",
                "ocr": {
                    "texts": list(first.get("rec_texts") or []),
                    "scores": [
                        float(value)
                        for value in first.get("rec_scores") or []
                    ],
                    "boxes": boxes,
                },
            }
        if task != "calibrate_axis":
            raise ValueError("unsupported_task")
        axes = request.get("axes")
        if not isinstance(axes, dict):
            raise ValueError("missing_axes")
        calibration = calibrate_axis_payload(
            image,
            axes,
            self.ocr,
            disable_robust_filter=bool(
                request.get("disable_robust_filter")
            ),
        )
        return {
            "request_id": request.get("request_id"),
            "backend": "PaddleOCR/PP-OCRv5",
            "calibration": calibration,
        }


def _serve(args) -> None:
    service = OCRCalibrationService(args)
    socket_path = Path(args.socket).expanduser()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    socket_path.unlink(missing_ok=True)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            line = self.rfile.readline(16 * 1024 * 1024 + 1)
            if not line:
                return
            if len(line) > 16 * 1024 * 1024:
                error = {
                    "ok": False,
                    "error_code": "request_too_large",
                    "retryable": False,
                }
            else:
                try:
                    request = json.loads(line.decode("utf-8"))
                    payload = service.handle(request)
                    error = {"ok": True, **payload}
                except ValueError as exc:
                    error = {
                        "ok": False,
                        "error_code": str(exc),
                        "retryable": False,
                    }
                except Exception as exc:
                    error = {
                        "ok": False,
                        "error_code": "ocr_internal_error",
                        "error_detail": (
                            f"{type(exc).__name__}: {exc}"
                        )[:1200],
                        "retryable": True,
                    }
            self.wfile.write(
                json.dumps(
                    error,
                    ensure_ascii=False,
                    default=str,
                ).encode("utf-8")
                + b"\n"
            )
            self.wfile.flush()

    class Server(socketserver.UnixStreamServer):
        allow_reuse_address = True

    stopping = False

    def _stop(*_args):
        nonlocal stopping
        stopping = True
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    with Server(str(socket_path), Handler) as server:
        os.chmod(socket_path, 0o600)
        server.timeout = 0.5
        print(json.dumps({
            "event": "ready",
            "socket": str(socket_path),
            "det_model": args.det_model,
            "rec_model": args.rec_model,
            "device": args.device,
        }, ensure_ascii=False), flush=True)
        try:
            while not stopping:
                server.handle_request()
        finally:
            socket_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--det-model", default="")
    parser.add_argument("--rec-model", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-home", default="")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.cache_home:
        os.environ["PADDLE_PDX_CACHE_HOME"] = args.cache_home
    if args.probe:
        service = OCRCalibrationService(args)
        print(json.dumps({
            "ready": True,
            "det_model": args.det_model,
            "rec_model": args.rec_model,
            "device": args.device,
            "pid": os.getpid(),
        }, ensure_ascii=False))
        return
    _serve(args)


if __name__ == "__main__":
    main()
