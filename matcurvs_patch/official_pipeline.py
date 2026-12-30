"""Official MatDeplot pipeline with local replacements for missing artifacts."""
# ##20261211 qing.zhou [OFFICIAL-DIFF] [HARD-PATH]
# 复用官方 stage/data contract，但 foreground 可换本地权重。必须经过质量门禁，
# 不能标记成官方 checkpoint reproduction。
from __future__ import annotations

import json
import base64
import os
import socket
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
import sys

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path

MATCURVS_SRC = ensure_matcurvs_import_path(include_root=True)
MATCURVS_ROOT = MATCURVS_SRC.parent if MATCURVS_SRC is not None else None

from matdeplot.calibration import (  # noqa: E402
    CalibrationResult,
    calibrate_axes as official_calibrate_axes,
)
from matdeplot.config import load_config  # noqa: E402
from matdeplot.detectors import (  # noqa: E402
    detect_axes_with_fallback as official_axes,
    detect_legends as official_legends,
)
from matdeplot.output import write_extraction  # noqa: E402
from matdeplot.schema import (  # noqa: E402
    AxisDetection,
    AxisMapping,
    AxisTick,
    Box,
)

from matcurvs_patch.lite_engine import detect_plot_area  # noqa: E402
from agent.service_queue import service_slot  # noqa: E402

_PIPELINE_LOCK = threading.Lock()


class RapidOCRAdapter:
    """Adapter exposing the PaddleOCR-like ``ocr`` method used by official code."""

    def __init__(self, python_path: str, script_path: str, timeout: int = 60):
        self.python_path = python_path
        self.script_path = script_path
        self.timeout = timeout

    def ocr(self, image_bgr):
        with tempfile.TemporaryDirectory(prefix="rapid_axis_") as tmp:
            image_path = Path(tmp) / "axis.png"
            output_path = Path(tmp) / "ocr.json"
            cv2.imwrite(str(image_path), image_bgr)
            process = subprocess.run(
                [
                    self.python_path,
                    self.script_path,
                    "--image",
                    str(image_path),
                    "--output",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            if process.returncode != 0 or not output_path.is_file():
                raise RuntimeError(
                    (process.stderr or process.stdout or "RapidOCR failed")[-800:]
                )
            payload = json.loads(output_path.read_text())
        return [{
            "dt_polys": payload.get("boxes", []),
            "rec_texts": payload.get("texts", []),
            "rec_scores": payload.get("scores", []),
        }]


class PaddleOCRCalibrationBridge:
    """Run official calibration with PaddleOCR in its isolated environment."""

    def __init__(
        self,
        python_path: str,
        script_path: str,
        timeout: int = 120,
        det_model: str = "",
        rec_model: str = "",
        cache_home: str = "",
        service_socket: str = "",
    ) -> None:
        self.python_path = python_path
        self.script_path = script_path
        self.timeout = timeout
        self.det_model = det_model
        self.rec_model = rec_model
        self.cache_home = cache_home
        self.service_socket = service_socket

    def _calibrate_via_service(self, image_bgr, axes: AxisDetection) -> dict:
        ok, encoded = cv2.imencode(".png", image_bgr)
        if not ok:
            raise RuntimeError("could_not_encode_image")
        request = {
            "request_id": f"axis_{os.getpid()}_{threading.get_ident()}",
            "task": "calibrate_axis",
            "image_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
            "axes": {
                "x_axis": list(axes.x_axis) if axes.x_axis else None,
                "y_axis": list(axes.y_axis) if axes.y_axis else None,
                "plot_box": (
                    [
                        axes.plot_box.x1,
                        axes.plot_box.y1,
                        axes.plot_box.x2,
                        axes.plot_box.y2,
                    ]
                    if axes.plot_box else None
                ),
            },
        }
        # ##20261220 qing.zhou [PROJECT-ONLY] [PERFORMANCE]
        # Cross-process admission gate records wait/run percentiles and keeps
        # several workers from piling requests into one Paddle service.
        with service_slot(
            "ocr",
            timeout_seconds=min(float(self.timeout), 60.0),
            request_id=str(request.get("request_id") or ""),
        ):
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(min(float(self.timeout), 60.0))
            try:
                client.connect(self.service_socket)
                client.sendall(
                    json.dumps(request, ensure_ascii=False).encode("utf-8")
                    + b"\n"
                )
                chunks = []
                total = 0
                while True:
                    chunk = client.recv(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > 8 * 1024 * 1024:
                        raise RuntimeError("ocr_service_response_too_large")
                    if b"\n" in chunk:
                        break
            finally:
                client.close()
        raw = b"".join(chunks).split(b"\n", 1)[0]
        response = json.loads(raw.decode("utf-8"))
        if not response.get("ok"):
            raise RuntimeError(
                str(response.get("error_code") or "ocr_service_failed")
                + ": "
                + str(response.get("error_detail") or "")
            )
        calibration = response.get("calibration")
        if not isinstance(calibration, dict):
            raise RuntimeError("ocr_service_missing_calibration")
        calibration.setdefault("diagnostics", {})[
            "ocr_transport"
        ] = "persistent_unix_socket"
        return calibration

    @staticmethod
    def _result_from_payload(payload: dict) -> CalibrationResult:
        def mapping(key: str) -> AxisMapping:
            item = payload[key]
            kind = str(item["kind"])
            calibrated = bool(
                item.get("calibrated", kind in {"linear", "log10"})
            )
            return AxisMapping(
                kind=kind,
                coefficients=tuple(
                    float(value) for value in item["coefficients"]
                ),
                ticks=[
                    AxisTick(
                        pixel=float(tick["pixel"]),
                        value=float(tick["value"]),
                    )
                    for tick in item.get("ticks", [])
                ],
                calibrated=calibrated,
            )

        return CalibrationResult(
            x_mapping=mapping("x"),
            y_mapping=mapping("y"),
            diagnostics=payload.get("diagnostics", {}),
        )

    def calibrate(self, image_bgr, axes: AxisDetection):
        service_error = None
        if self.service_socket and Path(self.service_socket).exists():
            try:
                return self._result_from_payload(
                    self._calibrate_via_service(image_bgr, axes)
                )
            except Exception as exc:
                # Keep the old isolated runner as a compatible fallback.
                service_error = f"{type(exc).__name__}: {exc}"[:500]
        with tempfile.TemporaryDirectory(prefix="paddle_axis_") as tmp:
            image_path = Path(tmp) / "image.png"
            axes_path = Path(tmp) / "axes.json"
            output_path = Path(tmp) / "calibration.json"
            cv2.imwrite(str(image_path), image_bgr)
            axes_path.write_text(json.dumps({
                "x_axis": list(axes.x_axis) if axes.x_axis else None,
                "y_axis": list(axes.y_axis) if axes.y_axis else None,
                "plot_box": (
                    [axes.plot_box.x1, axes.plot_box.y1,
                     axes.plot_box.x2, axes.plot_box.y2]
                    if axes.plot_box else None
                ),
            }))
            command = [
                self.python_path,
                self.script_path,
                "--image",
                str(image_path),
                "--axes",
                str(axes_path),
                "--output",
                str(output_path),
            ]
            if self.det_model:
                command.extend(["--det-model", self.det_model])
            if self.rec_model:
                command.extend(["--rec-model", self.rec_model])
            environment = os.environ.copy()
            if self.cache_home:
                environment["PADDLE_PDX_CACHE_HOME"] = self.cache_home
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=environment,
            )
            if process.returncode != 0 or not output_path.is_file():
                raise RuntimeError(
                    (process.stderr or process.stdout or "PaddleOCR failed")[-1200:]
                )
            payload = json.loads(output_path.read_text())
        if service_error:
            payload.setdefault("diagnostics", {})[
                "ocr_service_fallback_error"
            ] = service_error
        return self._result_from_payload(payload)


def _local_axis_fallback(image_path: Path) -> AxisDetection:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    x0, y0, x1, y1 = [int(value) for value in detect_plot_area(image)]
    return AxisDetection(
        x_axis=(float(x0), float(y1), float(x1), float(y1)),
        y_axis=(float(x0), float(y0), float(x0), float(y1)),
        plot_box=Box(
            x1=float(x0),
            y1=float(y0),
            x2=float(x1),
            y2=float(y1),
            confidence=0.5,
        ),
    )


def run_official_hybrid(
    image_path: str | Path,
    *,
    foreground_checkpoint: str | Path,
    axis_checkpoint: str | Path,
    legend_checkpoint: str | Path,
    output_dir: str | Path,
    explicit_curve_count: int,
    rapid_ocr_python: str,
    rapid_ocr_script: str,
    paddle_ocr_python: str = "",
    paddle_ocr_script: str = "",
    paddle_ocr_det_model: str = "",
    paddle_ocr_rec_model: str = "",
    paddle_ocr_cache_home: str = "",
    paddle_ocr_service_socket: str = "",
    foreground_threshold: float = 0.25,
) -> dict[str, Any]:
    """Run official stage-3 modules with a local foreground checkpoint."""
    # Import the full pipeline only when the hybrid pipeline is actually run.
    # Axis-only users must not need unrelated OpenAI/pipeline dependencies.
    import matdeplot.pipeline as official_pipeline

    image = Path(image_path)
    foreground = Path(foreground_checkpoint)
    axis = Path(axis_checkpoint)
    legend = Path(legend_checkpoint)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if not foreground.is_file():
        raise FileNotFoundError(foreground)
    if not axis.is_file():
        raise FileNotFoundError(axis)
    if not legend.is_file():
        raise FileNotFoundError(legend)

    raw_config = json.loads(
        (MATCURVS_ROOT / "configs" / "paper.json").read_text()
    )
    raw_config["models"].update({
        "axis": "axis_local.pt",
        "legend": "legend_local.pt",
        "foreground": "foreground_local.pt",
    })
    raw_config["foreground"]["threshold"] = float(foreground_threshold)

    model_root = ROOT / "data" / "official_models_local"
    model_root.mkdir(parents=True, exist_ok=True)
    links = {
        "axis_local.pt": axis,
        "legend_local.pt": legend,
        "foreground_local.pt": foreground,
    }
    for name, source in links.items():
        destination_link = model_root / name
        if destination_link.is_symlink() or destination_link.exists():
            if destination_link.resolve() == source.resolve():
                continue
            destination_link.unlink()
        destination_link.symlink_to(source.resolve())
    config_path = model_root / "official_config.json"
    config_path.write_text(json.dumps(raw_config, ensure_ascii=False, indent=2))
    config = load_config(config_path)
    ocr = RapidOCRAdapter(rapid_ocr_python, rapid_ocr_script)
    paddle_bridge = (
        PaddleOCRCalibrationBridge(
            paddle_ocr_python,
            paddle_ocr_script,
            det_model=paddle_ocr_det_model,
            rec_model=paddle_ocr_rec_model,
            cache_home=paddle_ocr_cache_home,
            service_socket=paddle_ocr_service_socket,
        )
        if paddle_ocr_python and paddle_ocr_script
        else None
    )

    def axis_wrapper(image_path, checkpoint, confidence=0.5, fallback=None):
        return official_axes(
            image_path,
            checkpoint,
            confidence=confidence,
            fallback=fallback or _local_axis_fallback,
            device="cpu",
        )

    def legend_wrapper(image_path, checkpoint, confidence=0.3, device=None):
        # 官方 pipeline 原生调用没有 device 参数；Agent 托管时统一改用 CPU，
        # 避免图例小模型长期占用 CUDA allocator。
        return official_legends(
            image_path,
            checkpoint,
            confidence=confidence,
            device="cpu",
        )

    def calibration_wrapper(image_bgr, axes, config, ocr_adapter=None):
        if paddle_bridge is not None and ocr_adapter is None:
            try:
                return paddle_bridge.calibrate(image_bgr, axes)
            except Exception:
                pass
        return official_calibrate_axes(
            image_bgr, axes, config, ocr=ocr_adapter or ocr
        )

    with _PIPELINE_LOCK:
        original_axes = official_pipeline.detect_axes_with_fallback
        original_legends = official_pipeline.detect_legends
        original_calibration = official_pipeline.calibrate_axes
        official_pipeline.detect_axes_with_fallback = axis_wrapper
        official_pipeline.detect_legends = legend_wrapper
        official_pipeline.calibrate_axes = calibration_wrapper
        try:
            pipeline = official_pipeline.MatDeplotPipeline(
                model_root, config=config
            )
            result = pipeline.extract(
                image_path=image,
                curve_count_source="explicit",
                explicit_curve_count=max(1, int(explicit_curve_count)),
                calibrate=True,
            )
            write_extraction(result, destination)
        finally:
            official_pipeline.detect_axes_with_fallback = original_axes
            official_pipeline.detect_legends = original_legends
            official_pipeline.calibrate_axes = original_calibration

    extraction_path = destination / "extraction.json"
    if not extraction_path.is_file():
        raise RuntimeError("official hybrid produced no extraction.json")
    payload = json.loads(extraction_path.read_text())
    return {
        "status": "ok" if payload.get("success") else "failed",
        "engine": "official_hybrid_local_foreground",
        "extraction_file": str(extraction_path),
        "payload": payload,
        "metadata": {
            "official_axis_yolo_primary": True,
            "local_axis_fallback": True,
            "official_legend_yolo": True,
            "local_foreground_checkpoint": str(foreground),
            "official_v4_separation": True,
            "official_calibration_with_rapidocr": True,
            "official_calibration_with_paddleocr_primary": bool(paddle_bridge),
        },
    }
