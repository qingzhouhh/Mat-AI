"""Adapter from Plottracer CSV output to MatCurvs-compatible curve records."""
# ##20261210 qing.zhou [OFFICIAL-DIFF] [HARD-PATH]
# 负责 Plottracer→MatCurvs schema、Axis rescue 和 raster 原点修正；官方代码
# 没有这条 fallback。real coordinate 不应应用 raster pixel offset。
from __future__ import annotations

import csv
import base64
import json
import re
import os
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2

from matcurvs_patch.lite_engine import detect_plot_area
from matcurvs_patch.inference_runtime import MODEL_INFERENCE_LOCK
from matcurvs_patch.runtime.model_runtime import load_yolo_model
from agent.service_queue import service_slot

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLOTTRACER = os.environ.get(
    "PLOTTRACER_BIN",
    str(PROJECT_ROOT / ".venv-plottracer" / "bin" / "plottracer"),
)
DEFAULT_AXIS_CHECKPOINT = os.environ.get(
    "MATCURVS_AXIS_CHECKPOINT",
    str(PROJECT_ROOT / "models" / "axisLine.pt"),
)
RASTER_PIXEL_OFFSET = 1.0
_CPU_AXIS_YOLO_MODELS: dict[str, object] = {}

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path

ensure_matcurvs_import_path()


def plot_area_reference(
    image_path: str,
    box: list[float] | tuple[float, float, float, float] | None = None,
) -> dict:
    """Build normalized three-point calibration from a detected plot rectangle."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    if box is None:
        x0, y0, x1, y1 = detect_plot_area(image)
    else:
        x0, y0, x1, y1 = [int(round(float(value))) for value in box]
    x0 = max(0, min(width - 2, x0))
    y0 = max(0, min(height - 2, y0))
    x1 = max(x0 + 2, min(width, x1))
    y1 = max(y0 + 2, min(height, y1))
    return {
        "plot_area": [x0, y0, x1, y1],
        "reference_points": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "locations": [
            [float(x0), float(height - y1)],
            [float(x1), float(height - y1)],
            [float(x0), float(height - y0)],
        ],
    }


def _predict_axis_boxes_on_cpu(
    image_path: str,
    checkpoint: str,
    confidence: float,
) -> list:
    """Return every Axis YOLO box using the CPU backend."""

    from matdeplot.schema import Box
    key = str(Path(checkpoint).resolve())
    model = _CPU_AXIS_YOLO_MODELS.get(key)
    if model is None:
        model, _ = load_yolo_model(
            key,
            model_id="matcurvs-axis-yolo",
            device="cpu",
        )
        _CPU_AXIS_YOLO_MODELS[key] = model
    prediction = model.predict(
        source=str(image_path),
        conf=float(confidence),
        device="cpu",
        verbose=False,
    )[0]
    boxes = []
    for detected in prediction.boxes:
        x1, y1, x2, y2 = map(float, detected.xyxy[0].tolist())
        boxes.append(
            Box(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=float(detected.conf[0]),
            )
        )
    return boxes


def _detect_axes_on_cpu(
    image_path: str,
    checkpoint: str,
    confidence: float,
):
    """Run the released Axis YOLO checkpoint without requiring CUDA memory."""
    from matdeplot.schema import AxisDetection

    boxes = _predict_axis_boxes_on_cpu(
        image_path,
        checkpoint,
        confidence,
    )
    if not boxes:
        return AxisDetection(x_axis=None, y_axis=None, plot_box=None)
    best = max(
        boxes,
        key=lambda box: box.confidence if box.confidence is not None else 0.0,
    )
    return AxisDetection(
        x_axis=(best.x1, best.y2, best.x2, best.y2),
        y_axis=(best.x1, best.y1, best.x1, best.y2),
        plot_box=best,
    )


# ##20261215 qing.zhou [OFFICIAL-DIFF] [PROJECT-ONLY]
# Multi-panel PDF 切分需要全部 Axis YOLO boxes，而不是 detect_axes 只返回的
# 最优框。GPU CUDA misaligned address 时在 CPU 上重跑同一 checkpoint，并把
# fallback 来源显式返回，避免静默退化成弱 CV 路径。
def predict_axis_boxes(
    image_path: str,
    checkpoint: str = DEFAULT_AXIS_CHECKPOINT,
    confidence: float = 0.5,
    device: str = "cpu",
) -> dict:
    from matdeplot.detectors import _predict_boxes

    gpu_error = None
    cpu_fallback = False
    if str(device).lower() == "cpu":
        # Agent 常驻进程默认在 CPU 执行小型 Axis YOLO。它只用于定位图框，
        # 在 GPU 上留下的微小常驻对象会阻止 Qwen/Precision 的大块显存回收。
        boxes = _predict_axis_boxes_on_cpu(
            image_path,
            checkpoint,
            confidence=confidence,
        )
        cpu_fallback = True
        return {
            "boxes": [
                {
                    "x1": float(box.x1),
                    "y1": float(box.y1),
                    "x2": float(box.x2),
                    "y2": float(box.y2),
                    "confidence": (
                        float(box.confidence)
                        if box.confidence is not None else None
                    ),
                }
                for box in boxes
            ],
            "axis_source": "axis_yolo_cpu",
            "axis_cpu_fallback": cpu_fallback,
            "axis_gpu_error": None,
            "checkpoint": str(checkpoint),
        }
    try:
        # GPU 模型前向与 foreground/instance router 串行，防止并发请求在同一
        # CUDA context 上触发 misaligned address；CPU fallback 独立运行。
        with MODEL_INFERENCE_LOCK:
            boxes = _predict_boxes(
                Path(image_path),
                Path(checkpoint),
                confidence=confidence,
            )
    except Exception as exc:
        boxes = []
        gpu_error = f"{type(exc).__name__}: {exc}"[:300]
    if not boxes:
        try:
            boxes = _predict_axis_boxes_on_cpu(
                image_path,
                checkpoint,
                confidence=confidence,
            )
            cpu_fallback = True
        except Exception as cpu_exc:
            if gpu_error:
                raise RuntimeError(
                    "official Axis YOLO failed on GPU and CPU"
                    f": {gpu_error}; cpu={type(cpu_exc).__name__}: {cpu_exc}"
                ) from cpu_exc
            raise
    return {
        "boxes": [
            {
                "x1": float(box.x1),
                "y1": float(box.y1),
                "x2": float(box.x2),
                "y2": float(box.y2),
                "confidence": (
                    float(box.confidence)
                    if box.confidence is not None else None
                ),
            }
            for box in boxes
        ],
        "axis_source": "axis_yolo_cpu" if cpu_fallback else "axis_yolo",
        "axis_cpu_fallback": cpu_fallback,
        "axis_gpu_error": gpu_error,
        "checkpoint": str(checkpoint),
    }


def warmup_axis_yolo_cpu(
    checkpoint: str = DEFAULT_AXIS_CHECKPOINT,
) -> dict:
    """Load the CPU Axis YOLO weights once during service startup."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    key = str(path.resolve())
    if key not in _CPU_AXIS_YOLO_MODELS:
        model, _ = load_yolo_model(
            key,
            model_id="matcurvs-axis-yolo",
            device="cpu",
        )
        _CPU_AXIS_YOLO_MODELS[key] = model
    return {
        "checkpoint": key,
        "device": "cpu",
        "loaded": True,
    }


def axis_yolo_reference(
    image_path: str,
    checkpoint: str = DEFAULT_AXIS_CHECKPOINT,
    device: str = "cpu",
) -> dict:
    """Build normalized calibration from the official Axis YOLO plot box."""
    from matdeplot.detectors import axes_are_valid

    gpu_error = None
    cpu_fallback = False
    if str(device).lower() == "cpu":
        # 默认即 CPU；仅离线实验显式传 device="cuda" 才进入 GPU 路径。
        axes = _detect_axes_on_cpu(image_path, checkpoint, confidence=0.5)
        cpu_fallback = True
    else:
        from matdeplot.detectors import detect_axes

        try:
            with MODEL_INFERENCE_LOCK:
                axes = detect_axes(
                    Path(image_path),
                    Path(checkpoint),
                    confidence=0.5,
                    device=str(device),
                )
        except Exception as exc:
            axes = None
            gpu_error = f"{type(exc).__name__}: {exc}"[:300]
    if axes is None or not axes_are_valid(axes):
        # The long-running Qwen/MatCurvs services can occupy the 24 GB demo
        # GPU. Axis YOLO is small enough to run on CPU and must not collapse
        # straight to the much weaker local plot-area fallback on CUDA OOM.
        try:
            axes = _detect_axes_on_cpu(image_path, checkpoint, confidence=0.5)
            cpu_fallback = True
        except Exception as cpu_exc:
            raise RuntimeError(
                "official Axis YOLO failed on GPU and CPU"
                + (f": {gpu_error}" if gpu_error else "")
                + f"; cpu={type(cpu_exc).__name__}: {cpu_exc}"
            ) from cpu_exc
    if not axes_are_valid(axes) or axes.plot_box is None:
        raise RuntimeError("official Axis YOLO found no valid plot box")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    x0 = max(0.0, min(float(width - 2), float(axes.plot_box.x1)))
    y0 = max(0.0, min(float(height - 2), float(axes.plot_box.y1)))
    x1 = max(x0 + 2.0, min(float(width), float(axes.plot_box.x2)))
    y1 = max(y0 + 2.0, min(float(height), float(axes.plot_box.y2)))
    return {
        "plot_area": [x0, y0, x1, y1],
        "reference_points": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "locations": [
            [x0, height - y1],
            [x1, height - y1],
            [x0, height - y0],
        ],
        "axis_source": "axis_yolo_cpu" if cpu_fallback else "axis_yolo",
        "axis_confidence": axes.plot_box.confidence,
        "checkpoint": str(checkpoint),
        "axis_cpu_fallback": cpu_fallback,
        "axis_gpu_error": gpu_error,
    }


def should_remove_grid(
    image_path: str,
    plot_area: list[float] | tuple[float, float, float, float],
) -> dict:
    """Detect grid-like internal rules before deciding to erase them."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    x0, y0, x1, y1 = [int(round(float(value))) for value in plot_area]
    inset = max(3, int(min(x1 - x0, y1 - y0) * 0.025))
    x0 = max(0, min(width - 2, x0 + inset))
    y0 = max(0, min(height - 2, y0 + inset))
    x1 = max(x0 + 2, min(width, x1 - inset))
    y1 = max(y0 + 2, min(height, y1 - inset))
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    minimum_length = max(20, int(min(crop.shape[:2]) * 0.28))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(20, minimum_length // 3),
        minLineLength=minimum_length,
        maxLineGap=max(3, minimum_length // 12),
    )
    horizontal = set()
    vertical = set()
    if lines is not None:
        for x_start, y_start, x_end, y_end in np.asarray(lines).reshape(-1, 4):
            delta_x = abs(int(x_end) - int(x_start))
            delta_y = abs(int(y_end) - int(y_start))
            if delta_y <= max(2, int(delta_x * 0.02)):
                horizontal.add(int(round((int(y_start) + int(y_end)) / 2)))
            elif delta_x <= max(2, int(delta_y * 0.02)):
                vertical.add(int(round((int(x_start) + int(x_end)) / 2)))

    def _groups(positions: set[int]) -> int:
        ordered = sorted(positions)
        groups = 0
        last = None
        for value in ordered:
            if last is None or value - last > 3:
                groups += 1
            last = value
        return groups

    horizontal_count = _groups(horizontal)
    vertical_count = _groups(vertical)
    grid_like = (
        (horizontal_count >= 2 and vertical_count >= 2)
        or horizontal_count >= 5
        or vertical_count >= 5
    )
    return {
        "remove_grid": bool(grid_like),
        "horizontal_rules": horizontal_count,
        "vertical_rules": vertical_count,
        "minimum_length": minimum_length,
        "crop": [x0, y0, x1, y1],
    }


def to_top_left_pixel_points(
    points: list[list[float]],
    raster_height: int,
) -> list[list[float]]:
    """Convert Plottracer bottom-left raster coordinates to array indices."""
    return [
        [
            float(x - RASTER_PIXEL_OFFSET),
            float(
                int(raster_height)
                - RASTER_PIXEL_OFFSET
                - y
            ),
        ]
        for x, y in points
    ]


def _inverse(values: list[float], pixels: list[float], targets: list[float], log: bool):
    value_array = np.asarray(values, dtype=float)
    pixel_array = np.asarray(pixels, dtype=float)
    if len(np.unique(pixel_array)) < 2:
        raise ValueError("insufficient calibration pixels")
    transformed = np.log10(value_array) if log else value_array
    slope, intercept = np.polyfit(pixel_array, transformed, 1)
    output = (np.asarray(targets, dtype=float) - intercept) / slope
    return np.power(10.0, output) if log else output


def _run_plottracer_command(
    command: list[str],
    *,
    source_path: str,
    timeout: int,
    service_socket: str = "",
    csv_to_stdout: bool = False,
    csv_path: str | Path | None = None,
):
    """Run via persistent service, falling back to the original CLI process."""
    # ##20261215 qing.zhou [PROJECT-ONLY] [HARD-PATH]
    # Plottracer 对多 panel 图会把 "-o out.csv" 拆成 "out_<panel>.csv"。
    # 图例/panel 名可能包含 "/"（例如 "C/2"），从而把文件名解释成子目录。
    # 这里统一请求合并 CSV 写 stdout；旧 service 不支持时自动回退直接 CLI，
    # 所以不依赖服务重启也能立即绕过该路径错误。
    output_path = Path(csv_path) if csv_path else None
    if output_path is None and "-o" in command:
        output_index = command.index("-o")
        if output_index + 1 < len(command):
            output_path = Path(command[output_index + 1])
    direct_command = list(command)
    if csv_to_stdout:
        direct_command = []
        skip_next = False
        for index, value in enumerate(command):
            if skip_next:
                skip_next = False
                continue
            if value == "-o":
                skip_next = True
                continue
            direct_command.append(value)
    if service_socket and Path(service_socket).exists():
        try:
            metadata_index = command.index("--metadata")
            metadata_path = Path(command[metadata_index + 1])
            skipped = {metadata_index, metadata_index + 1, 0, 1}
            if "-o" in command:
                output_index = command.index("-o")
                skipped.update({output_index, output_index + 1})
            args = [value for index, value in enumerate(command) if index not in skipped]
            source = Path(source_path)
            request = {
                "request_id": f"plottracer_{source.stem}",
                "task": "trace",
                "suffix": source.suffix or ".png",
                "image_b64": base64.b64encode(
                    source.read_bytes()
                ).decode("ascii"),
                "args": args,
                "csv_to_stdout": bool(csv_to_stdout),
                # ##20261216 qing.zhou [PROJECT-ONLY] [TIMEOUT]
                # 将调用端剩余总预算传给常驻服务，让服务端能够中止单次病态请求。
                "timeout": float(timeout),
            }
            # ##20261220 qing.zhou [PROJECT-ONLY] [PERFORMANCE]
            # Shared admission control; a timeout falls through to the bounded
            # direct-CLI fallback below.
            with service_slot(
                "plottracer",
                timeout_seconds=float(timeout),
                request_id=str(request.get("request_id") or ""),
            ):
                client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                client.settimeout(float(timeout))
                try:
                    client.connect(service_socket)
                    client.sendall(
                        json.dumps(request, ensure_ascii=False).encode("utf-8")
                        + b"\n"
                    )
                    with client.makefile("rb") as reader:
                        raw = reader.readline(16 * 1024 * 1024 + 1)
                finally:
                    client.close()
            if not raw or len(raw) > 16 * 1024 * 1024:
                raise RuntimeError("plottracer_service_response_too_large")
            response = json.loads(raw.decode("utf-8"))
            if not response.get("ok"):
                raise RuntimeError(
                    str(response.get("error_code") or "service_error")
                    + ": "
                    + str(response.get("error_detail") or "")
                )
            response_csv = str(response.get("csv_text") or "")
            response_metadata = str(response.get("metadata_text") or "")
            if response_csv and output_path is not None:
                output_path.write_text(response_csv, encoding="utf-8")
            if response_metadata:
                metadata_path.write_text(
                    response_metadata,
                    encoding="utf-8",
                )
            service_process = SimpleNamespace(
                returncode=int(response.get("returncode") or 0),
                stdout=str(response.get("stdout") or ""),
                stderr=str(response.get("stderr") or ""),
            )
            # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX] [SPEED]
            # 结构化返回码非 0 代表 Plottracer 已执行但判定图片/参数失败。
            # 旧逻辑只看 csv_text 是否为空，于是把真实算法失败误当成“旧版
            # 服务不返回 stdout”，再次启动相同 CLI，白白重复一次甚至多次。
            if not csv_to_stdout or response_csv or service_process.returncode != 0:
                return service_process
            # The running service may predate csv_to_stdout support. Its
            # response is empty for split/multi-panel output, so run the local
            # CLI once with stdout aggregation instead of returning a failure.
            service_error = "service_does_not_return_combined_csv"
        except Exception as exc:
            service_error = f"{type(exc).__name__}: {exc}"
    else:
        service_error = ""
    fallback_command = direct_command if csv_to_stdout else command
    # 服务通道已经失败时，CLI 只作为短兜底，不能再完整消耗一次长超时；
    # 未配置服务通道时仍沿用调用方给出的完整预算。
    fallback_timeout = (
        min(float(timeout), 15.0)
        if service_error
        else float(timeout)
    )
    process = subprocess.run(
        fallback_command,
        capture_output=True,
        text=True,
        timeout=fallback_timeout,
    )
    if csv_to_stdout and process.stdout and output_path is not None:
        output_path.write_text(process.stdout, encoding="utf-8")
        process = SimpleNamespace(
            returncode=process.returncode,
            stdout="" if process.returncode == 0 else process.stdout,
            stderr=process.stderr,
        )
    if service_error:
        process = SimpleNamespace(
            returncode=process.returncode,
            stdout=process.stdout,
            stderr=(
                (process.stderr or "")
                + "\nplottracer service fallback: "
                + service_error
            ).strip(),
        )
    return process


def extract_with_plottracer(
    image_path: str,
    n_curves: int,
    binary: str = DEFAULT_PLOTTRACER,
    timeout: int = 60,
    page: int | None = None,
    figure: str | None = None,
    box: list[float] | tuple[float, float, float, float] | None = None,
    reference_points: list[list[float]] | None = None,
    locations: list[list[float]] | None = None,
    mask_boxes: list[list[float]] | None = None,
    marker_hints: list[list[float]] | None = None,
    extra_args: list[str] | None = None,
    service_socket: str = "",
) -> dict:
    """Run Plottracer and return MatCurvs-like real and pixel points.

    ``image_path`` may be a raster image or a vector drawing (PDF, SVG, EPS).
    For PDFs, page/figure/box select the caption or drawing region. Figure
    labels are delegated to Plottracer's own caption-aware PDF parser.
    """

    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not Path(binary).is_file():
        raise FileNotFoundError(binary)
    with tempfile.TemporaryDirectory(prefix="plottracer_") as tmp:
        tmpdir = Path(tmp)
        csv_path = tmpdir / "curves.csv"
        metadata_path = tmpdir / "curves.json"
        command = [
            binary,
            str(source),
            "-o",
            str(csv_path),
            "--metadata",
            str(metadata_path),
        ]
        if marker_hints:
            raster = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if raster is None:
                raise RuntimeError("marker hints currently require a raster input")
            raster_height = raster.shape[0]
            for hint in marker_hints:
                if len(hint) != 2:
                    raise ValueError("marker hints must contain x,y")
                x_value, y_value = [float(value) for value in hint]
                command.extend([
                    "-m",
                    f"{x_value:.4f},{raster_height - y_value:.4f}",
                ])
        else:
            command.extend(["-n", str(max(1, int(n_curves)))])
        if page is not None:
            command.extend(["--page", str(max(1, int(page)))])
        if figure:
            command.extend(["--figure", str(figure)])
        if box is not None:
            if len(box) != 4:
                raise ValueError("box must contain x0,y0,x1,y1")
            command.extend(["--box", ",".join(f"{float(value):.4f}" for value in box)])
        if reference_points is not None or locations is not None:
            if (
                reference_points is None
                or locations is None
                or len(reference_points) != len(locations)
                or len(reference_points) < 3
            ):
                raise ValueError(
                    "manual calibration requires equal reference_points/locations "
                    "with at least three entries"
                )
            for x_value, y_value in reference_points:
                command.extend(["-p", f"{float(x_value):.9f},{float(y_value):.9f}"])
            for x_value, y_value in locations:
                command.extend(["-l", f"{float(x_value):.6f},{float(y_value):.6f}"])
        if mask_boxes:
            raster = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if raster is None:
                raise RuntimeError("legend masks currently require a raster input")
            raster_height, raster_width = raster.shape[:2]
            for box in mask_boxes:
                if len(box) != 4:
                    raise ValueError("mask boxes must contain x0,y0,x1,y1")
                x0, y0, x1, y1 = [
                    float(value) for value in box
                ]
                x0 = max(0.0, min(float(raster_width - 1), x0))
                y0 = max(0.0, min(float(raster_height - 1), y0))
                x1 = max(x0 + 1.0, min(float(raster_width), x1))
                y1 = max(y0 + 1.0, min(float(raster_height), y1))
                command.extend([
                    "--mask",
                    ",".join((
                        f"{x0:.4f}",
                        f"{raster_height - y1:.4f}",
                        f"{x1:.4f}",
                        f"{raster_height - y0:.4f}",
                    )),
                ])
        if extra_args:
            command.extend(str(value) for value in extra_args)
        process = _run_plottracer_command(
            command,
            source_path=str(source),
            timeout=timeout,
            service_socket=service_socket,
            csv_to_stdout=True,
            csv_path=csv_path,
        )
        process_message = (process.stderr or process.stdout or "").strip()
        marker_hint_fallback = False
        if (
            process.returncode != 0
            and marker_hints
            and re.search(
                r"found no marker|marker.*not found",
                process_message,
                re.I,
            )
        ):
            fallback_command = []
            skip_next = False
            for value in command:
                if skip_next:
                    skip_next = False
                    continue
                if value == "-m":
                    skip_next = True
                    continue
                fallback_command.append(value)
            fallback_command.extend([
                "-n",
                str(max(1, int(n_curves))),
            ])
            fallback = _run_plottracer_command(
                fallback_command,
                source_path=str(source),
                timeout=timeout,
                service_socket=service_socket,
                csv_to_stdout=True,
                csv_path=csv_path,
            )
            if fallback.returncode == 0:
                process = fallback
                process_message = (
                    (fallback.stderr or fallback.stdout or "").strip()
                    + "\nmarker hint fallback: -n"
                ).strip()
                marker_hint_fallback = True
        recovered_from_partial = None
        partial_match = re.search(r"found only\s+(\d+)\s+of\s+\d+\s+curves", process_message, re.I)
        if (
            process.returncode != 0
            and partial_match
            and 1 <= int(partial_match.group(1)) < max(1, int(n_curves))
        ):
            recovered_from_partial = int(partial_match.group(1))
            retry_command = list(command)
            count_index = retry_command.index("-n") + 1
            retry_command[count_index] = str(recovered_from_partial)
            retry = _run_plottracer_command(
                retry_command,
                source_path=str(source),
                timeout=timeout,
                service_socket=service_socket,
                csv_to_stdout=True,
                csv_path=csv_path,
            )
            if retry.returncode == 0:
                process = retry
                process_message = (retry.stderr or retry.stdout or "").strip()
        if not csv_path.is_file() or csv_path.stat().st_size <= 20:
            raise RuntimeError(process_message or "plottracer failed")
        if process.returncode != 0 and not metadata_path.is_file():
            raise RuntimeError(process_message or "plottracer failed")
        series: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            # Plottracer names the two coordinate columns after the detected
            # axis titles rather than "x"/"y". Multi-panel PDF output may also
            # add a panel column.
            fields = list(reader.fieldnames or [])
            if {"x", "y"}.issubset(fields):
                x_column, y_column = "x", "y"
            else:
                coordinate_columns = [
                    column
                    for column in fields
                    if column not in {"series", "panel", "y_low", "y_high"}
                ]
                if len(coordinate_columns) < 2:
                    raise RuntimeError("plottracer CSV has no coordinate columns")
                x_column, y_column = coordinate_columns[:2]
            for row in reader:
                try:
                    panel = str(row.get("panel") or "")
                    series[(panel, row.get("series") or "1")].append(
                        (float(row[x_column]), float(row[y_column]))
                    )
                except (KeyError, TypeError, ValueError):
                    continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    plots = metadata["inputs"][0].get("plots", [])
    if not plots:
        raise RuntimeError("plottracer metadata contains no plots")
    plots_by_panel = {
        str(plot.get("panel") or ""): plot for plot in plots
    }
    curve_coordinate_space = (
        "normalized_manual" if reference_points is not None else "real"
    )
    curves = []
    for index, ((panel, label), points) in enumerate(series.items()):
        if len(points) < 2:
            continue
        plot = plots_by_panel.get(panel, plots[0])
        calibration = plot["calibration"]
        x_cal = calibration["x"]
        y_cal = calibration["y"]
        x_ticks = x_cal.get("ticks", [])
        y_ticks = y_cal.get("ticks", [])
        if len(x_ticks) < 2 or len(y_ticks) < 2:
            raise RuntimeError("plottracer metadata has incomplete axis calibration")
        real_points = [[float(x), float(y)] for x, y in points]
        pixel_x = _inverse(
            [float(value) for value, _ in x_ticks],
            [float(pixel) for _, pixel in x_ticks],
            [x for x, _ in points],
            bool(x_cal.get("log")),
        )
        pixel_y = _inverse(
            [float(value) for value, _ in y_ticks],
            [float(pixel) for _, pixel in y_ticks],
            [y for _, y in points],
            bool(y_cal.get("log")),
        )
        pixel_points = [
            [float(x), float(y)]
            for x, y in zip(pixel_x.tolist(), pixel_y.tolist())
        ]
        pixel_origin = "bottom_left"
        pixel_center_correction = None
        if source.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
            raster = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if raster is not None:
                raster_height = raster.shape[0]
                pixel_points = to_top_left_pixel_points(
                    pixel_points,
                    raster_height,
                )
                pixel_origin = "top_left"
                pixel_center_correction = [
                    -RASTER_PIXEL_OFFSET,
                    -RASTER_PIXEL_OFFSET,
                ]
        curves.append(
            {
                "curve_index": index,
                "label": label,
                "panel": panel or None,
                "pixel_points": pixel_points,
                "pixel_origin": pixel_origin,
                "real_points": real_points,
                "coordinate_space": curve_coordinate_space,
                "confidence": 0.8,
                "abstain": False,
                "source": "plottracer",
            }
        )
    if not curves:
        raise RuntimeError("plottracer produced no usable curves")
    return {
        "curves": curves,
        "metadata": {
            "engine": "plottracer",
            "coordinate_space": (
                "normalized_manual" if reference_points is not None else
                "real_auto_axis"
            ),
            "pixel_center_correction": pixel_center_correction,
            "requested_curve_count": max(1, int(n_curves)),
            "recovered_curve_count": len(curves),
            "marker_hint_count": len(marker_hints or []),
            "marker_hint_mode": bool(marker_hints),
            "marker_hint_fallback": marker_hint_fallback,
            "partial": len(curves) < max(1, int(n_curves)),
            "partial_retry_count": recovered_from_partial,
            "calibration": {
                "synthetic_ticks_used": False,
                "ocr_available": True,
                "method": "plottracer_auto_axes",
            },
            "plottracer": {
                "version": metadata.get("plottracer"),
                "argv": metadata.get("argv"),
                "process_message": process_message[-1200:],
            },
            "plots": [
                {
                    "panel": plot.get("panel"),
                    "calibration": plot.get("calibration"),
                    "series": plot.get("series", []),
                }
                for plot in plots
            ],
        },
    }
