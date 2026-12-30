from __future__ import annotations

from pathlib import Path
import json
import socket
import threading

import cv2
import numpy as np
import pytest

pytest.importorskip("matdeplot")
from matcurvs_patch.official_pipeline import PaddleOCRCalibrationBridge
from matcurvs_patch.plottracer_adapter import (
    _run_plottracer_command,
    axis_yolo_reference,
    to_top_left_pixel_points,
)
from matdeplot.schema import AxisDetection, Box


def test_axis_yolo_reference_uses_normalized_bottom_left_points(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "panel.png"
    cv2.imwrite(str(image_path), np.zeros((100, 200, 3), dtype=np.uint8))
    axes = AxisDetection(
        x_axis=(20.0, 80.0, 180.0, 80.0),
        y_axis=(20.0, 10.0, 20.0, 80.0),
        plot_box=Box(20.0, 10.0, 180.0, 80.0, confidence=0.97),
    )
    monkeypatch.setattr(
        "matdeplot.detectors.detect_axes",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("default axis detection must stay on CPU")
        ),
    )
    monkeypatch.setattr(
        "matcurvs_patch.plottracer_adapter._detect_axes_on_cpu",
        lambda *args, **kwargs: axes,
    )
    reference = axis_yolo_reference(str(image_path), "unused.pt")
    assert reference["plot_area"] == [20.0, 10.0, 180.0, 80.0]
    assert reference["locations"] == [
        [20.0, 20.0],
        [180.0, 20.0],
        [20.0, 90.0],
    ]
    assert reference["axis_source"] == "axis_yolo_cpu"
    assert reference["axis_cpu_fallback"] is True
    assert reference["axis_confidence"] == 0.97


def test_axis_yolo_reference_falls_back_to_cpu_after_cuda_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "panel.png"
    cv2.imwrite(str(image_path), np.zeros((100, 200, 3), dtype=np.uint8))
    axes = AxisDetection(
        x_axis=(15.0, 70.0, 170.0, 70.0),
        y_axis=(15.0, 20.0, 15.0, 70.0),
        plot_box=Box(15.0, 20.0, 170.0, 70.0, confidence=0.91),
    )

    def _cuda_oom(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr("matdeplot.detectors.detect_axes", _cuda_oom)
    monkeypatch.setattr(
        "matcurvs_patch.plottracer_adapter._detect_axes_on_cpu",
        lambda *args, **kwargs: axes,
    )

    reference = axis_yolo_reference(
        str(image_path),
        "unused.pt",
        device="cuda",
    )

    assert reference["axis_source"] == "axis_yolo_cpu"
    assert reference["axis_cpu_fallback"] is True
    assert "CUDA out of memory" in reference["axis_gpu_error"]
    assert reference["plot_area"] == [15.0, 20.0, 170.0, 70.0]


def test_paddle_bridge_uses_persistent_unix_socket(tmp_path: Path) -> None:
    socket_path = tmp_path / "ocr.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)
    captured = {}

    def _serve():
        connection, _ = server.accept()
        with connection:
            with connection.makefile("rb") as reader:
                captured["request"] = json.loads(
                    reader.readline().decode("utf-8")
                )
            connection.sendall(
                json.dumps({
                    "ok": True,
                    "calibration": {
                        "calibrated": True,
                        "diagnostics": {"backend": "test"},
                        "x": {
                            "kind": "linear",
                            "coefficients": [2.0, 10.0],
                            "ticks": [
                                {"pixel": 10.0, "value": 30.0},
                                {"pixel": 20.0, "value": 50.0},
                                {"pixel": 30.0, "value": 70.0},
                            ],
                        },
                        "y": {
                            "kind": "unavailable",
                            "coefficients": [1.0, 0.0],
                            "ticks": [],
                        },
                    },
                }).encode("utf-8") + b"\n"
            )

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        axes = AxisDetection(
            x_axis=(2.0, 30.0, 38.0, 30.0),
            y_axis=(2.0, 2.0, 2.0, 30.0),
            plot_box=Box(2.0, 2.0, 38.0, 30.0, confidence=0.9),
        )
        bridge = PaddleOCRCalibrationBridge(
            "unused",
            "unused",
            service_socket=str(socket_path),
        )
        result = bridge.calibrate(image, axes)
    finally:
        server.close()
        thread.join(timeout=1.0)

    assert captured["request"]["task"] == "calibrate_axis"
    assert captured["request"]["axes"]["plot_box"] == [2.0, 2.0, 38.0, 30.0]
    assert result.calibrated is False
    assert result.x_mapping.calibrated is True
    assert result.y_mapping.calibrated is False
    assert result.x_mapping.kind == "linear"
    assert result.x_mapping.ticks[0].value == 30.0


def test_plottracer_command_uses_persistent_unix_socket(
    tmp_path: Path,
) -> None:
    source = tmp_path / "chart.jpg"
    source.write_bytes(b"fake-image")
    csv_path = tmp_path / "curves.csv"
    metadata_path = tmp_path / "curves.json"
    socket_path = tmp_path / "plottracer.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)
    captured = {}

    def _serve():
        connection, _ = server.accept()
        with connection:
            with connection.makefile("rb") as reader:
                captured["request"] = json.loads(
                    reader.readline().decode("utf-8")
                )
            connection.sendall(
                json.dumps({
                    "ok": True,
                    "returncode": 0,
                    "stdout": "",
                    "stderr": "",
                    "csv_text": "x,y,series\n1,2,1\n3,4,1\n",
                    "metadata_text": '{"inputs":[]}',
                }).encode("utf-8") + b"\n"
            )

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        process = _run_plottracer_command(
            [
                "unused",
                str(source),
                "-n",
                "1",
                "-o",
                str(csv_path),
                "--metadata",
                str(metadata_path),
            ],
            source_path=str(source),
            timeout=10,
            service_socket=str(socket_path),
        )
    finally:
        server.close()
        thread.join(timeout=1.0)

    assert process.returncode == 0
    assert captured["request"]["task"] == "trace"
    assert captured["request"]["args"] == ["-n", "1"]
    assert csv_path.read_text(encoding="utf-8").startswith("x,y")
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == {
        "inputs": []
    }


def test_plottracer_command_requests_combined_stdout_for_multi_panel(
    tmp_path: Path,
) -> None:
    source = tmp_path / "panel.png"
    source.write_bytes(b"fake-image")
    csv_path = tmp_path / "curves.csv"
    metadata_path = tmp_path / "curves.json"
    socket_path = tmp_path / "plottracer.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)
    captured = {}

    def _serve():
        connection, _ = server.accept()
        with connection:
            with connection.makefile("rb") as reader:
                captured["request"] = json.loads(
                    reader.readline().decode("utf-8")
                )
            connection.sendall(
                json.dumps({
                    "ok": True,
                    "returncode": 0,
                    "csv_mode": "stdout",
                    "stdout": "",
                    "stderr": "",
                    "csv_text": "panel,x,y\nC/2,1,2\n",
                    "metadata_text": '{"plots":[]}',
                }).encode("utf-8") + b"\n"
            )

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        process = _run_plottracer_command(
            [
                "unused",
                str(source),
                "-n",
                "1",
                "-o",
                str(csv_path),
                "--metadata",
                str(metadata_path),
            ],
            source_path=str(source),
            timeout=10,
            service_socket=str(socket_path),
            csv_to_stdout=True,
            csv_path=csv_path,
        )
    finally:
        server.close()
        thread.join(timeout=1.0)

    assert process.returncode == 0
    assert captured["request"]["csv_to_stdout"] is True
    assert captured["request"]["timeout"] == 10.0
    assert captured["request"]["args"] == ["-n", "1"]
    assert csv_path.read_text(encoding="utf-8").startswith("panel,x,y")


def test_plottracer_structured_failure_does_not_rerun_cli(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """服务已返回结构化失败时不能再次启动 CLI，否则会重复耗时。"""
    source = tmp_path / "panel.png"
    source.write_bytes(b"fake-image")
    csv_path = tmp_path / "curves.csv"
    metadata_path = tmp_path / "curves.json"
    socket_path = tmp_path / "plottracer.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)

    def _serve():
        connection, _ = server.accept()
        with connection:
            with connection.makefile("rb") as reader:
                reader.readline()
            connection.sendall(
                json.dumps({
                    "ok": True,
                    "returncode": 1,
                    "stdout": "",
                    "stderr": "plottracer: error: cannot compute",
                    "csv_text": "",
                    "metadata_text": "",
                }).encode("utf-8") + b"\n"
            )

    def _unexpected_cli(*args, **kwargs):
        raise AssertionError("structured failure must not rerun CLI")

    monkeypatch.setattr(
        "matcurvs_patch.plottracer_adapter.subprocess.run",
        _unexpected_cli,
    )
    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        process = _run_plottracer_command(
            [
                "unused",
                str(source),
                "-n",
                "1",
                "-o",
                str(csv_path),
                "--metadata",
                str(metadata_path),
            ],
            source_path=str(source),
            timeout=10,
            service_socket=str(socket_path),
            csv_to_stdout=True,
            csv_path=csv_path,
        )
    finally:
        server.close()
        thread.join(timeout=1.0)

    assert process.returncode == 1
    assert "cannot compute" in process.stderr


def test_plottracer_stdout_mode_falls_back_when_old_service_returns_no_csv(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "panel.png"
    source.write_bytes(b"fake-image")
    csv_path = tmp_path / "curves.csv"
    metadata_path = tmp_path / "curves.json"
    socket_path = tmp_path / "plottracer.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)

    def _serve():
        connection, _ = server.accept()
        with connection:
            with connection.makefile("rb") as reader:
                reader.readline()
            connection.sendall(
                json.dumps({
                    "ok": True,
                    "returncode": 0,
                    "csv_text": "",
                    "metadata_text": '{"plots":[]}',
                }).encode("utf-8") + b"\n"
            )

    def _direct_cli(command, **kwargs):
        assert "-o" not in command
        return type("P", (), {
            "returncode": 0,
            "stdout": "panel,x,y\nC/2,1,2\n",
            "stderr": "",
        })()

    monkeypatch.setattr(
        "matcurvs_patch.plottracer_adapter.subprocess.run",
        _direct_cli,
    )
    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        process = _run_plottracer_command(
            [
                "unused",
                str(source),
                "-n",
                "1",
                "-o",
                str(csv_path),
                "--metadata",
                str(metadata_path),
            ],
            source_path=str(source),
            timeout=10,
            service_socket=str(socket_path),
            csv_to_stdout=True,
            csv_path=csv_path,
        )
    finally:
        server.close()
        thread.join(timeout=1.0)

    assert process.returncode == 0
    assert csv_path.read_text(encoding="utf-8").startswith("panel,x,y")


def test_plottracer_service_supports_combined_stdout_csv(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from scripts.plottracer_service import PlottracerRuntime
    import base64

    runtime = PlottracerRuntime.__new__(PlottracerRuntime)
    captured = {}

    def _main(command):
        captured["command"] = list(command)
        print("panel,x,y\nC/2,1,2")
        return 0

    runtime.main = _main
    response = runtime.handle({
        "task": "trace",
        "suffix": ".png",
        "image_b64": base64.b64encode(b"fake-image").decode("ascii"),
        "args": ["-n", "1"],
        "csv_to_stdout": True,
    })

    assert response["returncode"] == 0
    assert response["csv_mode"] == "stdout"
    assert "-o" not in captured["command"]
    assert response["csv_text"].startswith("panel,x,y")


def test_plottracer_service_reclaims_timed_out_request() -> None:
    """病态请求必须按请求预算退出，不能永久占住单线程常驻服务。"""
    from scripts.plottracer_service import PlottracerRuntime
    import base64
    import time

    runtime = PlottracerRuntime.__new__(PlottracerRuntime)

    def _slow_main(command):
        time.sleep(1.0)
        return 0

    runtime.main = _slow_main
    started = time.monotonic()
    response = runtime.handle({
        "task": "trace",
        "suffix": ".png",
        "image_b64": base64.b64encode(b"fake-image").decode("ascii"),
        "args": ["-n", "1"],
        "csv_to_stdout": True,
        "timeout": 0.05,
    })

    assert response["returncode"] == 124
    assert "plottracer_request_timeout" in response["stderr"]
    assert time.monotonic() - started < 0.8


def test_raster_plotracer_points_map_to_pixel_centers() -> None:
    assert to_top_left_pixel_points(
        [[10.5, 20.5], [11.0, 21.0]],
        raster_height=100,
    ) == [[9.5, 78.5], [10.0, 78.0]]
