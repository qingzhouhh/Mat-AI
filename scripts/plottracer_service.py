#!/usr/bin/env python3
"""Persistent Plottracer service on a local Unix socket."""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
import signal
import socketserver
import tempfile
from pathlib import Path


MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class _RequestTimeout(Exception):
    """单次 Plottracer 请求超时，避免长驻服务被一张异常图永久占用。"""


def _raise_request_timeout(_signum: int, _frame: object) -> None:
    raise _RequestTimeout()


class PlottracerRuntime:
    def __init__(self) -> None:
        from plottracer.cli import main

        self.main = main

    def handle(self, request: dict) -> dict:
        task = str(request.get("task") or "")
        if task == "ping":
            return {
                "request_id": request.get("request_id"),
                "service": "plottracer",
                "ready": True,
                "pid": os.getpid(),
            }
        if task != "trace":
            raise ValueError("unsupported_task")
        image_value = str(request.get("image_b64") or "")
        if not image_value:
            raise ValueError("missing_image")
        suffix = str(request.get("suffix") or ".png")
        if not suffix.startswith(".") or len(suffix) > 10:
            suffix = ".png"
        args = request.get("args") or []
        if not isinstance(args, list):
            raise ValueError("invalid_args")
        csv_to_stdout = bool(request.get("csv_to_stdout"))
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX] [TIMEOUT]
        # 此前服务端没有请求级 deadline，一条病态输入可能让单线程服务永久
        # 阻塞，后续图片只能逐个等待。这里把调用端剩余预算传入并设置软定时器；
        # 超时返回独立的 124 状态，不污染进程，也不再重复启动 CLI。
        try:
            request_timeout = float(request.get("timeout") or 30.0)
        except (TypeError, ValueError):
            request_timeout = 30.0
        request_timeout = max(0.05, min(request_timeout, 120.0))
        image_bytes = base64.b64decode(image_value, validate=True)
        with tempfile.TemporaryDirectory(prefix="plottracer_service_") as tmp:
            root = Path(tmp)
            source = root / f"input{suffix}"
            csv_path = root / "curves.csv"
            metadata_path = root / "curves.json"
            source.write_bytes(image_bytes)
            command = [str(source), *[str(value) for value in args]]
            if not csv_to_stdout:
                command.extend(["-o", str(csv_path)])
            command.extend(["--metadata", str(metadata_path)])
            stdout = io.StringIO()
            stderr = io.StringIO()
            alarm_available = hasattr(signal, "setitimer")
            old_alarm_handler = None
            if alarm_available:
                old_alarm_handler = signal.getsignal(signal.SIGALRM)
                signal.signal(signal.SIGALRM, _raise_request_timeout)
                signal.setitimer(signal.ITIMER_REAL, request_timeout)
            try:
                with (
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    returncode = int(self.main(command) or 0)
            except _RequestTimeout:
                returncode = 124
                stderr.write(
                    f"plottracer_request_timeout: {request_timeout:.2f}s"
                )
            except SystemExit as exc:
                returncode = int(exc.code or 0)
            except Exception as exc:
                returncode = 1
                stderr.write(f"{type(exc).__name__}: {exc}")
            finally:
                if alarm_available:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old_alarm_handler)
            if csv_to_stdout:
                csv_text = stdout.getvalue()
            else:
                csv_text = (
                    csv_path.read_text(encoding="utf-8")
                    if csv_path.is_file()
                    else ""
                )
            metadata_text = (
                metadata_path.read_text(encoding="utf-8")
                if metadata_path.is_file()
                else ""
            )
            response_size = len(csv_text) + len(metadata_text)
            if response_size > MAX_RESPONSE_BYTES:
                raise RuntimeError("response_too_large")
            return {
                "request_id": request.get("request_id"),
                "returncode": returncode,
                "csv_mode": "stdout" if csv_to_stdout else "file",
                "stdout": (
                    "" if csv_to_stdout and returncode == 0
                    else stdout.getvalue()[-4000:]
                ),
                "stderr": stderr.getvalue()[-4000:],
                "csv_text": csv_text,
                "metadata_text": metadata_text,
            }


def _serve(runtime: PlottracerRuntime, socket_path: Path) -> None:
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    socket_path.unlink(missing_ok=True)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            line = self.rfile.readline(MAX_REQUEST_BYTES + 1)
            if not line:
                return
            if len(line) > MAX_REQUEST_BYTES:
                response = {
                    "ok": False,
                    "error_code": "request_too_large",
                    "retryable": False,
                }
            else:
                try:
                    request = json.loads(line.decode("utf-8"))
                    response = {"ok": True, **runtime.handle(request)}
                except ValueError as exc:
                    response = {
                        "ok": False,
                        "error_code": str(exc),
                        "retryable": False,
                    }
                except Exception as exc:
                    response = {
                        "ok": False,
                        "error_code": "plottracer_internal_error",
                        "error_detail": (
                            f"{type(exc).__name__}: {exc}"
                        )[:1200],
                        "retryable": True,
                    }
            self.wfile.write(
                json.dumps(
                    response,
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
        }), flush=True)
        try:
            while not stopping:
                server.handle_request()
        finally:
            socket_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    runtime = PlottracerRuntime()
    _serve(runtime, Path(args.socket).expanduser())


if __name__ == "__main__":
    main()
