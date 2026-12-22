"""Persistent, restartable Agent execution service for chat jobs."""
# ##20261212 qing.zhou [PROJECT-ONLY] [HARD-PATH]
# chat/batch 复用常驻 Agent，父 worker 仍负责 timeout/cancel/heartbeat；服务
# 或进程崩溃时回退一次性隔离 handler，不能用性能优化破坏任务控制。
from __future__ import annotations

import argparse
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from agent.errors import classify_exception

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOCKET = ROOT / "data/runtime/agent-service.sock"
DEFAULT_LOG = ROOT / "data/logs/agent-service.log"


class PersistentAgentService:
    """Run Agent requests in a reusable child process with explicit control."""
    # ##20261212 qing.zhou [HARD-PATH]
    # Unix socket 协议和父 PID 检查用于避免孤儿服务；超时/取消时 termination
    # 必须杀整个 process group。

    def __init__(
        self,
        *,
        socket_path: str | Path | None = None,
        log_path: str | Path = DEFAULT_LOG,
        max_requests: int | None = None,
    ) -> None:
        configured_socket = os.environ.get(
            "MATERIAL_AGENT_SERVICE_SOCKET",
            "",
        ).strip()
        self.socket_path = (
            Path(socket_path)
            if socket_path is not None
            else Path(configured_socket)
            if configured_socket
            else ROOT
            / "data"
            / "runtime"
            / f"agent-service-{os.getpid()}.sock"
        )
        self.log_path = Path(log_path)
        self.max_requests = max(
            1,
            int(
                max_requests
                if max_requests is not None
                else os.environ.get(
                    "MATERIAL_AGENT_SERVICE_MAX_REQUESTS",
                    "100",
                )
            ),
        )
        self.process: subprocess.Popen | None = None
        self.request_count = 0

    def _terminate(self) -> None:
        process = self.process
        self.process = None
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=3)

    def close(self) -> None:
        self._terminate()
        self.socket_path.unlink(missing_ok=True)
        self.request_count = 0

    def warm(self) -> None:
        """Start the reusable Agent process before the first chat job."""
        self._start()

    def _start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.socket_path.unlink(missing_ok=True)
        log_handle = self.log_path.open("ab")
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "agent.agent_service",
                    "--socket",
                    str(self.socket_path),
                    "--parent-pid",
                    str(os.getpid()),
                ],
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=log_handle,
                start_new_session=True,
            )
        finally:
            log_handle.close()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("persistent Agent service exited during startup")
            if self.socket_path.exists():
                return
            time.sleep(0.05)
        self._terminate()
        raise TimeoutError("persistent Agent service did not become ready")

    def request(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: float,
        cancelled: Callable[[], bool],
        heartbeat: Callable[[], None],
    ) -> dict[str, Any]:
        if self.request_count >= self.max_requests:
            self.close()
        self._start()
        assert self.process is not None

        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.setblocking(False)
        deadline = time.monotonic() + max(1.0, float(timeout_seconds))
        next_heartbeat = 0.0
        try:
            connect_deadline = time.monotonic() + 5.0
            while True:
                try:
                    client.connect(str(self.socket_path))
                    break
                except BlockingIOError:
                    if time.monotonic() >= connect_deadline:
                        raise TimeoutError("could not connect to Agent service")
                    time.sleep(0.02)
            client.sendall(
                json.dumps(payload, ensure_ascii=False, default=str).encode(
                    "utf-8"
                )
                + b"\n"
            )
            buffer = bytearray()
            while True:
                now = time.monotonic()
                if now >= deadline:
                    self._terminate()
                    return {
                        "ok": False,
                        "cancelled": False,
                        "timed_out": True,
                        "error": {
                            "error_code": "timeout",
                            "error_class": "timeout",
                            "retryable": True,
                            "error_detail": (
                                "persistent Agent service exceeded "
                                f"{float(timeout_seconds):.0f} seconds"
                            ),
                        },
                    }
                if cancelled():
                    self._terminate()
                    return {
                        "ok": False,
                        "cancelled": True,
                        "timed_out": False,
                    }
                if now >= next_heartbeat:
                    heartbeat()
                    next_heartbeat = now + 2.0
                if self.process.poll() is not None:
                    raise RuntimeError(
                        "persistent Agent service crashed during request"
                    )
                readable, _, _ = select.select([client], [], [], 0.25)
                if not readable:
                    continue
                chunk = client.recv(1024 * 1024)
                if not chunk:
                    raise RuntimeError(
                        "persistent Agent service closed without a response"
                    )
                buffer.extend(chunk)
                if b"\n" not in buffer:
                    continue
                line, _, _ = buffer.partition(b"\n")
                response = json.loads(line.decode("utf-8"))
                self.request_count += 1
                return response
        except Exception:
            self._terminate()
            raise
        finally:
            client.close()


def _serve(socket_path: Path, parent_pid: int) -> None:
    import socketserver

    from agent.core import MaterialsAgent
    from agent.tool_registry import register_all

    agent = MaterialsAgent()
    register_all(agent)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            raw = self.rfile.readline()
            if not raw:
                return
            try:
                request = json.loads(raw.decode("utf-8"))
                from agent.worker import _agent_batch, _agent_prompt

                operation = str(request["operation"])
                if operation == "agent.chat":
                    result = _agent_prompt(
                        agent,
                        request["input"],
                        request["job"],
                    )
                elif operation == "agent.batch":
                    result = _agent_batch(
                        request["input"],
                        request["job"],
                        agent=agent,
                    )
                elif operation == "tool.run":
                    from agent.worker import _tool_run

                    result = _tool_run(
                        request["input"],
                        request["job"],
                    )
                else:
                    raise ValueError(
                        f"unsupported persistent operation: {operation}"
                    )
                response = {"ok": True, "result": result}
            except BaseException as exc:
                response = {
                    "ok": False,
                    "error": classify_exception(exc).to_dict(),
                }
            self.wfile.write(
                json.dumps(
                    response,
                    ensure_ascii=False,
                    default=str,
                ).encode("utf-8")
                + b"\n"
            )

    socket_path.parent.mkdir(parents=True, exist_ok=True)
    socket_path.unlink(missing_ok=True)
    with socketserver.UnixStreamServer(
        str(socket_path),
        Handler,
    ) as server:
        os.chmod(socket_path, 0o600)
        server.timeout = 1.0
        while os.getppid() == parent_pid:
            server.handle_request()
    socket_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, default=DEFAULT_SOCKET)
    parser.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()
    _serve(args.socket, args.parent_pid)


if __name__ == "__main__":
    main()
