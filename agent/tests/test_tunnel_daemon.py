from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from tunnelmole_daemon import (  # noqa: E402
    build_client_command,
    extract_public_url,
    health_failure_transition,
    is_tunnel_timeout_line,
    normalize_subdomain,
    probe_ready_endpoint,
)


def _wait_for(predicate, *, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition was not met before timeout")


def test_extract_public_url_strips_ansi_and_trailing_punctuation() -> None:
    line = "\x1b[32mhttps://abc123.tunnelmole.net/.\x1b[0m ready"
    assert extract_public_url(line) == "https://abc123.tunnelmole.net"
    assert extract_public_url("not a public URL") is None


def test_reserved_subdomain_is_validated_and_added_to_client_command() -> None:
    subdomain = normalize_subdomain("Mat-AI-Demo.tunnelmole.net")
    assert subdomain == "mat-ai-demo"
    command = build_client_command(["npx"], 8091, subdomain)
    assert command[-2:] == ["as", "mat-ai-demo.tunnelmole.net"]
    assert command[command.index("tmole") + 1] == "8091"


def test_timeout_marker_is_detected_after_ansi_cleanup() -> None:
    assert is_tunnel_timeout_line(
        "\x1b[33mYour Tunnelmole connection has timed out.\x1b[0m"
    )
    assert is_tunnel_timeout_line("Free tunnels time out after 12 hours")
    assert not is_tunnel_timeout_line("https://probe1.tunnelmole.net")


def test_invalid_reserved_subdomain_is_rejected() -> None:
    for value in ("bad/subdomain", "-leading", "trailing-", "two.labels"):
        try:
            normalize_subdomain(value)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid subdomain: {value}")


def test_public_ready_probe_distinguishes_live_and_expired_tunnel() -> None:
    class Handler(BaseHTTPRequestHandler):
        mode = "ready"

        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            if self.path != "/ready":
                self.send_response(404)
                self.end_headers()
                return
            if self.mode == "ready":
                body = b'{"ready": true, "core_ready": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = b"No matching tunnelmole domain for expired-route.example"
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        assert probe_ready_endpoint(base_url, timeout=1.0) == (True, "ready")
        Handler.mode = "expired"
        assert probe_ready_endpoint(base_url, timeout=1.0) == (False, "http_404")
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2.0)


def test_health_failures_only_restart_tunnel_while_local_stack_is_ready() -> None:
    assert health_failure_transition(
        0, public_ok=True, local_ok=True, threshold=3
    ) == (0, "healthy", False)
    assert health_failure_transition(
        2, public_ok=False, local_ok=False, threshold=3
    ) == (0, "waiting_local_stack", False)
    assert health_failure_transition(
        2, public_ok=False, local_ok=True, threshold=3
    ) == (3, "degraded", True)


def test_daemon_persists_url_and_reconnects_after_client_exit(tmp_path: Path) -> None:
    counter_file = tmp_path / "counter.txt"
    fake_client = tmp_path / "fake_tmole.py"
    fake_client.write_text(
        "\n".join([
            "import pathlib, sys, time",
            "p = pathlib.Path(__file__).with_name('counter.txt')",
            "n = int(p.read_text()) + 1 if p.exists() else 1",
            "p.write_text(str(n))",
            "print(f'\\x1b[32mhttps://probe{n}.tunnelmole.net\\x1b[0m', flush=True)",
            "time.sleep(0.35)",
        ]) + "\n",
        encoding="utf-8",
    )
    url_file = tmp_path / "public-url.txt"
    state_file = tmp_path / "state.json"
    pid_file = tmp_path / "daemon.pid"
    log_file = tmp_path / "tunnel.log"
    command = f"{sys.executable} {fake_client}"

    process = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts" / "tunnelmole_daemon.py"),
            "--port",
            "8090",
            "--url-file",
            str(url_file),
            "--state-file",
            str(state_file),
            "--pid-file",
            str(pid_file),
            "--log-file",
            str(log_file),
            "--client-command",
            command,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pid_file.write_text(str(process.pid), encoding="utf-8")
    try:
        _wait_for(lambda: url_file.is_file() and url_file.read_text().strip().startswith("https://"))
        first_url = url_file.read_text(encoding="utf-8").strip()
        assert first_url.endswith(".tunnelmole.net")
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert state["status"] == "running"
        assert state["url"] == first_url

        _wait_for(lambda: url_file.is_file() and url_file.read_text().strip() != first_url)
        second_url = url_file.read_text(encoding="utf-8").strip()
        assert second_url != first_url
        reconnected = json.loads(state_file.read_text(encoding="utf-8"))
        assert reconnected["restart_count"] >= 1
        assert int(counter_file.read_text()) >= 2
    finally:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=8.0)

    assert not url_file.exists()
    assert not pid_file.exists()
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert final_state["status"] == "stopped"


def test_daemon_reconnects_when_client_reports_free_tunnel_timeout(
    tmp_path: Path,
) -> None:
    counter_file = tmp_path / "counter.txt"
    fake_client = tmp_path / "fake_timeout_client.py"
    fake_client.write_text(
        "\n".join([
            "import pathlib, time",
            "p = pathlib.Path(__file__).with_name('counter.txt')",
            "n = int(p.read_text()) + 1 if p.exists() else 1",
            "p.write_text(str(n))",
            "if n == 1:",
            "    print('\\x1b[33mhttps://expired.tunnelmole.net\\x1b[0m', flush=True)",
            "    print('Your Tunnelmole connection has timed out.', flush=True)",
            "    time.sleep(30)",
            "else:",
            "    print(f'https://fresh{n}.tunnelmole.net', flush=True)",
            "    time.sleep(0.35)",
        ]) + "\n",
        encoding="utf-8",
    )
    url_file = tmp_path / "public-url.txt"
    state_file = tmp_path / "state.json"
    pid_file = tmp_path / "daemon.pid"
    log_file = tmp_path / "tunnel.log"
    command = f"{sys.executable} {fake_client}"

    process = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "scripts" / "tunnelmole_daemon.py"),
            "--port",
            "8091",
            "--url-file",
            str(url_file),
            "--state-file",
            str(state_file),
            "--pid-file",
            str(pid_file),
            "--log-file",
            str(log_file),
            "--client-command",
            command,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pid_file.write_text(str(process.pid), encoding="utf-8")
    try:
        _wait_for(
            lambda: url_file.is_file()
            and url_file.read_text(encoding="utf-8").strip().startswith("https://fresh")
        )
        assert int(counter_file.read_text(encoding="utf-8")) >= 2
        state = json.loads(state_file.read_text(encoding="utf-8"))
        assert state["status"] == "running"
        assert state["restart_count"] >= 1
        assert "free-tunnel timeout" in log_file.read_text(encoding="utf-8")
    finally:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=8.0)

    assert not url_file.exists()
    assert not pid_file.exists()
