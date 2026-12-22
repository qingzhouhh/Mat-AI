from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from tunnelmole_daemon import (  # noqa: E402
    build_client_command,
    extract_public_url,
    is_tunnel_timeout_line,
    normalize_subdomain,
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
