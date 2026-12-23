#!/usr/bin/env python3
"""Keep a Tunnelmole tunnel alive and persist its current public URL.

The daemon is intentionally independent from the local application stack.  A
restart of uvicorn or an MCP server therefore does not terminate the tunnel and
does not change its URL.  If the Tunnelmole client exits unexpectedly, the
daemon starts it again with bounded exponential backoff.

Only the public base URL and process state are persisted.  Access tokens are
never written to the state file or log: one-click links are assembled by
``share_studio.sh`` at display time from the runtime credential store.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PUBLIC_URL_RE = re.compile(r"https://[A-Za-z0-9-]+\.tunnelmole\.net")
SUBDOMAIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
TUNNEL_TIMEOUT_MARKERS = (
    "your tunnelmole connection has timed out",
    "free tunnels time out after 12 hours",
    "free tunnels time out",
)
STOP_REQUESTED = False
CURRENT_CHILD: subprocess.Popen[str] | None = None
DEFAULT_HEALTH_INTERVAL_SECONDS = 30.0
DEFAULT_HEALTH_TIMEOUT_SECONDS = 8.0
DEFAULT_HEALTH_FAILURE_THRESHOLD = 3
DEFAULT_HEALTH_GRACE_SECONDS = 10.0


def extract_public_url(text: str) -> str | None:
    """Return the first Tunnelmole public base URL found in ``text``."""
    cleaned = ANSI_RE.sub("", str(text or ""))
    match = PUBLIC_URL_RE.search(cleaned)
    return match.group(0).rstrip("/") if match else None


def is_tunnel_timeout_line(text: str) -> bool:
    """Return whether client output reports an expired free-tunnel lease."""
    cleaned = ANSI_RE.sub("", str(text or ""))
    normalized = " ".join(cleaned.lower().split())
    return any(marker in normalized for marker in TUNNEL_TIMEOUT_MARKERS)


def normalize_subdomain(value: str | None) -> str | None:
    """Return a validated Tunnelmole subdomain label, if configured."""
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    suffix = ".tunnelmole.net"
    if raw.endswith(suffix):
        raw = raw[: -len(suffix)]
    if not SUBDOMAIN_RE.fullmatch(raw):
        raise ValueError(
            "subdomain must be one valid DNS label such as mat-ai-demo "
            "or mat-ai-demo.tunnelmole.net"
        )
    return raw


def build_client_command(
    prefix: list[str],
    port: int,
    subdomain: str | None = None,
) -> list[str]:
    """Build the ``tmole`` invocation without placing secrets in argv."""
    command = [
        *prefix,
        "--yes",
        "--package",
        "tunnelmole",
        "tmole",
        str(int(port)),
    ]
    if subdomain:
        command.extend(["as", f"{subdomain}.tunnelmole.net"])
    return command


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _write_state(path: Path, payload: dict[str, Any]) -> None:
    payload = {
        **payload,
        "schema_version": "mat-ai/tunnel-state/v1",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _append_log(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line.rstrip("\n") + "\n")


def _read_state(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _handle_stop(_signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    child = CURRENT_CHILD
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                child.terminate()
            except ProcessLookupError:
                pass


def _terminate_child(child: subprocess.Popen[str]) -> None:
    """Stop one Tunnelmole client and its process group without leaking it."""
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            child.terminate()
        except ProcessLookupError:
            pass
    try:
        child.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                child.kill()
            except ProcessLookupError:
                pass
        child.wait(timeout=3.0)


def _sleep_interruptible(seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while not STOP_REQUESTED and time.monotonic() < deadline:
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))


def _remove_own_pid_file(pid_file: Path) -> None:
    try:
        recorded = pid_file.read_text(encoding="utf-8").strip()
    except OSError:
        return
    if recorded == str(os.getpid()):
        try:
            pid_file.unlink()
        except OSError:
            pass


def probe_ready_endpoint(base_url: str, timeout: float) -> tuple[bool, str]:
    """Probe an application ``/ready`` endpoint through a public URL.

    Tunnelmole can keep the local client process alive after its public
    hostname has been released.  In that state the edge returns 404 (or a
    timeout) while the process itself still looks healthy.  An active tunnel
    that forwards to a healthy application returns HTTP 200 with a ready JSON
    payload, so this check catches the stale-route case.
    """
    endpoint = f"{str(base_url).rstrip('/')}/ready"
    request = urllib.request.Request(
        endpoint,
        headers={
            "User-Agent": "mat-ai-tunnel-health/1",
            "Cache-Control": "no-cache",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=max(0.1, float(timeout))) as response:
            status = int(getattr(response, "status", 0) or 0)
            body = response.read(65536).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return False, f"http_{int(exc.code)}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return False, f"network_error:{reason}"[:200]
    if status != 200:
        return False, f"http_{status}"
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return False, "invalid_ready_json"
    if not isinstance(payload, dict):
        return False, "invalid_ready_payload"
    if payload.get("core_ready") or payload.get("ready"):
        return True, "ready"
    return False, "core_not_ready"


def health_failure_transition(
    current_failures: int,
    *,
    public_ok: bool,
    local_ok: bool,
    threshold: int,
) -> tuple[int, str, bool]:
    """Return ``(failure_count, health_status, should_restart)``.

    A local application outage must not churn the tunnel: the public probe
    cannot succeed while the local application is down, even though the
    Tunnelmole route is still registered.  Only repeated public failures while
    the local ``/ready`` endpoint is healthy require reconnecting the tunnel.
    """
    if public_ok:
        return 0, "healthy", False
    if not local_ok:
        return 0, "waiting_local_stack", False
    failures = max(0, int(current_failures)) + 1
    required = max(1, int(threshold))
    return failures, "degraded", failures >= required


def main(argv: list[str] | None = None) -> int:
    global CURRENT_CHILD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--url-file", type=Path, required=True)
    parser.add_argument("--state-file", type=Path, required=True)
    parser.add_argument("--pid-file", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument(
        "--client-command",
        default=os.environ.get("MATERIAL_AGENT_TMOLE_CMD", "npx"),
        help="Tunnelmole executable (default: npx; tests may override).",
    )
    parser.add_argument(
        "--subdomain",
        default=os.environ.get("MATERIAL_AGENT_TMOLE_SUBDOMAIN"),
        help=(
            "Optional reserved Tunnelmole subdomain label; requires a paid "
            "Tunnelmole subscription configured once with --set-api-key."
        ),
    )
    parser.add_argument(
        "--health-interval",
        type=float,
        default=float(
            os.environ.get(
                "MATERIAL_AGENT_TMOLE_HEALTH_INTERVAL",
                DEFAULT_HEALTH_INTERVAL_SECONDS,
            )
        ),
        help="Seconds between public /ready health probes (default: 30).",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=float(
            os.environ.get(
                "MATERIAL_AGENT_TMOLE_HEALTH_TIMEOUT",
                DEFAULT_HEALTH_TIMEOUT_SECONDS,
            )
        ),
        help="Timeout in seconds for each public health probe (default: 8).",
    )
    parser.add_argument(
        "--health-failures",
        type=int,
        default=int(
            os.environ.get(
                "MATERIAL_AGENT_TMOLE_HEALTH_FAILURES",
                DEFAULT_HEALTH_FAILURE_THRESHOLD,
            )
        ),
        help="Consecutive public failures before reconnecting (default: 3).",
    )
    parser.add_argument(
        "--health-grace",
        type=float,
        default=float(
            os.environ.get(
                "MATERIAL_AGENT_TMOLE_HEALTH_GRACE",
                DEFAULT_HEALTH_GRACE_SECONDS,
            )
        ),
        help="Seconds to wait after a client starts before probing (default: 10).",
    )
    args = parser.parse_args(argv)
    if args.health_interval <= 0:
        parser.error("--health-interval must be greater than zero")
    if args.health_timeout <= 0:
        parser.error("--health-timeout must be greater than zero")
    if args.health_failures < 1:
        parser.error("--health-failures must be at least 1")
    if args.health_grace < 0:
        parser.error("--health-grace must not be negative")

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    previous_state = _read_state(args.state_file)
    previous_url = str(previous_state.get("url") or "").strip() or None
    restart_count = int(previous_state.get("restart_count") or 0)
    command_prefix = shlex.split(str(args.client_command))
    if not command_prefix:
        parser.error("--client-command must not be empty")
    try:
        subdomain = normalize_subdomain(args.subdomain)
    except ValueError as exc:
        parser.error(str(exc))
    command = build_client_command(command_prefix, args.port, subdomain)
    backoff_seconds = 1.0
    state_lock = threading.Lock()
    current_state: dict[str, Any] = {}

    def publish_state(**updates: Any) -> None:
        with state_lock:
            current_state.update(updates)
            _write_state(args.state_file, dict(current_state))

    publish_state(
        status="starting",
        daemon_pid=os.getpid(),
        port=int(args.port),
        subdomain=subdomain,
        url=previous_url,
        restart_count=restart_count,
        health_status="starting",
        consecutive_health_failures=0,
    )

    health_stop = threading.Event()

    def health_watchdog() -> None:
        failures = 0
        last_url = ""
        try:
            while not health_stop.wait(args.health_interval):
                with state_lock:
                    snapshot = dict(current_state)
                url = str(snapshot.get("url") or "").strip()
                child = CURRENT_CHILD
                if (
                    not url
                    or child is None
                    or child.poll() is not None
                    or snapshot.get("status") != "running"
                ):
                    failures = 0
                    continue
                started_at = float(snapshot.get("started_at") or 0.0)
                if started_at > 0 and time.time() - started_at < args.health_grace:
                    continue
                if url != last_url:
                    failures = 0
                    last_url = url

                public_ok, public_detail = probe_ready_endpoint(
                    url, timeout=args.health_timeout
                )
                local_ok = True
                local_detail = "ready"
                if not public_ok:
                    local_ok, local_detail = probe_ready_endpoint(
                        f"http://127.0.0.1:{int(args.port)}",
                        timeout=min(3.0, args.health_timeout),
                    )
                if health_stop.is_set():
                    break

                failures, health_status, should_restart = health_failure_transition(
                    failures,
                    public_ok=public_ok,
                    local_ok=local_ok,
                    threshold=args.health_failures,
                )
                if public_ok:
                    publish_state(
                        health_status=health_status,
                        last_health_ok_at=time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        ),
                        consecutive_health_failures=0,
                        last_health_error=None,
                    )
                    continue

                health_error = (
                    public_detail
                    if local_ok
                    else f"local:{local_detail};public:{public_detail}"
                )
                publish_state(
                    health_status=health_status,
                    consecutive_health_failures=failures,
                    last_health_error=health_error[:240],
                )
                _append_log(
                    args.log_file,
                    "[mat-ai] public health probe failed "
                    f"(status={health_status}, failures={failures}, "
                    f"detail={health_error[:180]})",
                )
                if should_restart:
                    publish_state(reason="public_endpoint_unhealthy")
                    _append_log(
                        args.log_file,
                        "[mat-ai] public tunnel remained unreachable while the "
                        "local service was ready; reconnecting the Tunnelmole client",
                    )
                    _terminate_child(child)
                    failures = 0
                    last_url = ""
        except Exception as exc:  # pragma: no cover - defensive daemon guard
            _append_log(
                args.log_file,
                f"[mat-ai] tunnel health watchdog stopped: {type(exc).__name__}: {exc}",
            )

    health_thread = threading.Thread(
        target=health_watchdog,
        name="tunnelmole-health",
        daemon=True,
    )
    health_thread.start()

    try:
        while not STOP_REQUESTED:
            started_at = time.time()
            child: subprocess.Popen[str] | None = None
            reconnect_reason: str | None = None
            try:
                child = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
                CURRENT_CHILD = child
                publish_state(
                    status="connecting",
                    daemon_pid=os.getpid(),
                    child_pid=child.pid,
                    port=int(args.port),
                    url=previous_url,
                    restart_count=restart_count,
                    health_status="checking",
                    consecutive_health_failures=0,
                    last_health_error=None,
                )
                assert child.stdout is not None
                for raw_line in child.stdout:
                    line = ANSI_RE.sub("", raw_line.rstrip("\n"))
                    _append_log(args.log_file, line)
                    public_url = extract_public_url(line)
                    if public_url:
                        previous_url = public_url
                        backoff_seconds = 1.0
                        publish_state(
                            status="running",
                            daemon_pid=os.getpid(),
                            child_pid=child.pid,
                            port=int(args.port),
                            url=public_url,
                            started_at=round(started_at, 3),
                            restart_count=restart_count,
                            client_ready=True,
                            health_status="checking",
                            consecutive_health_failures=0,
                        )
                        # Publish the URL only after the state file reports
                        # running, so observers that wait for the URL never
                        # observe a stale connecting state in between.
                        _atomic_write(args.url_file, public_url + "\n")
                    if is_tunnel_timeout_line(line):
                        reconnect_reason = "free_tunnel_lease_expired"
                        _append_log(
                            args.log_file,
                            "[mat-ai] Tunnelmole reported a free-tunnel timeout; "
                            "restarting the client to restore public access",
                        )
                        _terminate_child(child)
                        break
                    if STOP_REQUESTED:
                        break
                exit_code = child.wait()
            except FileNotFoundError:
                exit_code = 127
                _append_log(
                    args.log_file,
                    f"tunnelmole client not found: {command[0]}",
                )
            except Exception as exc:  # pragma: no cover - defensive daemon guard
                exit_code = 1
                _append_log(
                    args.log_file,
                    f"tunnelmole daemon error: {type(exc).__name__}: {exc}",
                )
            finally:
                CURRENT_CHILD = None
                if child is not None and child.poll() is None:
                    _terminate_child(child)

            if STOP_REQUESTED:
                break
            restart_count += 1
            publish_state(
                status="reconnecting",
                daemon_pid=os.getpid(),
                port=int(args.port),
                url=previous_url,
                restart_count=restart_count,
                last_exit_code=int(exit_code),
                reason=reconnect_reason or "client_exited",
                next_retry_seconds=round(backoff_seconds, 2),
                health_status="reconnecting",
            )
            _append_log(
                args.log_file,
                "[mat-ai] Tunnelmole client exited "
                f"(code={int(exit_code)}, reason={reconnect_reason or 'client_exited'}); "
                f"reconnecting in {backoff_seconds:.1f}s",
            )
            _sleep_interruptible(backoff_seconds)
            backoff_seconds = min(30.0, backoff_seconds * 1.6)
    finally:
        health_stop.set()
        health_thread.join(timeout=0.5)
        if previous_url:
            try:
                if args.url_file.is_file():
                    args.url_file.unlink()
            except OSError:
                pass
        publish_state(
            status="stopped",
            daemon_pid=os.getpid(),
            port=int(args.port),
            url=previous_url,
            restart_count=restart_count,
            health_status="stopped",
        )
        _remove_own_pid_file(args.pid_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
