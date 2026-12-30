#!/usr/bin/env python3
"""Run a read-only Phase 5 service-presence probe.

This command checks only local process metadata, listening TCP ports,
known Unix-socket files, and (when available) ``docker ps``.  It never starts,
stops or restarts a service.  HTTP/MCP calls are made only if a known service
port is already listening; the current result remains unverified when no
service is available.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs/roadmap/phase5/MAT_AI_LIVE_SERVICE_PROBE.json"
MCP_REGISTRY = ROOT / "deploy/mcp_registry.json"

PROCESS_MARKERS = (
    ("agent-api", ("agent.api", "uvicorn agent.api")),
    ("agent-worker", ("agent.worker",)),
    ("mcp-http", ("run_mcp_http.py",)),
    ("llama-server", ("llama-server",)),
    ("ocr-paddle", ("ocr_calibration_service.py",)),
    ("plottracer", ("plottracer_service.py",)),
    ("local-stack", ("local_stack.sh",)),
)
API_PORTS = (8090, 8091)
SOCKET_RELATIVE_PATHS = (
    "data/runtime/ocr-paddle.sock",
    "data/runtime/plottracer.sock",
)


def now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_command(command: str) -> list[str]:
    matches: list[str] = []
    for component, markers in PROCESS_MARKERS:
        if any(marker in command for marker in markers):
            matches.append(component)
    return matches


def scan_processes() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        command = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if not command:
            continue
        components = classify_command(command)
        if not components:
            continue
        found.append({
            "pid": int(entry.name),
            "components": components,
            "command_recorded": False,
        })
    found.sort(key=lambda item: item["pid"])
    return found


def listening_tcp_ports() -> list[int]:
    ports: set[int] = set()
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        path = Path(name)
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()[1:]
        except (OSError, UnicodeError):
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 4 or fields[3] != "0A":
                continue
            try:
                ports.add(int(fields[1].rsplit(":", 1)[1], 16))
            except (IndexError, ValueError):
                continue
    return sorted(ports)


def registered_unix_socket_paths(relative_paths: tuple[str, ...]) -> list[str]:
    """Return expected socket paths currently registered in the kernel table."""
    path = Path("/proc/net/unix")
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[1:]
    except (OSError, UnicodeError):
        return []
    registered: set[str] = set()
    for line in lines:
        fields = line.split()
        if len(fields) < 8:
            continue
        kernel_path = fields[-1]
        for relative in relative_paths:
            if kernel_path == relative or kernel_path.endswith(f"/{relative}"):
                registered.add(relative)
    return sorted(registered)


def mcp_registry_contract() -> tuple[list[dict[str, Any]], str | None]:
    try:
        payload = json.loads(MCP_REGISTRY.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], f"mcp_registry_unreadable:{type(exc).__name__}"
    servers = payload.get("servers") if isinstance(payload, dict) else None
    if not isinstance(servers, list):
        return [], "mcp_registry_servers_invalid"
    rows: list[dict[str, Any]] = []
    for item in servers:
        if not isinstance(item, dict):
            continue
        rows.append({
            "name": item.get("name"),
            "port": item.get("port"),
            "http_path": item.get("http_path"),
            "tool_count": len(item.get("tools") or []),
        })
    return rows, None


def docker_snapshot() -> dict[str, Any]:
    executable = shutil.which("docker")
    if not executable:
        return {
            "command_available": False,
            "status": "unavailable",
            "containers": [],
        }
    try:
        result = subprocess.run(
            [executable, "ps", "--format", "{{.Names}}\t{{.Status}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "command_available": True,
            "status": "probe_failed",
            "error_type": type(exc).__name__,
            "containers": [],
        }
    if result.returncode != 0:
        return {
            "command_available": True,
            "status": "daemon_unavailable",
            "containers": [],
        }
    containers: list[dict[str, str]] = []
    for line in result.stdout.splitlines():
        parts = line.split("\t", 1)
        if len(parts) == 2:
            containers.append({"name": parts[0], "status": parts[1]})
    return {
        "command_available": True,
        "status": "completed",
        "containers": containers,
    }


def http_probe(port: int, path: str) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    request = Request(url, method="GET")
    try:
        with urlopen(request, timeout=3) as response:  # noqa: S310
            body = response.read(4096).decode("utf-8", "replace")
            parsed: Any = None
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            return {
                "port": port,
                "path": path,
                "status_code": response.status,
                "json_object": isinstance(parsed, dict),
                "ok": 200 <= response.status < 300,
            }
    except HTTPError as exc:
        return {
            "port": port,
            "path": path,
            "status_code": exc.code,
            "json_object": False,
            "ok": False,
        }
    except (URLError, OSError) as exc:
        return {
            "port": port,
            "path": path,
            "status_code": None,
            "json_object": False,
            "ok": False,
            "error_type": type(exc).__name__,
        }


def build_probe() -> dict[str, Any]:
    processes = scan_processes()
    listening_ports = listening_tcp_ports()
    registry, registry_error = mcp_registry_contract()
    expected_ports = sorted({
        *API_PORTS,
        *(
            int(item["port"])
            for item in registry
            if isinstance(item.get("port"), int)
        ),
    })
    expected_listen_state = {
        str(port): port in listening_ports for port in expected_ports
    }
    registered_sockets = registered_unix_socket_paths(SOCKET_RELATIVE_PATHS)
    sockets = {
        relative: {
            "file_exists": (ROOT / relative).exists(),
            "kernel_registered": relative in registered_sockets,
        }
        for relative in SOCKET_RELATIVE_PATHS
    }
    docker = docker_snapshot()

    http_checks: list[dict[str, Any]] = []
    for port in API_PORTS:
        if port not in listening_ports:
            continue
        http_checks.extend([
            http_probe(port, "/health"),
            http_probe(port, "/ready"),
        ])

    service_process_count = sum(
        1 for item in processes if "local-stack" not in item["components"]
    )
    any_service_available = bool(
        service_process_count
        or any(expected_listen_state.values())
        or registered_sockets
        or docker.get("containers")
    )
    registry_ok = (
        registry_error is None
        and len(registry) == 7
        and sum(int(item["tool_count"]) for item in registry) == 44
    )
    return {
        "schema_version": "mat-ai/roadmap-phase5-live-service-probe/v1",
        "generated_at": now(),
        "scope": "read_only_service_presence_probe",
        "authorization_scope": "AUTH-PHASE5-LIVE",
        "status": (
            "service_presence_detected_contract_not_fully_verified"
            if any_service_available
            else "blocked_no_running_service"
        ),
        "presence_probe_executed": True,
        "network_requests_executed": bool(http_checks),
        "any_service_available": any_service_available,
        "live_verified": False,
        "mcp_live_verified": False,
        "worker_live_verified": False,
        "workbench_live_verified": False,
        "release_ready": False,
        "blocking_reasons": [
            reason
            for condition, reason in (
                (not any_service_available, "no_running_service_detected"),
                (not any_service_available, "local_stack_not_started"),
                (
                    not any(http_checks and item.get("ok") for item in http_checks),
                    "api_health_and_ready_not_verified",
                ),
                (True, "mcp_live_initialize_and_tool_call_not_verified"),
                (True, "worker_execution_not_verified"),
                (True, "workbench_authenticated_browser_e2e_not_verified"),
            )
            if condition
        ],
        "process_snapshot": {
            "matched_process_count": len(processes),
            "matched_processes": processes,
            "raw_command_lines_recorded": False,
        },
        "port_snapshot": {
            "expected_ports": expected_ports,
            "expected_listen_state": expected_listen_state,
            "all_listening_tcp_ports_recorded": False,
        },
        "unix_socket_snapshot": sockets,
        "docker_snapshot": docker,
        "http_probe_results": http_checks,
        "mcp_registry_contract": {
            "registry_path": "deploy/mcp_registry.json",
            "registry_sha256": (
                sha256_file(MCP_REGISTRY) if MCP_REGISTRY.is_file() else None
            ),
            "contract_ok": registry_ok,
            "server_count": len(registry),
            "tool_count": sum(int(item["tool_count"]) for item in registry),
            "servers": registry,
            "error": registry_error,
        },
        "boundaries": {
            "services_started_stopped_or_restarted": False,
            "environment_or_dependencies_modified": False,
            "model_or_data_downloaded": False,
            "production_data_or_configuration_modified": False,
            "formal_release_manifest_created": False,
            "git_write_operation_performed": False,
        },
        "next_action": (
            "No service is running. Obtaining live verification requires "
            "separate explicit authorization to start the local stack; "
            "this probe did not start it."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    payload = build_probe()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": payload["status"],
        "any_service_available": payload["any_service_available"],
        "live_verified": payload["live_verified"],
        "output": output.name,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
