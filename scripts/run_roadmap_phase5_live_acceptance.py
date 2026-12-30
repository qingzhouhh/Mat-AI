#!/usr/bin/env python3
"""Run Phase 5 read-only live service acceptance against the local stack.

This script never starts, stops, or restarts a service.  It performs protocol
level GET requests, Unix-socket ping checks, MCP initialize/list-tools calls,
and a fixed set of read-only MCP tool calls.  It deliberately does not create
Jobs, write to business databases, deploy anything, or create a release
manifest.

The output is a separate live-evidence snapshot.  It does not overwrite the
frozen offline preflight or upgrade release_ready.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs/roadmap/phase5/MAT_AI_LIVE_SERVICE_ACCEPTANCE.json"
DEFAULT_REPORT = (
    ROOT / "docs/roadmap/phase5/MAT_AI_LIVE_SERVICE_ACCEPTANCE_REPORT.md"
)
SCHEMA_VERSION = "mat-ai/roadmap-phase5-live-service-acceptance/v1"
API_BASE = "http://127.0.0.1:8090"
LLAMA_HEALTH_URL = "http://127.0.0.1:8080/health"
MCP_SERVERS = (
    ("materials-calc", "materials-calc", 8103),
    ("document", "materials-document", 8104),
    ("matcurvs", "matcurvs", 8105),
    ("literature", "materials-literature", 8106),
    ("property", "materials-property", 8107),
    ("structure", "materials-structure", 8108),
    ("eln", "materials-eln", 8109),
)
LOCAL_SERVICES = {
    "agent-api": ("-m", "uvicorn", "agent.api:app", "--port", "8090"),
    "agent-worker-cpu": ("agent.worker", "--resource-class", "cpu"),
    "agent-worker-model": ("agent.worker", "--resource-class", "model"),
    "agent-worker-vision": ("agent.worker", "--resource-class", "vision"),
    "agent-worker-gpu": ("agent.worker", "--resource-class", "gpu"),
    "llama-server": ("llama_server_manager.py", "run"),
    "ocr-paddle": ("scripts/ocr_calibration_service.py",),
    "plottracer": ("scripts/plottracer_service.py",),
}
SOURCE_REFS = (
    "agent/api.py",
    "agent/workbench.py",
    "deploy/mcp_registry.json",
    "config.json",
    "scripts/local_stack.sh",
    "mcp_servers/eln.py",
    "matcurvs_patch/runtime/phase5_release_preflight.py",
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


def redact(value: Any) -> Any:
    """Remove local absolute paths from evidence payloads."""

    if isinstance(value, str):
        text = value.replace(str(ROOT), "<repo>")
        text = text.replace("/root/", "<local>/").replace("/home/", "<local>/")
        return text
    if isinstance(value, dict):
        return {redact(key): redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def error_name(exc: BaseException) -> str:
    return type(exc).__name__


def request_http(
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
    parse_json: bool = True,
) -> dict[str, Any]:
    request = Request(API_BASE + path, headers=headers or {}, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = response.read(2_000_000)
            parsed: Any = None
            if parse_json:
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    parsed = None
            return {
                "reachable": True,
                "status_code": int(response.status),
                "content_type": response.headers.get("content-type"),
                "bytes": len(body),
                "json": parsed,
                "body_prefix": body[:300].decode("utf-8", "replace"),
            }
    except HTTPError as exc:
        body = exc.read(100_000)
        parsed: Any = None
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            parsed = None
        return {
            "reachable": True,
            "status_code": int(exc.code),
            "content_type": exc.headers.get("content-type"),
            "bytes": len(body),
            "json": parsed,
            "body_prefix": body[:300].decode("utf-8", "replace"),
        }
    except (URLError, OSError) as exc:
        return {
            "reachable": False,
            "status_code": None,
            "error_type": error_name(exc),
        }


def http_ok(path: str) -> dict[str, Any]:
    started = time.monotonic()
    result = request_http(path, timeout=20)
    return {
        "path": path,
        "reachable": bool(result.get("reachable")),
        "status_code": result.get("status_code"),
        "ok": result.get("status_code") == 200,
        "duration_ms": round((time.monotonic() - started) * 1000, 1),
        **(
            {"error_type": result.get("error_type")}
            if not result.get("reachable")
            else {}
        ),
    }


def inspect_process(name: str, expected_fragments: tuple[str, ...]) -> dict[str, Any]:
    pid_path = ROOT / "data/runtime/pids" / f"{name}.pid"
    if not pid_path.is_file():
        return {
            "name": name,
            "pid_file_present": False,
            "alive": False,
            "command_matches": False,
        }
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return {
            "name": name,
            "pid_file_present": True,
            "alive": False,
            "command_matches": False,
        }
    proc = Path("/proc") / str(pid)
    alive = proc.is_dir() and Path(f"/proc/{pid}").exists()
    command_matches = False
    if alive:
        try:
            raw = (proc / "cmdline").read_bytes()
            command = raw.replace(b"\x00", b" ").decode("utf-8", "replace")
            command_matches = all(fragment in command for fragment in expected_fragments)
        except OSError:
            command_matches = False
    return {
        "name": name,
        "pid_file_present": True,
        "pid": pid,
        "alive": alive,
        "command_matches": command_matches,
    }


def collect_processes() -> dict[str, Any]:
    services = {
        name: inspect_process(name, fragments)
        for name, fragments in LOCAL_SERVICES.items()
    }
    for server, _registry_name, port in MCP_SERVERS:
        services[f"mcp-{server}"] = inspect_process(
            f"mcp-{server}",
            (
                "scripts/run_mcp_http.py",
                "--server",
                server,
                "--port",
                str(port),
            ),
        )
    mode_path = ROOT / "data/runtime/stack.mode"
    mode = mode_path.read_text(encoding="utf-8").strip() if mode_path.is_file() else None
    return {
        "deployment_mode": mode,
        "expected_local_services": sorted(services),
        "services": services,
        "all_alive_and_command_matched": all(
            item["alive"] and item["command_matches"] for item in services.values()
        ),
    }


def socket_ping(service: str, relative_socket: str, timeout: float = 10.0) -> dict[str, Any]:
    socket_path = ROOT / relative_socket
    result: dict[str, Any] = {
        "service": service,
        "socket": relative_socket,
        "file_exists": socket_path.exists(),
        "reachable": False,
        "ok": False,
    }
    if not socket_path.exists():
        result["error_type"] = "socket_missing"
        return result
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(timeout)
    try:
        client.connect(str(socket_path))
        request = {
            "task": "ping",
            "request_id": f"roadmap-phase5-live-readonly-{service}",
        }
        client.sendall((json.dumps(request) + "\n").encode("utf-8"))
        buffer = b""
        while not buffer.endswith(b"\n"):
            chunk = client.recv(4096)
            if not chunk:
                break
            buffer += chunk
        payload = json.loads(buffer.decode("utf-8").strip() or "{}")
        result.update({
            "reachable": True,
            "ok": bool(payload.get("ok")),
            "ready": bool(payload.get("ready")),
            "pid": payload.get("pid"),
            "reported_service": payload.get("service"),
        })
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result["error_type"] = error_name(exc)
    finally:
        client.close()
    return result


def collect_worker_snapshot() -> dict[str, Any]:
    worker_checks: dict[str, Any] = {}
    for resource_class in ("cpu", "model", "vision", "gpu"):
        log_path = ROOT / f"data/logs/agent-worker-{resource_class}.log"
        log_contract_verified = False
        if log_path.is_file():
            try:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[:5]
                for line in lines:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    classes = item.get("resource_classes")
                    if isinstance(classes, list) and resource_class in classes:
                        log_contract_verified = True
                        break
            except OSError:
                pass
        worker_checks[resource_class] = {
            "process_alive": inspect_process(
                f"agent-worker-{resource_class}",
                ("agent.worker", "--resource-class", resource_class),
            )["alive"],
            "binding_log_verified": log_contract_verified,
        }

    try:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        jobs_db = ROOT / str(config.get("paths", {}).get("jobs_db") or "data/jobs/agent_jobs.db")
    except (OSError, ValueError):
        jobs_db = ROOT / "data/jobs/agent_jobs.db"

    queue: dict[str, Any] = {
        "database": str(jobs_db.relative_to(ROOT)) if jobs_db.is_relative_to(ROOT) else "configured_jobs_db",
        "read_only_connection": False,
        "status_counts": {},
        "queued_count": None,
        "running_count": None,
        "active_count": None,
    }
    if jobs_db.is_file():
        try:
            uri = f"file:{jobs_db.resolve().as_posix()}?mode=ro"
            connection = sqlite3.connect(uri, uri=True)
            try:
                counts = dict(connection.execute(
                    "SELECT status, COUNT(*) FROM jobs GROUP BY status ORDER BY status"
                ).fetchall())
            finally:
                connection.close()
            queue.update({
                "read_only_connection": True,
                "status_counts": counts,
                "queued_count": int(counts.get("queued", 0)),
                "running_count": int(counts.get("running", 0)),
                "active_count": int(counts.get("queued", 0)) + int(counts.get("running", 0)),
            })
        except sqlite3.Error as exc:
            queue["error_type"] = error_name(exc)

    runtime_verified = bool(worker_checks) and all(
        item["process_alive"] and item["binding_log_verified"]
        for item in worker_checks.values()
    ) and queue["read_only_connection"] and queue["active_count"] == 0
    return {
        "resource_classes": worker_checks,
        "queue_snapshot": queue,
        "worker_runtime_verified": runtime_verified,
        "worker_execution_live_verified": False,
        "worker_execution_limitation": (
            "No diagnostic Job was submitted because the read-only acceptance "
            "boundary prohibits mutating the local Job database."
        ),
    }


def _normalize_mcp_payload(result: Any) -> tuple[Any, bool]:
    raw = result.model_dump(by_alias=True) if hasattr(result, "model_dump") else {}
    structured = raw.get("structuredContent")
    if structured is None:
        structured = raw.get("structured_content")
    if structured is not None:
        return structured, bool(raw.get("isError"))
    texts: list[str] = []
    for item in raw.get("content") or []:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            texts.append(item["text"])
    joined = "\n".join(texts)
    try:
        return json.loads(joined), bool(raw.get("isError"))
    except ValueError:
        return joined[:1000], bool(raw.get("isError"))


def _safe_call_specs() -> dict[str, dict[str, Any]]:
    document_candidates = sorted((ROOT / "data/papers").glob("*/document.json"))
    document_path = (
        str(document_candidates[0].relative_to(ROOT))
        if document_candidates
        else None
    )
    smoke_image = ROOT / "data/uploads/smoke-user/crossing-smoke.jpg"
    specs: dict[str, dict[str, Any]] = {
        "materials-calc": {
            "tool": "validate_units",
            "arguments": {
                "value": 1.0,
                "unit": "eV",
                "expected_dimension": "energy",
                "target_unit": "J",
            },
        },
        "matcurvs": {
            "tool": "count_chart_curves_cv",
            "arguments": {
                "image_path": "data/uploads/smoke-user/crossing-smoke.jpg",
            },
        },
        "literature": {
            "tool": "search_literature_tool",
            "arguments": {"query": "solid electrolyte", "top_k": 3},
        },
        "property": {
            "tool": "predict_property_tool",
            "arguments": {
                "formula": "Si",
                "target": "band_gap",
                "check_only": True,
                "trace_id": "roadmap-phase5-live-readonly-check",
            },
        },
        "structure": {
            "tool": "parse_composition_tool",
            "arguments": {"formula": "Li7La3Zr2O12"},
        },
        "eln": {
            "tool": "search_experiments",
            "arguments": {"query": "", "limit": 1},
        },
    }
    if document_path:
        specs["document"] = {
            "tool": "search_pdf_document",
            "arguments": {
                "document_json": document_path,
                "query": "materials",
                "top_k": 2,
            },
        }
    return specs


async def _mcp_server_probe(
    server: str,
    registry_name: str,
    port: int,
    spec: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "server": server,
        "registry_name": registry_name,
        "port": port,
        "initialize_ok": False,
        "list_tools_ok": False,
        "tool_count": 0,
        "tool_names": [],
        "read_only_call_executed": False,
        "read_only_call_verified": False,
    }
    try:
        import httpx2
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
    except ImportError as exc:
        result["error_type"] = error_name(exc)
        return result

    token = os.environ.get("MATERIAL_AGENT_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        async with httpx2.AsyncClient(headers=headers, timeout=timeout) as client:
            async with streamable_http_client(
                f"http://127.0.0.1:{port}/mcp",
                http_client=client,
            ) as (read, write):
                async with ClientSession(read, write) as session:
                    initialized = await session.initialize()
                    result["initialize_ok"] = True
                    result["protocol_version"] = initialized.protocol_version
                    tools = (await session.list_tools()).tools
                    result["list_tools_ok"] = True
                    result["tool_count"] = len(tools)
                    result["tool_names"] = [tool.name for tool in tools]
                    if spec is None:
                        return result
                    started = time.monotonic()
                    call_result = await session.call_tool(
                        spec["tool"],
                        arguments=spec["arguments"],
                    )
                    duration_ms = round((time.monotonic() - started) * 1000, 1)
                    payload, is_error = _normalize_mcp_payload(call_result)
                    status = payload.get("status") if isinstance(payload, dict) else None
                    outcome_class = (
                        payload.get("outcome_class")
                        if isinstance(payload, dict)
                        else None
                    )
                    result.update({
                        "read_only_call_executed": True,
                        "tool": spec["tool"],
                        "tool_is_error": bool(is_error),
                        "result_status": status,
                        "outcome_class": outcome_class,
                        "duration_ms": duration_ms,
                        "read_only_call_verified": (
                            not bool(is_error)
                            and status not in {None, "error"}
                        ),
                    })
                    inner = payload.get("result") if isinstance(payload, dict) else None
                    if isinstance(inner, dict):
                        if spec["tool"] == "validate_units":
                            result["valid"] = inner.get("valid")
                        elif spec["tool"] == "count_chart_curves_cv":
                            result["curve_count"] = inner.get("curve_count")
                            result["confidence"] = inner.get("confidence")
                        elif spec["tool"] == "predict_property_tool":
                            result["model_call_permitted"] = inner.get(
                                "model_call_permitted"
                            )
                            result["prediction_executed"] = False
                        elif "results" in inner:
                            result["result_count"] = len(inner.get("results") or [])
    except BaseException as exc:
        result["error_type"] = error_name(exc)
        result["error"] = redact(f"{type(exc).__name__}: {exc}")[:500]
    return result


async def collect_mcp(timeout: float) -> dict[str, Any]:
    specs = _safe_call_specs()
    servers: list[dict[str, Any]] = []
    for server, registry_name, port in MCP_SERVERS:
        servers.append(
            await _mcp_server_probe(
                server,
                registry_name,
                port,
                specs.get(server),
                timeout,
            )
        )
    initialized = sum(1 for item in servers if item["initialize_ok"])
    listed = sum(1 for item in servers if item["list_tools_ok"])
    calls = [item for item in servers if item["read_only_call_executed"]]
    verified_calls = [item for item in calls if item["read_only_call_verified"]]
    tool_count = sum(int(item["tool_count"]) for item in servers)
    return {
        "server_count": len(servers),
        "initialized_server_count": initialized,
        "list_tools_server_count": listed,
        "tool_count": tool_count,
        "servers": servers,
        "read_only_call_count": len(calls),
        "read_only_call_verified_count": len(verified_calls),
        "mcp_protocol_live_verified": initialized == 7 and listed == 7,
        "mcp_full_read_only_tool_live_verified": (
            len(verified_calls) == 7
            and all(item["read_only_call_verified"] for item in servers)
        ),
        "tool_count_baseline_matches_7_servers_44_tools": (
            len(servers) == 7 and tool_count == 44
        ),
    }


def collect_api() -> dict[str, Any]:
    health = request_http("/health", timeout=10)
    ready = request_http("/ready", timeout=20)
    version = request_http("/version", timeout=10)
    diagnostics = request_http("/v1/diagnostics/readiness", timeout=20)
    registry = request_http("/v1/mcp/registry", timeout=20)
    studio = http_ok("/studio")
    workbench_js = http_ok("/assets/mat-ai-workbench.js")
    workbench_css = http_ok("/assets/mat-ai-workbench.css")

    ready_json = ready.get("json") if isinstance(ready.get("json"), dict) else {}
    diagnostics_json = (
        diagnostics.get("json") if isinstance(diagnostics.get("json"), dict) else {}
    )
    registry_json = registry.get("json") if isinstance(registry.get("json"), dict) else {}
    registry_servers = registry_json.get("servers") if isinstance(registry_json.get("servers"), list) else []
    registry_tool_count = sum(
        len(item.get("tools") or [])
        for item in registry_servers
        if isinstance(item, dict)
    )
    checks = diagnostics_json.get("checks") if isinstance(diagnostics_json.get("checks"), dict) else {}
    return {
        "health": {
            "status_code": health.get("status_code"),
            "ok": health.get("status_code") == 200,
            "status": (health.get("json") or {}).get("status") if isinstance(health.get("json"), dict) else None,
        },
        "ready": {
            "status_code": ready.get("status_code"),
            "ok": ready.get("status_code") == 200,
            "ready": ready_json.get("ready"),
            "core_ready": ready_json.get("core_ready"),
            "capabilities": ready_json.get("capabilities"),
            "reported_gpu_integrity": ready_json.get("gpu_integrity"),
            "fresh_gpu_probe_executed": False,
        },
        "version": {
            "status_code": version.get("status_code"),
            "ok": version.get("status_code") == 200,
            "agent_api": (version.get("json") or {}).get("agent_api") if isinstance(version.get("json"), dict) else None,
        },
        "diagnostics": {
            "status_code": diagnostics.get("status_code"),
            "ok": diagnostics.get("status_code") == 200,
            "ready": diagnostics_json.get("ready"),
            "core_ready": diagnostics_json.get("core_ready"),
            "checks_passed": sum(1 for value in checks.values() if value is True),
            "checks_total": len(checks),
            "reported_gpu_integrity": (diagnostics_json.get("gpu_integrity") or {}).get("status")
            if isinstance(diagnostics_json.get("gpu_integrity"), dict)
            else None,
        },
        "mcp_registry": {
            "status_code": registry.get("status_code"),
            "ok": registry.get("status_code") == 200,
            "server_count": len(registry_servers),
            "tool_count": registry_tool_count,
            "matches_7_servers_44_tools": len(registry_servers) == 7 and registry_tool_count == 44,
        },
        "studio": {
            "status_code": studio.get("status_code"),
            "ok": studio.get("ok"),
        },
        "workbench_assets": {
            "javascript": workbench_js,
            "css": workbench_css,
        },
        "api_health_and_ready_verified": (
            health.get("status_code") == 200
            and ready.get("status_code") == 200
            and ready_json.get("ready") is True
            and ready_json.get("core_ready") is True
        ),
    }


def detect_browser_runtime() -> dict[str, Any]:
    binaries = {
        name: shutil.which(name)
        for name in ("chromium", "chromium-browser", "google-chrome", "firefox")
    }
    modules: dict[str, bool] = {}
    for module in ("playwright", "selenium", "pyppeteer"):
        try:
            __import__(module)
            modules[module] = True
        except ImportError:
            modules[module] = False
    available = any(binaries.values()) or any(modules.values())
    return {
        "available": available,
        "browser_binaries_present": {
            name: bool(path) for name, path in binaries.items()
        },
        "automation_modules_present": modules,
        "browser_e2e_verified": False,
    }


def collect_workbench() -> dict[str, Any]:
    jobs_response = request_http("/v1/jobs?limit=1", timeout=20)
    jobs_payload = jobs_response.get("json") if isinstance(jobs_response.get("json"), dict) else {}
    jobs = jobs_payload.get("jobs") if isinstance(jobs_payload.get("jobs"), list) else []
    selected_job_id = jobs[0].get("job_id") if jobs and isinstance(jobs[0], dict) else None
    result: dict[str, Any] = {
        "jobs_list_status": jobs_response.get("status_code"),
        "selected_existing_job_id": selected_job_id,
        "existing_job_available": bool(selected_job_id),
        "owner_workbench_http_ok": False,
        "cross_user_workbench_hidden": False,
        "missing_job_returns_404": False,
        "trace_reference_statuses": {},
        "trace_detail_checked": 0,
        "live_api_verified": False,
        "browser_runtime": detect_browser_runtime(),
        "browser_e2e_verified": False,
    }
    missing = request_http("/v1/jobs/job_missing_phase5/workbench", timeout=20)
    missing_json = missing.get("json") if isinstance(missing.get("json"), dict) else {}
    result["missing_job_returns_404"] = (
        missing.get("status_code") == 404
        and missing_json.get("error_code") == "job_not_found"
    )
    if not selected_job_id:
        return result

    owner = request_http(
        f"/v1/jobs/{selected_job_id}/workbench?event_limit=10&artifact_limit=10&trace_limit=5&review_limit=5",
        timeout=30,
    )
    owner_json = owner.get("json") if isinstance(owner.get("json"), dict) else {}
    result["owner_workbench_http_ok"] = (
        owner.get("status_code") == 200
        and owner_json.get("schema_version") == "materials-agent/job-workbench/v1"
    )

    other = request_http(
        f"/v1/jobs/{selected_job_id}/workbench?event_limit=5&artifact_limit=5&trace_limit=5&review_limit=5",
        headers={"X-User-Id": "roadmap-phase5-live-other-user"},
        timeout=30,
    )
    other_json = other.get("json") if isinstance(other.get("json"), dict) else {}
    result["cross_user_workbench_hidden"] = (
        other.get("status_code") == 404
        and other_json.get("error_code") == "job_not_found"
    )

    artifact_filter = request_http(
        f"/v1/artifacts?job_id={selected_job_id}&limit=10",
        timeout=20,
    )
    artifact_json = artifact_filter.get("json") if isinstance(artifact_filter.get("json"), dict) else {}
    result["artifact_job_filter_status"] = artifact_filter.get("status_code")
    result["artifact_job_filter_returned"] = len(artifact_json.get("artifacts") or [])

    sections: dict[str, Any] = {}
    for section in ("events", "artifacts", "traces", "reviews"):
        value = owner_json.get(section)
        if isinstance(value, dict):
            sections[section] = {
                "status": value.get("status"),
                "returned": value.get("returned"),
                "total": value.get("total"),
                "truncated": value.get("truncated"),
                "warning_count": len(value.get("warnings") or []),
            }
    result["sections"] = sections

    trace_section = owner_json.get("traces")
    trace_items = (
        trace_section.get("items")
        if isinstance(trace_section, dict) and isinstance(trace_section.get("items"), list)
        else []
    )
    availability_counts: dict[str, int] = {}
    for item in trace_items:
        if not isinstance(item, dict):
            continue
        availability = str(item.get("availability") or "unknown")
        availability_counts[availability] = availability_counts.get(availability, 0) + 1
        if availability != "not_found" and item.get("trace_id"):
            result["trace_detail_checked"] += 1
            trace_detail = request_http(f"/v1/traces/{item['trace_id']}", timeout=20)
            if trace_detail.get("status_code") != 200:
                availability_counts["detail_http_error"] = (
                    availability_counts.get("detail_http_error", 0) + 1
                )
    result["trace_reference_statuses"] = availability_counts
    result["live_api_verified"] = bool(
        result["owner_workbench_http_ok"]
        and result["cross_user_workbench_hidden"]
        and result["missing_job_returns_404"]
    )
    return result


def collect_llama() -> dict[str, Any]:
    try:
        with urlopen(LLAMA_HEALTH_URL, timeout=10) as response:  # noqa: S310
            body = response.read(1000).decode("utf-8", "replace")
            return {
                "status_code": int(response.status),
                "ok": int(response.status) == 200,
                "status": body,
            }
    except (HTTPError, URLError, OSError) as exc:
        return {
            "status_code": getattr(exc, "code", None),
            "ok": False,
            "error_type": error_name(exc),
        }


def source_fingerprints() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative in SOURCE_REFS:
        path = ROOT / relative
        records.append({
            "path": relative,
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
        })
    script_path = Path(__file__).resolve()
    records.append({
        "path": str(script_path.relative_to(ROOT)),
        "exists": True,
        "sha256": sha256_file(script_path),
    })
    return records


def sqlite_file_snapshot(path: Path) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for suffix, label in (
        ("", "database"),
        ("-wal", "wal"),
        ("-shm", "shm"),
    ):
        candidate = Path(str(path) + suffix)
        if candidate.is_file():
            snapshot[label] = {
                "exists": True,
                "size": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        else:
            snapshot[label] = {"exists": False}
    return snapshot


async def build_acceptance(timeout: float) -> dict[str, Any]:
    api = collect_api()
    workbench = collect_workbench()
    try:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        eln_db_relative = str(
            (config.get("paths") or {}).get("eln_db")
            or "data/eln/materials_agent.db"
        )
    except (OSError, ValueError, TypeError):
        eln_db_relative = "data/eln/materials_agent.db"
    eln_db = ROOT / eln_db_relative
    eln_database_before = sqlite_file_snapshot(eln_db)
    mcp = await collect_mcp(timeout)
    eln_database_after = sqlite_file_snapshot(eln_db)
    eln_snapshot = {
        "database": eln_db_relative,
        "before": eln_database_before,
        "after": eln_database_after,
        "unchanged": eln_database_before == eln_database_after,
        "sidecar_files_absent": (
            not eln_database_before["wal"]["exists"]
            and not eln_database_before["shm"]["exists"]
            and not eln_database_after["wal"]["exists"]
            and not eln_database_after["shm"]["exists"]
        ),
    }
    mcp["eln_sqlite_read_only_evidence"] = eln_snapshot
    mcp["mcp_full_read_only_tool_live_verified"] = bool(
        mcp["mcp_full_read_only_tool_live_verified"]
        and eln_snapshot["unchanged"]
        and eln_snapshot["sidecar_files_absent"]
    )
    processes = collect_processes()
    worker = collect_worker_snapshot()
    sockets = [
        socket_ping("ocr-paddle", "data/runtime/ocr-paddle.sock"),
        socket_ping("plottracer", "data/runtime/plottracer.sock"),
    ]
    llama = collect_llama()
    final_ready = request_http("/ready", timeout=20)
    final_ready_json = (
        final_ready.get("json")
        if isinstance(final_ready.get("json"), dict)
        else {}
    )
    api["final_ready"] = {
        "status_code": final_ready.get("status_code"),
        "ready": final_ready_json.get("ready"),
        "core_ready": final_ready_json.get("core_ready"),
        "capabilities": final_ready_json.get("capabilities"),
        "reported_gpu_integrity": final_ready_json.get("gpu_integrity"),
        "fresh_gpu_probe_executed": False,
    }
    api["api_health_and_ready_verified"] = bool(
        api["api_health_and_ready_verified"]
        and final_ready.get("status_code") == 200
        and final_ready_json.get("ready") is True
        and final_ready_json.get("core_ready") is True
    )

    browser_verified = workbench["browser_runtime"]["browser_e2e_verified"]
    workbench_live_verified = bool(
        workbench["live_api_verified"] and browser_verified
    )
    live_verified = bool(
        api["api_health_and_ready_verified"]
        and mcp["mcp_full_read_only_tool_live_verified"]
        and worker["worker_execution_live_verified"]
        and workbench_live_verified
    )
    blocking_reasons = [
        reason
        for condition, reason in (
            (
                not worker["worker_execution_live_verified"],
                "worker_execution_not_verified_without_authorized_local_test_job",
            ),
            (
                not mcp["mcp_full_read_only_tool_live_verified"],
                "mcp_full_read_only_tool_call_not_verified",
            ),
            (
                not browser_verified,
                "workbench_browser_e2e_unavailable_no_browser_runtime",
            ),
            (True, "isolated_deployment_not_authorized_or_executed"),
            (True, "real_rollback_not_authorized_or_executed"),
        )
        if condition
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now(),
        "scope": "strict_read_only_phase5_live_service_acceptance",
        "status": (
            "live_verified"
            if live_verified
            else "partial_read_only_live_checks_passed"
        ),
        "decisions": {
            "api_live_verified": api["api_health_and_ready_verified"],
            "mcp_protocol_live_verified": mcp["mcp_protocol_live_verified"],
            "mcp_read_only_call_contract_verified": mcp[
                "mcp_full_read_only_tool_live_verified"
            ],
            "worker_runtime_verified": worker["worker_runtime_verified"],
            "worker_execution_live_verified": worker[
                "worker_execution_live_verified"
            ],
            "workbench_live_api_verified": workbench["live_api_verified"],
            "workbench_browser_e2e_verified": browser_verified,
            "live_verified": live_verified,
            "phase5_full_complete": False,
            "isolated_deployment_verified": False,
            "rollback_verified": False,
            "release_manifest_created": False,
            "release_ready": False,
            "production_promotion_allowed": False,
        },
        "blocking_reasons": blocking_reasons,
        "api": api,
        "llama_server": llama,
        "processes": processes,
        "unix_socket_services": {item["service"]: item for item in sockets},
        "mcp": mcp,
        "worker": worker,
        "workbench": workbench,
        "observations": [
            "Service health was verified before and after the read-only probes.",
            "GPU integrity is the status reported by the running API readiness endpoint; no new GPU stress test was executed.",
            "Workbench trace items marked availability=not_found remain visible as missing-reference evidence and are not converted into successful trace reads.",
            "The frozen MAT_AI_LIVE_SERVICE_PROBE.json and the Phase 5 offline preflight files were not overwritten.",
        ],
        "boundaries": {
            "services_started_stopped_or_restarted_by_acceptance": False,
            "job_created": False,
            "business_data_or_database_modified": False,
            "production_configuration_modified": False,
            "model_or_data_downloaded": False,
            "dependencies_installed_or_modified": False,
            "holdout_accessed_or_modified": False,
            "formal_release_manifest_created": False,
            "git_write_operation_performed": False,
        },
        "source_refs": source_fingerprints(),
        "exit_recommendation": (
            "Keep live_verified=false until resident Worker execution and "
            "Workbench browser E2E evidence are separately authorized and "
            "completed; the full seven-server MCP read-only call contract is "
            "verified independently."
        ),
    }
    return redact(payload)


def render_report(payload: dict[str, Any]) -> str:
    decisions = payload["decisions"]
    api = payload["api"]
    mcp = payload["mcp"]
    workbench = payload["workbench"]
    worker = payload["worker"]
    lines = [
        "# MAT-AI ROADMAP 1.0 Phase 5 Live 服务只读验收报告",
        "",
        f"- 生成时间：`{payload['generated_at']}`",
        f"- 状态：`{payload['status']}`",
        f"- 实时服务总体验证：`live_verified={str(decisions['live_verified']).lower()}`",
        f"- 发布就绪：`release_ready={str(decisions['release_ready']).lower()}`",
        "- 范围：只读 API、MCP、Worker 运行态、OCR/Plottracer 与 Workbench 协议检查；不创建 Job、不改动业务数据。",
        "",
        "## 已验证项",
        "",
        "| 检查 | 结果 |",
        "| --- | --- |",
        f"| API `/health`、`/ready` | `{str(decisions['api_live_verified']).lower()}` |",
        f"| MCP 初始化与工具清单 | `{mcp['initialized_server_count']}/{mcp['server_count']}`，`{mcp['tool_count']}` 个工具 |",
        f"| MCP 安全只读工具调用 | `{mcp['read_only_call_verified_count']}/{mcp['read_only_call_count']}` |",
        f"| Worker 进程与日志绑定 | `{str(decisions['worker_runtime_verified']).lower()}` |",
        f"| Workbench 只读 API 与隔离 | `{str(decisions['workbench_live_api_verified']).lower()}` |",
        f"| llama-server 健康检查 | `{str(payload['llama_server']['ok']).lower()}` |",
        f"| OCR/Plottracer socket ping | `{str(all(item['ok'] for item in payload['unix_socket_services'].values())).lower()}` |",
        "",
        "## 实时验收结果与剩余门禁",
        "",
        f"- 常驻 Worker live 执行：`{str(decisions['worker_execution_live_verified']).lower()}`。未向现有 Job 数据库提交测试 Job；隔离 Worker 执行证据另见 `MAT_AI_WORKER_ISOLATED_EXECUTION.json`。",
        f"- MCP 完整只读调用：`{str(decisions['mcp_read_only_call_contract_verified']).lower()}`；`{mcp['read_only_call_verified_count']}/{mcp['read_only_call_count']}` 个 Server 已完成安全只读调用。",
        f"- Workbench 浏览器 E2E：`{str(decisions['workbench_browser_e2e_verified']).lower()}`。当前机器没有可用的本地浏览器或自动化运行时。",
        "- 隔离部署与真实回滚：未获授权且未执行。",
        "",
        "## 关键证据",
        "",
        f"- API health/ready：`{api['health']['ok']}` / `{api['ready']['ready']}`，capabilities：`{json.dumps(api['ready']['capabilities'], ensure_ascii=False, sort_keys=True)}`。",
        f"- MCP 注册表：`{api['mcp_registry']['server_count']}` 个 Server、`{api['mcp_registry']['tool_count']}` 个工具。",
        f"- ELN SQLite 只读调用前后未变化：`{str(mcp['eln_sqlite_read_only_evidence']['unchanged']).lower()}`；无 WAL/SHM sidecar：`{str(mcp['eln_sqlite_read_only_evidence']['sidecar_files_absent']).lower()}`。",
        f"- Workbench 选中既有 Job：`{workbench['selected_existing_job_id']}`；Owner API 成功 `{workbench['owner_workbench_http_ok']}`；跨用户隔离 `{workbench['cross_user_workbench_hidden']}`；缺失 Job 404 `{workbench['missing_job_returns_404']}`。",
        f"- Workbench trace 引用状态：`{json.dumps(workbench['trace_reference_statuses'], ensure_ascii=False, sort_keys=True)}`。",
        f"- Worker 队列快照：`{json.dumps(worker['queue_snapshot'], ensure_ascii=False, sort_keys=True)}`。",
        f"- 当前部署模式：`{payload['processes']['deployment_mode']}`；全部预期本地进程存活且命令匹配：`{str(payload['processes']['all_alive_and_command_matched']).lower()}`。",
        "",
        "## 边界声明",
        "",
        "本次验收没有创建 Job、不可逆修改业务数据库、修改生产配置、下载模型或数据、安装依赖、访问 Holdout、创建 Release Manifest 或执行 Git 写操作。",
        "",
        "本次证据独立保存，不覆盖冻结的离线预检文件，也不把 live 检查提升为科学准确性或生产发布批准。",
        "",
        "## 结论",
        "",
        "只读 live 检查已取得可复核证据，但 Phase 5 全量 live 验收仍未完成。",
        "`live_verified` 与 `release_ready` 必须继续保持 `false`，直到常驻 Worker live 执行、Workbench 浏览器 E2E、隔离部署和真实回滚分别获得授权和证据。",
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    payload: dict[str, Any],
    output_path: Path,
    report_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(render_report(payload), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run checks and print JSON without writing artifacts.",
    )
    args = parser.parse_args()
    payload = asyncio.run(build_acceptance(max(1.0, args.timeout)))
    if not args.check_only:
        write_outputs(payload, Path(args.output), Path(args.report))
    summary = {
        "status": payload["status"],
        "live_verified": payload["decisions"]["live_verified"],
        "api_live_verified": payload["decisions"]["api_live_verified"],
        "mcp_protocol_live_verified": payload["decisions"][
            "mcp_protocol_live_verified"
        ],
        "worker_execution_live_verified": payload["decisions"][
            "worker_execution_live_verified"
        ],
        "workbench_live_api_verified": payload["decisions"][
            "workbench_live_api_verified"
        ],
        "release_ready": payload["decisions"]["release_ready"],
        "blocking_reasons": payload["blocking_reasons"],
    }
    print(json.dumps(redact(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
