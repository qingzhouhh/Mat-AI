"""Read-only WP9.2 connection and G8.0 Git audits.

The STDIO checks use short-lived, isolated child processes.  HTTP MCP and the
public tunnel are inspected locally only; no shared service is started,
stopped, restarted, or probed over the public network.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

from matcurvs_patch.data_governance.contracts import sha256_file, stable_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_REL = Path("deploy/mcp_registry.json")
TUNNEL_STATE_REL = Path("data/runtime/tunnel/state.json")
TUNNEL_URL_REL = Path("data/runtime/tunnel/public-url.txt")
TUNNEL_DAEMON_REL = Path("scripts/tunnelmole_daemon.py")
TUNNEL_STACK_REL = Path("scripts/local_stack.sh")
TUNNEL_TEST_REL = Path("agent/tests/test_tunnel_daemon.py")
HISTORICAL_MCP_BASELINE = {"servers": 7, "tools": 44}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _root(value: str | Path | None = None) -> Path:
    return Path(value).expanduser().resolve() if value else PROJECT_ROOT


def _file_ref(root: Path, relative: str | Path) -> dict[str, Any]:
    path = root / relative
    return {
        "path": str(relative),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def _port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _pid_alive(pid: Any) -> bool:
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return False
    if value <= 0:
        return False
    try:
        os.kill(value, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def load_mcp_registry(root: Path) -> dict[str, Any]:
    path = root / REGISTRY_REL
    payload = json.loads(path.read_text(encoding="utf-8"))
    servers = payload.get("servers") or []
    return {
        "path": REGISTRY_REL.as_posix(),
        "sha256": sha256_file(path),
        "server_count": len(servers),
        "tool_count": sum(len(server.get("tools") or []) for server in servers),
        "servers": servers,
    }


def _mcp_payload(result: Any) -> Any:
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured
    content = getattr(result, "content", None) or []
    text_parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            text_parts.append(text)
    text = "\n".join(text_parts).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"text": text[:2000]}


def _response_digest(payload: Any) -> str | None:
    if payload is None:
        return None
    return stable_sha256(payload)


def _extract_response_fields(payload: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if isinstance(payload, dict):
        for key in ("status", "source", "caveat", "tool", "error", "trace_id", "traceId"):
            if key in payload and not isinstance(payload[key], (dict, list)):
                fields[key] = payload[key]
        result = payload.get("result")
        if isinstance(result, dict):
            for key in ("status", "source", "error", "trace_id", "traceId"):
                if key in result and not isinstance(result[key], (dict, list)):
                    fields.setdefault(key, result[key])
            for key in ("curve_count", "count", "results", "curves"):
                if key in result:
                    value = result[key]
                    fields[f"result_has_{key}"] = bool(value) if isinstance(value, (list, dict)) else value is not None
    return fields


def _minimal_call(server_name: str, root: Path) -> tuple[str, dict[str, Any], str]:
    if server_name == "materials-literature":
        return "search_literature_tool", {"query": "LiFePO4", "top_k": 1}, "read_only_local_literature"
    if server_name == "materials-property":
        return "predict_property_tool", {"formula": "LiFePO4", "target": "band_gap"}, "read_only_property_lookup"
    if server_name == "materials-structure":
        return "parse_composition_tool", {"formula": "LiFePO4"}, "read_only_formula_parse"
    if server_name == "materials-calc":
        return "validate_units", {"value": 350, "unit": "mAh/g", "expected_dimension": "mAh/g"}, "read_only_unit_validate"
    if server_name == "materials-document":
        missing = str(root / "data" / "__wp9_missing_document__.json")
        return "search_pdf_document", {"document_json": missing, "query": "synthetic_probe", "top_k": 1}, "expected_structured_not_found_error"
    if server_name == "matcurvs":
        image = root / "examples" / "sample_data" / "02_xrd_pattern.png"
        return "count_chart_curves_cv", {"image_path": str(image)}, "read_only_cv_count"
    if server_name == "materials-eln":
        return "search_experiments", {"query": "wp9_probe_no_write", "limit": 1}, "temporary_eln_read_only"
    raise KeyError(server_name)


async def _stdio_probe_server(
    *,
    root: Path,
    name: str,
    module: str,
    expected_tools: list[str],
    timeout: float,
) -> dict[str, Any]:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    temporary_directory: tempfile.TemporaryDirectory[str] | None = None
    if name == "materials-eln":
        # ELN probe uses an isolated temporary database and never touches production data.
        temporary_directory = tempfile.TemporaryDirectory(prefix="mat-ai-wp9-eln-")
        env["MATERIAL_AGENT_ELN_DB"] = str(Path(temporary_directory.name) / "probe.db")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", module],
        env=env,
        cwd=str(root),
    )
    started = time.monotonic()
    result: dict[str, Any] = {
        "server": name,
        "module": module,
        "transport": "stdio",
        "expected_tool_count": len(expected_tools),
        "status": "blocked",
    }

    async def operation() -> dict[str, Any]:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                tool_list = list(listed.tools)
                observed = [str(tool.name) for tool in tool_list]
                tool_name, arguments, purpose = _minimal_call(name, root)
                call_error: str | None = None
                call_payload: Any = None
                is_error = False
                if tool_name in observed:
                    try:
                        response = await session.call_tool(tool_name, arguments)
                        is_error = bool(getattr(response, "isError", False))
                        call_payload = _mcp_payload(response)
                    except BaseException as exc:
                        call_error = f"{type(exc).__name__}: {exc}"
                else:
                    call_error = "minimal_call_tool_not_registered"
                return {
                    "observed_tools": observed,
                    "expected_tools_missing": sorted(set(expected_tools) - set(observed)),
                    "unexpected_tools": sorted(set(observed) - set(expected_tools)),
                    "tool_schemas": {
                        str(tool.name): {
                            "description_present": bool(getattr(tool, "description", None)),
                            "input_schema_type": (
                                (getattr(tool, "inputSchema", None) or {}).get("type")
                                if isinstance(getattr(tool, "inputSchema", None), dict)
                                else None
                            ),
                            "input_schema_sha256": stable_sha256(
                                getattr(tool, "inputSchema", None) or {}
                            ),
                        }
                        for tool in tool_list
                    },
                    "minimal_call": {
                        "tool": tool_name,
                        "purpose": purpose,
                        "arguments": arguments,
                        "call_error": call_error,
                        "is_error_response": is_error,
                        "response_is_null": call_payload is None,
                        "response_sha256": _response_digest(call_payload),
                        "response_fields": _extract_response_fields(call_payload),
                    },
                }

    try:
        details = await asyncio.wait_for(operation(), timeout=timeout)
        result.update(details)
        result["elapsed_seconds"] = round(time.monotonic() - started, 4)
        result["ok"] = (
            not details["expected_tools_missing"]
            and not details["unexpected_tools"]
            and details["minimal_call"]["call_error"] is None
        )
        result["status"] = "verified" if result["ok"] else "contract_mismatch"
    except asyncio.TimeoutError:
        result.update({
            "ok": False,
            "status": "timed_out",
            "error": f"timeout_after_{timeout}s",
            "elapsed_seconds": round(time.monotonic() - started, 4),
        })
    except BaseException as exc:
        result.update({
            "ok": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": round(time.monotonic() - started, 4),
        })
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()
    return result


async def _stdio_negative_probes(root: Path, timeout: float) -> dict[str, Any]:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    bad_exit = SubprocessErrorProbe()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_servers.module_that_does_not_exist_wp9"],
        env=env,
        cwd=str(root),
    )
    try:
        async def bad_operation() -> None:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
        await asyncio.wait_for(bad_operation(), timeout=min(timeout, 10.0))
        bad_exit.status = "unexpected_success"
    except BaseException as exc:
        bad_exit.status = "verified_failure_detected"
        bad_exit.error = f"{type(exc).__name__}: {exc}"

    sleep_params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "import time; time.sleep(30)"],
        env=env,
        cwd=str(root),
    )
    timeout_started = time.monotonic()
    timeout_probe = SubprocessErrorProbe()
    try:
        async def timeout_operation() -> None:
            async with stdio_client(sleep_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
        await asyncio.wait_for(timeout_operation(), timeout=1.5)
        timeout_probe.status = "unexpected_success"
    except asyncio.TimeoutError:
        timeout_probe.status = "verified_timeout_detected"
    except BaseException as exc:
        timeout_probe.status = "verified_failure_detected"
        timeout_probe.error = f"{type(exc).__name__}: {exc}"
    timeout_probe.elapsed_seconds = round(time.monotonic() - timeout_started, 4)
    return {
        "abnormal_exit": {
            "status": bad_exit.status,
            "error": bad_exit.error,
        },
        "timeout": {
            "status": timeout_probe.status,
            "error": timeout_probe.error,
            "elapsed_seconds": timeout_probe.elapsed_seconds,
        },
    }


class SubprocessErrorProbe:
    def __init__(self) -> None:
        self.status = "not_run"
        self.error: str | None = None
        self.elapsed_seconds: float | None = None


def audit_stdio_mcp(
    project_root: str | Path | None = None,
    *,
    timeout: float = 45.0,
) -> dict[str, Any]:
    root = _root(project_root)
    registry = load_mcp_registry(root)

    async def run_all() -> dict[str, Any]:
        results = []
        for server in registry["servers"]:
            expected = [
                str(tool.get("mcp_name") or tool["name"])
                for tool in server.get("tools") or []
            ]
            results.append(await _stdio_probe_server(
                root=root,
                name=str(server["name"]),
                module=str(server["module"]),
                expected_tools=expected,
                timeout=timeout,
            ))
        negative = await _stdio_negative_probes(root, timeout)
        return {"servers": results, "negative_probes": negative}

    executed = asyncio.run(run_all())
    servers = executed["servers"]
    observed_count = sum(len(item.get("observed_tools") or []) for item in servers)
    expected_count = sum(item.get("expected_tool_count", 0) for item in servers)
    all_registered = all(item.get("ok") for item in servers)
    negative_ok = (
        executed["negative_probes"]["abnormal_exit"].get("status")
        == "verified_failure_detected"
        and executed["negative_probes"]["timeout"].get("status")
        in {"verified_timeout_detected", "verified_failure_detected"}
    )
    return {
        "schema_version": "mat-ai/wp9-stdio-connection-audit/v1",
        "generated_at": utc_now(),
        "transport": "stdio",
        "status": "verified" if all_registered and negative_ok else "partially_verified",
        "status_legend": {
            "verified": "isolated child process initialized, listed tools and completed a minimal read-only call",
            "contract_verified": "configuration/schema/code evidence verified without live shared service",
            "requires_live_service": "shared service is not running or not authorized for live probe",
            "blocked": "execution is disallowed by current boundary",
            "unavailable": "required local asset or endpoint is absent",
        },
        "registry": {
            "path": registry["path"],
            "sha256": registry["sha256"],
            "server_count": registry["server_count"],
            "tool_count": registry["tool_count"],
        },
        "stdio_server_count": len(servers),
        "observed_tool_count": observed_count,
        "expected_tool_count": expected_count,
        "servers": servers,
        "negative_probes": executed["negative_probes"],
        "existing_process_note": (
            "Audit child processes are separate from any already running long-lived STDIO MCP processes; "
            "no existing process was signalled or restarted."
        ),
    }


def audit_http_mcp(project_root: str | Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    registry = load_mcp_registry(root)
    hosts = os.environ.get("MATERIAL_AGENT_MCP_HOST", "127.0.0.1")
    checks = []
    for server in registry["servers"]:
        port = server.get("port")
        open_now = bool(port and _port_open(hosts, int(port)))
        checks.append({
            "server": server["name"],
            "host": hosts,
            "port": port,
            "http_path": server.get("http_path", "/mcp"),
            "port_open": open_now,
            "status": "verified_local_port_open" if open_now else "requires_live_service",
            "live_http_tool_call_performed": False,
        })
    return {
        "schema_version": "mat-ai/wp9-http-mcp-audit/v1",
        "generated_at": utc_now(),
        "checks": checks,
        "shared_services_started": False,
        "shared_services_stopped": False,
        "status": (
            "partially_verified"
            if any(item["port_open"] for item in checks)
            else "requires_live_service"
        ),
    }


def audit_tunnel(project_root: str | Path | None = None) -> dict[str, Any]:
    root = _root(project_root)
    state_path = root / TUNNEL_STATE_REL
    state: dict[str, Any] = {}
    state_error: str | None = None
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            state_error = f"{type(exc).__name__}: {exc}"
    public_url = ""
    if (root / TUNNEL_URL_REL).is_file():
        public_url = (root / TUNNEL_URL_REL).read_text(encoding="utf-8").strip()
    port = state.get("port") or 8091
    loopback_open = _port_open("127.0.0.1", int(port))
    daemon_alive = _pid_alive(state.get("daemon_pid"))
    child_alive = _pid_alive(state.get("child_pid"))
    config_files = [
        _file_ref(root, TUNNEL_DAEMON_REL),
        _file_ref(root, TUNNEL_STACK_REL),
        _file_ref(root, TUNNEL_TEST_REL),
        _file_ref(root, TUNNEL_STATE_REL),
        _file_ref(root, TUNNEL_URL_REL),
    ]
    config_present = all(item["exists"] for item in config_files[:3])
    stale_state = bool(
        state.get("status") == "running"
        and (not daemon_alive or not loopback_open)
    )
    live_status = (
        "verified_local_stack_reachable"
        if daemon_alive and loopback_open
        else "requires_live_service"
    )
    return {
        "schema_version": "mat-ai/wp9-tunnel-connection-audit/v1",
        "generated_at": utc_now(),
        "status": live_status,
        "configuration_status": "contract_verified" if config_present else "unavailable",
        "public_connection_status": "requires_live_service",
        "public_network_probe_performed": False,
        "shared_tunnel_started_stopped_or_restarted": False,
        "state": state,
        "state_error": state_error,
        "public_url_recorded": public_url or None,
        "runtime_checks": {
            "daemon_pid": state.get("daemon_pid"),
            "daemon_pid_alive": daemon_alive,
            "child_pid": state.get("child_pid"),
            "child_pid_alive": child_alive,
            "loopback_port": int(port),
            "loopback_port_open": loopback_open,
            "state_appears_stale": stale_state,
        },
        "config_and_test_files": config_files,
        "contract_evidence": {
            "reconnect_logic_present": (root / TUNNEL_DAEMON_REL).is_file(),
            "connection_test_present": (root / TUNNEL_TEST_REL).is_file(),
            "live_probe_authorization_required": True,
        },
        "note": (
            "No public URL was contacted. Existing state is reported as recorded; "
            "a running state file is not treated as live verification."
        ),
    }


def audit_git_readonly(project_root: str | Path | None = None) -> dict[str, Any]:
    root = _root(project_root)

    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        return completed.stdout.strip()

    head = git("rev-parse", "HEAD")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    status_short = git("status", "--short")
    porcelain = git("status", "--porcelain=v1")
    lines = [line for line in porcelain.splitlines() if line]
    untracked = [line for line in lines if line.startswith("??")]
    tracked = [line for line in lines if not line.startswith("??")]
    # Porcelain v1 uses one status column for the index and one for the
    # worktree. Untracked entries begin with "??" and must not be counted in
    # both tracked buckets.
    staged = [line for line in tracked if len(line) >= 2 and line[0] != " "]
    unstaged = [line for line in tracked if len(line) >= 2 and line[1] != " "]

    def top_group(path: str) -> str:
        clean = path.strip().strip('"')
        parts = clean.split("/")
        return parts[0] if len(parts) > 1 else "<root>"

    modified_paths = []
    for line in lines:
        path = line[3:] if len(line) > 3 else line
        modified_paths.append(path)
    module_counts = Counter(top_group(path) for path in modified_paths)
    key_files = []
    for relative in (
        "deploy/mcp_registry.json",
        "configs/scientific_validation/independent_reference_benchmark.v1.json",
        "matcurvs_patch/model_optimization/reference_benchmarks.py",
        "matcurvs_patch/model_optimization/connection_audit.py",
        "data/benchmarks/wp9-independent-reference-v1/manifest.json",
        "data/benchmarks/wp9-independent-reference-v1/freeze.json",
    ):
        key_files.append(_file_ref(root, relative))
    return {
        "schema_version": "mat-ai/g8.0-git-readonly-audit/v1",
        "generated_at": utc_now(),
        "read_only": True,
        "git_write_operations_performed": False,
        "head": head or None,
        "branch": branch or None,
        "head_commit": git("log", "-1", "--format=%H%n%aI%n%s"),
        "status_short": status_short,
        "porcelain_line_count": len(lines),
        "staged_count": len(staged),
        "unstaged_count": len(unstaged),
        "untracked_count": len(untracked),
        "modified_paths_by_top_level_module": dict(sorted(module_counts.items())),
        "key_asset_fingerprints": key_files,
        "version_freeze_recommendation": {
            "decision": "review_before_commit",
            "git_operations_executed": [],
            "recommended_sequence": [
                "review WP9.2 reports and artifacts",
                "separate protected historical reports from new WP9.2 outputs",
                "stage only reviewed files after explicit authorization",
                "run release_security_check, scan_secrets and git diff --check again",
                "create a traceable commit/tag only after G8 approval",
            ],
            "do_not_commit": [
                "historical Holdout or bounded evaluation data",
                "runtime databases and logs",
                "temporary test directories",
                "unreviewed generated benchmark artifacts",
            ],
        },
    }


def audit_mcp_integration(
    project_root: str | Path | None = None,
    *,
    timeout: float = 45.0,
    stdio_audit: dict[str, Any] | None = None,
    http_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = _root(project_root)
    registry = load_mcp_registry(root)
    stdio = stdio_audit if stdio_audit is not None else audit_stdio_mcp(root, timeout=timeout)
    http = http_audit if http_audit is not None else audit_http_mcp(root)
    stdio_by_server = {item["server"]: item for item in stdio["servers"]}
    per_server = []
    for server in registry["servers"]:
        name = str(server["name"])
        expected = [
            str(tool.get("mcp_name") or tool["name"])
            for tool in server.get("tools") or []
        ]
        observed = stdio_by_server.get(name, {})
        per_server.append({
            "server": name,
            "module": server["module"],
            "expected_tools": expected,
            "expected_tool_count": len(expected),
            "stdio_status": observed.get("status"),
            "observed_tool_count": len(observed.get("observed_tools") or []),
            "stdio_verified": observed.get("status") == "verified",
            "http_live_status": next(
                (item["status"] for item in http["checks"] if item["server"] == name),
                "unavailable",
            ),
        })
    trace_id_presence = {
        item["server"]: bool(
            item.get("minimal_call", {}).get("response_fields", {}).get("trace_id")
            or item.get("minimal_call", {}).get("response_fields", {}).get("traceId")
        )
        for item in stdio["servers"]
    }
    return {
        "schema_version": "mat-ai/wp9-mcp-integration-audit/v1",
        "generated_at": utc_now(),
        "historical_baseline": HISTORICAL_MCP_BASELINE,
        "registered_server_count": registry["server_count"],
        "registered_tool_count": registry["tool_count"],
        "style_registered_stdio_verified_servers": sum(
            1 for item in per_server if item["stdio_verified"]
        ),
        "stdio_verified_tool_count": sum(
            item["observed_tool_count"] for item in per_server if item["stdio_verified"]
        ),
        "baseline_matches_registry": (
            registry["server_count"] == HISTORICAL_MCP_BASELINE["servers"]
            and registry["tool_count"] == HISTORICAL_MCP_BASELINE["tools"]
        ),
        "status": (
            "verified_isolated_stdio_partial_http"
            if all(item["stdio_verified"] for item in per_server)
            else "partially_verified"
        ),
        "per_server": per_server,
        "trace_id_presence": trace_id_presence,
        "trace_id_note": (
            "A missing trace_id is reported as absent and is not replaced with a synthetic ID."
        ),
        "error_propagation_evidence": {
            "document_missing_file_structured_error": next(
                (
                    item.get("minimal_call")
                    for item in stdio["servers"]
                    if item["server"] == "materials-document"
                ),
                None,
            ),
            "abnormal_exit_probe": stdio["negative_probes"]["abnormal_exit"],
            "timeout_probe": stdio["negative_probes"]["timeout"],
        },
        "reconnect_and_fallback_note": (
            "STDIO child processes are isolated one-shot probes. HTTP reconnect/fallback is "
            "not live-verified while shared HTTP MCP ports are closed."
        ),
        "shared_services_started_stopped_or_restarted": False,
    }

