#!/usr/bin/env python3
"""Build one bounded host-level diagnostic report for Mat-AI."""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.runtime_contract import load_env_file  # noqa: E402
from agent.service_queue import queue_summary  # noqa: E402
from agent.trace_store import ToolTraceStore  # noqa: E402


SCHEMA_VERSION = "materials-agent/runtime-diagnostics/v1"


def _load_config() -> dict[str, Any]:
    try:
        payload = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _api_token(env_file: Path) -> str:
    values: dict[str, str] = {}
    if env_file.is_file():
        try:
            values.update(load_env_file(env_file))
        except Exception:
            pass
    for key in ("MATERIAL_AGENT_API_KEYS_JSON",):
        raw = os.environ.get(key) or values.get(key) or ""
        if not raw.strip():
            continue
        try:
            mapping = json.loads(raw)
        except ValueError:
            mapping = None
        if isinstance(mapping, dict):
            for token in mapping:
                if isinstance(token, str) and token.strip():
                    return token
    return str(
        os.environ.get("MATERIAL_AGENT_API_KEY")
        or values.get("MATERIAL_AGENT_API_KEY")
        or ""
    ).strip()


def _get_json(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    try:
        response = client.get(url, headers=headers or {})
        payload: Any = None
        try:
            payload = response.json()
        except ValueError:
            payload = None
        return {
            "ok": 200 <= response.status_code < 300,
            "status": response.status_code,
            "data": payload if isinstance(payload, dict) else None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": None,
            "error": f"{type(exc).__name__}: {exc}"[:240],
        }


def _process_state(pid_dir: Path, name: str) -> dict[str, Any]:
    pid_file = pid_dir / f"{name}.pid"
    if not pid_file.is_file():
        return {"running": False, "pid": None}
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return {"running": False, "pid": None}
    try:
        os.kill(pid, 0)
        running = True
    except OSError:
        running = False
    return {"running": running, "pid": pid if running else None}


def _database_path(config: dict[str, Any]) -> Path:
    configured = os.environ.get("MATERIAL_AGENT_JOB_DB", "").strip()
    if configured:
        return Path(configured).expanduser()
    relative = (
        (config.get("paths") or {}).get("jobs_db")
        or "data/jobs/agent_jobs.db"
    )
    path = Path(str(relative)).expanduser()
    return path if path.is_absolute() else ROOT / path


def _job_summary(database: Path, since_hours: float) -> dict[str, Any]:
    if not database.is_file():
        return {"database": str(database), "available": False}
    cutoff = (
        datetime.now(timezone.utc) - timedelta(hours=max(0.1, since_hours))
    ).isoformat()
    try:
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT status, COUNT(*) AS count FROM jobs GROUP BY status"
        ).fetchall()
        recent = connection.execute(
            """
            SELECT status, COUNT(*) AS count FROM jobs
            WHERE created_at >= ? GROUP BY status
            """,
            (cutoff,),
        ).fetchall()
        connection.close()
    except sqlite3.Error as exc:
        return {"database": str(database), "available": False, "error": str(exc)}
    return {
        "database": str(database),
        "available": True,
        "all_status_counts": {str(row["status"]): int(row["count"]) for row in rows},
        "recent_status_counts": {str(row["status"]): int(row["count"]) for row in recent},
    }


def _tunnel_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"enabled": False, "health_status": "not_configured"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"enabled": True, "health_status": "invalid_state", "error": str(exc)}
    if not isinstance(payload, dict):
        return {"enabled": True, "health_status": "invalid_state"}
    # Never copy one-click URLs or any token-like field into diagnostics.
    return {
        "enabled": True,
        "health_status": str(payload.get("health_status") or "unknown"),
        "url": str(payload.get("url") or "") or None,
        "consecutive_health_failures": int(
            payload.get("consecutive_health_failures") or 0
        ),
        "updated_at": payload.get("updated_at"),
    }


def _chat_model_summary(config: dict[str, Any], client: httpx.Client) -> dict[str, Any]:
    ollama = config.get("ollama") if isinstance(config.get("ollama"), dict) else {}
    backend = str(ollama.get("backend") or "llama-server")
    base_url = str(
        os.environ.get("MAT_AI_BASE_URL") or ollama.get("base_url") or ""
    ).rstrip("/")
    path = "/api/tags" if backend == "ollama" else "/health"
    probe = _get_json(client, f"{base_url}{path}") if base_url else {
        "ok": False,
        "error": "base_url_missing",
    }
    return {
        "backend": backend,
        "base_url": base_url,
        "configured_model": str(ollama.get("model") or ""),
        "healthy": bool(probe.get("ok")),
        "status_code": probe.get("status"),
    }


def _recent_generation_speed(log_path: Path) -> dict[str, Any]:
    if not log_path.is_file():
        return {"samples": 0, "tokens_per_second": None}
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 256_000))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return {"samples": 0, "tokens_per_second": None}
    rates: list[float] = []
    for match in re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s+tokens per second", text, re.I):
        rates.append(float(match.group(1)))
    for match in re.finditer(
        r"eval time\s*=.*?([0-9]+(?:\.[0-9]+)?)\s+ms per token",
        text,
        re.I,
    ):
        ms = float(match.group(1))
        if ms > 0:
            rates.append(1000.0 / ms)
    return {
        "samples": len(rates),
        "tokens_per_second": round(rates[-1], 2) if rates else None,
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_config()
    mode_file = ROOT / "data/runtime/stack.mode"
    mode = mode_file.read_text(encoding="utf-8").strip() if mode_file.is_file() else "unknown"
    token = _api_token(args.env_file)
    auth_headers = {"X-API-Key": token} if token else {}
    issues: list[str] = []
    warnings: list[str] = []

    with httpx.Client(timeout=args.timeout) as client:
        local_ready = _get_json(client, f"{args.local_url}/ready")
        local_diag = _get_json(
            client,
            f"{args.local_url}/v1/diagnostics/readiness",
            headers=auth_headers if mode == "api" else None,
        )
        registry = _get_json(
            client,
            f"{args.local_url}/v1/mcp/registry",
            headers=auth_headers if mode == "api" else None,
        )
        public_health = None
        public_ready = None
        if mode == "dual":
            public_health = _get_json(client, f"{args.public_url}/health")
            public_ready = _get_json(
                client,
                f"{args.public_url}/ready",
                headers=auth_headers,
            )
        chat_model = _chat_model_summary(config, client)

    ready_data = local_ready.get("data") or {}
    local_go = bool(local_ready.get("ok") and ready_data.get("ready"))
    if not local_go:
        issues.append("local_api_not_ready")
    elif ready_data.get("gpu_integrity") in {"failed", "error", "allocation_failed"}:
        issues.append("gpu_integrity_failed")
    elif ready_data.get("gpu_integrity") in {"not_checked", "stale", "unknown"}:
        warnings.append(f"gpu_integrity_{ready_data.get('gpu_integrity')}")

    if not chat_model.get("healthy"):
        issues.append("chat_model_unhealthy")

    registry_data = registry.get("data") or {}
    servers = registry_data.get("servers") or []
    tool_count = sum(
        len(item.get("tools") or [])
        for item in servers
        if isinstance(item, dict)
    )
    if not registry.get("ok") or not servers:
        issues.append("mcp_registry_unavailable")
    elif not any(
        isinstance(item, dict) and item.get("tools")
        for item in servers
    ):
        warnings.append("mcp_registry_empty")

    if mode == "dual":
        if not (public_health and public_health.get("ok")):
            issues.append("public_health_unreachable")
        if not (public_ready and public_ready.get("ok")):
            issues.append("public_ready_unreachable")

    pid_dir = ROOT / "data/runtime/pids"
    worker_names = (
        "agent-worker-cpu",
        "agent-worker-model",
        "agent-worker-vision",
        "agent-worker-gpu",
    )
    workers = {name: _process_state(pid_dir, name) for name in worker_names}
    for name, state in workers.items():
        if not state.get("running"):
            issues.append(f"{name}_stopped")

    tunnel = _tunnel_summary(ROOT / "data/runtime/tunnel/state.json")
    if tunnel.get("enabled") and tunnel.get("health_status") != "healthy":
        warnings.append("public_tunnel_degraded")

    trace_summary: dict[str, Any] = {}
    try:
        trace_summary = ToolTraceStore(
            db_path=_database_path(config)
        ).summary(since_hours=args.since_hours)
    except Exception as exc:
        warnings.append(f"trace_summary_unavailable:{type(exc).__name__}")
    try:
        queues = queue_summary(since_hours=args.since_hours)
    except Exception as exc:
        queues = {"error": f"{type(exc).__name__}: {exc}"}
        warnings.append("queue_summary_unavailable")

    jobs = _job_summary(_database_path(config), args.since_hours)
    overall = trace_summary.get("overall") if isinstance(trace_summary, dict) else {}
    if isinstance(overall, dict):
        if float(overall.get("failure_rate") or 0.0) >= 0.10:
            warnings.append("tool_failure_rate_high")
        if float(overall.get("degraded_rate") or 0.0) >= 0.30:
            warnings.append("tool_degraded_rate_high")

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ok": not issues,
        "deployment_mode": mode,
        "endpoints": {
            "local_url": args.local_url,
            "public_url": args.public_url if mode == "dual" else None,
            "local_ready": local_ready,
            "public_health": public_health,
            "public_ready": public_ready,
        },
        "chat_model": {
            **chat_model,
            "generation_speed": _recent_generation_speed(
                ROOT / "data/logs/llama-server.log"
            ),
        },
        "gpu_integrity": ready_data.get("gpu_integrity"),
        "services": {
            "workers": workers,
            "mcp_server_count": len(servers),
            "mcp_tool_count": tool_count,
            "readiness_diagnostics_ok": bool(local_diag.get("ok")),
        },
        "tunnel": tunnel,
        "jobs": jobs,
        "service_queues": queues,
        "tool_metrics": trace_summary,
        "issues": issues,
        "warnings": warnings,
    }


def _print_human(report: dict[str, Any]) -> None:
    state = "正常" if report.get("ok") else "异常"
    print(f"运行诊断：{state}（mode={report.get('deployment_mode')}）")
    endpoints = report.get("endpoints") or {}
    local_ready = endpoints.get("local_ready") or {}
    print(f"- 本地 API：{'ready' if local_ready.get('ok') else 'unreachable'}")
    chat = report.get("chat_model") or {}
    speed = (chat.get("generation_speed") or {}).get("tokens_per_second")
    speed_text = f"，最近速度 {speed} token/s" if speed else ""
    print(f"- 对话模型：{'healthy' if chat.get('healthy') else 'unavailable'}{speed_text}")
    services = report.get("services") or {}
    print(
        f"- MCP：{services.get('mcp_server_count', 0)} 个服务，"
        f"{services.get('mcp_tool_count', 0)} 个工具"
    )
    print(f"- GPU 完整性：{report.get('gpu_integrity') or 'unknown'}")
    active_workers = sum(
        1 for item in (services.get("workers") or {}).values()
        if item.get("running")
    )
    print(f"- Worker：{active_workers}/4 运行")
    tunnel = report.get("tunnel") or {}
    if tunnel.get("enabled"):
        print(f"- 公网隧道：{tunnel.get('health_status')} {tunnel.get('url') or ''}".rstrip())
    jobs = report.get("jobs") or {}
    print(f"- 任务状态：{jobs.get('recent_status_counts') or {}}")
    overall = (report.get("tool_metrics") or {}).get("overall") or {}
    if overall:
        print(
            "- 近窗口工具："
            f"P50={overall.get('duration_ms_p50')}ms，"
            f"P95={overall.get('duration_ms_p95')}ms，"
            f"失败率={overall.get('failure_rate')}"
        )
    if report.get("issues"):
        print("问题：" + ", ".join(report["issues"]))
    if report.get("warnings"):
        print("提示：" + ", ".join(report["warnings"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-url", default="http://127.0.0.1:8090")
    parser.add_argument(
        "--public-url",
        default=f"http://127.0.0.1:{os.environ.get('MATERIAL_AGENT_PUBLIC_API_PORT', '8091')}",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(
            os.environ.get(
                "MATERIAL_AGENT_ENV_FILE",
                ROOT / "data/runtime/security.env",
            )
        ),
    )
    parser.add_argument("--since-hours", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    report = build_report(args)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
