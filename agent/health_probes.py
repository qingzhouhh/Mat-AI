"""Live dependency probes for readiness reporting.

The helpers in this module only inspect liveness and configuration.  They do
not run heavy inference, allocate GPU memory or include secret values in their
responses, so they are safe to reuse from the API readiness layer.
"""
from __future__ import annotations

import json
import os
import socket
import stat
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx2


_GPU_PASSED = "passed"
_GPU_NEGATIVE_STATUSES = {"failed", "error", "allocation_failed"}
_GPU_STATUSES = {
    _GPU_PASSED,
    *_GPU_NEGATIVE_STATUSES,
    "not_checked",
    "stale",
    "unknown",
}


def resolve_runtime_path(root: str | Path, value: str | Path | None) -> Path | None:
    """Resolve a configured path relative to the project root."""
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    return Path(root).expanduser().resolve() / path


def _error_text(exc: BaseException, *, limit: int = 240) -> str:
    return f"{type(exc).__name__}: {str(exc)[:limit]}"


def _model_ids(payload: Any) -> list[str]:
    if not isinstance(payload, Mapping):
        return []
    raw = payload.get("data") or payload.get("models") or []
    if not isinstance(raw, list):
        return []
    output: list[str] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        name = item.get("id") or item.get("model") or item.get("name")
        if name:
            output.append(str(name))
    return output


def _model_matches(configured: str, available: list[str]) -> bool:
    if not configured:
        return bool(available)
    configured_name = Path(configured).name
    for item in available:
        item_name = Path(item).name
        if configured == item or configured_name == item_name:
            return True
        # Ollama tags such as qwen3:4b have an optional tag suffix.
        if configured.split(":", 1)[0] == item.split(":", 1)[0]:
            return True
    return False


def probe_chat_model(
    config: Mapping[str, Any],
    *,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Probe the configured chat backend without generating tokens."""
    ollama = config.get("ollama") if isinstance(config, Mapping) else {}
    if not isinstance(ollama, Mapping):
        ollama = {}
    base_url = str(
        os.environ.get("MAT_AI_BASE_URL") or ollama.get("base_url") or ""
    ).strip().rstrip("/")
    model = str(
        os.environ.get("MAT_AI_MODEL") or ollama.get("model") or ""
    ).strip()
    backend = str(ollama.get("backend") or "ollama").strip().lower()
    result: dict[str, Any] = {
        "ready": False,
        "backend": backend,
        "model": model,
        "url": base_url,
        "detail": None,
    }
    if not base_url:
        result["error"] = "missing_base_url"
        return result

    try:
        with httpx2.Client(timeout=httpx2.Timeout(timeout)) as client:
            if backend == "ollama":
                response = client.get(f"{base_url}/api/tags")
                if response.status_code != 200:
                    result["error"] = f"tags_http_{response.status_code}"
                    return result
                available = _model_ids(response.json())
                if not available:
                    result["error"] = "no_models"
                    return result
                matched = _model_matches(model, available)
                result["model_available"] = matched
                if not matched:
                    result["error"] = "configured_model_not_found"
                    result["detail"] = "api_tags_ok_but_model_missing"
                    return result
                result.update(ready=True, detail="api_tags_ok")
                return result

            health = client.get(f"{base_url}/health")
            if health.status_code != 200:
                result["error"] = f"health_http_{health.status_code}"
                return result
            health_payload: Any = {}
            try:
                health_payload = health.json()
            except Exception:
                health_payload = {}
            if isinstance(health_payload, Mapping):
                state = str(health_payload.get("status") or "").strip().lower()
                if state and state not in {"ok", "ready", "healthy"}:
                    result["error"] = f"health_status_{state}"
                    return result

            models_response = client.get(f"{base_url}/v1/models")
            if models_response.status_code != 200:
                result["error"] = f"models_http_{models_response.status_code}"
                return result
            available = _model_ids(models_response.json())
            if not available:
                result["error"] = "no_models"
                return result
            matched = _model_matches(model, available)
            result["model_available"] = matched
            if not matched:
                result["error"] = "configured_model_not_found"
                result["detail"] = "health_ok_but_model_missing"
                return result
            result.update(ready=True, detail="health_and_models_ok")
            return result
    except Exception as exc:
        result["error"] = _error_text(exc)
        return result


def probe_unix_socket_service(
    socket_path: str | Path | None,
    service: str,
    *,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Send the lightweight ``ping`` task to a persistent Unix-socket service."""
    path_text = str(socket_path or "")
    result: dict[str, Any] = {
        "ready": False,
        "service": service,
        "socket": path_text,
        "detail": None,
    }
    if not path_text:
        result["error"] = "missing_socket_path"
        return result
    path = Path(path_text)
    if not path.exists():
        result["error"] = "socket_missing"
        return result
    try:
        if not stat.S_ISSOCK(path.stat().st_mode):
            result["error"] = "not_a_socket"
            return result
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(timeout)
            client.connect(str(path))
            client.sendall(b'{"task":"ping"}\n')
            raw = b""
            while b"\n" not in raw and len(raw) < 8192:
                chunk = client.recv(4096)
                if not chunk:
                    break
                raw += chunk
        line = raw.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
        if not line:
            result["error"] = "empty_response"
            return result
        payload = json.loads(line)
        if not isinstance(payload, dict):
            result["error"] = "invalid_response"
            return result
        if payload.get("ok") is True and payload.get("ready") is True:
            result["ready"] = True
            result["detail"] = str(payload.get("service") or "ping_ok")
            return result
        result["error"] = str(payload.get("error_code") or "service_not_ready")
        detail = payload.get("error_detail")
        if detail:
            result["error_detail"] = str(detail)[:300]
    except Exception as exc:
        result["error"] = _error_text(exc)
    return result


def _read_linux_boot_id() -> str | None:
    """Return the current Linux boot id so stale reports survive reboots."""
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(
            encoding="utf-8"
        ).strip()
    except OSError:
        return None
    return value or None


def _normalized_gpu_status(value: Any, ok: Any) -> str:
    status = str(value or "").strip().lower()
    if status in _GPU_STATUSES:
        return status
    if ok is True:
        return _GPU_PASSED
    if ok is False:
        return "failed"
    return "unknown"


def write_gpu_integrity_report(
    path: str | Path,
    result: Mapping[str, Any],
    *,
    probe: str,
    device: str | None = None,
) -> dict[str, Any]:
    """Atomically persist a GPU integrity probe result for readiness probes.

    The report contains no credentials. The file is written as ``0600`` so it
    cannot be exposed by a permissive static server or shared host account.
    """
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_result = dict(result)
    status = _normalized_gpu_status(raw_result.get("status"), raw_result.get("ok"))
    payload: dict[str, Any] = {
        "schema_version": "materials-agent/gpu-integrity/v1",
        "status": status,
        "ok": (
            True
            if status == _GPU_PASSED
            else False
            if status in _GPU_NEGATIVE_STATUSES
            else None
        ),
        "probe": str(probe or "unknown")[:80],
        "device": str(device or raw_result.get("device") or "")[:120],
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "boot_id": _read_linux_boot_id(),
        "message": str(raw_result.get("message") or "")[:300] or None,
        "result": raw_result,
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
        os.replace(temporary_path, target)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return payload


def read_gpu_integrity_state(path: str | Path | None) -> dict[str, Any]:
    """Read the last GPU integrity gate result without running another probe."""
    source = str(path or "")
    result: dict[str, Any] = {
        "status": "not_checked",
        "ok": None,
        "source": source,
    }
    if not source:
        return result
    report_path = Path(source)
    if not report_path.is_file():
        return result
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        result.update(status="unknown", error=_error_text(exc))
        return result
    if not isinstance(payload, Mapping):
        result.update(status="unknown", error="invalid_report")
        return result
    original_status = _normalized_gpu_status(payload.get("status"), payload.get("ok"))
    status = original_status
    reported_boot_id = str(payload.get("boot_id") or "").strip()
    current_boot_id = _read_linux_boot_id()
    if reported_boot_id and current_boot_id and reported_boot_id != current_boot_id:
        status = "stale"
        result["stale_from_status"] = original_status
        result["reason"] = "boot_id_changed"
    result["status"] = status
    result["ok"] = (
        True
        if status == _GPU_PASSED
        else False
        if status in _GPU_NEGATIVE_STATUSES
        else None
    )
    if payload.get("probe"):
        result["probe"] = str(payload["probe"])[:80]
    if payload.get("device"):
        result["device"] = str(payload["device"])[:120]
    if payload.get("message"):
        result["message"] = str(payload["message"])[:300]
    if payload.get("checked_at"):
        result["checked_at"] = str(payload["checked_at"])[:80]
    return result
