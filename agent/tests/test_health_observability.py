from __future__ import annotations

import importlib.util
import json
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent import api
from agent import health_probes
from agent.health_probes import (
    probe_chat_model,
    probe_unix_socket_service,
    read_gpu_integrity_state,
    write_gpu_integrity_report,
)


ROOT = Path(__file__).resolve().parents[2]


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    responses: dict[str, _FakeResponse] = {}
    requested_urls: list[str] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def get(self, url: str) -> _FakeResponse:
        self.requested_urls.append(url)
        return self.responses[url]


def _load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probe_chat_model_checks_llama_health_and_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeClient.responses = {
        "http://model.test/health": _FakeResponse(200, {"status": "ok"}),
        "http://model.test/v1/models": _FakeResponse(200, {
            "data": [{"id": "Qwen3-14B-Q4_K_M.gguf"}],
        }),
    }
    _FakeClient.requested_urls = []
    monkeypatch.setattr(health_probes.httpx2, "Client", _FakeClient)
    monkeypatch.delenv("MAT_AI_BASE_URL", raising=False)
    monkeypatch.delenv("MAT_AI_MODEL", raising=False)

    result = probe_chat_model({
        "ollama": {
            "base_url": "http://model.test",
            "model": "Qwen3-14B-Q4_K_M.gguf",
            "backend": "llama-server",
        },
    })

    assert result["ready"] is True
    assert result["model_available"] is True
    assert result["detail"] == "health_and_models_ok"
    assert _FakeClient.requested_urls == [
        "http://model.test/health",
        "http://model.test/v1/models",
    ]


def test_probe_chat_model_reports_wrong_or_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeClient.responses = {
        "http://model.test/health": _FakeResponse(200, {"status": "ok"}),
        "http://model.test/v1/models": _FakeResponse(200, {
            "data": [{"id": "different-model"}],
        }),
    }
    monkeypatch.setattr(health_probes.httpx2, "Client", _FakeClient)
    monkeypatch.delenv("MAT_AI_BASE_URL", raising=False)
    monkeypatch.delenv("MAT_AI_MODEL", raising=False)

    result = probe_chat_model({
        "ollama": {
            "base_url": "http://model.test",
            "model": "Qwen3-14B-Q4_K_M.gguf",
            "backend": "llama-server",
        },
    })

    assert result["ready"] is False
    assert result["error"] == "configured_model_not_found"


def test_probe_unix_socket_service_sends_ping(tmp_path: Path) -> None:
    socket_path = tmp_path / "service.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)
    server.settimeout(3)
    observed: dict[str, object] = {}

    def serve() -> None:
        connection, _ = server.accept()
        with connection:
            raw = b""
            while b"\n" not in raw:
                chunk = connection.recv(1024)
                if not chunk:
                    break
                raw += chunk
            observed["request"] = json.loads(raw.decode("utf-8"))
            connection.sendall(
                b'{"ok":true,"ready":true,"service":"dummy-service"}\n'
            )

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        result = probe_unix_socket_service(socket_path, "dummy-service")
    finally:
        thread.join(timeout=3)
        server.close()

    assert result["ready"] is True
    assert result["detail"] == "dummy-service"
    assert observed["request"] == {"task": "ping"}


def test_probe_unix_socket_service_reports_missing_socket(tmp_path: Path) -> None:
    result = probe_unix_socket_service(
        tmp_path / "missing.sock",
        "dummy-service",
    )
    assert result["ready"] is False
    assert result["error"] == "socket_missing"


def test_ocr_and_plottracer_ping_handlers(tmp_path: Path) -> None:
    ocr_module = _load_script("ocr_calibration_service_test", "scripts/ocr_calibration_service.py")
    plottracer_module = _load_script("plottracer_service_test", "scripts/plottracer_service.py")

    ocr = object.__new__(ocr_module.OCRCalibrationService)
    ocr.started_at = 123.0
    # The service only needs `started_at` for the ping branch.
    ocr.args = None
    ocr_result = ocr.handle({"task": "ping", "request_id": "ocr-1"})
    assert ocr_result["ready"] is True
    assert ocr_result["service"] == "ocr-paddle"
    assert ocr_result["request_id"] == "ocr-1"

    plottracer = object.__new__(plottracer_module.PlottracerRuntime)
    plottracer_result = plottracer.handle({"task": "ping", "request_id": "plot-1"})
    assert plottracer_result["ready"] is True
    assert plottracer_result["service"] == "plottracer"
    assert plottracer_result["request_id"] == "plot-1"


def test_read_gpu_integrity_state(tmp_path: Path) -> None:
    report = tmp_path / "gpu_integrity.json"
    report.write_text(
        json.dumps({"status": "failed", "message": "mismatch"}),
        encoding="utf-8",
    )
    state = read_gpu_integrity_state(report)
    assert state["status"] == "failed"
    assert state["ok"] is False
    assert state["message"] == "mismatch"

    missing = read_gpu_integrity_state(tmp_path / "missing.json")
    assert missing["status"] == "not_checked"
    assert missing["ok"] is None


def test_gpu_integrity_report_is_private_and_expires_after_reboot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = tmp_path / "runtime" / "gpu_integrity.json"
    monkeypatch.setattr(health_probes, "_read_linux_boot_id", lambda: "boot-a")

    payload = write_gpu_integrity_report(
        report,
        {"ok": True, "status": "passed", "size_mib": 256},
        probe="quick_vram_roundtrip",
        device="cuda:0",
    )
    assert payload["status"] == "passed"
    assert report.stat().st_mode & 0o077 == 0

    current = read_gpu_integrity_state(report)
    assert current["status"] == "passed"
    assert current["ok"] is True
    assert current["probe"] == "quick_vram_roundtrip"

    monkeypatch.setattr(health_probes, "_read_linux_boot_id", lambda: "boot-b")
    stale = read_gpu_integrity_state(report)
    assert stale["status"] == "stale"
    assert stale["ok"] is None
    assert stale["reason"] == "boot_id_changed"
    assert stale["stale_from_status"] == "passed"


def test_gpu_integrity_error_is_not_reported_as_passed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = tmp_path / "gpu_integrity.json"
    monkeypatch.setattr(health_probes, "_read_linux_boot_id", lambda: "boot-a")

    write_gpu_integrity_report(
        report,
        {"ok": False, "status": "allocation_failed", "message": "out of memory"},
        probe="full_vram_roundtrip",
    )
    state = read_gpu_integrity_state(report)
    assert state["status"] == "allocation_failed"
    assert state["ok"] is False
    assert state["message"] == "out of memory"


def test_ready_public_is_minimal_and_diagnostics_require_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detailed = {
        "ready": True,
        "core_ready": True,
        "capabilities": {
            "chat": "ok",
            "ocr": "ok",
            "plottracer": "ok",
            "vision": "ok",
            "mcp": "ok",
        },
        "checks": {"mcp_servers": True, "chat_model": True},
        "mcp_servers": {
            "materials-calc": {
                "ready": True,
                "tools": 13,
                "url": "http://127.0.0.1:8103/mcp",
            },
        },
        "chat_model": {"ready": True, "url": "http://127.0.0.1:8080"},
        "ocr_service": {"ready": True, "socket": "/tmp/ocr.sock"},
        "plottracer_service": {"ready": True, "socket": "/tmp/plottracer.sock"},
        "gpu_integrity": {"status": "not_checked", "ok": None},
        "generated_at": "2026-12-22T00:00:00+00:00",
    }

    async def fake_report() -> dict:
        return detailed

    monkeypatch.setattr(api, "_build_readiness_report", fake_report)
    monkeypatch.delenv("MATERIAL_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("MATERIAL_AGENT_API_KEYS_JSON", raising=False)
    monkeypatch.setenv("MATERIAL_AGENT_REQUIRE_AUTH", "true")

    client = TestClient(api.app)
    public = client.get("/ready")
    assert public.status_code == 200
    public_payload = public.json()
    assert set(public_payload) == {
        "ready",
        "core_ready",
        "capabilities",
        "gpu_integrity",
    }
    serialized = json.dumps(public_payload)
    assert "mcp_servers" not in serialized
    assert "8103" not in serialized
    assert "http://" not in serialized

    assert client.get("/v1/diagnostics/readiness").status_code == 401

    monkeypatch.setenv("MATERIAL_AGENT_API_KEY", "health-unit-key")
    diagnostics = client.get(
        "/v1/diagnostics/readiness",
        headers={"X-API-Key": "health-unit-key"},
    )
    assert diagnostics.status_code == 200
    assert diagnostics.json()["checks"]["mcp_servers"] is True
    assert diagnostics.json()["mcp_servers"]["materials-calc"]["tools"] == 13


def test_ready_reports_partial_core_state_without_false_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_report() -> dict:
        return {
            "ready": False,
            "core_ready": True,
            "capabilities": {
                "chat": "unavailable",
                "ocr": "ok",
                "plottracer": "ok",
                "vision": "ok",
                "mcp": "ok",
            },
            "checks": {},
            "mcp_servers": {},
            "chat_model": {"ready": False},
            "ocr_service": {"ready": True},
            "plottracer_service": {"ready": True},
            "gpu_integrity": {"status": "not_checked", "ok": None},
            "generated_at": "2026-12-22T00:00:00+00:00",
        }

    monkeypatch.setattr(api, "_build_readiness_report", fake_report)
    payload = TestClient(api.app).get("/ready").json()
    assert payload["ready"] is False
    assert payload["core_ready"] is True
    assert payload["capabilities"]["chat"] == "unavailable"


def test_browser_status_uses_minimal_capability_contract() -> None:
    studio = (ROOT / "web" / "studio.html").read_text(encoding="utf-8")
    chat = (ROOT / "web" / "chat.html").read_text(encoding="utf-8")
    assert "ready.capabilities" in studio
    assert "ready.capabilities" in chat
    assert "ready.mcp_servers" not in studio
    assert "ready.mcp_servers" not in chat
    assert "GPU完整性" in chat
    assert "GPU:" in studio
