from __future__ import annotations

import argparse
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from agent import api
from agent.runtime_contract import (
    AGENT_AUTH_ENV_KEYS,
    RUNTIME_CONTRACT_SCHEMA,
    build_runtime_fingerprints,
    prepare_runtime_environment,
    runtime_profile,
)
from scripts import check_api_consistency
from scripts.run_api import build_process_environment


def _clear_runtime_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MATERIAL_AGENT_RUNTIME_PROFILE", raising=False)
    monkeypatch.delenv("MATERIAL_AGENT_DEPLOYMENT_MODE", raising=False)
    monkeypatch.delenv("MATERIAL_AGENT_REQUIRE_AUTH", raising=False)
    for key in AGENT_AUTH_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_runtime_profile_is_explicit_and_has_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv("MATERIAL_AGENT_REQUIRE_AUTH", "true")
    monkeypatch.setenv("MATERIAL_AGENT_API_KEY", "legacy-token")
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")

    assert runtime_profile() == "local"

    monkeypatch.delenv("MATERIAL_AGENT_RUNTIME_PROFILE")
    assert runtime_profile() == "public"
    monkeypatch.delenv("MATERIAL_AGENT_REQUIRE_AUTH")
    monkeypatch.delenv("MATERIAL_AGENT_API_KEY")
    assert runtime_profile() == "local"


def test_prepare_runtime_environment_isolates_only_agent_auth() -> None:
    base = {
        "MATERIALS_PROJECT_API_KEY": "external-project-key",
        "MATERIAL_AGENT_API_KEY": "agent-secret",
        "MATERIAL_AGENT_REQUIRE_AUTH": "true",
    }

    local = prepare_runtime_environment("local", base=base)
    assert local["MATERIALS_PROJECT_API_KEY"] == "external-project-key"
    assert local["MATERIAL_AGENT_RUNTIME_PROFILE"] == "local"
    assert local["MATERIAL_AGENT_DEPLOYMENT_MODE"] == "local"
    for key in AGENT_AUTH_ENV_KEYS:
        assert key not in local

    public = prepare_runtime_environment(
        "public",
        base={},
        loaded={"MATERIAL_AGENT_API_KEY": "public-secret"},
    )
    assert public["MATERIAL_AGENT_API_KEY"] == "public-secret"
    assert public["MATERIAL_AGENT_REQUIRE_AUTH"] == "true"
    assert public["MATERIAL_AGENT_RUNTIME_PROFILE"] == "public"
    assert public["MATERIAL_AGENT_DEPLOYMENT_MODE"] == "api"

    with pytest.raises(ValueError, match="requires"):
        prepare_runtime_environment("public", base={}, loaded={})


def test_runtime_launcher_validates_profile_without_echoing_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_environment(monkeypatch)
    env_file = tmp_path / "security.env"
    env_file.write_text(
        "MATERIAL_AGENT_API_KEY='do-not-print-this-value'\n",
        encoding="utf-8",
    )

    public_args = argparse.Namespace(
        profile="public",
        env_file=str(env_file),
        require_env_file=True,
    )
    public = build_process_environment(public_args)
    assert public["MATERIAL_AGENT_RUNTIME_PROFILE"] == "public"
    assert public["MATERIAL_AGENT_API_KEY"] == "do-not-print-this-value"

    local_args = argparse.Namespace(
        profile="local",
        env_file=str(env_file),
        require_env_file=True,
    )
    local = build_process_environment(local_args)
    assert "MATERIAL_AGENT_API_KEY" not in local


def test_runtime_fingerprints_track_served_code_and_config_only(
    tmp_path: Path,
) -> None:
    (tmp_path / "agent" / "tests").mkdir(parents=True)
    (tmp_path / "agent" / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "agent" / "tests" / "test_runtime.py").write_text(
        "VALUE = 1\n",
        encoding="utf-8",
    )
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "studio.html").write_text("<main>one</main>", encoding="utf-8")
    (tmp_path / "deploy").mkdir()
    (tmp_path / "deploy" / "mcp_registry.json").write_text("{}", encoding="utf-8")
    (tmp_path / "config.json").write_text('{"value": 1}', encoding="utf-8")

    baseline = build_runtime_fingerprints(tmp_path)

    (tmp_path / "agent" / "tests" / "test_runtime.py").write_text(
        "VALUE = 2\n",
        encoding="utf-8",
    )
    assert build_runtime_fingerprints(tmp_path) == baseline

    checkpoints = tmp_path / "agent" / ".ipynb_checkpoints"
    checkpoints.mkdir()
    (checkpoints / "runtime-checkpoint.py").write_text(
        "VALUE = 99\n",
        encoding="utf-8",
    )
    assert build_runtime_fingerprints(tmp_path) == baseline

    (tmp_path / "web" / "studio.html").write_text("<main>two</main>", encoding="utf-8")
    changed_code = build_runtime_fingerprints(tmp_path)
    assert changed_code["source_fingerprint"] != baseline["source_fingerprint"]
    assert (
        changed_code["configuration_fingerprint"]
        == baseline["configuration_fingerprint"]
    )

    (tmp_path / "config.json").write_text('{"value": 2}', encoding="utf-8")
    changed_config = build_runtime_fingerprints(tmp_path)
    assert (
        changed_config["configuration_fingerprint"]
        != changed_code["configuration_fingerprint"]
    )


def test_version_exposes_stable_contract_across_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")
    client = TestClient(api.app)

    local = client.get("/version")
    assert local.status_code == 200
    local_contract = local.json()["runtime_contract"]
    assert local_contract["schema_version"] == RUNTIME_CONTRACT_SCHEMA
    assert local_contract["profile"] == "local"
    assert local_contract["auth_required"] is False

    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "public")
    monkeypatch.setenv("MATERIAL_AGENT_API_KEY", "profile-unit-key")
    public = client.get("/version")
    assert public.status_code == 200
    public_contract = public.json()["runtime_contract"]
    assert public_contract["profile"] == "public"
    assert public_contract["auth_required"] is True

    for key in (
        "service_version",
        "source_fingerprint",
        "configuration_fingerprint",
        "openapi_fingerprint",
    ):
        assert public_contract[key] == local_contract[key]


def test_route_contract_and_error_envelope_match_across_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_runtime_environment(monkeypatch)
    client = TestClient(api.app)
    local_openapi = client.get("/openapi.json")
    local_error = client.post(
        "/v1/chat",
        json={"message": {}, "answer_mode": "auto"},
    )

    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "public")
    monkeypatch.setenv("MATERIAL_AGENT_API_KEY", "contract-unit-key")
    headers = {"X-API-Key": "contract-unit-key"}
    public_openapi = client.get("/openapi.json", headers=headers)
    public_error = client.post(
        "/v1/chat",
        headers=headers,
        json={"message": {}, "answer_mode": "auto"},
    )

    assert local_openapi.status_code == public_openapi.status_code == 200
    assert local_openapi.json() == public_openapi.json()
    assert local_error.status_code == public_error.status_code == 422
    local_payload = local_error.json()
    public_payload = public_error.json()
    local_payload.pop("request_id", None)
    public_payload.pop("request_id", None)
    assert local_payload == public_payload
    assert client.get("/v1/xrd/phases").status_code == 401
    assert client.get("/v1/xrd/phases", headers=headers).status_code == 200


def test_consistency_checker_detects_contract_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / "security.env"
    env_file.write_text(
        "MATERIAL_AGENT_API_KEY=consistency-unit-key\n",
        encoding="utf-8",
    )
    common_runtime = {
        "schema_version": RUNTIME_CONTRACT_SCHEMA,
        "profile_schema_version": "materials-agent/runtime-profile/v1",
        "service_version": "0.1.0",
        "source_fingerprint": "a" * 64,
        "configuration_fingerprint": "b" * 64,
        "openapi_fingerprint": "c" * 64,
    }

    def response_for(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/ready":
            return httpx.Response(
                200,
                json={
                    "ready": True,
                    "core_ready": True,
                    "capabilities": {"chat": "ok"},
                    "gpu_integrity": "passed",
                },
            )
        if path == "/version":
            runtime = dict(common_runtime)
            runtime["profile"] = "local" if request.url.port == 8090 else "public"
            return httpx.Response(200, json={"agent_api": "0.1.0", "runtime_contract": runtime})
        if path == "/openapi.json":
            payload = {"openapi": "3.1.0", "paths": {"/health": {}}}
            if request.url.port == 8091:
                payload["paths"]["/drift"] = {}
            return httpx.Response(200, json=payload)
        if path in check_api_consistency.STATIC_PATHS:
            return httpx.Response(200, content=b"same-static-content")
        if path == "/v1/xrd/phases":
            return httpx.Response(200, json={"default_source": "local"})
        if path == "/v1/chat":
            return httpx.Response(
                422,
                json={
                    "detail": "请求参数校验失败",
                    "error_code": "request_validation_failed",
                    "retryable": False,
                    "request_id": f"req-{request.url.port}",
                },
            )
        return httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout: real_client(
            transport=httpx.MockTransport(response_for),
            timeout=timeout,
        ),
    )

    report = check_api_consistency.check_consistency(
        local_url="http://127.0.0.1:8090",
        public_url="http://127.0.0.1:8091",
        env_file=env_file,
        timeout=2.0,
        expected_fingerprints={
            "source_fingerprint": "a" * 64,
            "configuration_fingerprint": "b" * 64,
        },
    )
    assert report["ok"] is False
    assert report["mismatch_count"] == 1
    assert report["mismatches"] == ["/openapi.json: route contract differs"]

    stale = check_api_consistency.check_consistency(
        local_url="http://127.0.0.1:8090",
        public_url="http://127.0.0.1:8091",
        env_file=env_file,
        timeout=2.0,
        expected_fingerprints={
            "source_fingerprint": "d" * 64,
            "configuration_fingerprint": "b" * 64,
        },
    )
    assert any("source_fingerprint is stale" in item for item in stale["mismatches"])
