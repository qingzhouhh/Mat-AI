from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent import api
from scripts.init_api_key import main as init_api_key
from scripts.run_public_api import load_env_file, public_env_is_valid


def test_public_env_parser_preserves_json_and_rejects_missing_key(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "security.env"
    env_file.write_text(
        "\n".join([
            "# comment",
            "MATERIALS_PROJECT_API_KEY=project-secret",
            "MATERIAL_AGENT_API_KEYS_JSON='{"
            "\"hello-token\":{\"user\":\"alice\",\"role\":\"user\"}}'",
            "MATERIAL_AGENT_REQUIRE_AUTH=true",
        ]),
        encoding="utf-8",
    )
    loaded = load_env_file(env_file)

    assert loaded["MATERIALS_PROJECT_API_KEY"] == "project-secret"
    assert public_env_is_valid(loaded) is True
    assert public_env_is_valid({"MATERIAL_AGENT_API_KEYS_JSON": "{}"}) is False
    assert public_env_is_valid({"MATERIAL_AGENT_API_KEYS_JSON": "bad"}) is False
    assert public_env_is_valid({}) is False


def test_init_api_key_preserves_existing_secrets_and_never_prints_token(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env_file = tmp_path / "security.env"
    env_file.write_text(
        "MATERIALS_PROJECT_API_KEY=keep-this-value\n",
        encoding="utf-8",
    )

    assert init_api_key(["--env-file", str(env_file)]) == 0
    output = capsys.readouterr().out
    loaded = load_env_file(env_file)

    assert loaded["MATERIALS_PROJECT_API_KEY"] == "keep-this-value"
    assert public_env_is_valid(loaded) is True
    assert len(loaded["MATERIAL_AGENT_API_KEY"]) >= 32
    assert loaded["MATERIAL_AGENT_REQUIRE_AUTH"] == "true"
    assert loaded["MATERIAL_AGENT_API_KEY"] not in output
    assert "secret_value=not_printed" in output
    assert os.stat(env_file).st_mode & 0o777 == 0o600


def test_init_api_key_is_idempotent_without_force(tmp_path: Path) -> None:
    env_file = tmp_path / "security.env"
    assert init_api_key(["--env-file", str(env_file)]) == 0
    first = load_env_file(env_file)["MATERIAL_AGENT_API_KEY"]
    assert init_api_key(["--env-file", str(env_file)]) == 0
    second = load_env_file(env_file)["MATERIAL_AGENT_API_KEY"]

    assert second == first


def test_studio_and_chat_load_fragment_access_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[2]
    studio = (root / "web" / "studio.html").read_text(encoding="utf-8")
    chat = (root / "web" / "chat.html").read_text(encoding="utf-8")
    script = (
        root / "web" / "assets" / "mat-ai-access-bootstrap.js"
    ).read_text(encoding="utf-8")

    marker = '<script src="/assets/mat-ai-access-bootstrap.js"></script>'
    assert marker in studio
    assert marker in chat
    assert "window.location.hash" in script
    assert '#access_token=' in script
    assert 'localStorage.setItem("materialsAgentStudioApiKey", token)' in script
    assert 'localStorage.setItem("materialsChatApiKey", token)' in script
    assert "window.history.replaceState" in script

    monkeypatch.setenv("MATERIAL_AGENT_REQUIRE_AUTH", "true")
    monkeypatch.delenv("MATERIAL_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("MATERIAL_AGENT_API_KEYS_JSON", raising=False)
    with TestClient(api.app) as client:
        response = client.get("/assets/mat-ai-access-bootstrap.js")
        job_stream = client.get("/assets/mat-ai-job-stream.js")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/javascript")
    assert '#access_token=' in response.text
    assert job_stream.status_code == 200
    assert "MatAIJobStream" in job_stream.text


