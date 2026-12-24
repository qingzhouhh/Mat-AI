from __future__ import annotations

from pathlib import Path

from scripts import demo_cli


def test_demo_cli_loads_runtime_env_without_overriding_shell(
    tmp_path: Path,
    monkeypatch,
) -> None:
    env_file = tmp_path / "security.env"
    env_file.write_text(
        "MATERIALS_PROJECT_API_KEY=test-runtime-file\n"
        "MATERIAL_AGENT_API_KEY=from-runtime-file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MATERIAL_AGENT_ENV_FILE", str(env_file))
    monkeypatch.delenv("MATERIALS_PROJECT_API_KEY", raising=False)
    monkeypatch.setenv("MATERIAL_AGENT_API_KEY", "from-shell")

    demo_cli.load_runtime_environment()

    assert demo_cli.os.environ["MATERIALS_PROJECT_API_KEY"] == "test-runtime-file"
    assert demo_cli.os.environ["MATERIAL_AGENT_API_KEY"] == "from-shell"


def test_demo_cli_tolerates_missing_runtime_env(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("MATERIALS_PROJECT_API_KEY", raising=False)

    demo_cli.load_runtime_environment()

    assert "MATERIALS_PROJECT_API_KEY" not in demo_cli.os.environ
