from __future__ import annotations

import importlib.util
from pathlib import Path

from agent.secret_safety import scan_text_for_secrets


ROOT = Path(__file__).resolve().parents[2]


def _load_release_check():
    spec = importlib.util.spec_from_file_location(
        "release_security_check",
        ROOT / "scripts" / "release_security_check.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_security_baseline_files_exist() -> None:
    for relative in (
        "LICENSE",
        "AGENTS.md",
        "SKILLS.md",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "THIRD_PARTY_NOTICES.md",
        "docs/README.md",
        ".github/workflows/ci.yml",
        "deploy/security.env.example",
    ):
        assert (ROOT / relative).is_file(), relative


def test_release_security_forbidden_path_rules() -> None:
    module = _load_release_check()
    assert module._is_forbidden("config.json") is True
    assert module._is_forbidden("his.md") is True
    assert module._is_forbidden("data/runtime/security.env") is True
    assert module._is_forbidden("models/model.gguf") is True
    assert module._is_forbidden("models/model.onnx") is True
    assert module._is_forbidden("models/weights.bin") is True
    assert module._is_forbidden("matcurvs_repo/upstream/file.py") is True
    assert module._is_forbidden("training_runs/run/checkpoint.pt") is True
    assert module._is_forbidden(".env.local") is True
    assert module._is_forbidden(".codex/config.toml") is True
    assert module._is_forbidden("agent/api.py") is False
    assert module._is_forbidden("deploy/security.env.example") is False


def test_secret_scanner_ignores_documentation_placeholders() -> None:
    text = "\n".join([
        'POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-local-development-only}',
        'X-API-Key: YOUR_KEY',
        'print(f"api_key=already_configured env_file={env_path}")',
        'API_KEY = os.getenv("MP_API_KEY")',
        'API_KEY = os.environ.get("MP_API_KEY")',
        'API_KEY = os.environ["MP_API_KEY"]',
    ])
    assert scan_text_for_secrets(text) == []


def test_release_check_detects_materials_project_key_assignment() -> None:
    module = _load_release_check()
    fake_value = "A" * 32
    text = f'mp_api_key = "{fake_value}"'
    assert any(pattern.search(text) for _, pattern in module.SECRET_PATTERNS)


def test_ci_runs_security_baseline_and_contract_tests() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert "scripts/release_security_check.py" in workflow
    assert "scripts/scan_secrets.py" in workflow
    assert "pytest -q --tb=short agent/tests" in workflow
