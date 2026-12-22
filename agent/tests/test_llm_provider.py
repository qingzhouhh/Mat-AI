from __future__ import annotations

import pytest

from agent.llm_provider import QwenProvider, build_chat_provider


def test_qwen_provider_uses_llama_server_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MAT_AI_BASE_URL", raising=False)
    monkeypatch.delenv("MAT_AI_MODEL", raising=False)
    provider = build_chat_provider({
        "ollama": {
            "base_url": "http://127.0.0.1:8080",
            "model": "Qwen3-14B-Q4_K_M.gguf",
            "embed_model": "nomic-embed-text",
            "timeout": 120,
            "backend": "llama-server",
        }
    })
    assert isinstance(provider, QwenProvider)
    assert provider.provider_name == "qwen"
    assert provider.backend == "llama-server"
    assert provider.model == "Qwen3-14B-Q4_K_M.gguf"
    provider.close()


def test_unknown_provider_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported LLM backend"):
        build_chat_provider({
            "ollama": {
                "base_url": "http://127.0.0.1:8080",
                "model": "unknown",
                "backend": "magic",
            }
        })
