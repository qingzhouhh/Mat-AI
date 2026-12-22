"""LLM provider boundary used by the Agent orchestration layer."""
# ##20261214 qing.zhou [PROJECT-ONLY]
# Agent 只依赖 ChatProvider，不直接依赖 Ollama 或 llama.cpp 的调用细节。
from __future__ import annotations

from typing import Any, Protocol

from agent.ollama import OllamaClient


class ChatProvider(Protocol):
    model: str
    backend: str

    def chat(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> str: ...

    def is_ready(self) -> bool: ...

    def close(self) -> None: ...


class QwenProvider(OllamaClient):
    """Qwen served by llama.cpp OpenAI-compatible or Ollama API."""

    provider_name = "qwen"


def build_chat_provider(config: dict[str, Any]) -> ChatProvider:
    """Build the configured provider from the existing config shape."""
    llm = config.get("ollama") or {}
    backend = str(llm.get("backend") or "llama-server")
    if backend == "llama-server":
        return QwenProvider(
            base_url=str(llm["base_url"]),
            model=str(llm["model"]),
            embed_model=str(llm.get("embed_model") or ""),
            timeout=int(llm.get("timeout", 300)),
            backend=backend,
        )
    if backend == "ollama":
        return QwenProvider(
            base_url=str(llm["base_url"]),
            model=str(llm["model"]),
            embed_model=str(llm.get("embed_model") or ""),
            timeout=int(llm.get("timeout", 300)),
            backend=backend,
        )
    raise ValueError(f"unsupported LLM backend: {backend}")
