"""本地 LLM 客户端 —— 支持双后端：

1. Ollama 原生 API（/api/chat, /api/embed）
2. llama-server OpenAI 兼容 API（/v1/chat/completions, /v1/embeddings）

通过 config.json 的 ollama.backend 切换："ollama" | "llama-server"
所有调用都指向 127.0.0.1，数据不出本机。
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from typing import Any, Mapping

import httpx


class _VisibleAnswerFilter:
    """Incrementally remove Qwen think blocks before forwarding text to users."""

    _OPEN = "<" + "think" + ">"
    _CLOSE = "</" + "think" + ">"

    def __init__(self) -> None:
        self._buffer = ""
        self._in_think = False

    @staticmethod
    def _partial_marker_suffix(text: str, marker: str) -> str:
        max_size = min(len(text), len(marker) - 1)
        for size in range(max_size, 0, -1):
            if marker.startswith(text[-size:]):
                return text[-size:]
        return ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        visible: list[str] = []
        while self._buffer:
            if self._in_think:
                close = self._buffer.find(self._CLOSE)
                if close < 0:
                    self._buffer = self._buffer[
                        -min(len(self._buffer), len(self._CLOSE) - 1) :
                    ]
                    break
                self._buffer = self._buffer[close + len(self._CLOSE) :]
                self._in_think = False
                continue

            opening = self._buffer.find(self._OPEN)
            if opening >= 0:
                visible.append(self._buffer[:opening])
                self._buffer = self._buffer[opening + len(self._OPEN) :]
                self._in_think = True
                continue

            suffix = self._partial_marker_suffix(self._buffer, self._OPEN)
            if suffix:
                visible.append(self._buffer[: -len(suffix)])
                self._buffer = suffix
            else:
                visible.append(self._buffer)
                self._buffer = ""
            break
        return "".join(visible)

    def finish(self) -> str:
        if self._in_think:
            self._buffer = ""
            return ""
        tail = self._buffer
        self._buffer = ""
        return tail


def hashing_embed(text: str, dim: int = 256) -> list[float]:
    """确定性的本地文本向量（字符 uni+bigram hashing trick）。

    不依赖任何 embedding 模型，零显存/内存开销，适合 8GB 机器。
    同一文本永远得到同一向量，build_index 与检索端各自独立计算即可对齐。
    """
    vec = [0.0] * dim
    chars = re.sub(r"\s+", "", text.lower())
    feats = list(chars) + [chars[i : i + 2] for i in range(len(chars) - 1)]
    for feat in feats:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h, "big") % dim
        vec[idx] += 1.0 if (h[0] & 1) else -1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm else vec


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3:4b",
        embed_model: str = "nomic-embed-text",
        timeout: int = 300,
        backend: str = "ollama",
    ) -> None:
        # 环境变量覆盖（方案C：本地 demo 与云端开发共用一套代码，只切地址）
        #   MAT_AI_BASE_URL  指向云端 SSH 隧道端口，如 http://127.0.0.1:8081
        #   MAT_AI_MODEL     云端模型名（llama.cpp 忽略此字段，仅作审计记录）
        #   MAT_AI_TIMEOUT   单次请求超时秒数
        # 不设这些变量时行为与原来完全一致——本地 4B demo 不受影响。
        import os

        self.base_url = os.environ.get("MAT_AI_BASE_URL", base_url).rstrip("/")
        self.model = os.environ.get("MAT_AI_MODEL", model)
        self.timeout = int(os.environ.get("MAT_AI_TIMEOUT", timeout))
        self.embed_model = embed_model
        self.backend = backend
        self._client = httpx.Client(timeout=httpx.Timeout(self.timeout))
        self._metadata_lock = threading.Lock()
        self._last_call_metadata: dict[str, Any] | None = None
        self._last_usage: dict[str, Any] | None = None
        self._last_usage_source: str | None = None
        self._last_fallback_ratio: float = 1.0

    def _reset_call_tracking(self) -> None:
        self._last_usage = None
        self._last_usage_source = None
        self._last_fallback_ratio = 1.0

    @staticmethod
    def _nonnegative_int(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if number >= 0 else None

    def _capture_usage(self, payload: Any) -> None:
        """Capture provider-reported usage only; never estimate token counts."""
        if not isinstance(payload, Mapping):
            return
        usage = payload.get("usage")
        if isinstance(usage, Mapping):
            input_tokens = self._nonnegative_int(
                usage.get("prompt_tokens", usage.get("input_tokens"))
            )
            output_tokens = self._nonnegative_int(
                usage.get("completion_tokens", usage.get("output_tokens"))
            )
            total_tokens = self._nonnegative_int(usage.get("total_tokens"))
            if input_tokens is not None or output_tokens is not None:
                if (
                    total_tokens is None
                    and input_tokens is not None
                    and output_tokens is not None
                ):
                    total_tokens = input_tokens + output_tokens
                self._last_usage = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "estimated": False,
                }
                self._last_usage_source = "provider_usage"
                return
        timings = payload.get("timings")
        if isinstance(timings, Mapping):
            input_tokens = self._nonnegative_int(timings.get("prompt_n"))
            output_tokens = self._nonnegative_int(timings.get("predicted_n"))
            if input_tokens is not None or output_tokens is not None:
                total_tokens = (
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                )
                self._last_usage = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "estimated": False,
                }
                self._last_usage_source = "llama_cpp_timings"
                return
        if "prompt_eval_count" in payload or "eval_count" in payload:
            input_tokens = self._nonnegative_int(payload.get("prompt_eval_count"))
            output_tokens = self._nonnegative_int(payload.get("eval_count"))
            if input_tokens is not None or output_tokens is not None:
                total_tokens = (
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                )
                self._last_usage = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "estimated": False,
                }
                self._last_usage_source = "ollama_usage"

    def _publish_call_metadata(
        self,
        *,
        latency_ms: float,
        stream: bool,
        status: str,
        error_type: str | None = None,
    ) -> None:
        metadata: dict[str, Any] = {
            "schema_version": "materials-agent/llm-call/v1",
            "provider": "qwen",
            "backend": self.backend,
            "model": self.model,
            "status": status,
            "latency_ms": round(max(0.0, float(latency_ms)), 3),
            "stream": bool(stream),
            "fallback_ratio": float(self._last_fallback_ratio),
            "usage": copy.deepcopy(self._last_usage),
            "usage_source": self._last_usage_source or "unavailable",
            "usage_estimated": False,
        }
        if error_type:
            metadata["error_type"] = error_type
        with self._metadata_lock:
            self._last_call_metadata = metadata

    def consume_last_call_metadata(self) -> dict[str, Any] | None:
        """Return and clear metadata for the most recently completed call."""
        with self._metadata_lock:
            metadata = self._last_call_metadata
            self._last_call_metadata = None
        return copy.deepcopy(metadata) if metadata is not None else None

    # ---------- 健康检查 ----------
    def is_ready(self) -> bool:
        path = "/api/tags" if self.backend == "ollama" else "/health"
        try:
            r = self._client.get(f"{self.base_url}{path}")
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        if self.backend == "ollama":
            try:
                r = self._client.get(f"{self.base_url}/api/tags")
                r.raise_for_status()
                return [m.get("name", "") for m in r.json().get("models", [])]
            except Exception:
                return []
        return [self.model]

    # ---------- 对话 ----------
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        json_mode: bool = False,
        think: bool = False,
        max_tokens: int = 256,
    ) -> str:
        # Qwen3 是混合思考模型：不关闭思考时，<think> 会吃掉大部分 max_tokens，
        # 导致 Agent 的规划/回答步骤拿到空答案。/no_think 是 Qwen3 官方开关，
        # 在 llama.cpp 上实测把 38s/轮降到 6s/轮且答案完整。
        # 用模型名识别（含 qwen3）而非全局注入，避免影响其他模型。
        started = time.monotonic()
        self._reset_call_tracking()
        try:
            if not think and "qwen3" in self.model.lower():
                messages = self._inject_no_think(messages)
            if self.backend == "ollama":
                content = self._chat_ollama(messages, temperature, json_mode, think, max_tokens)
            else:
                content = self._chat_openai(messages, temperature, json_mode, max_tokens)
        except Exception as exc:
            self._publish_call_metadata(
                latency_ms=(time.monotonic() - started) * 1000.0,
                stream=False,
                status="error",
                error_type=type(exc).__name__,
            )
            raise
        self._publish_call_metadata(
            latency_ms=(time.monotonic() - started) * 1000.0,
            stream=False,
            status="ok",
        )
        return self._strip_think(content)

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        on_delta: Callable[[str], None],
        temperature: float = 0.2,
        json_mode: bool = False,
        think: bool = False,
        max_tokens: int = 256,
    ) -> str:
        """Stream visible answer text while preserving the non-streaming API.

        JSON planning is intentionally not streamed.  The callback receives
        only user-visible content: Qwen ``think`` blocks are filtered across
        chunk boundaries, even when a tag is split between network packets.
        """
        if json_mode:
            content = self.chat(
                messages,
                temperature=temperature,
                json_mode=True,
                think=think,
                max_tokens=max_tokens,
            )
            if content:
                on_delta(content)
            return content

        started = time.monotonic()
        self._reset_call_tracking()
        try:
            if not think and "qwen3" in self.model.lower():
                messages = self._inject_no_think(messages)
            if self.backend == "ollama":
                content = self._chat_ollama_stream(
                    messages,
                    on_delta,
                    temperature=temperature,
                    think=think,
                    max_tokens=max_tokens,
                )
            else:
                content = self._chat_openai_stream(
                    messages,
                    on_delta,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
        except Exception as exc:
            self._publish_call_metadata(
                latency_ms=(time.monotonic() - started) * 1000.0,
                stream=True,
                status="error",
                error_type=type(exc).__name__,
            )
            raise
        self._publish_call_metadata(
            latency_ms=(time.monotonic() - started) * 1000.0,
            stream=True,
            status="ok",
        )
        return content

    def _chat_ollama(self, messages, temperature, json_mode, think, max_tokens) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": think,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        r = self._client.post(f"{self.base_url}/api/chat", json=payload)
        r.raise_for_status()
        body = r.json()
        self._capture_usage(body)
        return body.get("message", {}).get("content", "")

    def _chat_openai(self, messages, temperature, json_mode, max_tokens) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            # 小模型在 CPU 上极易重复退化，采样参数必须显式约束
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        }
        if json_mode:
            # llama.cpp + Qwen3(/no_think) 下 response_format=json_object 实测稳定输出空 {}，
            # 会让 Agent 规划器拿到空决策、退化成 finish 并诱发幻觉。
            # 改用 system 提示约束 JSON 格式（文本 JSON 实测稳定），不传 response_format。
            messages = [
                {
                    **m,
                    "content": m["content"]
                    + "\n【输出格式】只输出一个合法 JSON 对象，不要输出任何其他文字。",
                }
                if m.get("role") == "system"
                else m
                for m in messages
            ]

        # 上下文溢出自动降级：本地 8GB 机器的 n_ctx 很小，兜底检索叠加多条证据
        # 时请求可能超过 n_ctx 而返回 400。逐级裁剪 user 载荷重试，保证单条
        # 超长请求不会中断整轮评测/演示（工程上的鲁棒性兜底）。
        for ratio, mt in ((1.0, max_tokens), (0.6, max_tokens), (0.35, 128), (0.2, 96)):
            self._last_fallback_ratio = ratio
            if ratio == 1.0:
                current = messages
            else:
                current = []
                for m in messages:
                    cm = dict(m)
                    if m.get("role") == "user" and isinstance(m.get("content"), str):
                        cm["content"] = m["content"][: max(80, int(len(m["content"]) * ratio))]
                    current.append(cm)
            payload["messages"] = current
            payload["max_tokens"] = mt
            r = self._client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            if r.status_code == 400 and ratio != 0.2:
                continue
            r.raise_for_status()
            body = r.json()
            self._capture_usage(body)
            return body["choices"][0]["message"]["content"]
        raise RuntimeError("unreachable")

    def _chat_openai_stream(
        self,
        messages,
        on_delta: Callable[[str], None],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "stream": True,
        }
        last_content_type_error: Exception | None = None
        for ratio, mt in ((1.0, max_tokens), (0.6, max_tokens), (0.35, 128), (0.2, 96)):
            self._last_fallback_ratio = ratio
            if ratio == 1.0:
                current = messages
            else:
                current = []
                for message in messages:
                    item = dict(message)
                    if message.get("role") == "user" and isinstance(
                        message.get("content"), str
                    ):
                        item["content"] = message["content"][
                            : max(80, int(len(message["content"]) * ratio))
                        ]
                    current.append(item)
            payload["messages"] = current
            payload["max_tokens"] = mt
            visible_chunks: list[str] = []
            think_filter = _VisibleAnswerFilter()
            emitted = False

            def forward(text: str) -> None:
                nonlocal emitted
                if not text:
                    return
                visible_chunks.append(text)
                emitted = True
                on_delta(text)

            with self._client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
            ) as response:
                if response.status_code == 400 and ratio != 0.2:
                    continue
                response.raise_for_status()
                for raw_line in response.iter_lines():
                    line = (
                        raw_line.decode("utf-8", errors="replace")
                        if isinstance(raw_line, bytes)
                        else str(raw_line)
                    ).strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except ValueError:
                        # Some intermediary gateways send plain text after a
                        # valid prefix. Ignore incomplete transport metadata.
                        continue
                    self._capture_usage(event)
                    choices = event.get("choices") if isinstance(event, dict) else None
                    if not isinstance(choices, list) or not choices:
                        continue
                    delta = choices[0].get("delta") if isinstance(choices[0], dict) else {}
                    if isinstance(delta, dict):
                        forward(think_filter.feed(str(delta.get("content") or "")))
            forward(think_filter.finish())
            content = "".join(visible_chunks).strip()
            if not content and not emitted:
                last_content_type_error = RuntimeError("stream returned no visible content")
                if ratio != 0.2:
                    continue
            return content
        raise last_content_type_error or RuntimeError("streaming request failed")

    def _chat_ollama_stream(
        self,
        messages,
        on_delta: Callable[[str], None],
        *,
        temperature: float,
        think: bool,
        max_tokens: int,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        visible_chunks: list[str] = []
        think_filter = _VisibleAnswerFilter()
        with self._client.stream(
            "POST",
            f"{self.base_url}/api/chat",
            json=payload,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines():
                line = (
                    raw_line.decode("utf-8", errors="replace")
                    if isinstance(raw_line, bytes)
                    else str(raw_line)
                ).strip()
                if not line:
                    continue
                event = json.loads(line)
                self._capture_usage(event)
                message = event.get("message") if isinstance(event, dict) else {}
                if not isinstance(message, dict):
                    continue
                visible = think_filter.feed(str(message.get("content") or ""))
                if visible:
                    visible_chunks.append(visible)
                    on_delta(visible)
                if event.get("done"):
                    break
        tail = think_filter.finish()
        if tail:
            visible_chunks.append(tail)
            on_delta(tail)
        return "".join(visible_chunks).strip()

    @staticmethod
    def _inject_no_think(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """给 Qwen3 注入 /no_think：追加到 system 末尾，保持对话结构不变。"""
        out: list[dict[str, str]] = []
        injected = False
        for m in messages:
            cm = dict(m)
            if cm.get("role") == "system" and not injected:
                suffix = "/no_think 直接给出答案，不要输出思考过程。"
                content = cm.get("content", "")
                cm["content"] = f"{content}\n{suffix}" if content else suffix
                injected = True
            out.append(cm)
        if not injected:
            out.insert(0, {"role": "system", "content": "/no_think 直接给出答案，不要输出思考过程。"})
        return out

    @staticmethod
    def _strip_think(text: str) -> str:
        # Qwen3 是混合思考模型：即使 system 里要求简洁，仍会先输出 <think>。
        # 完整标签对直接剥掉；max_tokens 截断导致 think 未闭合时，
        # 去掉从 <think> 到结尾的部分（否则答案全是思考过程）。
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        if "<think>" in text:
            text = text.split("<think>", 1)[0]
        return text.strip()

    # ---------- 嵌入 ----------
    def embed(self, text: str) -> list[float]:
        # llama-server 单实例只能加载一个模型（chat 模型不支持 embedding），
        # 因此本地哈希嵌入是 8GB 机器上的确定性替代方案。
        if self.backend == "llama-server":
            return hashing_embed(text)
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if self.backend == "llama-server":
            return [hashing_embed(t) for t in texts]
        if self.backend == "ollama":
            r = self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.embed_model, "input": texts},
            )
            r.raise_for_status()
            data = r.json()
            embeddings = data.get("embeddings") or []
            if embeddings and isinstance(embeddings[0], (int, float)):
                return [embeddings]
            return embeddings
        else:
            r = self._client.post(
                f"{self.base_url}/v1/embeddings",
                json={"model": self.embed_model, "input": texts},
            )
            r.raise_for_status()
            return [item["embedding"] for item in r.json()["data"]]

    def close(self) -> None:
        self._client.close()
