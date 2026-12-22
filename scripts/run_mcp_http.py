#!/usr/bin/env python3
"""Launch an allowlisted project MCP server over Streamable HTTP."""
# ##20261211 qing.zhou [PROJECT-ONLY] [HARD-PATH]
# 远程 MCP 强制 auth 边界，并按 tool name 应用 registry timeout；这不是官方
# MatCurvs 自带的功能。
from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import os
import signal
import sys
from pathlib import Path

import anyio
import uvicorn
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.security import (  # noqa: E402
    RateLimitExceeded,
    RateLimiter,
    authenticate,
)
from agent.tool_contracts import policy_for_tool  # noqa: E402

SERVERS = {
    "literature": "mcp_servers.literature",
    "property": "mcp_servers.property",
    "structure": "mcp_servers.structure",
    "materials-calc": "mcp_servers.materials_calc",
    "matcurvs": "mcp_servers.matcurvs_tool",
    "document": "mcp_servers.document_tool",
    "eln": "mcp_servers.eln",
}


class MCPAuthMiddleware:
    def __init__(self, app):
        self.app = app
        self.limiter = RateLimiter()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        # Streamable HTTP 的一次工具调用会包含 initialize、GET 轮询和 DELETE
        # 等多个协议请求。限流只统计真正的 JSON-RPC tools/call，否则协议
        # 开销会被重复计费，约二十次调用就会误触发 429。
        replay_messages = []
        request_body = b""
        if scope.get("method") == "POST":
            while True:
                message = await receive()
                replay_messages.append(message)
                if (
                    message["type"] != "http.request"
                    or not message.get("more_body", False)
                ):
                    break
            request_body = b"".join(
                message.get("body", b"")
                for message in replay_messages
                if message["type"] == "http.request"
            )
        try:
            identity = authenticate(
                headers,
                requested_user=headers.get("x-user-id", "mcp-local"),
            )
            if _is_tool_call(request_body):
                self.limiter.check(
                    identity.user_id,
                    identity.requests_per_minute,
                )
        except PermissionError as exc:
            response = JSONResponse(
                status_code=401,
                content={"detail": str(exc)},
            )
            await response(scope, receive, send)
            return
        except ValueError as exc:
            response = JSONResponse(
                status_code=400,
                content={"detail": str(exc)},
            )
            await response(scope, receive, send)
            return
        except RateLimitExceeded:
            response = JSONResponse(
                status_code=429,
                content={"detail": "rate_limit_exceeded"},
            )
            await response(scope, receive, send)
            return
        if replay_messages:
            async def replay_receive():
                if replay_messages:
                    return replay_messages.pop(0)
                return await receive()

            await self.app(scope, replay_receive, send)
            return
        await self.app(scope, receive, send)


def _is_tool_call(body: bytes) -> bool:
    """判断请求体是否为真实工具调用；协议握手请求不占业务限流额度。"""
    if not body:
        return False
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if isinstance(payload, list):
        return any(
            isinstance(item, dict) and item.get("method") == "tools/call"
            for item in payload
        )
    return (
        isinstance(payload, dict)
        and payload.get("method") == "tools/call"
    )


class MCPTimeoutMiddleware:
    def __init__(
        self,
        app,
        timeout_seconds: float,
        tool_timeouts: dict[str, float] | None = None,
    ):
        self.app = app
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.tool_timeouts = tool_timeouts or {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        timeout_seconds = self.timeout_seconds
        replay_messages = []
        if scope.get("method") == "POST":
            while True:
                message = await receive()
                replay_messages.append(message)
                if (
                    message["type"] != "http.request"
                    or not message.get("more_body", False)
                ):
                    break
            body = b"".join(
                message.get("body", b"")
                for message in replay_messages
                if message["type"] == "http.request"
            )
            try:
                payload = json.loads(body.decode("utf-8"))
                if payload.get("method") == "tools/call":
                    tool_name = str(
                        (payload.get("params") or {}).get("name") or ""
                    )
                    timeout_seconds = self.tool_timeouts.get(
                        tool_name,
                        self.timeout_seconds,
                    )
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

            async def replay_receive():
                if replay_messages:
                    return replay_messages.pop(0)
                return await receive()
        else:
            async def replay_receive():
                return await receive()
        response_started = False

        async def tracked_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            with anyio.fail_after(timeout_seconds):
                await self.app(scope, replay_receive, tracked_send)
        except TimeoutError:
            if response_started:
                return
            response = JSONResponse(
                status_code=504,
                content={"detail": "mcp_tool_timeout"},
            )
            await response(scope, receive, send)


def main() -> None:
    # ##20261216 qing.zhou [PROJECT-ONLY] [DIAGNOSTICS]
    # 给常驻 MCP 进程注册 SIGUSR1 堆栈转储，定位长耗时工具时无需暂停服务或
    # 依赖被容器 ptrace 策略拦截的 py-spy；仅在运维显式发信号时生效。
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", choices=sorted(SERVERS), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--path", default="/mcp")
    parser.add_argument("--stateless", action="store_true")
    parser.add_argument("--json-response", action="store_true")
    parser.add_argument("--max-request-body", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--session-idle-timeout", type=float, default=1800)
    parser.add_argument("--max-sessions", type=int, default=100)
    parser.add_argument("--tool-timeout", type=float, default=900)
    parser.add_argument("--allow-insecure-remote", action="store_true")
    args = parser.parse_args()
    loopback = args.host in {"127.0.0.1", "::1", "localhost"}
    has_auth = bool(
        os.environ.get("MATERIAL_AGENT_API_KEYS_JSON")
        or os.environ.get("MATERIAL_AGENT_API_KEY")
    )
    if not loopback and not has_auth and not args.allow_insecure_remote:
        raise SystemExit(
            "refusing non-loopback MCP without API authentication; "
            "configure MATERIAL_AGENT_API_KEYS_JSON or pass "
            "--allow-insecure-remote for an isolated network"
        )
    module = importlib.import_module(SERVERS[args.server])
    server = getattr(module, "mcp", None)
    if server is None:
        raise SystemExit(f"{SERVERS[args.server]} does not expose an mcp server")
    warmup = (
        getattr(module, "warmup_server", None)
        or getattr(module, "warmup_semantic_retrieval", None)
    )
    if (
        callable(warmup)
        and os.environ.get(
            "MATERIAL_AGENT_SEMANTIC_WARMUP",
            "true",
        ).lower() in {"1", "true", "yes"}
    ):
        print("warming server caches before accepting requests", flush=True)
        try:
            print(json.dumps(warmup(), ensure_ascii=False), flush=True)
        except Exception as exc:
            # Warmup is an optimization; startup must still work if it fails.
            print(
                f"semantic warmup failed: {type(exc).__name__}: {exc}",
                flush=True,
            )
    app = server.streamable_http_app(
        streamable_http_path=args.path,
        json_response=args.json_response,
        stateless_http=args.stateless,
        max_request_body_size=max(1024, args.max_request_body),
        session_idle_timeout=max(10.0, args.session_idle_timeout),
        max_sessions=max(1, args.max_sessions),
        host=args.host,
    )
    app.add_middleware(
        MCPTimeoutMiddleware,
        timeout_seconds=args.tool_timeout,
        tool_timeouts={
            str(tool.get("mcp_name") or tool["name"]):
                float(policy_for_tool(tool).timeout_seconds)
            for server in json.loads(
                (ROOT / "deploy/mcp_registry.json").read_text(
                    encoding="utf-8"
                )
            )["servers"]
            if server["name"] == args.server
            for tool in server.get("tools", [])
        },
    )
    app.add_middleware(MCPAuthMiddleware)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
