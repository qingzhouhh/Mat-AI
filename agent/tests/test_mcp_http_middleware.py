from __future__ import annotations

import asyncio
import json
from unittest import mock

from agent.security import Identity
from scripts.run_mcp_http import MCPAuthMiddleware


def _call_middleware(middleware, body: bytes, method: str = "POST") -> list[dict]:
    sent: list[dict] = []
    scope = {
        "type": "http",
        "method": method,
        "path": "/mcp",
        "headers": [],
    }
    messages = iter([
        {"type": "http.request", "body": body, "more_body": False}
    ])

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    return sent


def test_mcp_rate_limit_counts_only_tool_calls() -> None:
    received: list[bytes] = []

    async def echo_app(scope, receive, send):
        message = await receive()
        received.append(message.get("body", b""))
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [],
        })
        await send({"type": "http.response.body", "body": b"ok"})

    identity = Identity(user_id="mcp-test", requests_per_minute=2)
    middleware = MCPAuthMiddleware(echo_app)
    initialize = json.dumps({"jsonrpc": "2.0", "method": "initialize"}).encode()
    tool_call = json.dumps({"jsonrpc": "2.0", "method": "tools/call"}).encode()

    with mock.patch(
        "scripts.run_mcp_http.authenticate",
        return_value=identity,
    ):
        # 多个协议握手和 GET 轮询不能消耗 tools/call 的额度。
        for _ in range(5):
            assert _call_middleware(middleware, initialize)[0]["status"] == 200
            assert _call_middleware(middleware, b"", method="GET")[0]["status"] == 200
        # 前两个真实工具调用允许，第三个才应触发限流。
        assert _call_middleware(middleware, tool_call)[0]["status"] == 200
        assert _call_middleware(middleware, tool_call)[0]["status"] == 200
        limited = _call_middleware(middleware, tool_call)
        assert limited[0]["status"] == 429

    # 中间件读取请求体判断 tools/call 后，必须原样回放给下游 MCP 处理层。
    assert received.count(initialize) == 5
    assert received.count(tool_call) >= 2
