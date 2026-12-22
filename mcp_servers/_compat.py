"""MCP SDK 版本兼容层：同时支持 mcp 1.x（FastMCP）与 2.x（MCPServer）。

背景：mcp 2.x 把 FastMCP 重命名为 MCPServer，from mcp.server.fastmcp import FastMCP
会抛 ModuleNotFoundError 并给出迁移提示。本项目原先的代码因此全部静默降级为
"纯函数库"，stdio server 根本没启动——这是必须修的工程硬伤。

用法：
    from mcp_servers._compat import make_server, run_stdio
    mcp = make_server("materials-literature")
    @mcp.tool()
    def my_tool(...): ...
    if __name__ == "__main__":
        run_stdio(mcp)
"""
# ##20261211 qing.zhou [PROJECT-ONLY]
# 官方 MatCurvs 不提供 MCP server。该兼容层同时支持 SDK 1.x/2.x，避免 import
# 失败后被误当成“纯函数库”静默运行。
from __future__ import annotations

import asyncio
from typing import Any, Callable

from agent.tool_contracts import wrap_tool_callable


def make_server(name: str) -> Any:
    """创建 MCP server 实例，自动适配已安装的 SDK 版本。"""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
        return FastMCP(name)
    except (ImportError, ModuleNotFoundError):
        pass
    from mcp.server.mcpserver import MCPServer  # mcp 2.x
    return MCPServer(name)


def run_stdio(server: Any) -> None:
    """以 stdio 传输运行 server（阻塞直到 stdin 关闭）。"""
    run = getattr(server, "run", None)
    if run is not None:
        # FastMCP 1.x 与 MCPServer 2.x 都有 run(transport="stdio") 风格；
        # 但签名不同，优先用明确的 stdio 异步入口。
        pass
    stdio_async = getattr(server, "run_stdio_async", None)
    if stdio_async is not None:
        asyncio.run(stdio_async())
        return
    if run is not None:
        try:
            run(transport="stdio")
        except TypeError:
            run()
        return
    raise RuntimeError("无法启动 MCP stdio server：未找到 run/run_stdio_async 方法")


def register_tools(
    server: Any,
    tools: dict[str, Callable[..., Any]],
) -> None:
    """Register every tool with the common structured output envelope."""
    for name, function in tools.items():
        wrapped = wrap_tool_callable(function, name=name)
        server.tool(
            name=name,
            structured_output=True,
        )(wrapped)
