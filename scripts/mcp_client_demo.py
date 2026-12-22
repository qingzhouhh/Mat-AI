"""真正的 MCP 客户端演示 —— 通过 stdio 协议调用本地 MCP server。

这证明工具的 MCP 封装不是“进程内函数调用”，而是符合 MCP 标准的独立进程通信。
Agent、Codex 或其他 Harness 只需配置 server 模块，就能复用同一套工具。

用法：python scripts/mcp_client_demo.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


async def call_server(module: str, tool: str, args: dict) -> bool:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", f"mcp_servers.{module}"],
        cwd=str(ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print(f"[{module}] 暴露工具: {[t.name for t in tools.tools]}")
            result = await session.call_tool(tool, args)
            for content in result.content:
                text = getattr(content, "text", str(content))
                try:
                    envelope = json.loads(text)
                    status = str(envelope.get("status") or "unknown")
                    payload = envelope.get("result") or {}
                    if module == "literature":
                        results = payload.get("results") or []
                        top = results[0] if results else {}
                        source = top.get("source") or envelope.get("source")
                        print(
                            f"  调用: {tool} | status={status} | source={source}\n"
                            f"  结果: {len(results)} 条 | "
                            f"top_score={top.get('score')} | "
                            f"source={top.get('source')}"
                        )
                        return status == "ok" and bool(results)
                    print(
                        f"  调用: {tool} | status={status} | "
                        f"source={envelope.get('source')}"
                    )
                    if tool == "parse_composition_tool":
                        print(
                            f"  结果: formula={payload.get('formula')} | "
                            f"molar_mass={payload.get('molar_mass_g_mol')} g/mol | "
                            f"elements={payload.get('elements')}"
                        )
                        return status == "ok" and payload.get("formula") == "SiO2"
                    if tool == "analyze_structure":
                        print(
                            f"  结果: formula={payload.get('formula')} | "
                            f"elements={payload.get('elements')} | "
                            f"source={payload.get('source') or envelope.get('source')}"
                        )
                        return status in {"ok", "degraded", "needs_review"} and bool(payload)
                    print("  结果:", json.dumps(payload, ensure_ascii=False)[:240])
                    return status in {"ok", "degraded", "needs_review"}
                except json.JSONDecodeError:
                    print("  返回:", text[:200])
                    return False
    return False


async def main() -> None:
    print("=== 真·MCP stdio 客户端演示 ===")
    print("客户端通过标准协议启动独立 server 进程，非进程内函数调用。\n")
    checks = []
    checks.append(await call_server(
        "literature",
        "search_literature_tool",
        {"query": "钙钛矿太阳能电池核心材料", "top_k": 2},
    ))
    print()
    checks.append(await call_server(
        "structure",
        "parse_composition_tool",
        {"formula": "SiO2"},
    ))
    print()
    checks.append(await call_server(
        "materials_calc",
        "analyze_structure",
        {"formula": "LiFePO4"},
    ))
    if not all(checks):
        print("FAIL: 至少一个 stdio MCP 验证失败。")
        raise SystemExit(1)
    print(f"PASS: {len(checks)}/{len(checks)} 个 stdio MCP 工具调用成功。")


if __name__ == "__main__":
    asyncio.run(main())
