#!/usr/bin/env python3
"""Initialize every local Streamable HTTP MCP server and list its tools."""
from __future__ import annotations

import argparse
import asyncio
import json
import os

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

SERVICES = [
    ("materials-calc", 8103),
    ("document", 8104),
    ("matcurvs", 8105),
    ("literature", 8106),
    ("property", 8107),
    ("structure", 8108),
    ("eln", 8109),
]


def _configured_services() -> list[tuple[str, int]]:
    raw = os.environ.get("MATERIAL_AGENT_MCP_PORTS_JSON", "").strip()
    if not raw:
        return SERVICES
    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError:
        return SERVICES
    if not isinstance(mapping, dict):
        return SERVICES
    return [
        (
            name,
            int(mapping[name])
            if type(mapping.get(name)) is int and int(mapping[name]) > 0
            else port,
        )
        for name, port in SERVICES
    ]


async def _check(host: str, name: str, port: int, timeout: float) -> dict:
    token = ""
    raw_keys = os.environ.get("MATERIAL_AGENT_API_KEYS_JSON", "").strip()
    if raw_keys:
        token = next(iter(json.loads(raw_keys)), "")
    token = token or os.environ.get("MATERIAL_AGENT_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    async def operation() -> list[str]:
        async with httpx2.AsyncClient(
            headers=headers,
            timeout=timeout,
        ) as client:
            async with streamable_http_client(
                f"http://{host}:{port}/mcp",
                http_client=client,
            ) as streams:
                read, write = streams
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return [
                        tool.name for tool in (await session.list_tools()).tools
                    ]

    try:
        tools = await asyncio.wait_for(operation(), timeout=timeout)
        return {
            "name": name,
            "port": port,
            "ok": True,
            "tools": tools,
        }
    except BaseException as exc:
        return {
            "name": name,
            "port": port,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def main_async(host: str, timeout: float) -> int:
    results = []
    for name, port in _configured_services():
        result = await _check(host, name, port, timeout)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if all(result["ok"] for result in results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main_async(args.host, args.timeout)))


if __name__ == "__main__":
    main()
