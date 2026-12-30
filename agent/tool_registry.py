"""Unified MCP tool registry shared by the natural-language Agent and deployment."""
# ##20261211 qing.zhou [PROJECT-ONLY]
# registry 是 MCP server 与工具清单的单一声明源，官方 MatCurvs 没有该层。
from __future__ import annotations

import asyncio
import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from agent.tool_contracts import (
    ToolCallPolicy,
    ToolRegistryContract,
    callable_input_schema,
    contract_for_tool,
    normalize_tool_result,
    policy_for_tool,
    wrap_tool_callable,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "deploy" / "mcp_registry.json"
_RUNTIME_REGISTRY_CACHE: dict[str, Any] | None = None


class LazyTool:
    """Import and wrap one MCP tool only when the Agent actually calls it."""
    # ##20261212 qing.zhou [HARD-PATH]
    # 懒加载减少模块冷启动；auto transport 可切到常驻 MCP。写工具在 HTTP
    # 失败时不回退进程内执行，避免同一副作用被调用两次。

    def __init__(
        self,
        *,
        name: str,
        module: str,
        callable_name: str,
        server: str,
        port: int | None,
        http_path: str,
        mcp_name: str | None = None,
        version: str = "1.0",
        read_only: bool = True,
        timeout_seconds: float = 120,
    ) -> None:
        self.name = name
        self.module_name = module
        self.callable_name = callable_name
        self.server = server
        self.port = port
        self.http_path = http_path
        self.mcp_name = mcp_name or callable_name
        self.version = version
        self.read_only = read_only
        self.timeout_seconds = timeout_seconds
        self._wrapped: Callable[..., Any] | None = None
        self._input_schema: dict[str, Any] | None = None

    @property
    def loaded(self) -> bool:
        return self._wrapped is not None

    def load(self) -> Callable[..., Any]:
        if self._wrapped is None:
            module = importlib.import_module(self.module_name)
            function = getattr(module, self.callable_name)
            self._wrapped = wrap_tool_callable(
                function,
                name=self.name,
                version=self.version,
            )
        return self._wrapped

    def input_schema(self) -> dict[str, Any]:
        """Resolve schema lazily for the selected tool only."""
        if self._input_schema is None:
            self._input_schema = callable_input_schema(self.load())
        return dict(self._input_schema)

    @property
    def transport(self) -> str:
        value = os.environ.get(
            "MATERIAL_AGENT_TOOL_TRANSPORT",
            "inprocess",
        ).strip().lower()
        return value if value in {"inprocess", "mcp_http", "auto"} else "inprocess"

    def _call_http(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            raise TypeError("MCP HTTP tools accept keyword arguments only")
        if self.port is None:
            raise RuntimeError(f"tool {self.name} has no MCP HTTP port")

        async def invoke() -> dict[str, Any]:
            import httpx2
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client

            token = os.environ.get("MATERIAL_AGENT_API_KEY", "").strip()
            raw_keys = os.environ.get(
                "MATERIAL_AGENT_API_KEYS_JSON",
                "",
            ).strip()
            if not token and raw_keys:
                keys = json.loads(raw_keys)
                token = str(next(iter(keys), ""))
            headers = {"X-API-Key": token} if token else {}
            host = os.environ.get("MATERIAL_AGENT_MCP_HOST", "127.0.0.1")
            url = f"http://{host}:{self.port}{self.http_path}"
            timeout = max(5.0, float(self.timeout_seconds))
            # ##20261222 qing.zhou [PROJECT-ONLY] [STABILITY]
            # streamable HTTP client 的 Session/TaskGroup 退出阶段可能抛
            # ExceptionGroup（例如 DELETE 会话时对端已断开）。如果 tools/call
            # 已返回完整结果，关闭阶段异常不能覆盖已成功的科学结果。
            payloads: list[dict[str, Any]] = []
            try:
                async with httpx2.AsyncClient(
                    headers=headers,
                    timeout=timeout,
                ) as client:
                    async with streamable_http_client(
                        url,
                        http_client=client,
                    ) as (read, write):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            result = await session.call_tool(
                                self.mcp_name,
                                kwargs,
                            )
                            parsed_result: dict[str, Any] | None = None
                            if result.structured_content:
                                parsed_result = dict(result.structured_content)
                            else:
                                for content in result.content:
                                    text = getattr(content, "text", None)
                                    if not text:
                                        continue
                                    parsed = json.loads(text)
                                    if isinstance(parsed, dict):
                                        parsed_result = parsed
                                        break
                            if parsed_result is None:
                                raise RuntimeError(
                                    f"MCP tool {self.name} returned no structured content"
                                )
                            payloads.append(parsed_result)
            except BaseExceptionGroup:
                if payloads:
                    return payloads[-1]
                raise
            except Exception:
                if payloads:
                    return payloads[-1]
                raise
            if payloads:
                return payloads[-1]
            raise RuntimeError(
                f"MCP tool {self.name} returned no structured content"
            )

        payload = asyncio.run(invoke())
        return normalize_tool_result(self.name, payload)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.transport in {"mcp_http", "auto"}:
            try:
                return self._call_http(*args, **kwargs)
            except Exception:
                shared_only = {
                    item.strip()
                    for item in os.environ.get(
                        "MATERIAL_AGENT_SHARED_ONLY_SERVERS",
                        "materials-literature,matcurvs",
                    ).split(",")
                    if item.strip()
                }
                if (
                    self.transport == "mcp_http"
                    or not self.read_only
                    or self.server in shared_only
                ):
                    raise
        return self.load()(*args, **kwargs)

    def __repr__(self) -> str:
        state = "loaded" if self.loaded else "lazy"
        return (
            f"LazyTool(name={self.name!r}, "
            f"module={self.module_name!r}, state={state})"
        )


def load_registry(path: str | Path | None = None) -> dict[str, Any]:
    registry_path = Path(path or DEFAULT_REGISTRY)
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    if int(payload.get("version", 0)) != 1:
        raise ValueError("unsupported MCP registry version")
    return payload


def iter_tool_specs(
    path: str | Path | None = None,
):
    payload = load_registry(path)
    for server in payload.get("servers", []):
        for tool in server.get("tools", []):
            spec = {
                **tool,
                "server": server["name"],
                "module": server["module"],
                "port": server.get("port"),
                "http_path": server.get("http_path", "/mcp"),
            }
            contract = contract_for_tool(spec)
            yield {
                **spec,
                "version": contract.version,
                "risk_level": contract.risk_level,
                "requires_confirmation": contract.requires_confirmation,
                "permissions": list(contract.permissions),
                "idempotent": contract.idempotent,
                "source": contract.source,
                "policy": policy_for_tool(tool).to_dict(),
                "contract": contract.model_dump(mode="json"),
            }


def load_callable_tools(
    path: str | Path | None = None,
) -> dict[str, Callable[..., Any]]:
    output = {}
    for spec in iter_tool_specs(path):
        output[spec["name"]] = LazyTool(
            name=spec["name"],
            module=spec["module"],
            callable_name=spec["callable"],
            server=spec["server"],
            port=spec["port"],
            http_path=spec["http_path"],
            mcp_name=spec.get("mcp_name"),
            version=str(spec.get("version") or "1.0"),
            read_only=bool(spec["contract"].get("read_only", True)),
            timeout_seconds=float(
                spec["policy"].get("timeout_seconds", 120)
            ),
        )
    return output


def load_tool_policies(
    path: str | Path | None = None,
) -> dict[str, ToolCallPolicy]:
    payload = load_registry(path)
    output: dict[str, ToolCallPolicy] = {}
    for server in payload.get("servers", []):
        for tool in server.get("tools", []):
            output[str(tool["name"])] = policy_for_tool(tool)
    return output


def load_tool_contracts(
    path: str | Path | None = None,
) -> dict[str, ToolRegistryContract]:
    """Return complete static contracts keyed by Agent-facing tool name."""
    return {
        str(spec["name"]): contract_for_tool(spec)
        for spec in iter_tool_specs(path)
    }


def planner_tool_text(path: str | Path | None = None) -> str:
    """Build a planner catalog with tool contracts but without runtime policies."""
    lines = []
    for index, spec in enumerate(iter_tool_specs(path), 1):
        label = str(spec.get("display_name") or "").strip()
        guide = str(spec.get("description_zh") or spec.get("description") or "").strip()
        example_args = spec.get("example_args")
        example_text = ""
        if isinstance(example_args, dict) and example_args:
            example_text = (
                "；参数示例="
                + json.dumps(example_args, ensure_ascii=False, separators=(",", ":"))
            )
        name = spec["name"] + (f"（{label}）" if label else "")
        lines.append(
            f"{index}. {name} [{spec['category']}] - {guide}{example_text}"
        )
    return "\n".join(lines)


async def build_runtime_registry(
    path: str | Path | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Attach live MCP input/output schemas and call policies to the registry."""
    global _RUNTIME_REGISTRY_CACHE
    if use_cache and _RUNTIME_REGISTRY_CACHE is not None:
        return _RUNTIME_REGISTRY_CACHE
    payload = load_registry(path)
    runtime_tools: dict[str, dict[str, Any]] = {}
    for server in payload.get("servers", []):
        module = importlib.import_module(server["module"])
        mcp = getattr(module, "mcp")
        listed = await mcp.list_tools()
        for tool in listed:
            runtime_tools[str(tool.name)] = {
                "input_schema": tool.input_schema,
                "output_schema": tool.output_schema,
                "description": tool.description,
            }
    enriched_servers = []
    for server in payload.get("servers", []):
        tools = []
        for tool in server.get("tools", []):
            runtime_name = str(tool.get("mcp_name") or tool["name"])
            runtime = runtime_tools.get(runtime_name, {})
            policy = policy_for_tool(tool)
            contract = contract_for_tool({
                **tool,
                "server": server["name"],
                "input_schema": runtime.get("input_schema"),
                "output_schema": runtime.get("output_schema"),
            })
            tools.append({
                **tool,
                "mcp_registered_name": runtime_name,
                "input_schema": runtime.get("input_schema"),
                "output_schema": runtime.get("output_schema"),
                "version": contract.version,
                "risk_level": contract.risk_level,
                "requires_confirmation": contract.requires_confirmation,
                "permissions": list(contract.permissions),
                "idempotent": contract.idempotent,
                "source": contract.source,
                "policy": policy.to_dict(),
                "contract": contract.model_dump(mode="json"),
            })
        enriched_servers.append({**server, "tools": tools})
    result = {
        **payload,
        "schema_version": "1.0",
        "servers": enriched_servers,
    }
    _RUNTIME_REGISTRY_CACHE = result
    return result


def register_all(agent, path: str | Path | None = None):
    tools = load_callable_tools(path)
    policies = load_tool_policies(path)
    contracts = load_tool_contracts(path)
    for name, function in tools.items():
        contract = contracts.get(name)
        agent.register(
            name,
            function,
            policy=policies.get(name),
            version=contract.version if contract else "1.0",
        )
    agent.set_tool_descriptions(planner_tool_text(path))
    return tools
