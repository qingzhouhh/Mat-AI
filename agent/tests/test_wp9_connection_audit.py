from __future__ import annotations

import asyncio
from pathlib import Path

from matcurvs_patch.model_optimization.connection_audit import (
    HISTORICAL_MCP_BASELINE,
    _stdio_probe_server,
    audit_git_readonly,
    audit_tunnel,
    load_mcp_registry,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_mcp_registry_matches_historical_baseline() -> None:
    registry = load_mcp_registry(PROJECT_ROOT)
    assert registry["server_count"] == HISTORICAL_MCP_BASELINE["servers"] == 7
    assert registry["tool_count"] == HISTORICAL_MCP_BASELINE["tools"] == 44
    assert {
        server["name"] for server in registry["servers"]
    } == {
        "materials-literature",
        "materials-property",
        "materials-structure",
        "materials-calc",
        "materials-document",
        "matcurvs",
        "materials-eln",
    }


def test_isolated_stdio_probe_verifies_structure_server_without_shared_service() -> None:
    registry = load_mcp_registry(PROJECT_ROOT)
    server = next(item for item in registry["servers"] if item["name"] == "materials-structure")
    expected = [
        item.get("mcp_name") or item["name"]
        for item in server["tools"]
    ]
    result = asyncio.run(_stdio_probe_server(
        root=PROJECT_ROOT,
        name="materials-structure",
        module="mcp_servers.structure",
        expected_tools=expected,
        timeout=20.0,
    ))
    assert result["status"] == "verified"
    assert result["ok"] is True
    assert len(result["observed_tools"]) == 3
    assert result["minimal_call"]["tool"] == "parse_composition_tool"
    assert result["minimal_call"]["call_error"] is None
    assert result["minimal_call"]["is_error_response"] is False
    assert result["minimal_call"]["response_sha256"]


def test_tunnel_audit_and_git_audit_are_strictly_read_only() -> None:
    tunnel = audit_tunnel(PROJECT_ROOT)
    assert tunnel["public_network_probe_performed"] is False
    assert tunnel["shared_tunnel_started_stopped_or_restarted"] is False
    assert tunnel["public_connection_status"] == "requires_live_service"
    assert tunnel["configuration_status"] in {"contract_verified", "unavailable"}

    git_audit = audit_git_readonly(PROJECT_ROOT)
    assert git_audit["read_only"] is True
    assert git_audit["git_write_operations_performed"] is False
    assert git_audit["version_freeze_recommendation"]["git_operations_executed"] == []

