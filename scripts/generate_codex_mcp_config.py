#!/usr/bin/env python3
"""Generate project-scoped Codex remote Streamable HTTP MCP config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "deploy" / "mcp_registry.json",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--token-env",
        default="MATERIAL_AGENT_MCP_TOKEN",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Omit bearer_token_env_var for a loopback-only local stack.",
    )
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    lines = [
        "# Generated from deploy/mcp_registry.json.",
        "# Use a project-scoped .codex/config.toml only in a trusted project.",
        "",
    ]
    for server in registry.get("servers", []):
        lines.extend([
            f"[mcp_servers.{server['name']}]",
            f"url = \"http://{args.host}:{server['port']}{server.get('http_path', '/mcp')}\"",
        ])
        if not args.no_auth:
            lines.append(f"bearer_token_env_var = \"{args.token_env}\"")
        lines.extend([
            "startup_timeout_sec = 30",
            "tool_timeout_sec = 900",
            "",
        ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "servers": len(registry.get("servers", [])),
        "auth": not args.no_auth,
        "token_env": None if args.no_auth else args.token_env,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
