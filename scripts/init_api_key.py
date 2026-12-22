#!/usr/bin/env python3
"""Generate and persist one local API key without printing the secret value."""
# ##20261221 qing.zhou [PROJECT-ONLY] [HARD-PATH]
# 公网入口需要独立于 local 模式的鉴权 token。脚本保留 runtime env 中已有的
# Materials Project 等外部凭据，只更新 Agent API key 字段，并强制 0600 权限。
from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLACED_PREFIXES = (
    "MATERIAL_AGENT_API_KEY=",
    "MATERIAL_AGENT_API_KEY_USER=",
    "MATERIAL_AGENT_API_KEY_ROLE=",
    "MATERIAL_AGENT_API_KEYS_JSON=",
    "MATERIAL_AGENT_REQUIRE_AUTH=",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env-file",
        default=str(ROOT / "data/runtime/security.env"),
    )
    parser.add_argument("--user", default="interview-demo")
    parser.add_argument("--role", default="user")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    env_path = Path(args.env_file)
    env_path.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        env_path.read_text(encoding="utf-8").splitlines()
        if env_path.is_file()
        else []
    )
    already_configured = any(
        line.startswith("MATERIAL_AGENT_API_KEY=")
        or line.startswith("MATERIAL_AGENT_API_KEYS_JSON=")
        for line in existing
    )
    if already_configured and not args.force:
        os.chmod(env_path, 0o600)
        print(f"api_key=already_configured env_file={env_path}")
        return 0

    retained = [
        line for line in existing
        if not line.startswith(REPLACED_PREFIXES)
    ]
    token = secrets.token_urlsafe(36)
    retained.extend([
        f"MATERIAL_AGENT_API_KEY='{token}'",
        f"MATERIAL_AGENT_API_KEY_USER='{args.user}'",
        f"MATERIAL_AGENT_API_KEY_ROLE='{args.role}'",
        "MATERIAL_AGENT_REQUIRE_AUTH=true",
    ])
    env_path.write_text("\n".join(retained).rstrip() + "\n", encoding="utf-8")
    os.chmod(env_path, 0o600)
    print(f"api_key=configured env_file={env_path}")
    print("secret_value=not_printed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

