#!/usr/bin/env python3
"""Start the authenticated public API frontend without exposing secrets in argv."""
# ##20261221 qing.zhou [PROJECT-ONLY] [DUAL-MODE]
# local 与 api 模式并存时，本进程独占 8091 鉴权入口；8090 继续用于本机
# 免认证体验。两套入口共用同一 SQLite 任务库、Worker 和本地 MCP 服务。
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _decode_env_value(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1]
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value[1:-1]
        return str(decoded)
    return value


def load_env_file(path: str | Path) -> dict[str, str]:
    """Read the small shell-compatible KEY=VALUE file without executing it."""
    env_path = Path(path)
    output: dict[str, str] = {}
    for lineno, original in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        line = original.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"{env_path}:{lineno}: expected KEY=VALUE")
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"{env_path}:{lineno}: invalid environment key")
        output[key] = _decode_env_value(raw_value)
    return output


def public_env_is_valid(env: Mapping[str, str]) -> bool:
    """Return whether the authenticated frontend has at least one usable key."""
    raw_keys = str(env.get("MATERIAL_AGENT_API_KEYS_JSON", "")).strip()
    if raw_keys:
        try:
            payload = json.loads(raw_keys)
        except json.JSONDecodeError:
            return False
        return isinstance(payload, dict) and any(
            isinstance(token, str) and bool(token.strip())
            for token in payload
        )
    return bool(str(env.get("MATERIAL_AGENT_API_KEY", "")).strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env-file",
        default=str(ROOT / "data/runtime/security.env"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    env_path = Path(args.env_file)
    if not env_path.is_file():
        print(
            f"authenticated API environment file not found: {env_path}",
            file=sys.stderr,
        )
        return 1
    try:
        loaded = load_env_file(env_path)
    except (OSError, ValueError) as exc:
        print(f"authenticated API environment is invalid: {exc}", file=sys.stderr)
        return 1
    if not public_env_is_valid(loaded):
        print(
            "authenticated API requires MATERIAL_AGENT_API_KEY or "
            "MATERIAL_AGENT_API_KEYS_JSON in the runtime environment file",
            file=sys.stderr,
        )
        return 1
    if args.check:
        print("public_api_env=ok")
        return 0

    os.environ.update(loaded)
    os.environ["MATERIAL_AGENT_REQUIRE_AUTH"] = "true"
    os.environ["MATERIAL_AGENT_DEPLOYMENT_MODE"] = "api"
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            "agent.api:app",
            "--host",
            args.host,
            "--port",
            str(args.port),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

