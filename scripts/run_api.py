#!/usr/bin/env python3
"""Start one Mat-AI HTTP process through the shared runtime launcher."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.runtime_contract import (  # noqa: E402
    load_env_file,
    prepare_runtime_environment,
    public_env_is_valid,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start Mat-AI with an explicit local or public runtime profile.",
    )
    parser.add_argument(
        "--profile",
        choices=("local", "public"),
        required=True,
    )
    parser.add_argument(
        "--env-file",
        default=str(ROOT / "data/runtime/security.env"),
    )
    parser.add_argument(
        "--require-env-file",
        action="store_true",
        help="Fail when --env-file does not exist.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the profile environment without starting Uvicorn.",
    )
    return parser


def build_process_environment(args: argparse.Namespace) -> dict[str, str]:
    env_path = Path(args.env_file)
    loaded: dict[str, str] = {}
    if env_path.is_file():
        loaded = load_env_file(env_path)
    elif args.require_env_file:
        raise FileNotFoundError(f"runtime env file not found: {env_path}")
    prepared = prepare_runtime_environment(
        args.profile,
        base=os.environ,
        loaded=loaded,
    )
    if args.profile == "public" and not public_env_is_valid(prepared):
        raise ValueError("public profile has no usable API key")
    return prepared


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        environment = build_process_environment(args)
    except (OSError, ValueError) as exc:
        print(f"runtime profile validation failed: {exc}", file=sys.stderr)
        return 1

    if args.check:
        state = "ok" if public_env_is_valid(environment) else "not_required"
        print(
            f"runtime_profile={args.profile} "
            f"public_env={state if args.profile == 'public' else 'not_required'}"
        )
        return 0

    os.execve(
        environment.get("MATERIAL_AGENT_PYTHON", sys.executable),
        [
            environment.get("MATERIAL_AGENT_PYTHON", sys.executable),
            "-m",
            "uvicorn",
            "agent.api:app",
            "--host",
            str(args.host),
            "--port",
            str(args.port),
        ],
        environment,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
