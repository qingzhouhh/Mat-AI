#!/usr/bin/env python3
"""Compatibility entrypoint for the authenticated Mat-AI HTTP profile.

The actual launch path is shared with the local profile in ``scripts/run_api.py``.
This wrapper is retained for existing deployment commands and imports.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.runtime_contract import (  # noqa: E402
    load_env_file,
    public_env_is_valid,
)
from scripts.run_api import main as run_api_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--env-file",
        default=str(ROOT / "data/runtime/security.env"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--check", action="store_true")
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw)
    forwarded = [
        "--profile",
        "public",
        "--require-env-file",
        "--env-file",
        args.env_file,
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.check:
        forwarded.append("--check")
    return run_api_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
