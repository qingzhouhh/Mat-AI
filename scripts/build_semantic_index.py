#!/usr/bin/env python3
"""Build the local Qwen3 dense index for the BM25 literature chunks."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.semantic_retrieval import Qwen3Embedder, build_dense_index  # noqa: E402


def _default_embedding_model() -> Path:
    """Resolve the embedding model from env/config without leaking local paths."""

    configured = os.environ.get("MATERIAL_AGENT_EMBEDDING_MODEL", "").strip()
    if not configured:
        config_file = ROOT / "config.json"
        if config_file.is_file():
            config = json.loads(config_file.read_text(encoding="utf-8"))
            configured = str(
                (config.get("retrieval") or {}).get("embedding_model") or ""
            ).strip()
    path = Path(configured or "models/Qwen3-Embedding-0.6B").expanduser()
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index-file",
        type=Path,
        default=ROOT / "data" / "index.json",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=_default_embedding_model(),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "semantic_index_qwen3_0.6b",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-chars", type=int, default=4000)
    args = parser.parse_args()

    payload = json.loads(args.index_file.read_text())
    chunks = payload.get("chunks", [])
    if not chunks:
        raise SystemExit("BM25 index has no chunks")
    embedder = Qwen3Embedder(
        args.model,
        max_length=args.max_length,
    )
    metadata = build_dense_index(
        chunks,
        embedder,
        args.output,
        batch_size=args.batch_size,
        max_chars=args.max_chars,
    )
    print(json.dumps({
        key: value for key, value in metadata.items()
        if key not in {"chunk_ids", "sources"}
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
