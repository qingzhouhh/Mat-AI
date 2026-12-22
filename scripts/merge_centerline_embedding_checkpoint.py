#!/usr/bin/env python3
"""Merge an embedding checkpoint with a trained full-resolution centerline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.embedding_model import HighResCenterlineEmbeddingModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-checkpoint", type=Path, required=True)
    parser.add_argument("--centerline-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    embedding = torch.load(
        args.embedding_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    centerline = torch.load(
        args.centerline_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    model = HighResCenterlineEmbeddingModel(
        embedding_dim=int(
            embedding.get("config", {}).get("embedding_dim", 16)
        ),
        centerline_width=int(
            centerline.get("config", {}).get("centerline_width", 64)
        ),
    )
    merged = dict(embedding["model"])
    for key in model.state_dict():
        if key.startswith("centerline_decoder."):
            if key not in centerline["model"]:
                raise KeyError(key)
            merged[key] = centerline["model"][key]
    model.load_state_dict(merged, strict=True)
    payload = {
        "model": merged,
        "epoch": max(
            int(embedding.get("epoch", 0)),
            int(centerline.get("epoch", 0)),
        ),
        "config": {
            "encoder": "mit_b3",
            "hidden_dim": 256,
            "n_queries": 12,
            "dec_layers": 3,
            "embedding_dim": model.embedding_dim,
            "official_checkpoint": False,
            "inference_head": "embedding+centerline",
            "combined_checkpoint": True,
            "embedding_checkpoint": str(args.embedding_checkpoint),
            "centerline_checkpoint": str(args.centerline_checkpoint),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(json.dumps({
        "output": str(args.output),
        "embedding_checkpoint": str(args.embedding_checkpoint),
        "centerline_checkpoint": str(args.centerline_checkpoint),
        "centerline_width": model.centerline_decoder.head.in_channels,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
