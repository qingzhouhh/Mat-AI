#!/usr/bin/env python3
"""Evaluate a manifest-backed instance/embedding checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path  # noqa: E402

ensure_matcurvs_import_path()

from matcurvs_patch.embedding_model import (  # noqa: E402
    IndependentEmbeddingCenterlineModel,
    PrecisionEmbeddingCenterlineModel,
)
from scripts.train_l1_embedding import validate_embedding_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--foreground-mode",
        choices=["query", "aux", "fused", "precision"],
        default="query",
    )
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = payload.get("config", {})
    model_class = (
        PrecisionEmbeddingCenterlineModel
        if config.get("precision_decoder")
        else IndependentEmbeddingCenterlineModel
    )
    model = model_class(
        embedding_dim=int(config.get("embedding_dim", 16))
    ).cuda()
    model.load_state_dict(payload["model"])
    model.eval()
    started = time.time()
    metrics = validate_embedding_manifest(
        model,
        args.manifest,
        args.image_size,
        threshold=args.threshold,
        foreground_mode=args.foreground_mode,
        include_panel_rows=True,
    )
    panel_rows = metrics.pop("panel_rows", [])
    output = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "threshold": args.threshold,
        "foreground_mode": args.foreground_mode,
        "metrics": metrics,
        "panel_rows": panel_rows,
        "latency_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
