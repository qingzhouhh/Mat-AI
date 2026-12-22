#!/usr/bin/env python3
"""Run MatCurvs official foreground engine with the released L1 split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

MATCURVS_ROOT = Path("/root/for_SICCAS/Mat-AI/matcurvs")
sys.path.insert(0, str(MATCURVS_ROOT))
sys.path.insert(0, str(MATCURVS_ROOT / "src"))

import training.foreground.train as official_train  # noqa: E402
from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from training.foreground.data import (  # noqa: E402
    build_yolo_region_map,
    build_train_records,
    collect_pairs,
    split_synthetic_pairs,
)
from training.foreground.train import TrainingPaths, run_training  # noqa: E402
from training.foreground.model import normalize_state_dict_keys  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--real-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--axis-model", type=Path, required=True)
    parser.add_argument("--legend-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--real-repeat", type=int, default=8)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="warm-start the official engine from an existing local checkpoint",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path, default=(
        MATCURVS_ROOT / "training/foreground/configs/paper_q12_d3_h256.yaml"
    ))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    config["training"]["epochs"] = int(args.epochs)
    config["training"]["real_repeat"] = int(args.real_repeat)
    config["training"]["warmup_epochs"] = min(
        int(config["training"]["warmup_epochs"]), max(1, args.epochs // 3)
    )
    split = json.loads(args.split_file.read_text())
    train_ids = set(split["train"])
    val_ids = set(split["val"])

    synthetic_records = collect_pairs(args.synthetic_dir, source="synthetic")
    synthetic_train, synthetic_val = split_synthetic_pairs(
        synthetic_records,
        val_ratio=float(config["splits"]["synthetic_val_ratio"]),
        seed=int(config["training"]["seed"]),
    )
    real_records = collect_pairs(args.real_dir, source="real")
    by_stem = {record.image_path.stem: record for record in real_records}
    missing = (train_ids | val_ids) - set(by_stem)
    if missing:
        raise RuntimeError(f"Real staging is missing {len(missing)} panels")
    real_train = [by_stem[stem] for stem in sorted(train_ids)]
    real_val = [by_stem[stem] for stem in sorted(val_ids)]
    train_records = build_train_records(
        real_train=real_train,
        synthetic_train=synthetic_train,
        real_repeat=int(args.real_repeat),
        seed=int(config["training"]["seed"]),
    )
    records = {
        "synthetic_records": synthetic_records,
        "real_records": real_records,
        "synthetic_train": synthetic_train,
        "synthetic_val": synthetic_val,
        "real_train": real_train,
        "real_val": real_val,
        "real_test": real_val,
        "train_records": train_records,
    }

    # Use the official data, model, loss and engine implementation while
    # replacing only the unavailable private split and reduced epoch budget.
    official_train.validate_training_config = lambda _config: None
    official_train._discover_records = lambda _config, _paths: records
    official_train._build_region_map_if_needed = (
        lambda _config, _paths, real_records: build_yolo_region_map(
            real_records,
            axis_weights=args.axis_model,
            legend_weights=args.legend_model,
            axis_confidence=0.5,
            legend_confidence=0.3,
            cache_path=args.output.parent / "official_region_map.json",
        )
    )

    def build_image_net_model():
        import segmentation_models_pytorch as smp

        model = Mask2FormerStyleModel(
            encoder_name="mit_b3",
            hidden_dim=256,
            n_queries=12,
            dec_layers=3,
        )
        model.encoder = smp.encoders.get_encoder("mit_b3", weights="imagenet")
        if args.init_checkpoint is not None:
            initial = torch.load(
                args.init_checkpoint,
                map_location="cpu",
                weights_only=True,
            )
            state = normalize_state_dict_keys(initial.get("model", initial))
            model.load_state_dict(state, strict=True)
        return model

    official_train._load_model_helpers = lambda: (
        build_image_net_model,
        normalize_state_dict_keys,
    )
    paths = TrainingPaths(
        synthetic_dir=args.synthetic_dir,
        real_dir=args.real_dir,
        output_dir=args.output,
        axis_model=args.axis_model,
        legend_model=args.legend_model,
    )
    print(json.dumps({
        "real_train": len(real_train),
        "real_val": len(real_val),
        "synthetic_train": len(synthetic_train),
        "synthetic_val": len(synthetic_val),
        "epochs": args.epochs,
        "real_repeat": args.real_repeat,
        "encoder": "ImageNet MiT-B3",
        "train_samples": len(train_records),
    }), flush=True)
    run_training(config, paths, device=args.device)


if __name__ == "__main__":
    main()
