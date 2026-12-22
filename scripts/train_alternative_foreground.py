#!/usr/bin/env python3
"""Train a SegFormer-style / U-Net++ foreground alternative."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import ConcatDataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.foreground_engine import _separate
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.train_l1_foreground import (  # noqa: E402
    MEAN,
    STD,
    L1RealDataset,
    PersistedSyntheticDataset,
    _collect_synthetic_paths,
    _load_annotation,
    _loss,
    _plot_crop,
    _rasterize,
    _split_records,
)


def _model_probability(model, tensor):
    logits = model(tensor)
    return torch.sigmoid(logits)


@torch.inference_mode()
def evaluate_iou(model, loader, device):
    model.eval()
    intersection = union = pred_count = gt_count = 0
    for batch in loader:
        image = batch["image"].to(device)
        target = batch["mask"].to(device)[:, None].float().clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.float16):
            probability = _model_probability(model, image)
        prediction = probability >= 0.5
        gt = target >= 0.5
        intersection += int((prediction & gt).sum())
        union += int((prediction | gt).sum())
        pred_count += int(prediction.sum())
        gt_count += int(gt.sum())
    iou = intersection / union if union else 0.0
    precision = intersection / pred_count if pred_count else 0.0
    recall = intersection / gt_count if gt_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


@torch.inference_mode()
def evaluate_lr(model, records, device, image_size):
    scores = []
    for record in records:
        image = cv2.imread(str(record["image_path"]))
        annotation = _load_annotation(record["annotation_path"])
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = image[y0:y1, x0:x1]
        rgb = cv2.cvtColor(
            cv2.resize(crop, (image_size, image_size)),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            probability = _model_probability(model, tensor)
        probability = F.interpolate(
            probability,
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].float().cpu().numpy()
        gt_points = [
            [tuple(point["pixel"]) for point in line.get("points", [])]
            for line in annotation.get("lines", {}).values()
        ]
        gt_masks = [
            _rasterize(points, image.shape, thickness=5).astype(bool)
            for points in gt_points
        ]
        masks = _separate(
            crop,
            probability >= 0.4,
            max(1, len(gt_masks)),
            spatial_weight=1.0,
        )
        pred_masks = []
        for mask in masks:
            points = [(x + x0, y + y0) for x, y in mask_to_polyline(mask)]
            pred_masks.append(
                _rasterize(points, image.shape, thickness=5).astype(bool)
            )
        if not gt_masks or not pred_masks:
            scores.append(0.0)
            continue
        matrix = np.asarray([
            [
                float(np.logical_and(gt, pred).sum() /
                      max(1, np.logical_or(gt, pred).sum()))
                for pred in pred_masks
            ]
            for gt in gt_masks
        ])
        rows, columns = linear_sum_assignment(-matrix)
        matched = [float(matrix[row, col]) for row, col in zip(rows, columns)]
        scores.append(sum(value >= 0.5 for value in matched) / len(gt_masks))
    return float(np.mean(scores)) if scores else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-dir", type=Path)
    parser.add_argument("--architecture", default="unetplusplus")
    parser.add_argument("--encoder", default="mit_b3")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--real-repeats", type=int, default=2)
    parser.add_argument("--synthetic-limit", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--init-encoder-checkpoint",
        type=Path,
        help="load encoder state from a local MatCurvs foreground checkpoint",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_records, val_records, _ = _split_records(
        args.data_root,
        args.data_root / "leakage_clean_hold.txt",
        args.seed,
        0.20,
    )
    real_train = L1RealDataset(
        train_records,
        args.image_size,
        args.real_repeats,
        augment=True,
    )
    synthetic_paths = (
        _collect_synthetic_paths([args.synthetic_dir])[:args.synthetic_limit]
        if args.synthetic_dir else []
    )
    datasets = [real_train]
    if synthetic_paths:
        datasets.append(PersistedSyntheticDataset(
            synthetic_paths, args.image_size
        ))
    train_loader = DataLoader(
        ConcatDataset(datasets),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        L1RealDataset(val_records, args.image_size, 1, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
    )
    architectures = {
        "unet": smp.Unet,
        "unetplusplus": smp.UnetPlusPlus,
        "deeplabv3plus": smp.DeepLabV3Plus,
        "manet": smp.MAnet,
    }
    if args.architecture not in architectures:
        raise ValueError(f"unsupported architecture: {args.architecture}")
    model_class = architectures[args.architecture]
    model = model_class(
        encoder_name=args.encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).cuda()
    if args.init_encoder_checkpoint:
        payload = torch.load(
            args.init_encoder_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        state = payload["model"]
        encoder_state = {
            key[len("encoder."):]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        load_result = model.encoder.load_state_dict(encoder_state)
        missing = list(getattr(load_result, "missing_keys", []))
        unexpected = list(getattr(load_result, "unexpected_keys", []))
        print(json.dumps({
            "encoder_initialized_from": str(args.init_encoder_checkpoint),
            "missing_encoder_keys": len(missing),
            "unexpected_encoder_keys": len(unexpected),
        }), flush=True)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    best = (-1.0, -1.0)
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            image = batch["image"].cuda(non_blocking=True)
            target = batch["mask"].cuda(non_blocking=True).float().clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                probability = _model_probability(model, image)
            probability = probability.float().clamp(0.0, 1.0)
            if not bool(torch.isfinite(probability).all().item()):
                raise RuntimeError(
                    f"alternative foreground produced non-finite probability at step {step}"
                )
            loss = _loss(probability, target.float())
            if not torch.isfinite(loss):
                raise RuntimeError("alternative foreground produced non-finite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach())
            if step % 50 == 0:
                print(json.dumps({
                    "epoch": epoch,
                    "step": step,
                    "steps": len(train_loader),
                    "loss": round(total_loss / step, 5),
                }), flush=True)
        scheduler.step()
        metrics = evaluate_iou(model, val_loader, torch.device("cuda"))
        lr05 = evaluate_lr(
            model, val_records, torch.device("cuda"), args.image_size
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, len(train_loader)),
            **metrics,
            "val_oracle_lr05": lr05,
            "seconds": time.perf_counter() - started,
        }
        rows.append(row)
        print("VALIDATION", json.dumps(row), flush=True)
        with (args.output / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        payload = {
            "model": model.state_dict(),
            "config": {
                "architecture": args.architecture,
                "encoder": args.encoder,
                "image_size": args.image_size,
                "alternative_model": True,
            },
            "metrics": row,
        }
        torch.save(payload, args.output / "last.pt")
        score = (lr05, float(metrics["iou"]))
        if score > best:
            best = score
            torch.save(payload, args.output / "alternative_best.pt")
    print(json.dumps({
        "best_lr05": best[0],
        "best_iou": best[1],
    }))


if __name__ == "__main__":
    main()
