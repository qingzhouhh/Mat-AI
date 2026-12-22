#!/usr/bin/env python3
"""Fine-tune query masks with Hungarian per-curve instance supervision."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.train_l1_foreground import (  # noqa: E402
    MEAN,
    STD,
    _augment_color,
    _augment_geometry,
    _load_annotation,
    _loss,
    _plot_crop,
    _rasterize,
    _rasterize_points,
    _split_records,
)


class L1InstanceDataset(Dataset):
    def __init__(self, records, image_size: int, repeats: int, augment: bool, max_instances: int = 8):
        self.records = records
        self.image_size = int(image_size)
        self.repeats = int(repeats)
        self.augment = augment
        self.max_instances = int(max_instances)
        self.memory = []
        for record in records:
            self.memory.append((
                cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR),
                _load_annotation(record["annotation_path"]),
            ))

    def __len__(self):
        return len(self.records) * self.repeats

    def __getitem__(self, index):
        image, annotation = self.memory[index % len(self.records)]
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = np.array(image[y0:y1, x0:x1], copy=True)
        instances = []
        for line in annotation.get("lines", {}).values():
            points = [
                (point["pixel"][0] - x0, point["pixel"][1] - y0)
                for point in line.get("points", [])
                if "pixel" in point
            ]
            if len(points) >= 2:
                instances.append(_rasterize(points, crop.shape[:2], thickness=3))
        instances = instances[: self.max_instances]
        if self.augment:
            crop = _augment_color(crop)
            crop, instances = self._augment_geometry(crop, instances)
        rgb = cv2.cvtColor(cv2.resize(crop, (self.image_size, self.image_size)), cv2.COLOR_BGR2RGB)
        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        resized = np.stack([
            cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            for mask in instances
        ]) if instances else np.zeros((1, self.image_size, self.image_size), np.uint8)
        padded = np.zeros((self.max_instances, self.image_size, self.image_size), np.float32)
        padded[: len(resized)] = (resized > 0).astype(np.float32)
        return {
            "image": torch.from_numpy(rgb.transpose(2, 0, 1)),
            "instances": torch.from_numpy(padded),
            "count": torch.tensor(len(instances), dtype=torch.long),
        }

    @staticmethod
    def _augment_geometry(image, instances):
        if not instances:
            return image, instances
        height, width = image.shape[:2]
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            instances = [cv2.flip(mask, 1) for mask in instances]
        angle = random.uniform(-2.0, 2.0)
        scale = random.uniform(0.94, 1.06)
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
        image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        instances = [
            cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
            for mask in instances
        ]
        return image, instances


class PersistedSyntheticInstanceDataset(Dataset):
    """Per-curve instance supervision from generated chart annotations."""

    def __init__(
        self,
        annotation_paths: list[Path],
        image_size: int,
        augment: bool,
        max_instances: int = 8,
    ) -> None:
        self.annotation_paths = list(annotation_paths)
        self.image_size = int(image_size)
        self.augment = augment
        self.max_instances = int(max_instances)

    def __len__(self):
        return len(self.annotation_paths)

    def __getitem__(self, index):
        annotation_path = self.annotation_paths[index]
        annotation = _load_annotation(annotation_path)
        image = cv2.imread(
            str(annotation_path.parent / annotation["image_path"]),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise FileNotFoundError(annotation["image_path"])
        instances = []
        for line in annotation.get("lines", {}).values():
            mask_path = line.get("mask_path")
            instance = None
            if mask_path:
                instance = cv2.imread(
                    str(annotation_path.parent / mask_path),
                    cv2.IMREAD_GRAYSCALE,
                )
            if instance is None:
                points = [
                    tuple(point["pixel"])
                    for point in line.get("points", [])
                    if "pixel" in point
                ]
                if len(points) >= 2:
                    instance = _rasterize(
                        points, image.shape[:2], thickness=3
                    )
            if instance is not None and int(instance.sum()) > 0:
                instances.append(instance.astype(np.uint8))
        instances = instances[: self.max_instances]
        if self.augment and instances:
            image = _augment_color(image)
            image, instances = L1InstanceDataset._augment_geometry(image, instances)
        rgb = cv2.cvtColor(
            cv2.resize(image, (self.image_size, self.image_size)),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        resized = np.stack([
            cv2.resize(
                mask,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_NEAREST,
            )
            for mask in instances
        ]) if instances else np.zeros((1, self.image_size, self.image_size), np.uint8)
        padded = np.zeros(
            (self.max_instances, self.image_size, self.image_size),
            dtype=np.float32,
        )
        padded[: len(resized)] = (resized > 0).astype(np.float32)
        return {
            "image": torch.from_numpy(rgb.transpose(2, 0, 1)),
            "instances": torch.from_numpy(padded),
            "count": torch.tensor(len(instances), dtype=torch.long),
        }


def _collect_synthetic_paths(directories: list[Path], limit: int) -> list[Path]:
    paths = []
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError(f"synthetic directory not found: {directory}")
        for path in sorted(directory.glob("*_annotation.json")):
            annotation = _load_annotation(path)
            if annotation.get("lines"):
                paths.append(path)
    return paths[:limit] if limit > 0 else paths


def instance_losses(
    model,
    images,
    targets,
    max_instances: int,
    diversity_weight: float = 0.0,
    diversity_margin: float = 0.55,
):
    output = model(images)
    query_logits = output["mask_logits"]
    query_probability = query_logits.sigmoid()
    aux_probability = output["aux_logits"].sigmoid()
    union_probability = 0.5 * query_probability.amax(dim=1, keepdim=True) + 0.5 * aux_probability
    union = targets["instances"].amax(dim=1, keepdim=True)
    union_loss = _loss(union_probability.float(), union[:, 0].float())
    aux_loss = _loss(aux_probability.float(), union[:, 0].float())
    query_union_loss = _loss(
        query_probability.float().amax(dim=1, keepdim=True),
        union[:, 0].float(),
    )

    resized_targets = F.interpolate(
        targets["instances"].float().flatten(0, 1)[:, None],
        size=query_logits.shape[-2:],
        mode="nearest",
    ).unflatten(0, (images.shape[0], max_instances)).squeeze(2)
    instance_terms = []
    objectness_targets = torch.zeros_like(output["objectness_logits"])
    for batch_index, count in enumerate(targets["count"].tolist()):
        count = int(count)
        if count == 0:
            continue
        predicted = query_probability[batch_index]
        target_masks = resized_targets[batch_index, :count] > 0.5
        costs = torch.empty((predicted.shape[0], count), device=images.device)
        for query_index in range(predicted.shape[0]):
            for target_index in range(count):
                candidate = predicted[query_index]
                target = target_masks[target_index]
                intersection = (candidate * target).sum()
                dice = (2 * intersection + 1e-6) / (candidate.sum() + target.sum() + 1e-6)
                costs[query_index, target_index] = 1 - dice
        rows, columns = linear_sum_assignment(costs.detach().float().cpu().numpy())
        for query_index, target_index in zip(rows, columns):
            logits = query_logits[batch_index, query_index]
            target = target_masks[target_index].float()
            bce = F.binary_cross_entropy_with_logits(
                logits,
                target,
                pos_weight=torch.tensor(5.0, device=images.device),
            )
            probability = logits.sigmoid()
            dice = 1 - (2 * (probability * target).sum() + 1e-6) / (
                probability.sum() + target.sum() + 1e-6
            )
            instance_terms.append(bce + dice)
            objectness_targets[batch_index, query_index] = 1.0
    instance_loss = torch.stack(instance_terms).mean() if instance_terms else union_loss * 0
    objectness_loss = F.binary_cross_entropy_with_logits(
        output["objectness_logits"], objectness_targets
    )
    flat_probability = query_probability.float().flatten(2)
    intersection = torch.bmm(
        flat_probability, flat_probability.transpose(1, 2)
    )
    area = flat_probability.sum(dim=2)
    union = area[:, :, None] + area[:, None, :] - intersection
    pairwise_iou = intersection / (union + 1e-6)
    query_count = pairwise_iou.shape[1]
    upper = torch.triu_indices(
        query_count, query_count, offset=1, device=images.device
    )
    excessive_overlap = F.relu(
        pairwise_iou[:, upper[0], upper[1]] - float(diversity_margin)
    )
    diversity_loss = excessive_overlap.mean()
    total = (
        union_loss
        + aux_loss
        + 0.25 * query_union_loss
        + instance_loss
        + 0.2 * objectness_loss
        + float(diversity_weight) * diversity_loss
    )
    return total, {
        "union": float(union_loss.detach()),
        "aux": float(aux_loss.detach()),
        "instance": float(instance_loss.detach()),
        "objectness": float(objectness_loss.detach()),
        "diversity": float(diversity_loss.detach()),
    }


def _rasterize_global(points, shape, offset, thickness=5):
    return _rasterize(
        [(x + offset[0], y + offset[1]) for x, y in points],
        shape,
        thickness=thickness,
    )


@torch.inference_mode()
def validate_instance_lr(model, records, data_root: Path, image_size: int):
    device = next(model.parameters()).device
    scores = []
    for record in records:
        image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
        annotation = _load_annotation(record["annotation_path"])
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = image[y0:y1, x0:x1]
        rgb = cv2.cvtColor(cv2.resize(crop, (image_size, image_size)), cv2.COLOR_BGR2RGB)
        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(tensor)
        query_logits = output["mask_logits"].float()
        query_probability = F.interpolate(
            query_logits.sigmoid(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0]
        objectness = output["objectness_logits"][0].float()
        selected = torch.topk(objectness, k=min(len(annotation.get("lines", {})), query_probability.shape[0])).indices
        predicted_masks = [
            _rasterize_global(
                mask_to_polyline((query_probability[index] >= 0.5).cpu().numpy()),
                image.shape,
                (x0, y0),
            )
            for index in selected.tolist()
        ]
        gt_masks = []
        for line in annotation.get("lines", {}).values():
            points = [tuple(point["pixel"]) for point in line.get("points", []) if "pixel" in point]
            gt_masks.append(_rasterize_points(points, image.shape))
        if not gt_masks or not predicted_masks:
            scores.append(0.0)
            continue
        matrix = np.asarray([
            [
                float(np.logical_and(gt, pred).sum() / max(1, np.logical_or(gt, pred).sum()))
                for pred in predicted_masks
            ]
            for gt in gt_masks
        ])
        rows, columns = linear_sum_assignment(-matrix)
        matched = [float(matrix[row, column]) for row, column in zip(rows, columns)]
        scores.append(sum(value >= 0.5 for value in matched) / len(gt_masks))
    return float(np.mean(scores)) if scores else 0.0


@torch.inference_mode()
def validate_union_iou(model, records, image_size: int, threshold: float = 0.25):
    device = next(model.parameters()).device
    intersection = union = 0
    for record in records:
        image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
        annotation = _load_annotation(record["annotation_path"])
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = image[y0:y1, x0:x1]
        rgb = cv2.cvtColor(
            cv2.resize(crop, (image_size, image_size)),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(tensor)
        query_probability = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
        probability = 0.5 * query_probability + 0.5 * output["aux_logits"].sigmoid()
        probability = F.interpolate(
            probability,
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].float().cpu().numpy()
        target = np.zeros(crop.shape[:2], dtype=np.uint8)
        for line in annotation.get("lines", {}).values():
            points = [
                (point["pixel"][0] - x0, point["pixel"][1] - y0)
                for point in line.get("points", [])
                if "pixel" in point
            ]
            target = np.maximum(target, _rasterize(points, crop.shape, thickness=3))
        prediction = probability >= threshold
        gt = target > 0
        intersection += int((prediction & gt).sum())
        union += int((prediction | gt).sum())
    return float(intersection / union) if union else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"))
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--real-repeats", type=int, default=8)
    parser.add_argument("--synthetic-dir", type=Path, action="append")
    parser.add_argument(
        "--synthetic-limit",
        type=int,
        default=0,
        help="deterministic total path limit across synthetic directories",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--diversity-weight", type=float, default=0.0)
    parser.add_argument("--diversity-margin", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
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
    real_dataset = L1InstanceDataset(
        train_records, args.image_size, args.real_repeats, True
    )
    datasets = [real_dataset]
    synthetic_paths = []
    if args.synthetic_dir:
        synthetic_paths = _collect_synthetic_paths(
            args.synthetic_dir, args.synthetic_limit
        )
        datasets.append(
            PersistedSyntheticInstanceDataset(
                synthetic_paths,
                args.image_size,
                augment=True,
                max_instances=real_dataset.max_instances,
            )
        )
    train_dataset = ConcatDataset(datasets)
    max_instances = real_dataset.max_instances
    print(json.dumps({
        "real_train_samples": len(real_dataset),
        "synthetic_train_samples": len(synthetic_paths),
        "train_samples": len(train_dataset),
        "validation_panels": len(val_records),
    }), flush=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    model = Mask2FormerStyleModel(
        encoder_name="mit_b3", hidden_dim=256, n_queries=12, dec_layers=3
    )
    model.load_state_dict(payload["model"], strict=True)
    model.to(device)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=0.05,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_lr = -1.0
    stale = 0
    rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.eval()
        started = time.perf_counter()
        totals = {
            "loss": 0.0,
            "union": 0.0,
            "aux": 0.0,
            "instance": 0.0,
            "objectness": 0.0,
            "diversity": 0.0,
        }
        for step, batch in enumerate(train_loader, 1):
            images = batch["image"].to(device, non_blocking=True)
            targets = {
                "instances": batch["instances"].to(device, non_blocking=True),
                "count": batch["count"].to(device, non_blocking=True),
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss, parts = instance_losses(
                    model,
                    images,
                    targets,
                    max_instances,
                    diversity_weight=args.diversity_weight,
                    diversity_margin=args.diversity_margin,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            totals["loss"] += float(loss.detach())
            for key, value in parts.items():
                totals[key] += value
            if step % 50 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "steps": len(train_loader), **{k: round(v / step, 5) for k, v in totals.items()}}), flush=True)
        metrics = {
            "epoch": epoch,
            "train_loss": totals["loss"] / max(1, len(train_loader)),
            "instance": totals["instance"] / max(1, len(train_loader)),
            "val_instance_lr05": validate_instance_lr(model, val_records, args.data_root, args.image_size),
            "val_union_iou": validate_union_iou(model, val_records, args.image_size),
            "seconds": time.perf_counter() - started,
        }
        rows.append(metrics)
        print("VALIDATION", json.dumps(metrics), flush=True)
        with (args.output / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        model_payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": {
                "encoder": "mit_b3",
                "hidden_dim": 256,
                "n_queries": 12,
                "dec_layers": 3,
                "official_checkpoint": False,
                "inference_head": "instance",
                "training": (
                    "L1 + synthetic Hungarian instance fine-tune"
                    if synthetic_paths
                    else "L1 Hungarian instance fine-tune"
                ),
                "synthetic_dirs": [
                    str(path) for path in (args.synthetic_dir or [])
                ],
                "diversity_weight": args.diversity_weight,
                "diversity_margin": args.diversity_margin,
            },
            "metrics": metrics,
        }
        torch.save(model_payload, args.output / "last.pt")
        if metrics["val_instance_lr05"] > best_lr:
            best_lr = metrics["val_instance_lr05"]
            stale = 0
            torch.save(model_payload, args.output / "instance_best.pt")
        else:
            stale += 1
        if epoch >= 3 and stale >= args.patience:
            print(f"early stop at epoch {epoch}", flush=True)
            break
    print(f"finished best_val_instance_lr05={best_lr:.4f}", flush=True)


if __name__ == "__main__":
    main()
