#!/usr/bin/env python3
"""E2: train only a centerline head from ordered L1 polylines."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from torch.utils.data import ConcatDataset

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader, Dataset

try:
    from skimage.morphology import skeletonize
except ImportError:  # pragma: no cover - environment fallback
    skeletonize = None

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.centerline_model import (  # noqa: E402
    CenterlineMask2Former,
    HighResolutionCenterlineModel,
)
from scripts.train_l1_foreground import (  # noqa: E402
    MEAN,
    STD,
    _augment_color,
    _load_annotation,
    _loss,
    _rasterize,
    _plot_crop,
    _split_records,
)


def _write_progress(output: Path, payload: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "progress.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _centerline_binary(image_shape, annotation, x0, y0, thickness=1):
    mask = np.zeros(image_shape[:2], np.uint8)
    for line in annotation.get("lines", {}).values():
        points = [
            [int(round(point["pixel"][0] - x0)), int(round(point["pixel"][1] - y0))]
            for point in line.get("points", [])
            if "pixel" in point
        ]
        if len(points) >= 2:
            cv2.polylines(
                mask,
                [np.asarray(points, np.int32).reshape((-1, 1, 2))],
                False,
                1,
                int(thickness),
                cv2.LINE_AA,
            )
    return mask


def _target_tensors(crop, centerline, foreground, image_size):
    rgb = cv2.cvtColor(
        cv2.resize(crop, (image_size, image_size)),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    target = cv2.resize(
        centerline,
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.float32)
    target = cv2.GaussianBlur(
        target, (0, 0), sigmaX=1.0, sigmaY=1.0
    )
    target /= max(float(target.max()), 1e-6)
    target_mask = target >= 0.05
    distance = distance_transform_edt(~target_mask)
    distance = np.minimum(distance, 8.0).astype(np.float32) / 8.0
    foreground_target = cv2.resize(
        foreground,
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.float32)
    return {
        "image": torch.from_numpy(rgb.transpose(2, 0, 1)),
        "centerline": torch.from_numpy(target),
        "centerline_distance": torch.from_numpy(distance),
        "foreground": torch.from_numpy(foreground_target),
    }


def _augment_centerline(crop, centerline, foreground):
    crop = _augment_color(crop)
    height, width = crop.shape[:2]
    if random.random() < 0.5:
        crop = cv2.flip(crop, 1)
        centerline = cv2.flip(centerline, 1)
        foreground = cv2.flip(foreground, 1)
    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2),
        random.uniform(-2.0, 2.0),
        random.uniform(0.94, 1.06),
    )
    crop = cv2.warpAffine(
        crop,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=(255, 255, 255),
    )
    centerline = cv2.warpAffine(
        centerline,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
    )
    foreground = cv2.warpAffine(
        foreground,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
    )
    return crop, centerline, foreground


def _foreground_union(image_shape, annotation, x0, y0):
    mask = np.zeros(image_shape[:2], np.uint8)
    for line in annotation.get("lines", {}).values():
        points = [
            (point["pixel"][0] - x0, point["pixel"][1] - y0)
            for point in line.get("points", [])
            if "pixel" in point
        ]
        if len(points) >= 2:
            mask = np.maximum(mask, _rasterize(points, image_shape[:2], thickness=3))
    return mask


class CenterlineDataset(Dataset):
    def __init__(self, records, image_size, repeats, augment):
        self.records = records
        self.image_size = int(image_size)
        self.repeats = int(repeats)
        self.augment = augment
        self.memory = [
            (
                cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR),
                _load_annotation(record["annotation_path"]),
            )
            for record in records
        ]

    def __len__(self):
        return len(self.records) * self.repeats

    def __getitem__(self, index):
        image, annotation = self.memory[index % len(self.records)]
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = np.array(image[y0:y1, x0:x1], copy=True)
        centerline = _centerline_binary(
            image.shape, annotation, x0, y0, thickness=2
        )[y0:y1, x0:x1]
        foreground = _foreground_union(image.shape, annotation, x0, y0)[y0:y1, x0:x1]
        if self.augment:
            crop, centerline, foreground = _augment_centerline(
                crop, centerline, foreground
            )
        return _target_tensors(
            crop,
            centerline,
            foreground,
            self.image_size,
        )


class PseudoCenterlineDataset(Dataset):
    def __init__(self, manifest: Path, repeats: int, image_size: int):
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        self.rows = [
            row for row in rows
            if row["split"] == "train" and row["grade"] == "A" and row.get("label_file")
        ]
        self.repeats = int(repeats)
        self.image_size = int(image_size)
        self.memory = []
        for row in self.rows:
            label = json.loads(Path(row["label_file"]).read_text())
            image = cv2.imread(str(label["image_path"]), cv2.IMREAD_COLOR)
            self.memory.append((image, label))

    def __len__(self):
        return len(self.rows) * self.repeats

    def __getitem__(self, index):
        image, label = self.memory[index % len(self.rows)]
        centerline = np.zeros(image.shape[:2], np.uint8)
        foreground = np.zeros(image.shape[:2], np.uint8)
        for curve in label.get("curves", []):
            points = np.rint(np.asarray(curve.get("pixel_points", []))).astype(np.int32)
            if len(points) < 2:
                continue
            cv2.polylines(centerline, [points.reshape((-1, 1, 2))], False, 1, 1, cv2.LINE_AA)
            cv2.polylines(foreground, [points.reshape((-1, 1, 2))], False, 1, 3, cv2.LINE_AA)
        crop, centerline, foreground = _augment_centerline(
            image, centerline, foreground
        )
        return _target_tensors(
            crop,
            centerline,
            foreground,
            self.image_size,
        )


class SyntheticCenterlineDataset(Dataset):
    """Use exact synthetic or annotation-only simulated charts."""

    def __init__(self, annotation_paths, image_size: int):
        self.annotation_paths = list(annotation_paths)
        self.image_size = int(image_size)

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
            raise FileNotFoundError(annotation_path.parent / annotation["image_path"])
        centerline = np.zeros(image.shape[:2], np.uint8)
        foreground = np.zeros(image.shape[:2], np.uint8)
        for line in annotation.get("lines", {}).values():
            points = np.rint(np.asarray([
                point["pixel"]
                for point in line.get("points", [])
                if "pixel" in point
            ])).astype(np.int32)
            if len(points) < 2:
                continue
            polyline = points.reshape((-1, 1, 2))
            cv2.polylines(
                centerline,
                [polyline],
                False,
                1,
                2,
                cv2.LINE_AA,
            )
            mask_path = line.get("mask_path")
            if mask_path:
                visible = cv2.imread(
                    str(annotation_path.parent / mask_path),
                    cv2.IMREAD_GRAYSCALE,
                )
                if visible is not None:
                    foreground = np.maximum(foreground, visible)
                    continue
            cv2.polylines(
                foreground,
                [polyline],
                False,
                1,
                3,
                cv2.LINE_AA,
            )
        crop, centerline, foreground = _augment_centerline(
            image, centerline, foreground
        )
        return _target_tensors(
            crop,
            centerline,
            foreground,
            self.image_size,
        )


class ManifestCenterlineDataset(Dataset):
    """Read union or instance manifest panels for centerline supervision."""

    def __init__(self, manifest_path: Path, image_size: int):
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.output_root = Path(manifest_path).parent
        self.panels = [
            panel for panel in payload.get("panels", [])
            if panel.get("split", "train") == "train"
        ]
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.panels)

    def __getitem__(self, index):
        panel = self.panels[index]
        image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(panel["source_image"])
        x0, y0, x1, y1 = panel["crop_box"]
        crop = np.array(image[y0:y1, x0:x1], copy=True)
        centerline = np.zeros(crop.shape[:2], np.uint8)
        foreground = np.zeros(crop.shape[:2], np.uint8)
        for instance in panel.get("instances", []):
            points = np.rint(np.asarray(instance.get("polyline", []))).astype(np.int32)
            if len(points) >= 2:
                cv2.polylines(
                    centerline,
                    [points.reshape((-1, 1, 2))],
                    False,
                    1,
                    2,
                    cv2.LINE_AA,
                )
            mask_path = instance.get("mask_path")
            if mask_path:
                visible = cv2.imread(
                    str(self.output_root / mask_path),
                    cv2.IMREAD_GRAYSCALE,
                )
                if visible is not None:
                    foreground = np.maximum(foreground, visible)
            elif len(points) >= 2:
                cv2.polylines(
                    foreground,
                    [points.reshape((-1, 1, 2))],
                    False,
                    1,
                    3,
                    cv2.LINE_AA,
                )
        crop, centerline, foreground = _augment_centerline(
            crop, centerline, foreground
        )
        return _target_tensors(
            crop,
            centerline,
            foreground,
            self.image_size,
        )


def centerline_loss(logits, target, distance=None):
    target = F.interpolate(
        target[:, None], size=logits.shape[-2:], mode="bilinear", align_corners=False
    )[:, 0]
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        target = target.float()
        if distance is not None:
            distance = F.interpolate(
                distance[:, None],
                size=logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[:, 0].float()
            pixel_weight = 1.0 + 3.0 * (1.0 - distance)
        else:
            pixel_weight = torch.ones_like(target)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            target,
            weight=pixel_weight,
            pos_weight=torch.tensor(8.0, device=logits.device),
        )
        probability = logits.sigmoid()
        dice = 1 - (2 * (probability * target).sum() + 1e-6) / (
            probability.sum() + target.sum() + 1e-6
        )
        if distance is None:
            return bce + dice
        soft_distance = (probability * distance).sum() / (
            probability.sum() + 1e-6
        )
        return bce + dice + 0.1 * soft_distance


@torch.inference_mode()
def validate_centerline(
    model,
    records,
    data_root,
    image_size,
    tolerance_px: float = 2.0,
):
    model.eval()
    f1_scores = []
    strict_f1_scores = []
    precision_scores = []
    recall_scores = []
    chamfers = []
    for record in records:
        image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
        annotation = _load_annotation(record["annotation_path"])
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = image[y0:y1, x0:x1]
        target = _centerline_binary(image.shape, annotation, x0, y0)[y0:y1, x0:x1] > 0
        rgb = cv2.cvtColor(cv2.resize(crop, (image_size, image_size)), cv2.COLOR_BGR2RGB)
        rgb = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(tensor)["centerline_logits"]
        probability = F.interpolate(
            logits.float().sigmoid(), size=crop.shape[:2], mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        predicted = probability >= 0.5
        if skeletonize is not None and predicted.any():
            predicted = skeletonize(predicted)
        if skeletonize is not None and target.any():
            target = skeletonize(target)
        intersection = (predicted & target).sum()
        precision = intersection / max(1, predicted.sum())
        recall = intersection / max(1, target.sum())
        strict_f1_scores.append(
            float(2 * precision * recall / max(1e-6, precision + recall))
        )
        if predicted.any() and target.any():
            distance_to_target = distance_transform_edt(~target)
            distance_to_predicted = distance_transform_edt(~predicted)
            tolerant_precision = float(
                (distance_to_target[predicted] <= tolerance_px).mean()
            )
            tolerant_recall = float(
                (distance_to_predicted[target] <= tolerance_px).mean()
            )
            precision_scores.append(tolerant_precision)
            recall_scores.append(tolerant_recall)
            f1_scores.append(float(
                2 * tolerant_precision * tolerant_recall
                / max(1e-6, tolerant_precision + tolerant_recall)
            ))
            chamfers.append(float(
                0.5 * (
                    distance_to_target[predicted].mean()
                    + distance_to_predicted[target].mean()
                )
            ))
        else:
            precision_scores.append(0.0)
            recall_scores.append(0.0)
            f1_scores.append(0.0)
    return {
        "centerline_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "centerline_strict_f1": (
            float(np.mean(strict_f1_scores))
            if strict_f1_scores else 0.0
        ),
        "centerline_precision": (
            float(np.mean(precision_scores))
            if precision_scores else 0.0
        ),
        "centerline_recall": (
            float(np.mean(recall_scores))
            if recall_scores else 0.0
        ),
        "centerline_chamfer_px": float(np.mean(chamfers)) if chamfers else float("inf"),
        "centerline_tolerance_px": float(tolerance_px),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--real-repeats", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze-base", action="store_true")
    parser.add_argument("--union-weight", type=float, default=0.5)
    parser.add_argument("--centerline-weight", type=float, default=1.0)
    parser.add_argument("--pseudo-manifest", type=Path)
    parser.add_argument(
        "--pseudo-manifest-extra",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--pseudo-repeats", type=int, default=4)
    parser.add_argument(
        "--synthetic-dir",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--synthetic-limit", type=int, default=0)
    parser.add_argument(
        "--extra-train-manifest",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--architecture",
        choices=["centerline-head", "highres"],
        default="centerline-head",
    )
    parser.add_argument("--centerline-width", type=int, default=64)
    parser.add_argument("--eval-tolerance-px", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    training_manifests = [
        path for path in [
            args.pseudo_manifest,
            *args.pseudo_manifest_extra,
            *args.extra_train_manifest,
        ]
        if path is not None
    ]
    if any(
        "l2" in str(path).lower() or "l2" in path.name.lower()
        for path in training_manifests
    ):
        raise ValueError("l2_benchmark_training_forbidden")
    _write_progress(args.output, {
        "stage": "starting",
        "epoch": 0,
        "epochs": int(args.epochs),
        "progress": 0.0,
        "timestamp": time.time(),
    })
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
    real_dataset = CenterlineDataset(
        train_records, args.image_size, args.real_repeats, augment=True
    )
    datasets = [real_dataset]
    if args.pseudo_manifest and args.pseudo_manifest.is_file():
        pseudo_dataset = PseudoCenterlineDataset(
            args.pseudo_manifest, args.pseudo_repeats, args.image_size
        )
        if len(pseudo_dataset):
            datasets.append(pseudo_dataset)
            print(
                json.dumps({
                    "pseudo_panels": len(pseudo_dataset.rows),
                    "pseudo_repeats": args.pseudo_repeats,
                }),
                flush=True,
            )
    for pseudo_manifest in args.pseudo_manifest_extra:
        if not pseudo_manifest.is_file():
            raise FileNotFoundError(pseudo_manifest)
        pseudo_dataset = PseudoCenterlineDataset(
            pseudo_manifest, args.pseudo_repeats, args.image_size
        )
        if len(pseudo_dataset):
            datasets.append(pseudo_dataset)
            print(
                json.dumps({
                    "pseudo_manifest": str(pseudo_manifest),
                    "pseudo_panels": len(pseudo_dataset.rows),
                    "pseudo_repeats": args.pseudo_repeats,
                }),
                flush=True,
            )
    annotation_paths = []
    for synthetic_dir in args.synthetic_dir:
        if not synthetic_dir.is_dir():
            raise FileNotFoundError(synthetic_dir)
        for annotation_path in sorted(
            synthetic_dir.glob("*_annotation.json")
        ):
            annotation = _load_annotation(annotation_path)
            if annotation.get("lines"):
                metadata = annotation.get("synthetic_metadata") or {}
                if metadata.get("plot_crop") is not True:
                    raise ValueError(
                        "synthetic_plot_crop_required:"
                        f"{annotation_path}"
                    )
                annotation_paths.append(annotation_path)
    if args.synthetic_limit > 0:
        annotation_paths = annotation_paths[: args.synthetic_limit]
    if annotation_paths:
        synthetic_dataset = SyntheticCenterlineDataset(
            annotation_paths,
            args.image_size,
        )
        datasets.append(synthetic_dataset)
        print(
            json.dumps({
                "synthetic_samples": len(synthetic_dataset),
                "synthetic_dirs": [
                    str(path) for path in args.synthetic_dir
                ],
            }),
            flush=True,
        )
    for extra_manifest in args.extra_train_manifest:
        if not extra_manifest.is_file():
            raise FileNotFoundError(extra_manifest)
        extra_dataset = ManifestCenterlineDataset(
            extra_manifest,
            args.image_size,
        )
        if len(extra_dataset):
            datasets.append(extra_dataset)
            print(
                json.dumps({
                    "extra_train_manifest": str(extra_manifest),
                    "panels": len(extra_dataset),
                }),
                flush=True,
            )
    dataset = ConcatDataset(datasets)
    print(
        json.dumps({
            "train_samples": len(dataset),
            "real_samples": len(real_dataset),
            "datasets": len(datasets),
        }),
        flush=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    model = (
        HighResolutionCenterlineModel(
            centerline_width=max(32, int(args.centerline_width))
        )
        if args.architecture == "highres"
        else CenterlineMask2Former()
    ).cuda()
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    non_center_missing = [
        key for key in missing
        if not key.startswith(("centerline_head.", "centerline_decoder."))
    ]
    if non_center_missing or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch missing={non_center_missing} unexpected={unexpected}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if args.unfreeze_base:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(False)
    else:
        if args.architecture == "highres":
            for parameter in model.centerline_decoder.parameters():
                parameter.requires_grad_(True)
        else:
            for parameter in model.centerline_head.parameters():
                parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    best_f1 = -1.0
    stale = 0
    rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.eval()
        started = time.perf_counter()
        total_loss = 0.0
        for step, batch in enumerate(loader, 1):
            image = batch["image"].cuda(non_blocking=True)
            target = batch["centerline"].cuda(non_blocking=True)
            distance = batch["centerline_distance"].cuda(non_blocking=True)
            foreground_target = batch["foreground"].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(image)
                logits = output["centerline_logits"][:, 0]
                center_loss = centerline_loss(logits, target, distance)
                if args.unfreeze_base:
                    union_probability = output["mask_logits"].sigmoid().amax(
                        dim=1, keepdim=True
                    )
                    union_loss = _loss(union_probability.float(), foreground_target.float())
                    loss = (
                        float(args.centerline_weight) * center_loss
                        + float(args.union_weight) * union_loss
                    )
                else:
                    loss = center_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach())
            if step % 50 == 0:
                _write_progress(args.output, {
                    "stage": "training",
                    "epoch": epoch,
                    "epochs": int(args.epochs),
                    "step": step,
                    "steps_per_epoch": len(loader),
                    "progress": (
                        (epoch - 1) + step / max(1, len(loader))
                    ) / max(1, int(args.epochs)),
                    "loss": total_loss / step,
                    "timestamp": time.time(),
                })
                print(json.dumps({
                    "epoch": epoch, "step": step, "steps": len(loader),
                    "loss": round(total_loss / step, 5),
                }), flush=True)
        metrics = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, len(loader)),
            **validate_centerline(
                model,
                val_records,
                args.data_root,
                args.image_size,
                tolerance_px=args.eval_tolerance_px,
            ),
            "seconds": time.perf_counter() - started,
        }
        rows.append(metrics)
        print("VALIDATION", json.dumps(metrics), flush=True)
        _write_progress(args.output, {
            "stage": "epoch_complete",
            "epoch": epoch,
            "epochs": int(args.epochs),
            "progress": epoch / max(1, int(args.epochs)),
            "metrics": metrics,
            "timestamp": time.time(),
        })
        with (args.output / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        checkpoint = {
            "model": model.state_dict(),
            "config": {
                "encoder": "mit_b3",
                "hidden_dim": 256,
                "n_queries": 12,
                "dec_layers": 3,
                "official_checkpoint": False,
                "inference_head": "query",
                "centerline_head": True,
                "architecture": args.architecture,
                "centerline_decoder": args.architecture == "highres",
                "centerline_width": (
                    int(args.centerline_width)
                    if args.architecture == "highres"
                    else None
                ),
                "unfreeze_base": bool(args.unfreeze_base),
                "training": (
                    "ordered-polyline full-resolution centerline decoder"
                    if args.architecture == "highres"
                    else "ordered-polyline centerline head only"
                ),
                "centerline_target": "2px gaussian heatmap",
                "centerline_loss": (
                    "distance-weighted BCE + Dice + soft distance"
                ),
                "eval_tolerance_px": float(args.eval_tolerance_px),
                "pseudo_manifest": (
                    str(args.pseudo_manifest)
                    if args.pseudo_manifest else None
                ),
                "pseudo_manifest_extra": [
                    str(path) for path in args.pseudo_manifest_extra
                ],
                "synthetic_dirs": [
                    str(path) for path in args.synthetic_dir
                ],
                "extra_train_manifests": [
                    str(path) for path in args.extra_train_manifest
                ],
            },
            "epoch": epoch,
            "metrics": metrics,
        }
        torch.save(checkpoint, args.output / "last.pt")
        if metrics["centerline_f1"] > best_f1:
            best_f1 = metrics["centerline_f1"]
            torch.save(checkpoint, args.output / "centerline_best.pt")
            stale = 0
        else:
            stale += 1
        if (
            epoch >= int(args.min_epochs)
            and stale >= int(args.patience)
        ):
            print(
                f"early stop at epoch {epoch}: validation F1 did not improve",
                flush=True,
            )
            break
    _write_progress(args.output, {
        "stage": "finished",
        "epoch": len(rows),
        "epochs": int(args.epochs),
        "progress": 1.0,
        "best_val_centerline_f1": best_f1,
        "timestamp": time.time(),
    })
    print(json.dumps({"best_val_centerline_f1": best_f1}), flush=True)


if __name__ == "__main__":
    main()
