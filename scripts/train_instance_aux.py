#!/usr/bin/env python3
"""Train query-instance masks with overlap ignore and centerline auxiliary loss."""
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
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path  # noqa: E402

ensure_matcurvs_import_path()

from matcurvs_patch.centerline_model import HighResolutionCenterlineModel  # noqa: E402
from matcurvs_patch.embedding_model import (  # noqa: E402
    IndependentEmbeddingCenterlineModel,
)
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from matcurvs_patch.centerline_model import centerline_loss  # noqa: E402
from scripts.train_l1_foreground import (  # noqa: E402
    MEAN,
    STD,
    _augment_color,
    _load_annotation,
    _loss,
    _rasterize,
)


def _centerline(points, shape) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    if len(points) >= 2:
        array = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [array], False, 1, 1, cv2.LINE_8)
    return mask


def _geometry_augment(image, instances, centerline, ignore):
    image = _augment_color(image)
    height, width = image.shape[:2]
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        instances = [cv2.flip(mask, 1) for mask in instances]
        centerline = cv2.flip(centerline, 1)
        ignore = cv2.flip(ignore, 1)
    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2),
        random.uniform(-2.0, 2.0),
        random.uniform(0.94, 1.06),
    )
    image = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=(255, 255, 255),
    )
    instances = [
        cv2.warpAffine(
            mask, matrix, (width, height), flags=cv2.INTER_NEAREST
        )
        for mask in instances
    ]
    centerline = cv2.warpAffine(
        centerline, matrix, (width, height), flags=cv2.INTER_NEAREST
    )
    ignore = cv2.warpAffine(
        ignore, matrix, (width, height), flags=cv2.INTER_NEAREST
    )
    return image, instances, centerline, ignore


def _prepare(
    image,
    instances,
    centerline,
    ignore,
    image_size,
    max_instances,
    query_valid,
):
    rgb = cv2.cvtColor(
        cv2.resize(image, (image_size, image_size)),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    resized_instances = [
        cv2.resize(
            mask,
            (image_size, image_size),
            interpolation=cv2.INTER_NEAREST,
        )
        for mask in instances[:max_instances]
    ]
    padded = np.zeros(
        (max_instances, image_size, image_size),
        dtype=np.float32,
    )
    if resized_instances:
        padded[:len(resized_instances)] = (
            np.stack(resized_instances) > 0
        ).astype(np.float32)
    union = padded.max(axis=0)
    center_target = cv2.resize(
        centerline,
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.float32)
    center_target = cv2.GaussianBlur(
        center_target, (0, 0), sigmaX=1.0, sigmaY=1.0
    )
    center_target /= max(1e-6, float(center_target.max()))
    center_ignore = center_target < 0.05
    distance = distance_transform_edt(center_ignore)
    distance = np.minimum(distance, 8.0).astype(np.float32) / 8.0
    ignore_target = cv2.resize(
        ignore,
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    )
    return {
        "image": torch.from_numpy(rgb.transpose(2, 0, 1)),
        "instances": torch.from_numpy(padded),
        "count": torch.tensor(
            min(len(instances), max_instances),
            dtype=torch.long,
        ),
        "union": torch.from_numpy(union),
        "centerline": torch.from_numpy(center_target),
        "centerline_distance": torch.from_numpy(distance),
        "ignore": torch.from_numpy((ignore_target > 0).astype(np.float32)),
        "query_valid": torch.tensor(float(query_valid)),
    }


class ManifestInstanceDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        image_size: int,
        repeats: int,
        augment: bool,
        max_instances: int = 12,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.panels = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )["panels"]
        self.image_size = int(image_size)
        self.repeats = int(repeats)
        self.augment = bool(augment)
        self.max_instances = int(max_instances)

    def __len__(self):
        return len(self.panels) * self.repeats

    def __getitem__(self, index):
        panel = self.panels[index % len(self.panels)]
        image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = panel["crop_box"]
        crop = np.array(image[y0:y1, x0:x1], copy=True)
        instances = []
        centerline = np.zeros(crop.shape[:2], np.uint8)
        for instance in panel["instances"][:self.max_instances]:
            mask = cv2.imread(
                str(self.root / instance["mask_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            center = cv2.imread(
                str(self.root / instance["centerline_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            if mask is None or center is None:
                continue
            instances.append((mask > 0).astype(np.uint8))
            centerline = np.maximum(centerline, center)
        ignore = cv2.imread(
            str(self.root / panel["ignore_path"]),
            cv2.IMREAD_GRAYSCALE,
        )
        if ignore is None:
            ignore = np.zeros(crop.shape[:2], np.uint8)
        if self.augment and instances:
            crop, instances, centerline, ignore = _geometry_augment(
                crop, instances, centerline, ignore
            )
        return _prepare(
            crop,
            instances,
            centerline,
            ignore,
            self.image_size,
            self.max_instances,
            True,
        )


class SyntheticInstanceDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        image_size: int,
        max_instances: int = 12,
    ) -> None:
        self.paths = list(paths)
        self.image_size = int(image_size)
        self.max_instances = int(max_instances)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        annotation_path = self.paths[index]
        annotation = _load_annotation(annotation_path)
        image = cv2.imread(
            str(annotation_path.parent / annotation["image_path"]),
            cv2.IMREAD_COLOR,
        )
        instances = []
        centerline = np.zeros(image.shape[:2], np.uint8)
        for line in annotation.get("lines", {}).values():
            points = [
                tuple(point["pixel"])
                for point in line.get("points", [])
                if "pixel" in point
            ]
            mask_path = line.get("mask_path")
            mask = cv2.imread(
                str(annotation_path.parent / mask_path),
                cv2.IMREAD_GRAYSCALE,
            ) if mask_path else None
            if mask is None and len(points) >= 2:
                mask = _rasterize(points, image.shape, thickness=3)
            if mask is not None and int(mask.sum()) > 0:
                instances.append((mask > 0).astype(np.uint8))
                centerline = np.maximum(
                    centerline,
                    _centerline(points, image.shape),
                )
        count = np.zeros(image.shape[:2], np.uint8)
        for mask in instances:
            count += mask
        ignore = ((count > 1) * 255).astype(np.uint8)
        if instances:
            image, instances, centerline, ignore = _geometry_augment(
                image, instances, centerline, ignore
            )
        return _prepare(
            image,
            instances,
            centerline,
            ignore,
            self.image_size,
            self.max_instances,
            True,
        )


class AuxUnionDataset(Dataset):
    def __init__(self, manifest_path: Path, image_size: int) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.panels = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )["panels"]
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.panels)

    def __getitem__(self, index):
        panel = self.panels[index]
        image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = panel["crop_box"]
        crop = np.array(image[y0:y1, x0:x1], copy=True)
        union = np.zeros(crop.shape[:2], np.uint8)
        centerline = np.zeros(crop.shape[:2], np.uint8)
        for instance in panel.get("instances", []):
            mask = cv2.imread(
                str(self.root / instance["mask_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            center = cv2.imread(
                str(self.root / instance["centerline_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            if mask is not None:
                union = np.maximum(union, mask)
            if center is not None:
                centerline = np.maximum(centerline, center)
        return _prepare(
            crop,
            [],
            centerline,
            np.zeros(crop.shape[:2], np.uint8),
            self.image_size,
            12,
            False,
        ) | {
            "union": torch.from_numpy(
                cv2.resize(
                    union,
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.float32) / 255.0
            )
        }


def _valid_instance_loss(logits, target, valid):
    denominator = valid.sum().clamp_min(1.0)
    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
    )
    bce = (bce * valid).sum() / denominator
    probability = logits.sigmoid()
    dice = 1 - (
        2 * (probability * target * valid).sum() + 1e-6
    ) / (
        (probability * valid).sum()
        + (target * valid).sum()
        + 1e-6
    )
    return bce + dice


def instance_aux_loss(output, targets, centerline_weight):
    query_logits = output["mask_logits"]
    query_probability = query_logits.sigmoid()
    union = targets["union"]
    valid = 1.0 - targets["ignore"]
    output_size = query_logits.shape[-2:]
    union_low = F.interpolate(
        union[:, None],
        size=output_size,
        mode="nearest",
    )[:, 0]
    valid_low = 1.0 - F.interpolate(
        targets["ignore"][:, None],
        size=output_size,
        mode="nearest",
    )[:, 0]
    union_prediction = query_probability.amax(dim=1, keepdim=True)
    union_loss = _valid_instance_loss(
        union_prediction[:, 0],
        union_low,
        valid_low,
    )
    aux_loss = _valid_instance_loss(
        output["aux_logits"][:, 0],
        union_low,
        valid_low,
    )
    resized_targets = F.interpolate(
        targets["instances"].flatten(0, 1)[:, None],
        size=query_logits.shape[-2:],
        mode="nearest",
    ).unflatten(0, targets["instances"].shape[:2]).squeeze(2)
    resized_ignore = F.interpolate(
        targets["ignore"][:, None],
        size=query_logits.shape[-2:],
        mode="nearest",
    )[:, 0]
    instance_terms = []
    objectness_targets = torch.zeros_like(output["objectness_logits"])
    for batch_index, count in enumerate(targets["count"].tolist()):
        if count == 0 or targets["query_valid"][batch_index] < 0.5:
            continue
        predicted = query_probability[batch_index]
        target_masks = resized_targets[batch_index, :count] > 0.5
        costs = torch.zeros(
            (predicted.shape[0], count),
            device=predicted.device,
        )
        for query_index in range(predicted.shape[0]):
            for target_index in range(count):
                candidate = predicted[query_index]
                target = target_masks[target_index]
                intersection = (candidate * target).sum()
                denominator = candidate.sum() + target.sum()
                costs[query_index, target_index] = 1 - (
                    2 * intersection + 1e-6
                ) / (denominator + 1e-6)
        rows, columns = linear_sum_assignment(
            costs.detach().float().cpu().numpy()
        )
        valid_mask = 1.0 - resized_ignore[batch_index]
        for query_index, target_index in zip(rows, columns):
            instance_terms.append(_valid_instance_loss(
                query_logits[batch_index, query_index],
                target_masks[target_index].float(),
                valid_mask,
            ))
            objectness_targets[batch_index, query_index] = 1.0
    instance_loss = (
        torch.stack(instance_terms).mean()
        if instance_terms
        else union_loss * 0
    )
    objectness_raw = F.binary_cross_entropy_with_logits(
        output["objectness_logits"],
        objectness_targets,
        reduction="none",
    ).mean(dim=1)
    objectness_loss = (
        objectness_raw * targets["query_valid"]
    ).sum() / targets["query_valid"].sum().clamp_min(1.0)
    center = centerline_loss(
        output["centerline_logits"][:, 0],
        targets["centerline"],
        targets["centerline_distance"],
    )
    total = (
        union_loss
        + 0.2 * aux_loss
        + instance_loss
        + 0.2 * objectness_loss
        + centerline_weight * center
    )
    return total, {
        "union": float(union_loss.detach()),
        "aux": float(aux_loss.detach()),
        "instance": float(instance_loss.detach()),
        "objectness": float(objectness_loss.detach()),
        "centerline": float(center.detach()),
    }


@torch.inference_mode()
def validate_manifest(model, manifest_path, image_size):
    dataset = ManifestInstanceDataset(
        manifest_path,
        image_size,
        repeats=1,
        augment=False,
    )
    model.eval()
    scores = []
    ious = []
    centerline_f1_scores = []
    centerline_chamfers = []
    for index in range(len(dataset.panels)):
        panel = dataset.panels[index]
        item = dataset[index]
        image = item["image"].unsqueeze(0).cuda()
        output = model(image)
        query = output["mask_logits"].sigmoid()[0]
        count = int(item["count"])
        selected = torch.topk(
            output["objectness_logits"][0].float(),
            k=min(count, query.shape[0]),
        ).indices
        crop_shape = (
            panel["crop_box"][3] - panel["crop_box"][1],
            panel["crop_box"][2] - panel["crop_box"][0],
        )
        centerline_probability = F.interpolate(
            output["centerline_logits"].float().sigmoid(),
            size=crop_shape,
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        centerline_target = cv2.resize(
            item["centerline"].numpy(),
            (crop_shape[1], crop_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0.1
        centerline_prediction = centerline_probability >= 0.5
        if centerline_prediction.any() and centerline_target.any():
            to_target = distance_transform_edt(~centerline_target)
            to_pred = distance_transform_edt(~centerline_prediction)
            precision = float(
                (to_target[centerline_prediction] <= 2.0).mean()
            )
            recall = float(
                (to_pred[centerline_target] <= 2.0).mean()
            )
            centerline_f1_scores.append(
                2 * precision * recall / max(1e-9, precision + recall)
            )
            centerline_chamfers.append(float(0.5 * (
                to_target[centerline_prediction].mean()
                + to_pred[centerline_target].mean()
            )))
        else:
            centerline_f1_scores.append(0.0)
            centerline_chamfers.append(float("inf"))
        predicted = []
        for query_index in selected.tolist():
            probability = F.interpolate(
                query[query_index][None, None],
                size=crop_shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0].cpu().numpy()
            predicted.append(
                _rasterize(
                    mask_to_polyline(probability >= 0.5),
                    tuple(crop_shape),
                    thickness=5,
                ) > 0
            )
        targets = []
        for instance_index in range(count):
            targets.append(
                cv2.resize(
                    item["instances"][instance_index].numpy(),
                    (crop_shape[1], crop_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0.5
            )
        if not targets or not predicted:
            scores.append(0.0)
            continue
        matrix = np.asarray([
            [
                float((target & pred).sum() / max(1, (target | pred).sum()))
                for pred in predicted
            ]
            for target in targets
        ])
        rows, columns = linear_sum_assignment(-matrix)
        matched = [
            float(matrix[row, column])
            for row, column in zip(rows, columns)
        ]
        scores.append(sum(value >= 0.5 for value in matched) / len(targets))
        union_target = np.logical_or.reduce(targets)
        union_pred = np.logical_or.reduce(predicted)
        ious.append(float(
            (union_target & union_pred).sum()
            / max(1, (union_target | union_pred).sum())
        ))
    return {
        "val_instance_lr05": float(np.mean(scores)),
        "val_union_iou": float(np.mean(ious)),
        "val_centerline_f1": float(np.mean(centerline_f1_scores)),
        "val_centerline_chamfer": float(np.mean(centerline_chamfers)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-dir", type=Path, action="append")
    parser.add_argument("--synthetic-limit", type=int, default=1000)
    parser.add_argument("--aux-manifest", type=Path, action="append")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--real-repeats", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--centerline-weight", type=float, default=0.2)
    parser.add_argument(
        "--model-architecture",
        choices=["highres", "embedding"],
        default="highres",
    )
    parser.add_argument(
        "--stage",
        choices=["joint", "centerline", "query"],
        default="joint",
    )
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    max_instances = 12
    datasets = [ManifestInstanceDataset(
        args.train_manifest,
        args.image_size,
        args.real_repeats,
        True,
        max_instances,
    )]
    synthetic_paths = []
    if args.synthetic_dir:
        for directory in args.synthetic_dir:
            for annotation_path in sorted(
                directory.glob("*_annotation.json")
            ):
                if _load_annotation(annotation_path).get("lines"):
                    synthetic_paths.append(annotation_path)
        synthetic_paths = synthetic_paths[:args.synthetic_limit]
        datasets.append(SyntheticInstanceDataset(
            synthetic_paths,
            args.image_size,
            max_instances,
        ))
    for manifest in args.aux_manifest or []:
        datasets.append(AuxUnionDataset(manifest, args.image_size))
    train_dataset = ConcatDataset(datasets)
    print(json.dumps({
        "train_samples": len(train_dataset),
        "synthetic_samples": len(synthetic_paths),
        "aux_manifests": [
            str(path) for path in (args.aux_manifest or [])
        ],
    }), flush=True)
    loader = DataLoader(
        train_dataset,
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
            centerline_width=int(
                payload.get("config", {}).get("centerline_width", 64)
            )
        )
        if args.model_architecture == "highres"
        else IndependentEmbeddingCenterlineModel(
            embedding_dim=int(
                payload.get("config", {}).get("embedding_dim", 16)
            )
        )
    ).cuda()
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    invalid_missing = [
        key for key in missing
        if not key.startswith((
            "centerline_decoder.",
            "centerline_head.",
            "embedding_decoder.",
            "embedding_head.",
            "precision_decoder.",
        ))
    ]
    if invalid_missing or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch missing={invalid_missing} unexpected={unexpected}"
        )
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    if args.stage == "centerline":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        centerline_modules = [
            module for name, module in (
                ("centerline_decoder", getattr(
                    model, "centerline_decoder", None
                )),
                ("centerline_head", getattr(
                    model, "centerline_head", None
                )),
            )
            if module is not None
        ]
        for module in centerline_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
    elif args.stage == "query":
        for module_name in (
            "centerline_decoder",
            "centerline_head",
            "embedding_decoder",
            "embedding_head",
            "precision_decoder",
        ):
            module = getattr(model, module_name, None)
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.05,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    rows = []
    best_lr = -1.0
    best_centerline = -1.0
    best_selection_score = -1.0
    stale = 0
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
            "centerline": 0.0,
        }
        for step, batch in enumerate(loader, 1):
            images = batch["image"].cuda(non_blocking=True)
            targets = {
                key: batch[key].cuda(non_blocking=True)
                for key in (
                    "instances",
                    "count",
                    "union",
                    "centerline",
                    "centerline_distance",
                    "ignore",
                    "query_valid",
                )
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(images)
            loss, parts = instance_aux_loss(
                output,
                targets,
                args.centerline_weight,
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                1.0,
            )
            scaler.step(optimizer)
            scaler.update()
            totals["loss"] += float(loss.detach())
            for key, value in parts.items():
                totals[key] += value
            if step % 50 == 0:
                print(json.dumps({
                    "epoch": epoch,
                    "step": step,
                    "steps": len(loader),
                    **{
                        key: round(value / step, 5)
                        for key, value in totals.items()
                    },
                }), flush=True)
        validation = validate_manifest(
            model,
            args.val_manifest,
            args.image_size,
        )
        metrics = {
            "epoch": epoch,
            **{
                key: value / max(1, len(loader))
                for key, value in totals.items()
            },
            **validation,
            "seconds": time.perf_counter() - started,
        }
        rows.append(metrics)
        print("VALIDATION", json.dumps(metrics), flush=True)
        with (args.output / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": {
                "encoder": "mit_b3",
                "hidden_dim": 256,
                "n_queries": 12,
                "dec_layers": 3,
                "official_checkpoint": False,
                "inference_head": "query",
                "overlap_ignore": True,
                "centerline_auxiliary": True,
                "training_stage": args.stage,
                "model_architecture": args.model_architecture,
                "train_manifest": str(args.train_manifest),
                "val_manifest": str(args.val_manifest),
                "synthetic_dirs": [
                    str(path) for path in (args.synthetic_dir or [])
                ],
                "aux_manifests": [
                    str(path) for path in (args.aux_manifest or [])
                ],
            },
            "metrics": metrics,
        }
        best_lr = max(best_lr, metrics["val_instance_lr05"])
        best_centerline = max(
            best_centerline,
            metrics["val_centerline_f1"],
        )
        select_centerline = args.stage == "centerline"
        selection_score = (
            metrics["val_centerline_f1"]
            if select_centerline
            else metrics["val_instance_lr05"]
        )
        improved = selection_score > best_selection_score
        checkpoint["selection_score"] = selection_score
        torch.save(checkpoint, args.output / "last.pt")
        if improved:
            best_selection_score = selection_score
            stale = 0
            torch.save(checkpoint, args.output / "instance_aux_best.pt")
        else:
            stale += 1
        if epoch >= 2 and stale >= args.patience:
            print(f"early stop at epoch {epoch}", flush=True)
            break
    print(json.dumps({
        "best_val_instance_lr05": best_lr,
        "best_val_centerline_f1": best_centerline,
    }), flush=True)


if __name__ == "__main__":
    main()
