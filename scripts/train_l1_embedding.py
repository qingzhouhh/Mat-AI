#!/usr/bin/env python3
"""Train centerline and discriminative pixel embeddings for curve instances."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shlex
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path  # noqa: E402
from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    sha256_file,
    write_json,
)
from matcurvs_patch.model_optimization.dataset import load_governed_dataset  # noqa: E402
from matcurvs_patch.model_optimization.embedding import (  # noqa: E402
    validate_embedding_records,
)
from matcurvs_patch.model_optimization.synthetic import (  # noqa: E402
    build_synthetic_usage_snapshot,
    load_versioned_synthetic_dataset,
    stratified_synthetic_sample,
)

ensure_matcurvs_import_path()

from matdeplot.polyline import mask_to_polyline  # noqa: E402
from matcurvs_patch.embedding_model import (  # noqa: E402
    EmbeddingCenterlineMask2Former,
    IndependentEmbeddingCenterlineModel,
    PrecisionEmbeddingCenterlineModel,
)
from matcurvs_patch.centerline_model import centerline_loss  # noqa: E402
from scripts.train_l1_foreground import (  # noqa: E402
    MEAN,
    STD,
    _augment_color,
    _load_annotation,
    _loss,
    _plot_crop,
    _rasterize,
    _split_records,
)


def _write_progress(output: Path, payload: dict) -> None:
    path = output / "progress.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _centerline(points, shape) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    if len(points) >= 2:
        array = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [array], False, 1, 1, cv2.LINE_AA)
    return mask


def _prepare_targets(image, instances, centerline, image_size, max_instances):
    rgb = cv2.cvtColor(
        cv2.resize(image, (image_size, image_size)),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    resized_instances = [
        cv2.resize(
            instance,
            (image_size, image_size),
            interpolation=cv2.INTER_NEAREST,
        )
        for instance in instances[:max_instances]
    ]
    padded = np.zeros((max_instances, image_size, image_size), np.float32)
    if resized_instances:
        padded[: len(resized_instances)] = (
            np.stack(resized_instances) > 0
        ).astype(np.float32)
    centerline_target = cv2.resize(
        centerline,
        (image_size, image_size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(np.float32)
    centerline_target = cv2.GaussianBlur(
        centerline_target, (0, 0), sigmaX=1.5, sigmaY=1.5
    )
    centerline_target /= max(float(centerline_target.max()), 1e-6)
    union = padded.max(axis=0)
    return {
        "image": torch.from_numpy(rgb.transpose(2, 0, 1)),
        "instances": torch.from_numpy(padded),
        "centerline": torch.from_numpy(centerline_target),
        "union": torch.from_numpy(union),
        "count": torch.tensor(min(len(instances), max_instances), dtype=torch.long),
    }


def _augment_targets(image, instances, centerline):
    image = _augment_color(image)
    height, width = image.shape[:2]
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        instances = [cv2.flip(mask, 1) for mask in instances]
        centerline = cv2.flip(centerline, 1)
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
        cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
        for mask in instances
    ]
    centerline = cv2.warpAffine(
        centerline, matrix, (width, height), flags=cv2.INTER_NEAREST
    )
    return image, instances, centerline


class RealEmbeddingDataset(Dataset):
    def __init__(self, records, image_size, repeats, max_instances=8):
        self.records = records
        self.image_size = int(image_size)
        self.repeats = int(repeats)
        self.max_instances = int(max_instances)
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
        instances = []
        centerline = np.zeros(crop.shape[:2], np.uint8)
        curve_points = []
        if isinstance(annotation.get("curves"), list):
            for curve in annotation["curves"]:
                if not isinstance(curve, dict):
                    continue
                curve_points.append([
                    (float(point[0]) - x0, float(point[1]) - y0)
                    for point in curve.get("pixel_points", [])
                    if isinstance(point, (list, tuple)) and len(point) >= 2
                ])
        else:
            for line in annotation.get("lines", {}).values():
                curve_points.append([
                    (point["pixel"][0] - x0, point["pixel"][1] - y0)
                    for point in line.get("points", [])
                    if isinstance(point, dict) and "pixel" in point
                ])
        for points in curve_points:
            if len(points) >= 2:
                instances.append(_rasterize(points, crop.shape, thickness=3))
                centerline = np.maximum(
                    centerline, _centerline(points, crop.shape)
                )
        crop, instances, centerline = _augment_targets(
            crop, instances, centerline
        )
        return _prepare_targets(
            crop,
            instances,
            centerline,
            self.image_size,
            self.max_instances,
        )


class SyntheticEmbeddingDataset(Dataset):
    def __init__(self, paths, image_size, max_instances=8):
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
            instance = None
            mask_path = line.get("mask_path")
            if mask_path:
                instance = cv2.imread(
                    str(annotation_path.parent / mask_path),
                    cv2.IMREAD_GRAYSCALE,
                )
            if instance is None and len(points) >= 2:
                instance = _rasterize(points, image.shape, thickness=3)
            if instance is not None and int(instance.sum()) > 0:
                instances.append(instance.astype(np.uint8))
                centerline = np.maximum(
                    centerline, _centerline(points, image.shape)
                )
        image, instances, centerline = _augment_targets(
            image, instances, centerline
        )
        return _prepare_targets(
            image,
            instances,
            centerline,
            self.image_size,
            self.max_instances,
        )


class VersionedSyntheticEmbeddingDataset(Dataset):
    """Read task-governed synthetic instances and centerlines."""

    def __init__(self, rows, image_size, repeats=1, max_instances=8):
        self.rows = list(rows)
        self.image_size = int(image_size)
        self.repeats = int(repeats)
        self.max_instances = int(max_instances)

    def __len__(self):
        return len(self.rows) * self.repeats

    def __getitem__(self, index):
        row = self.rows[index % len(self.rows)]
        annotation = _load_annotation(Path(row["annotation_path"]))
        image = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row["image_path"])
        root = Path(row["dataset_dir"])
        instances = []
        centerline = np.zeros(image.shape[:2], np.uint8)
        curves = []
        if isinstance(annotation.get("curves"), list):
            for curve in annotation["curves"]:
                if not isinstance(curve, dict):
                    continue
                points = [
                    (float(point[0]), float(point[1]))
                    for point in curve.get("pixel_points") or []
                    if isinstance(point, (list, tuple)) and len(point) >= 2
                ]
                curves.append({
                    "points": points,
                    "mask_path": curve.get("mask_path"),
                    "centerline_path": curve.get("centerline_path"),
                })
        else:
            for line in (annotation.get("lines") or {}).values():
                points = [
                    (float(point["pixel"][0]), float(point["pixel"][1]))
                    for point in line.get("points") or []
                    if isinstance(point, dict) and "pixel" in point
                ]
                curves.append({
                    "points": points,
                    "mask_path": line.get("mask_path"),
                    "centerline_path": line.get("centerline_path"),
                })
        for curve in curves:
            points = curve["points"]
            if len(points) < 2:
                continue
            instance = None
            mask_path = curve.get("mask_path")
            if mask_path:
                mask_file = (root / mask_path).resolve()
                if mask_file.is_relative_to(root.resolve()) and mask_file.is_file():
                    instance = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if instance is None or instance.shape[:2] != image.shape[:2]:
                instance = _rasterize(points, image.shape, thickness=3)
            if instance is None or int(instance.sum()) <= 0:
                continue
            instances.append((instance > 0).astype(np.uint8))
            center = None
            center_path = curve.get("centerline_path")
            if center_path:
                center_file = (root / center_path).resolve()
                if center_file.is_relative_to(root.resolve()) and center_file.is_file():
                    center = cv2.imread(str(center_file), cv2.IMREAD_GRAYSCALE)
            if center is None or center.shape[:2] != image.shape[:2]:
                center = _centerline(points, image.shape)
            centerline = np.maximum(centerline, (center > 0).astype(np.uint8))
        image, instances, centerline = _augment_targets(
            image,
            instances,
            centerline,
        )
        return _prepare_targets(
            image,
            instances,
            centerline,
            self.image_size,
            self.max_instances,
        )


class ManifestEmbeddingDataset(Dataset):
    """Read persistent instance-v1 masks and centerlines."""

    def __init__(
        self,
        manifest_path: Path,
        image_size: int,
        repeats: int = 1,
        augment: bool = False,
        max_instances: int = 8,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.output_root = self.manifest_path.parent
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.panels = payload.get("panels", [])
        self.image_size = int(image_size)
        self.repeats = int(repeats)
        self.augment = bool(augment)
        self.max_instances = int(max_instances)

    def __len__(self):
        return len(self.panels) * self.repeats

    def __getitem__(self, index):
        panel = self.panels[index % len(self.panels)]
        image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(panel["source_image"])
        x0, y0, x1, y1 = panel["crop_box"]
        crop = np.array(image[y0:y1, x0:x1], copy=True)
        instances = []
        centerline = np.zeros(crop.shape[:2], dtype=np.uint8)
        for instance in panel["instances"][: self.max_instances]:
            mask = cv2.imread(
                str(self.output_root / instance["mask_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            center = cv2.imread(
                str(self.output_root / instance["centerline_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            if mask is None or center is None:
                continue
            instances.append((mask > 0).astype(np.uint8))
            centerline = np.maximum(centerline, (center > 0).astype(np.uint8))
        if self.augment and instances:
            crop, instances, centerline = _augment_targets(
                crop, instances, centerline
            )
        return _prepare_targets(
            crop,
            instances,
            centerline,
            self.image_size,
            self.max_instances,
        )


def _collect_synthetic_paths(directories: list[Path], limit: int) -> list[Path]:
    paths = []
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.glob("*_annotation.json")):
            annotation = _load_annotation(path)
            if annotation.get("lines"):
                paths.append(path)
    return paths[:limit] if limit > 0 else paths


def _governed_records(view, split: str) -> list[dict]:
    records = []
    for row in view.records(split):
        records.append({
            "stem": str(row["source_id"]),
            "article": str(row["paper_id"]),
            "sample_id": str(row["sample_id"]),
            "image_path": view.image_path(row),
            "annotation_path": view.normalized_annotation_path(row),
            "difficulty_tags": list(row.get("difficulty_tags") or []),
        })
    return records


def _selection_tuple(metrics: dict, mode: str) -> tuple[float, float, float, float]:
    lr05 = float(metrics.get("val_embedding_lr05") or 0.0)
    coverage = float(metrics.get("instance_pixel_coverage") or 0.0)
    centerline = float(metrics.get("centerline_f1") or 0.0)
    purity = float(metrics.get("val_embedding_purity") or 0.0)
    if mode == "centerline_f1":
        return (centerline, lr05, coverage, purity)
    if mode == "composite":
        return (0.7 * lr05 + 0.3 * centerline, lr05, centerline, purity)
    return (lr05, coverage, centerline, purity)


def discriminative_embedding_loss(
    embeddings,
    instance_targets,
    margin: float = 1.5,
    max_pixels_per_instance: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, instance_count = instance_targets.shape[:2]
    resized = F.interpolate(
        instance_targets.flatten(0, 1)[:, None],
        size=embeddings.shape[-2:],
        mode="nearest",
    ).unflatten(0, (batch_size, instance_count)).squeeze(2)
    overlap = resized.sum(dim=1, keepdim=True) > 1.0
    pull_terms = []
    centers = []
    for batch_index in range(embeddings.shape[0]):
        image_centers = []
        feature = embeddings[batch_index].permute(1, 2, 0)
        flat_feature = feature.reshape(-1, feature.shape[-1])
        for instance_index in range(resized.shape[1]):
            mask = resized[batch_index, instance_index] > 0.5
            mask = mask & ~overlap[batch_index, 0]
            indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
            if len(indices) < 4:
                continue
            if len(indices) > int(max_pixels_per_instance):
                selected = torch.randperm(
                    len(indices), device=indices.device
                )[:int(max_pixels_per_instance)]
                indices = indices[selected]
            pixels = flat_feature[indices]
            center = pixels.mean(dim=0)
            image_centers.append(center)
            pull_terms.append((pixels - center).pow(2).sum(dim=1).mean())
        centers.append(image_centers)
    pull = (
        torch.stack(pull_terms).mean()
        if pull_terms
        else embeddings.sum() * 0
    )
    push_terms = []
    regularizer_terms = []
    for image_centers in centers:
        if image_centers:
            center_tensor = torch.stack(image_centers)
            regularizer_terms.append(center_tensor.norm(dim=1).mean())
            if len(image_centers) >= 2:
                distance = torch.cdist(center_tensor, center_tensor)
                upper = torch.triu_indices(
                    len(image_centers),
                    len(image_centers),
                    offset=1,
                    device=distance.device,
                )
                push_terms.extend(
                    F.relu(float(margin) - distance[upper[0], upper[1]]).pow(2)
                )
    push = (
        torch.stack(push_terms).mean()
        if push_terms
        else embeddings.sum() * 0
    )
    regularizer = (
        torch.stack(regularizer_terms).mean()
        if regularizer_terms
        else embeddings.sum() * 0
    )
    return pull, push, regularizer


def train_loss(
    output,
    targets,
    embedding_weight,
    centerline_weight,
    margin,
    aux_weight=0.1,
    precision_weight=0.0,
    precision_alpha=0.7,
    precision_beta=0.3,
):
    query_probability = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
    aux_probability = output["aux_logits"].sigmoid()
    precision_logits = output.get("precision_logits")
    precision_probability = (
        precision_logits.sigmoid()
        if precision_logits is not None
        else query_probability
    )
    union = _loss(
        precision_probability.float(), targets["union"].float()
    ) + float(aux_weight) * _loss(
        aux_probability.float(), targets["union"].float()
    )
    center = centerline_loss(
        output["centerline_logits"][:, 0],
        targets["centerline"].float(),
    )
    pull, push, regularizer = discriminative_embedding_loss(
        output["embeddings"].float(),
        targets["instances"].float(),
        margin=margin,
    )
    embedding = pull + push + 0.001 * regularizer
    precision = precision_probability.float()
    target = F.interpolate(
        targets["union"].float()[:, None],
        size=precision.shape[-2:],
        mode="nearest",
    )
    true_positive = (precision * target).sum()
    false_positive = (precision * (1.0 - target)).sum()
    false_negative = ((1.0 - precision) * target).sum()
    tversky = (true_positive + 1e-6) / (
        true_positive
        + float(precision_alpha) * false_positive
        + float(precision_beta) * false_negative
        + 1e-6
    )
    precision_loss = 1.0 - tversky
    total = (
        union
        + float(centerline_weight) * center
        + float(embedding_weight) * embedding
        + float(precision_weight) * precision_loss
    )
    return total, {
        "union": float(union.detach()),
        "centerline": float(center.detach()),
        "pull": float(pull.detach()),
        "push": float(push.detach()),
        "embedding": float(embedding.detach()),
        "precision_loss": float(precision_loss.detach()),
    }


def _iou(first, second):
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


@torch.inference_mode()
def validate_embedding_lr(
    model,
    records,
    image_size,
    threshold=0.25,
    foreground_mode="query",
):
    """Backward-compatible LR@0.5 helper backed by the governed evaluator."""
    summary, _ = validate_embedding_records(
        model,
        records,
        image_size=image_size,
        foreground_threshold=threshold,
        foreground_mode=foreground_mode,
    )
    return float(summary["embedding_lr05"])


@torch.inference_mode()
def validate_embedding_manifest(
    model,
    manifest_path: Path,
    image_size: int,
    threshold: float = 0.25,
    foreground_mode: str = "query",
    include_panel_rows: bool = False,
):
    model.eval()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    output_root = Path(manifest_path).parent
    device = next(model.parameters()).device
    lr_scores = []
    purity_scores = []
    centerline_f1_scores = []
    chamfers = []
    foreground_ious = []
    foreground_recalls = []
    instance_coverages = []
    panel_rows = []
    for panel in manifest.get("panels", []):
        image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = panel["crop_box"]
        crop = image[y0:y1, x0:x1]
        rgb = cv2.cvtColor(
            cv2.resize(crop, (image_size, image_size)),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            output = model(tensor)
        query_probability = output["mask_logits"].sigmoid().amax(
            dim=1, keepdim=True
        )
        if foreground_mode == "precision" and "precision_logits" in output:
            foreground_probability = output["precision_logits"].sigmoid()
        elif foreground_mode == "aux":
            foreground_probability = output["aux_logits"].sigmoid()
        elif foreground_mode == "fused":
            foreground_probability = (
                0.5 * query_probability
                + 0.5 * output["aux_logits"].sigmoid()
            )
        else:
            foreground_probability = query_probability
        foreground_probability = F.interpolate(
            foreground_probability,
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].float().cpu().numpy()
        embeddings = F.interpolate(
            output["embeddings"].float(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0].cpu().numpy()
        centerline_probability = F.interpolate(
            output["centerline_logits"].float().sigmoid(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        gt_masks = []
        centerline_target = np.zeros(crop.shape[:2], dtype=bool)
        primary_target = np.full(crop.shape[:2], -1, dtype=np.int16)
        overlaps = np.zeros(crop.shape[:2], dtype=np.uint8)
        for instance_index, instance in enumerate(panel["instances"]):
            points = [tuple(point) for point in instance.get("polyline", [])]
            mask = _rasterize(points, crop.shape, thickness=5) > 0
            gt_masks.append(mask)
            overlaps += mask.astype(np.uint8)
            primary_target[(mask) & (primary_target < 0)] = instance_index
            center = cv2.imread(
                str(output_root / instance["centerline_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            if center is not None:
                centerline_target |= center > 0
        primary_target[overlaps > 1] = -1
        gt_union = overlaps > 0
        predicted_centerline = centerline_probability >= 0.5
        intersection = (predicted_centerline & centerline_target).sum()
        precision = intersection / max(1, predicted_centerline.sum())
        recall = intersection / max(1, centerline_target.sum())
        centerline_f1 = float(
            2 * precision * recall / max(1e-6, precision + recall)
        )
        centerline_f1_scores.append(centerline_f1)
        centerline_chamfer = 100.0
        if predicted_centerline.any() and centerline_target.any():
            distance_to_target = distance_transform_edt(~centerline_target)
            centerline_chamfer = float(
                distance_to_target[predicted_centerline].mean()
            )
            chamfers.append(centerline_chamfer)

        foreground = foreground_probability >= threshold
        foreground_fraction = float(foreground.mean())
        centerline_mean_probability = float(centerline_probability.mean())
        centerline_high_fraction = float(
            (centerline_probability >= 0.5).mean()
        )
        foreground_intersection = (foreground & gt_union).sum()
        foreground_union = (foreground | gt_union).sum()
        foreground_iou = float(
            foreground_intersection / max(1, foreground_union)
        )
        foreground_recall = float(
            foreground_intersection / max(1, gt_union.sum())
        )
        foreground_ious.append(foreground_iou)
        foreground_recalls.append(foreground_recall)
        ys, xs = np.where(foreground)
        k = len(gt_masks)
        if k == 0 or len(xs) < max(50, k * 10):
            lr_scores.append(0.0)
            purity_scores.append(0.0)
            instance_coverages.append(0.0)
            if include_panel_rows:
                panel_rows.append({
                    "image_id": str(panel["image_id"]),
                    "n_gt": k,
                    "n_pred": 0,
                    "lr05": 0.0,
                    "lr06": 0.0,
                    "lr07": 0.0,
                    "mean_matched_iou": 0.0,
                    "purity": 0.0,
                    "centerline_precision": float(precision),
                    "centerline_recall": float(recall),
                    "centerline_f1": centerline_f1,
                    "centerline_chamfer_px": centerline_chamfer,
                    "foreground_iou": foreground_iou,
                    "foreground_recall": foreground_recall,
                    "instance_pixel_coverage": 0.0,
                    "axis_source": "manifest",
                    "error": "insufficient_foreground",
                    "predicted_polylines": [],
                    "inference_features": {
                        "foreground_fraction": foreground_fraction,
                        "centerline_mean_probability": (
                            centerline_mean_probability
                        ),
                        "centerline_high_fraction": (
                            centerline_high_fraction
                        ),
                        "embedding_silhouette": 0.0,
                        "cluster_balance": 0.0,
                    },
                })
            continue
        features = embeddings[:, ys, xs].T
        labels = KMeans(
            n_clusters=k,
            n_init=5,
            random_state=42,
        ).fit_predict(features)
        cluster_sizes = np.bincount(labels, minlength=k)
        cluster_balance = float(
            cluster_sizes.min() / max(1, cluster_sizes.max())
        )
        embedding_silhouette = 0.0
        if k > 1 and len(features) >= 20:
            rng = np.random.default_rng(42)
            if len(features) > 2000:
                sample = rng.choice(len(features), 2000, replace=False)
                silhouette_features = features[sample]
                silhouette_labels = labels[sample]
            else:
                silhouette_features = features
                silhouette_labels = labels
            if len(np.unique(silhouette_labels)) > 1:
                embedding_silhouette = float(silhouette_score(
                    silhouette_features,
                    silhouette_labels,
                    sample_size=min(1000, len(silhouette_features)),
                    random_state=42,
                ))
        cluster_masks = []
        for cluster_index in range(k):
            cluster_mask = np.zeros(crop.shape[:2], dtype=bool)
            cluster_mask[
                ys[labels == cluster_index],
                xs[labels == cluster_index],
            ] = True
            cluster_masks.append(cluster_mask)
        coverages = []
        for target in gt_masks:
            area = max(1, int(target.sum()))
            coverages.append(max(
                float((target & cluster).sum() / area)
                for cluster in cluster_masks
            ) if cluster_masks else 0.0)
        instance_coverage = float(np.mean(coverages))
        instance_coverages.append(instance_coverage)
        predictions = []
        predicted_polylines = []
        for cluster_index in range(k):
            cluster = np.zeros(crop.shape[:2], dtype=np.uint8)
            cluster[ys[labels == cluster_index], xs[labels == cluster_index]] = 1
            polyline = [
                [float(x), float(y)]
                for x, y in mask_to_polyline(cluster)
            ]
            predicted_polylines.append(polyline)
            predictions.append(
                _rasterize(
                    polyline,
                    crop.shape,
                    thickness=5,
                ) > 0
            )
        matrix = np.asarray([
            [_iou(target, predicted) for predicted in predictions]
            for target in gt_masks
        ])
        rows, columns = linear_sum_assignment(-matrix)
        matched = [
            float(matrix[row, column]) for row, column in zip(rows, columns)
        ]
        panel_lr05 = sum(value >= 0.5 for value in matched) / max(1, k)
        panel_lr06 = sum(value >= 0.6 for value in matched) / max(1, k)
        panel_lr07 = sum(value >= 0.7 for value in matched) / max(1, k)
        lr_scores.append(panel_lr05)
        target_labels = primary_target[ys, xs]
        valid = target_labels >= 0
        purity = 0.0
        if valid.any():
            correct = 0
            for cluster_index in np.unique(labels[valid]):
                selected = valid & (labels == cluster_index)
                if not selected.any():
                    continue
                counts = np.bincount(target_labels[selected])
                correct += int(counts.max())
            purity = correct / max(1, int(valid.sum()))
        purity_scores.append(purity)
        if include_panel_rows:
            panel_rows.append({
                "image_id": str(panel["image_id"]),
                "n_gt": k,
                "n_pred": len(predictions),
                "lr05": float(panel_lr05),
                "lr06": float(panel_lr06),
                "lr07": float(panel_lr07),
                "mean_matched_iou": (
                    float(np.mean(matched)) if matched else 0.0
                ),
                "purity": float(purity),
                "centerline_precision": float(precision),
                "centerline_recall": float(recall),
                "centerline_f1": centerline_f1,
                "centerline_chamfer_px": centerline_chamfer,
                "foreground_iou": foreground_iou,
                "foreground_recall": foreground_recall,
                "instance_pixel_coverage": instance_coverage,
                "axis_source": "manifest",
                "predicted_polylines": predicted_polylines,
                "inference_features": {
                    "foreground_fraction": foreground_fraction,
                    "centerline_mean_probability": (
                        centerline_mean_probability
                    ),
                    "centerline_high_fraction": (
                        centerline_high_fraction
                    ),
                    "embedding_silhouette": embedding_silhouette,
                    "cluster_balance": cluster_balance,
                },
            })
    result = {
        "val_embedding_lr05": (
            float(np.mean(lr_scores)) if lr_scores else 0.0
        ),
        "val_embedding_purity": (
            float(np.mean(purity_scores)) if purity_scores else 0.0
        ),
        "centerline_f1": (
            float(np.mean(centerline_f1_scores))
            if centerline_f1_scores else 0.0
        ),
        "centerline_chamfer_px": (
            float(np.mean(chamfers)) if chamfers else float("inf")
        ),
        "foreground_iou": (
            float(np.mean(foreground_ious)) if foreground_ious else 0.0
        ),
        "foreground_recall": (
            float(np.mean(foreground_recalls)) if foreground_recalls else 0.0
        ),
        "instance_pixel_coverage": (
            float(np.mean(instance_coverages))
            if instance_coverages else 0.0
        ),
    }
    if include_panel_rows:
        result["panel_rows"] = panel_rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            os.environ.get(
                "MATCURVS_DATA_ROOT",
                str(ROOT / "data" / "matcurvs_l1"),
            )
        ),
    )
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--extra-train-manifest", type=Path, action="append")
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument(
        "--governance-dataset",
        type=Path,
        help="validated dataset release; Train is used for training and Validation for selection",
    )
    parser.add_argument("--synthetic-dir", type=Path, action="append")
    parser.add_argument("--synthetic-limit", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--real-repeats", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=8)
    parser.add_argument("--embedding-weight", type=float, default=0.5)
    parser.add_argument("--centerline-weight", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--freeze-base",
        action="store_true",
        help="train only centerline and embedding heads",
    )
    parser.add_argument(
        "--independent-decoder",
        action="store_true",
        help="use a dedicated FPN decoder for pixel embeddings",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--selection-metric",
        choices=("lr05", "centerline_f1", "composite"),
        default="composite",
    )
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-epochs", type=int, default=4)
    parser.add_argument("--val-threshold", type=float, default=0.7)
    parser.add_argument(
        "--foreground-mode",
        choices=["query", "aux", "fused", "precision"],
        default="query",
    )
    parser.add_argument(
        "--precision-decoder",
        action="store_true",
        help="add a dedicated foreground precision decoder",
    )
    parser.add_argument(
        "--precision-only",
        action="store_true",
        help="train only the dedicated precision decoder",
    )
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--precision-weight", type=float, default=0.0)
    parser.add_argument("--precision-alpha", type=float, default=0.7)
    parser.add_argument("--precision-beta", type=float, default=0.3)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        parser.error(
            f"output directory already exists and is not empty: {args.output}; "
            "use a new directory or pass --overwrite"
        )

    governance_snapshot = None
    synthetic_usage_snapshot = None
    if args.governance_dataset:
        if args.train_manifest or args.extra_train_manifest or args.val_manifest:
            parser.error(
                "--governance-dataset cannot be mixed with explicit train/val manifests"
            )
        view = load_governed_dataset(
            args.governance_dataset,
            "embedding_centerline",
            splits=("train", "val"),
        )
        train_records = _governed_records(view, "train")
        val_records = _governed_records(view, "val")
        governance_snapshot = view.snapshot()
        real_dataset = RealEmbeddingDataset(
            train_records,
            args.image_size,
            args.real_repeats,
        )
    else:
        train_records, val_records, _ = _split_records(
            args.data_root,
            args.data_root / "leakage_clean_hold.txt",
            args.seed,
            0.20,
        )
        if args.train_manifest:
            real_dataset = ManifestEmbeddingDataset(
                args.train_manifest,
                args.image_size,
                repeats=args.real_repeats,
                augment=True,
            )
        else:
            real_dataset = RealEmbeddingDataset(
                train_records,
                args.image_size,
                args.real_repeats,
            )
    datasets = [real_dataset]
    for extra_manifest in args.extra_train_manifest or []:
        datasets.append(
            ManifestEmbeddingDataset(
                extra_manifest,
                args.image_size,
                repeats=1,
                augment=True,
            )
        )
    synthetic_paths = []
    synthetic_count = 0
    if args.synthetic_dir:
        if governance_snapshot:
            versioned_records = []
            descriptors = []
            for directory in args.synthetic_dir:
                try:
                    available, descriptor = load_versioned_synthetic_dataset(
                        directory,
                        required_task="instance",
                        require_annotation=True,
                    )
                except (OSError, ValueError) as exc:
                    parser.error(str(exc))
                versioned_records.extend(available)
                descriptors.append(descriptor)
            selected = stratified_synthetic_sample(
                versioned_records,
                limit=int(args.synthetic_limit),
                seed=int(args.seed),
            )
            synthetic_usage_snapshot = build_synthetic_usage_snapshot(
                selected,
                descriptors,
                limit=int(args.synthetic_limit),
                seed=int(args.seed),
                task="embedding_centerline",
            )
            synthetic_count = len(selected)
            datasets.append(
                VersionedSyntheticEmbeddingDataset(
                    selected,
                    args.image_size,
                )
            )
        else:
            synthetic_paths = _collect_synthetic_paths(
                args.synthetic_dir,
                args.synthetic_limit,
            )
            synthetic_count = len(synthetic_paths)
            datasets.append(
                SyntheticEmbeddingDataset(synthetic_paths, args.image_size)
            )
    dataset = ConcatDataset(datasets)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    print(json.dumps({
        "real_samples": len(real_dataset),
        "synthetic_samples": synthetic_count,
        "train_samples": len(dataset),
        "validation_panels": len(val_records),
        "train_manifest": str(args.train_manifest) if args.train_manifest else None,
        "extra_train_manifests": [
            str(path) for path in (args.extra_train_manifest or [])
        ],
        "val_manifest": str(args.val_manifest) if args.val_manifest else None,
        "governance_dataset": (
            str(args.governance_dataset) if args.governance_dataset else None
        ),
        "dataset_usage_snapshot_digest": (
            governance_snapshot["snapshot_digest"]
            if governance_snapshot
            else None
        ),
        "synthetic_usage_snapshot_digest": (
            synthetic_usage_snapshot["snapshot_digest"]
            if synthetic_usage_snapshot
            else None
        ),
    }), flush=True)

    device = torch.device("cuda")
    payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    model_class = (
        PrecisionEmbeddingCenterlineModel
        if args.precision_decoder
        else (
            IndependentEmbeddingCenterlineModel
            if args.independent_decoder
            else EmbeddingCenterlineMask2Former
        )
    )
    model = model_class(embedding_dim=args.embedding_dim).to(device)
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    allowed_missing = (
        "centerline_head.",
        "embedding_head.",
        "embedding_decoder.",
        "precision_decoder.",
        "mask_features",
        "centerline_features",
    )
    invalid_missing = [
        key for key in missing if not key.startswith(allowed_missing)
    ]
    if invalid_missing or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch missing={invalid_missing} unexpected={unexpected}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(not args.freeze_base)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    if args.precision_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.precision_decoder.parameters():
            parameter.requires_grad_(True)
    elif args.freeze_base:
        for parameter in model.centerline_head.parameters():
            parameter.requires_grad_(True)
        embedding_module = (
            model.embedding_decoder
            if hasattr(model, "embedding_decoder")
            else model.embedding_head
        )
        for parameter in embedding_module.parameters():
            parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=0.05,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if governance_snapshot:
        write_json(args.output / "dataset_usage_snapshot.json", governance_snapshot)
    if synthetic_usage_snapshot:
        write_json(
            args.output / "synthetic_usage_snapshot.json",
            synthetic_usage_snapshot,
        )
    training_run = {
        "schema_version": "mat-ai/embedding-training-run/v1",
        "command": shlex.join(sys.argv),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(args.seed),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "epochs": int(args.epochs),
        "initial_checkpoint": {
            "path": str(args.init_checkpoint.resolve()),
            "sha256": sha256_file(args.init_checkpoint),
        },
        "dataset_usage_snapshot_digest": (
            governance_snapshot["snapshot_digest"]
            if governance_snapshot
            else None
        ),
        "synthetic_usage_snapshot_digest": (
            synthetic_usage_snapshot["snapshot_digest"]
            if synthetic_usage_snapshot
            else None
        ),
        "selection_metric": args.selection_metric,
        "training_config": {
            "batch_size": int(args.batch_size),
            "image_size": int(args.image_size),
            "real_repeats": int(args.real_repeats),
            "embedding_dim": int(args.embedding_dim),
            "embedding_weight": float(args.embedding_weight),
            "centerline_weight": float(args.centerline_weight),
            "margin": float(args.margin),
            "learning_rate": float(args.lr),
            "freeze_base": bool(args.freeze_base),
            "independent_decoder": bool(args.independent_decoder),
            "foreground_mode": args.foreground_mode,
            "val_threshold": float(args.val_threshold),
        },
    }
    write_json(args.output / "training_run.json", training_run)
    _write_progress(args.output, {
        "stage": "starting",
        "progress": 0.0,
        "epoch": 0,
        "epochs": int(args.epochs),
        "timestamp": time.time(),
    })
    rows = []
    best_lr = -1.0
    best_purity = -1.0
    best_score = (-1.0, -1.0, -1.0, -1.0)
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.eval()
        totals = {
            "loss": 0.0,
            "union": 0.0,
            "centerline": 0.0,
            "pull": 0.0,
            "push": 0.0,
            "embedding": 0.0,
            "precision_loss": 0.0,
        }
        started = time.perf_counter()
        for step, batch in enumerate(loader, 1):
            images = batch["image"].to(device, non_blocking=True)
            targets = {
                key: batch[key].to(device, non_blocking=True)
                for key in ("instances", "centerline", "union", "count")
            }
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(images)
            loss, parts = train_loss(
                output,
                targets,
                args.embedding_weight,
                args.centerline_weight,
                args.margin,
                aux_weight=args.aux_weight,
                precision_weight=args.precision_weight,
                precision_alpha=args.precision_alpha,
                precision_beta=args.precision_beta,
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scaler.step(optimizer)
            scaler.update()
            totals["loss"] += float(loss.detach())
            for key, value in parts.items():
                totals[key] += value
            if step % 50 == 0:
                _write_progress(args.output, {
                    "stage": "training",
                    "progress": (
                        (epoch - 1) + step / max(1, len(loader))
                    ) / max(1, int(args.epochs)),
                    "epoch": epoch,
                    "epochs": int(args.epochs),
                    "step": step,
                    "steps_per_epoch": len(loader),
                    "loss": totals["loss"] / step,
                    "timestamp": time.time(),
                })
                print(json.dumps({
                    "epoch": epoch,
                    "step": step,
                    "steps": len(loader),
                    **{
                        key: round(value / step, 5)
                        for key, value in totals.items()
                    },
                }), flush=True)
        if args.val_manifest:
            validation = validate_embedding_manifest(
                model,
                args.val_manifest,
                args.image_size,
                threshold=float(args.val_threshold),
                foreground_mode=args.foreground_mode,
            )
        else:
            validation_summary, _ = validate_embedding_records(
                model,
                val_records,
                image_size=args.image_size,
                foreground_threshold=float(args.val_threshold),
                foreground_mode=args.foreground_mode,
            )
            validation = {
                "val_embedding_lr05": validation_summary["embedding_lr05"],
                "val_embedding_lr06": validation_summary["embedding_lr06"],
                "val_embedding_lr07": validation_summary["embedding_lr07"],
                "val_embedding_purity": validation_summary["instance_purity"],
                "instance_pixel_coverage": validation_summary[
                    "instance_pixel_coverage"
                ],
                "mean_matched_iou": validation_summary["mean_matched_iou"],
                "centerline_f1": validation_summary["centerline_f1"],
                "centerline_precision": validation_summary[
                    "centerline_precision"
                ],
                "centerline_recall": validation_summary["centerline_recall"],
                "centerline_chamfer_px": validation_summary[
                    "centerline_chamfer_px"
                ],
                "foreground_iou": validation_summary["foreground_iou"],
                "foreground_recall": validation_summary["foreground_recall"],
            }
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
        _write_progress(args.output, {
            "stage": "epoch_complete",
            "progress": epoch / max(1, int(args.epochs)),
            "epoch": epoch,
            "epochs": int(args.epochs),
            "metrics": metrics,
            "timestamp": time.time(),
        })
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": {
                "encoder": "mit_b3",
                "hidden_dim": 256,
                "n_queries": 12,
                "dec_layers": 3,
                "embedding_dim": args.embedding_dim,
                "centerline_head": True,
                "embedding_head": True,
                "independent_embedding_decoder": bool(
                    args.independent_decoder or args.precision_decoder
                ),
                "precision_decoder": bool(args.precision_decoder),
                "precision_only": bool(args.precision_only),
                "official_checkpoint": False,
                "inference_head": "embedding",
                "freeze_base": bool(args.freeze_base),
                "governance_dataset": (
                    str(args.governance_dataset)
                    if args.governance_dataset
                    else None
                ),
                "dataset_usage_snapshot_digest": (
                    governance_snapshot["snapshot_digest"]
                    if governance_snapshot
                    else None
                ),
                "synthetic_usage_snapshot_digest": (
                    synthetic_usage_snapshot["snapshot_digest"]
                    if synthetic_usage_snapshot
                    else None
                ),
                "selection_metric": args.selection_metric,
                "train_manifest": (
                    str(args.train_manifest) if args.train_manifest else None
                ),
                "extra_train_manifests": [
                    str(path) for path in (args.extra_train_manifest or [])
                ],
                "val_manifest": (
                    str(args.val_manifest) if args.val_manifest else None
                ),
                "val_threshold": float(args.val_threshold),
                "foreground_mode": args.foreground_mode,
                "aux_weight": float(args.aux_weight),
                "precision_weight": float(args.precision_weight),
                "precision_alpha": float(args.precision_alpha),
                "precision_beta": float(args.precision_beta),
            },
            "metrics": metrics,
        }
        torch.save(checkpoint, args.output / "last.pt")
        current_score = _selection_tuple(metrics, args.selection_metric)
        if current_score > best_score:
            best_score = current_score
            best_lr = float(metrics["val_embedding_lr05"])
            best_purity = float(metrics["val_embedding_purity"])
            torch.save(checkpoint, args.output / "embedding_best.pt")
            stale = 0
        else:
            stale += 1
        if (
            epoch >= int(args.min_epochs)
            and stale >= int(args.patience)
        ):
            print(
                f"early stop at epoch {epoch}: embedding validation did not improve",
                flush=True,
            )
            break
    print(json.dumps({
        "best_val_embedding_lr05": best_lr,
        "best_val_embedding_purity": best_purity,
    }), flush=True)
    _write_progress(args.output, {
        "stage": "finished",
        "progress": 1.0,
        "epoch": len(rows),
        "epochs": int(args.epochs),
        "best_val_embedding_lr05": best_lr,
        "best_val_embedding_purity": best_purity,
        "timestamp": time.time(),
    })
    best_checkpoint = args.output / "embedding_best.pt"
    training_run.update({
        "best_validation": {
            "val_embedding_lr05": best_lr,
            "val_embedding_purity": best_purity,
        },
        "best_checkpoint": {
            "path": str(best_checkpoint.resolve()),
            "sha256": (
                sha256_file(best_checkpoint) if best_checkpoint.is_file() else None
            ),
        },
    })
    write_json(args.output / "training_run.json", training_run)


if __name__ == "__main__":
    main()
