#!/usr/bin/env python3
"""Fast MatCurvs-compatible foreground baseline trained from L1 calibration."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path  # noqa: E402
from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.model_optimization.dataset import (  # noqa: E402
    load_governed_dataset,
)
from matcurvs_patch.model_optimization.foreground import plot_crop_rect  # noqa: E402

ensure_matcurvs_import_path()

import segmentation_models_pytorch as smp  # noqa: E402

from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402

MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _write_progress(output: Path, payload: dict) -> None:
    path = output / "progress.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_annotation(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _curve_pixel_lists(annotation: dict) -> list[list[list[float]]]:
    curves: list[list[list[float]]] = []
    normalized_curves = annotation.get("curves")
    if isinstance(normalized_curves, list):
        for curve in normalized_curves:
            if not isinstance(curve, dict):
                continue
            points = [
                [float(point[0]), float(point[1])]
                for point in curve.get("pixel_points", [])
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
            if len(points) >= 2:
                curves.append(points)
        return curves
    for line in annotation.get("lines", {}).values():
        points = [
            [float(point["pixel"][0]), float(point["pixel"][1])]
            for point in line.get("points", [])
            if isinstance(point, dict) and "pixel" in point
        ]
        if len(points) >= 2:
            curves.append(points)
    return curves


def _plot_crop(image: np.ndarray, annotation: dict) -> tuple[int, int, int, int]:
    if isinstance(annotation.get("axis"), dict):
        height, width = image.shape[:2]
        return plot_crop_rect(annotation, width=width, height=height)
    axes = annotation.get("axis_detection") or {}
    xline = axes.get("x_axis_line")
    yline = axes.get("y_axis_line")
    if not xline or not yline:
        h, w = image.shape[:2]
        return 0, 0, w, h
    x1, _, x2, y2 = [float(v) for v in xline]
    _, y1, _, _ = [float(v) for v in yline]
    h, w = image.shape[:2]
    x0i = max(0, min(w - 2, int(math.floor(min(x1, x2)))))
    y0i = max(0, min(h - 2, int(math.floor(min(y1, y2)))))
    x1i = max(x0i + 2, min(w, int(math.ceil(max(x1, x2)))))
    y1i = max(y0i + 2, min(h, int(math.ceil(max(y1, y2)))))
    return x0i, y0i, x1i, y1i


def _rasterize(points, shape, thickness: int) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(points) >= 2:
        arr = np.rint(np.asarray(points, dtype=np.float32)).astype(np.int32)
        cv2.polylines(
            mask,
            [arr.reshape((-1, 1, 2))],
            False,
            1,
            int(thickness),
            cv2.LINE_8,
        )
    return mask


def _augment_color(image: np.ndarray) -> np.ndarray:
    output = image.astype(np.float32)
    alpha = random.uniform(0.82, 1.18)
    beta = random.uniform(-14, 14)
    output = np.clip(output * alpha + beta, 0, 255)
    gamma = random.uniform(0.8, 1.25)
    output = np.clip(((output / 255.0) ** gamma) * 255.0, 0, 255)
    hsv = cv2.cvtColor(output.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= random.uniform(0.75, 1.25)
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-7, 7)) % 180
    output = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < 0.25:
        output = cv2.GaussianBlur(output, (3, 3), random.uniform(0.2, 1.2))
    if random.random() < 0.25:
        noise = np.random.default_rng().normal(0, random.uniform(1, 7), output.shape)
        output = np.clip(output.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.30:
        quality = random.randint(30, 95)
        ok, encoded = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            output = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return output


def _augment_geometry(image: np.ndarray, mask: np.ndarray):
    h, w = image.shape[:2]
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
    angle = random.uniform(-2.0, 2.0)
    scale = random.uniform(0.94, 1.06)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    image = cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
    )
    mask = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)
    return image, mask


def _prepare_tensor(image: np.ndarray, mask: np.ndarray, image_size: int):
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(rgb.transpose(2, 0, 1)), torch.from_numpy((mask > 0).astype(np.float32))


class L1RealDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        image_size: int,
        repeats: int,
        augment: bool,
    ) -> None:
        self.records = records
        self.image_size = int(image_size)
        self.repeats = int(repeats)
        self.augment = augment
        self.memory = []
        for record in records:
            image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
            annotation = _load_annotation(record["annotation_path"])
            self.memory.append((image, annotation))

    def __len__(self):
        return len(self.records) * self.repeats

    def __getitem__(self, index):
        record_index = index % len(self.records)
        image, annotation = self.memory[record_index]
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = np.array(image[y0:y1, x0:x1], copy=True)
        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        for curve_points in _curve_pixel_lists(annotation):
            points = [(point[0] - x0, point[1] - y0) for point in curve_points]
            local_mask = _rasterize(points, crop.shape[:2], thickness=3)
            mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], local_mask)
        crop = image[y0:y1, x0:x1]
        mask = mask[y0:y1, x0:x1]
        if self.augment:
            crop = _augment_color(crop)
            crop, mask = _augment_geometry(crop, mask)
            if random.random() < 0.5:
                radius = random.choice([0, 0, 1, 1, 2])
                if radius:
                    kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
                    )
                    mask = cv2.dilate(mask, kernel)
        image_tensor, mask_tensor = _prepare_tensor(crop, mask, self.image_size)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "source": torch.tensor(1.0),
        }


class L1SyntheticDataset(Dataset):
    def __init__(self, records: list[dict], image_size: int, count: int) -> None:
        self.records = records
        self.image_size = int(image_size)
        self.count = int(count)
        self.shapes = []
        for record in records:
            annotation = _load_annotation(record["annotation_path"])
            image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
            x0, y0, x1, y1 = _plot_crop(image, annotation)
            width, height = max(2, x1 - x0), max(2, y1 - y0)
            curves = []
            for curve_points in _curve_pixel_lists(annotation):
                points = [
                    (
                        (point[0] - x0) / width,
                        1.0 - (point[1] - y0) / height,
                    )
                    for point in curve_points
                ]
                if len(points) >= 2:
                    curves.append(points)
            if curves:
                self.shapes.append(curves)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        size = self.image_size
        base = random.choice([235, 245, 250, 255])
        noise = np.random.default_rng().normal(0, 1.5, (size, size, 3))
        image = np.clip(np.full((size, size, 3), base, np.float32) + noise, 0, 255).astype(
            np.uint8
        )
        if random.random() < 0.45:
            spacing = random.choice([40, 64, 80, 128])
            color = int(random.choice([210, 220, 230]))
            for coordinate in range(0, size, spacing):
                cv2.line(image, (coordinate, 0), (coordinate, size), (color,) * 3, 1)
                cv2.line(image, (0, coordinate), (size, coordinate), (color,) * 3, 1)
        mask = np.zeros((size, size), np.uint8)
        shapes = random.choice(self.shapes)
        chosen = random.sample(shapes, k=random.randint(1, min(6, len(shapes))))
        palette = [
            (31, 119, 180),
            (214, 39, 40),
            (44, 160, 44),
            (23, 23, 23),
            (148, 103, 189),
            (140, 86, 75),
        ]
        for line_index, shape in enumerate(chosen):
            points = np.asarray(
                [(int(x * (size - 1)), int((1 - y) * (size - 1))) for x, y in shape],
                np.int32,
            )
            thickness = random.randint(1, 5)
            color = palette[line_index % len(palette)]
            if random.random() < 0.35:
                color = tuple(int(v * random.uniform(0.65, 1.0)) for v in color)
            cv2.polylines(image, [points.reshape((-1, 1, 2))], False, color, thickness, cv2.LINE_AA)
            cv2.polylines(mask, [points.reshape((-1, 1, 2))], False, 1, thickness, cv2.LINE_AA)
        image = _augment_color(image)
        image, mask = _augment_geometry(image, mask)
        image_tensor, mask_tensor = _prepare_tensor(image, mask, size)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "source": torch.tensor(0.0),
        }


class PersistedSyntheticDataset(Dataset):
    """Consume versioned foreground-mask records or legacy chart annotations."""

    def __init__(self, records: list[dict | Path], image_size: int) -> None:
        self.records = list(records)
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        if isinstance(record, Path):
            annotation_path = record
            annotation = _load_annotation(annotation_path)
            image_path = annotation_path.parent / annotation["image_path"]
            mask_path = None
        else:
            annotation_path = None
            image_path = Path(record["image_path"])
            mask_path = Path(record["mask_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read synthetic image: {image_path}")
        if mask_path is not None:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(
                    f"cannot read synthetic foreground mask: {mask_path}"
                )
            mask = (mask > 0).astype(np.uint8)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for line in annotation.get("lines", {}).values():
                line_mask_path = line.get("mask_path")
                line_mask = None
                if line_mask_path:
                    line_mask = cv2.imread(
                        str(annotation_path.parent / line_mask_path),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    if line_mask is not None:
                        line_mask = line_mask.astype(np.uint8)
                if line_mask is None:
                    points = [
                        (point["pixel"][0], point["pixel"][1])
                        for point in line.get("points", [])
                        if "pixel" in point
                    ]
                    line_mask = _rasterize(points, image.shape, thickness=3)
                mask = np.maximum(mask, line_mask)
        image = _augment_color(image)
        image, mask = _augment_geometry(image, mask)
        image_tensor, mask_tensor = _prepare_tensor(image, mask, self.image_size)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "source": torch.tensor(0.0),
        }


class PseudoLabelForegroundDataset(Dataset):
    """Union-mask supervision from quality-gated document trajectories."""

    def __init__(self, labels: list[dict], image_size: int, repeats: int = 1):
        self.labels = labels
        self.image_size = int(image_size)
        self.repeats = int(repeats)

    def __len__(self):
        return len(self.labels) * self.repeats

    def __getitem__(self, index):
        row = self.labels[index % len(self.labels)]
        payload = json.loads(Path(row["label_file"]).read_text())
        image = cv2.imread(str(payload["image_path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(payload["image_path"])
        mask = np.zeros(image.shape[:2], np.uint8)
        for curve in payload.get("curves", []):
            points = [
                tuple(map(float, point))
                for point in curve.get("pixel_points", [])
                if len(point) >= 2 and np.isfinite(point[0]) and np.isfinite(point[1])
            ]
            mask = np.maximum(mask, _rasterize(points, image.shape, thickness=3))
        image = _augment_color(image)
        image, mask = _augment_geometry(image, mask)
        image_tensor, mask_tensor = _prepare_tensor(
            image, mask, self.image_size
        )
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "source": torch.tensor(0.5),
        }


def _safe_dataset_path(root: Path, relative: str, *, label: str) -> Path:
    resolved_root = root.resolve()
    resolved = (resolved_root / str(relative)).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"{label} escapes its dataset root: {relative!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def _stratified_synthetic_sample(
    rows: list[dict],
    *,
    limit: int,
    seed: int,
) -> list[dict]:
    if limit <= 0 or limit >= len(rows):
        return sorted(rows, key=lambda row: str(row.get("sample_id") or ""))
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        buckets.setdefault(str(row.get("scenario") or "unknown"), []).append(row)
    rng = random.Random(int(seed))
    for scenario in sorted(buckets):
        bucket = sorted(
            buckets[scenario], key=lambda row: str(row.get("sample_id") or "")
        )
        rng.shuffle(bucket)
        buckets[scenario] = bucket
    selected: list[dict] = []
    positions = {scenario: 0 for scenario in buckets}
    scenarios = sorted(buckets)
    while len(selected) < limit:
        progressed = False
        for scenario in scenarios:
            position = positions[scenario]
            bucket = buckets[scenario]
            if position >= len(bucket):
                continue
            selected.append(bucket[position])
            positions[scenario] = position + 1
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return sorted(selected, key=lambda row: str(row.get("sample_id") or ""))


def _load_versioned_synthetic_dataset(
    directory: Path,
) -> tuple[list[dict], dict]:
    root = directory.resolve()
    manifest_path = root / "dataset_manifest.json"
    rows_path = root / "manifest.jsonl"
    if not manifest_path.is_file() or not rows_path.is_file():
        raise ValueError(
            f"synthetic directory must contain dataset_manifest.json and manifest.jsonl: {root}"
        )
    dataset_manifest = read_json(manifest_path)
    if dataset_manifest.get("schema_version") != "mat-ai/synthetic-dataset/v1":
        raise ValueError(f"unsupported synthetic dataset schema in {manifest_path}")
    digest_core = dict(dataset_manifest)
    declared_digest = str(digest_core.pop("dataset_digest", "") or "")
    if not declared_digest or stable_sha256(digest_core) != declared_digest:
        raise ValueError(f"synthetic dataset digest mismatch: {manifest_path}")
    declared_manifest_sha = str(dataset_manifest.get("manifest_sha256") or "")
    if sha256_file(rows_path) != declared_manifest_sha:
        raise ValueError(f"synthetic manifest hash mismatch: {rows_path}")

    available: list[dict] = []
    for line in rows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "foreground" not in (row.get("task_labels") or []):
            continue
        if int(row.get("curve_count") or 0) < 1:
            continue
        image_path = _safe_dataset_path(
            root, row.get("image_path") or "", label="synthetic image"
        )
        mask_path = _safe_dataset_path(
            root,
            row.get("foreground_mask_path") or "",
            label="synthetic foreground mask",
        )
        available.append({
            "sample_id": str(row.get("sample_id") or ""),
            "scenario": str(row.get("scenario") or "unknown"),
            "dataset_dir": str(root),
            "image_path": image_path,
            "mask_path": mask_path,
            "image_sha256": str(row.get("image_sha256") or ""),
            "annotation_sha256": str(row.get("annotation_sha256") or ""),
        })
    if not available:
        raise ValueError(f"synthetic dataset has no eligible foreground records: {root}")
    descriptor = {
        "dataset_dir": str(root),
        "dataset_digest": declared_digest,
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "manifest_sha256": declared_manifest_sha,
        "available_foreground_samples": len(available),
    }
    return available, descriptor


def _build_synthetic_usage_snapshot(
    selected: list[dict],
    descriptors: list[dict],
    *,
    limit: int,
    seed: int,
) -> dict:
    scenario_counts: dict[str, int] = {}
    selected_by_dir: dict[str, int] = {}
    for row in selected:
        scenario = str(row.get("scenario") or "unknown")
        scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
        dataset_dir = str(row.get("dataset_dir") or "")
        selected_by_dir[dataset_dir] = selected_by_dir.get(dataset_dir, 0) + 1
    components = []
    for descriptor in sorted(descriptors, key=lambda item: item["dataset_dir"]):
        dataset_dir = str(descriptor["dataset_dir"])
        components.append({
            **descriptor,
            "selected_samples": int(selected_by_dir.get(dataset_dir, 0)),
        })
    identity = [
        f"{row.get('dataset_dir', '')}:{row.get('sample_id', '')}"
        for row in selected
    ]
    snapshot_core = {
        "schema_version": "mat-ai/synthetic-usage-snapshot/v1",
        "components": components,
        "available_foreground_samples": sum(
            int(item["available_foreground_samples"]) for item in components
        ),
        "selected_samples": len(selected),
        "requested_limit": int(limit),
        "selection_seed": int(seed),
        "selection_policy": "deterministic_scenario_round_robin",
        "selected_scenario_counts": dict(sorted(scenario_counts.items())),
        "selected_sample_ids_sha256": stable_sha256(sorted(identity)),
    }
    return {**snapshot_core, "snapshot_digest": stable_sha256(snapshot_core)}


def _collect_legacy_synthetic_paths(directories: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError(f"synthetic directory not found: {directory}")
        for path in sorted(directory.glob("*_annotation.json")):
            annotation = _load_annotation(path)
            if annotation.get("lines"):
                paths.append(path)
    return paths


def _load_pseudo_labels(path: Path | None, grades: set[str]) -> list[dict]:
    if path is None or not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("grade") in grades and row.get("label_file"):
            rows.append(row)
    return rows


def _split_records(root: Path, hold_path: Path, seed: int, val_fraction: float):
    hold = set(hold_path.read_text().split())
    records = []
    for annotation_path in sorted((root / "annotations").glob("*.json")):
        stem = annotation_path.stem
        if stem in hold:
            continue
        records.append(
            {
                "stem": stem,
                "article": stem.split("_")[0],
                "image_path": root / "images" / f"{stem}.jpg",
                "annotation_path": annotation_path,
            }
        )
    articles = sorted({record["article"] for record in records})
    rng = random.Random(seed)
    rng.shuffle(articles)
    n_val = max(1, round(len(articles) * val_fraction))
    val_articles = set(articles[:n_val])
    train = [record for record in records if record["article"] not in val_articles]
    val = [record for record in records if record["article"] in val_articles]
    return train, val, sorted(val_articles)


def _governed_records(view, split: str) -> list[dict]:
    records = []
    for row in view.records(split):
        records.append({
            "stem": str(row["source_id"]),
            "article": str(row["paper_id"]),
            "sample_id": str(row["sample_id"]),
            "image_path": view.image_path(row),
            "annotation_path": view.normalized_annotation_path(row),
        })
    return records


def _loss(prob: torch.Tensor, target: torch.Tensor):
    with torch.autocast(device_type=prob.device.type, enabled=False):
        target = F.interpolate(target[:, None], size=prob.shape[-2:], mode="nearest")
        bce = F.binary_cross_entropy(prob.float(), target.float())
        intersection = (prob * target).sum(dim=(1, 2, 3))
        denominator = (prob + target - prob * target).sum(dim=(1, 2, 3))
        iou_loss = 1.0 - ((intersection + 1e-6) / (denominator + 1e-6)).mean()
        dice_denominator = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (dice_denominator + 1e-6)).mean()
        return 0.5 * bce + 0.3 * dice_loss + 0.2 * iou_loss


def _predict_probability(
    model,
    image: torch.Tensor,
    inference_head: str,
) -> torch.Tensor:
    output = model(image)
    query_probability = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
    if inference_head == "aux":
        return output["aux_logits"].sigmoid()
    if inference_head == "fused":
        return 0.5 * query_probability + 0.5 * output["aux_logits"].sigmoid()
    return query_probability


@torch.inference_mode()
def evaluate(model, loader, device, threshold=0.5, inference_head="query"):
    model.eval()
    intersection = union = pred_count = gt_count = 0
    for batch in loader:
        image = batch["image"].to(device)
        target = batch["mask"].to(device)
        with torch.autocast(
            device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            probability = _predict_probability(model, image, inference_head)
        probability = F.interpolate(
            probability, size=target.shape[-2:], mode="bilinear", align_corners=False
        )
        prediction = probability >= threshold
        gt = target[:, None] >= 0.5
        intersection += int((prediction & gt).sum())
        union += int((prediction | gt).sum())
        pred_count += int(prediction.sum())
        gt_count += int(gt.sum())
    iou = intersection / union if union else 0.0
    precision = intersection / pred_count if pred_count else 0.0
    recall = intersection / gt_count if gt_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


def _rasterize_points(points, shape, thickness=5):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(points) >= 2:
        array = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [array], False, 1, thickness, cv2.LINE_8)
    return mask.astype(bool)


def _mask_iou(first, second):
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _selection_score(metrics: dict, selection_metric: str) -> tuple[float, float]:
    if selection_metric == "legacy":
        return (
            float(metrics.get("val_oracle_lr05") or 0.0),
            float(metrics.get("iou") or 0.0),
        )
    if selection_metric == "iou":
        return (
            float(metrics.get("iou") or 0.0),
            float(metrics.get("f1") or 0.0),
        )
    if selection_metric == "f1":
        return (
            float(metrics.get("f1") or 0.0),
            float(metrics.get("iou") or 0.0),
        )
    return (-1.0, -1.0)


def _separate_foreground(crop, foreground, k):
    ys, xs = np.where(foreground)
    if len(xs) < max(50, k * 10):
        return []
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    colors = lab[ys, xs].astype(np.float32)
    height, width = crop.shape[:2]
    coords = np.column_stack([xs / width, ys / height]).astype(np.float32)
    features = np.concatenate(
        [
            StandardScaler().fit_transform(colors),
            StandardScaler().fit_transform(coords) * 0.5,
        ],
        axis=1,
    )
    if np.unique(features, axis=0).shape[0] < k:
        return []
    labels = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(features)
    masks = []
    for index in range(k):
        mask = np.zeros((height, width), np.uint8)
        selected = labels == index
        mask[ys[selected], xs[selected]] = 1
        masks.append(mask)
    return masks


@torch.inference_mode()
def evaluate_validation_lr05(
    model,
    records: list[dict],
    device,
    image_size: int,
    threshold: float,
    inference_head: str,
) -> float:
    """Oracle-K LR0.5 on the article-disjoint validation split."""

    scores = []
    for record in records:
        image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
        annotation = _load_annotation(record["annotation_path"])
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = image[y0:y1, x0:x1]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        rgb = (rgb - MEAN) / STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.autocast(
            device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            probability = _predict_probability(model, tensor, inference_head)
        probability = F.interpolate(
            probability,
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].float().cpu().numpy()
        foreground = probability >= threshold
        gt_points = [
            [tuple(point) for point in curve_points]
            for curve_points in _curve_pixel_lists(annotation)
        ]
        clusters = _separate_foreground(crop, foreground, max(1, len(gt_points)))
        pred_masks = []
        for cluster in clusters:
            local = mask_to_polyline(cluster)
            pred_masks.append(
                _rasterize_points([(x + x0, y + y0) for x, y in local], image.shape)
            )
        gt_masks = [_rasterize_points(points, image.shape) for points in gt_points]
        if not gt_masks or not pred_masks:
            scores.append(0.0)
            continue
        matrix = np.asarray([[_mask_iou(g, p) for p in pred_masks] for g in gt_masks])
        rows, columns = linear_sum_assignment(-matrix)
        matched = [float(matrix[row, column]) for row, column in zip(rows, columns)]
        scores.append(sum(value >= 0.5 for value in matched) / len(gt_masks))
    return float(np.mean(scores)) if scores else 0.0


def main():
    parser = argparse.ArgumentParser()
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
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "training_runs" / "l1_foreground",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--real-repeats", type=int, default=8)
    parser.add_argument("--synthetic-count", type=int, default=912)
    parser.add_argument(
        "--synthetic-dir",
        type=Path,
        action="append",
        help="pre-generated chart directory; may be repeated",
    )
    parser.add_argument("--synthetic-limit", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--aux-weight", type=float, default=1.0)
    parser.add_argument("--query-weight", type=float, default=0.2)
    parser.add_argument("--objectness-weight", type=float, default=0.05)
    parser.add_argument("--unfreeze-encoder", action="store_true")
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1)
    parser.add_argument(
        "--loss-mode",
        choices=["bce_dice_iou", "official_iou"],
        default="bce_dice_iou",
    )
    parser.add_argument("--real-weight", type=float, default=3.0)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-epochs", type=int, default=6)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument(
        "--selection-metric",
        choices=("legacy", "iou", "f1"),
        default="legacy",
        help="Validation metric used to select the best checkpoint",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a directory that already contains a training run",
    )
    parser.add_argument(
        "--governance-dataset",
        type=Path,
        help="validated data-governance release; uses its fixed Train/Validation split",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--pseudo-manifest",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--pseudo-grades", default="A_union")
    parser.add_argument("--pseudo-repeats", type=int, default=1)
    parser.add_argument(
        "--inference-head", choices=["query", "aux", "fused"], default="fused"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if (
        not args.overwrite
        and args.output.exists()
        and any(
            (args.output / name).exists()
            for name in ("split.json", "dataset_usage_snapshot.json", "progress.json")
        )
    ):
        parser.error(
            f"training output already contains a run: {args.output}; "
            "choose a new directory or pass --overwrite"
        )

    governance_snapshot = None
    if args.governance_dataset:
        if args.synthetic_count and not args.synthetic_dir:
            parser.error(
                "--governance-dataset requires --synthetic-count 0 or a separately "
                "versioned --synthetic-dir"
            )
        if args.pseudo_manifest:
            parser.error(
                "--governance-dataset cannot mix untracked pseudo manifests; "
                "register them in the governed dataset first"
            )
        view = load_governed_dataset(
            args.governance_dataset,
            "foreground",
            splits=("train", "val"),
        )
        train_records = _governed_records(view, "train")
        val_records = _governed_records(view, "val")
        val_articles = sorted({record["article"] for record in val_records})
        governance_snapshot = view.snapshot()
    else:
        train_records, val_records, val_articles = _split_records(
            args.data_root,
            args.data_root / "leakage_clean_hold.txt",
            args.seed,
            0.20,
        )
    print(f"train panels={len(train_records)} val panels={len(val_records)}", flush=True)
    print(f"val articles={len(val_articles)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if governance_snapshot:
        write_json(args.output / "dataset_usage_snapshot.json", governance_snapshot)

    real_train = L1RealDataset(train_records, args.image_size, args.real_repeats, True)
    real_val = L1RealDataset(val_records, args.image_size, 1, False)
    synthetic_usage_snapshot = None
    if args.synthetic_dir:
        synthetic_records: list[dict | Path] = []
        versioned_records: list[dict] = []
        versioned_descriptors: list[dict] = []
        legacy_directories: list[Path] = []
        try:
            for directory in args.synthetic_dir:
                versioned = (
                    directory.is_dir()
                    and (directory / "dataset_manifest.json").is_file()
                    and (directory / "manifest.jsonl").is_file()
                )
                if versioned:
                    available, descriptor = _load_versioned_synthetic_dataset(
                        directory
                    )
                    versioned_records.extend(available)
                    versioned_descriptors.append(descriptor)
                else:
                    if governance_snapshot:
                        raise ValueError(
                            "--governance-dataset requires every --synthetic-dir to "
                            "provide dataset_manifest.json and manifest.jsonl"
                        )
                    legacy_directories.append(directory)
            if versioned_records and legacy_directories:
                raise ValueError(
                    "do not mix versioned and legacy synthetic directories"
                )
            if versioned_records:
                selected = _stratified_synthetic_sample(
                    versioned_records,
                    limit=int(args.synthetic_limit),
                    seed=int(args.seed),
                )
                synthetic_usage_snapshot = _build_synthetic_usage_snapshot(
                    selected,
                    versioned_descriptors,
                    limit=int(args.synthetic_limit),
                    seed=int(args.seed),
                )
                write_json(
                    args.output / "synthetic_usage_snapshot.json",
                    synthetic_usage_snapshot,
                )
                synthetic_records = selected
            else:
                legacy_paths = _collect_legacy_synthetic_paths(legacy_directories)
                if args.synthetic_limit > 0:
                    legacy_paths = legacy_paths[: args.synthetic_limit]
                synthetic_records = legacy_paths
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        synthetic = PersistedSyntheticDataset(synthetic_records, args.image_size)
        print(f"persisted synthetic charts={len(synthetic)}", flush=True)
    else:
        synthetic = L1SyntheticDataset(
            train_records, args.image_size, args.synthetic_count
        )

    write_json(
        args.output / "split.json",
        {
            "seed": args.seed,
            "train": [record["stem"] for record in train_records],
            "val": [record["stem"] for record in val_records],
            "val_articles": val_articles,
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
            "ignored_hold": str(args.data_root / "leakage_clean_hold.txt"),
        },
    )
    train_datasets = [real_train, synthetic]
    pseudo_labels = []
    for pseudo_manifest in args.pseudo_manifest:
        pseudo_labels.extend(_load_pseudo_labels(
            pseudo_manifest,
            {value for value in args.pseudo_grades.split(",") if value},
        ))
    if pseudo_labels:
        train_datasets.append(
            PseudoLabelForegroundDataset(
                pseudo_labels,
                args.image_size,
                args.pseudo_repeats,
            )
        )
        print(f"pseudo foreground panels={len(pseudo_labels)}", flush=True)
    train_loader = DataLoader(
        ConcatDataset(train_datasets),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        real_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=True,
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model = Mask2FormerStyleModel(
        encoder_name="mit_b3",
        hidden_dim=256,
        n_queries=12,
        dec_layers=3,
    ).to(device)
    try:
        model.encoder = smp.encoders.get_encoder("mit_b3", weights="imagenet").to(device)
        print("encoder initialized from ImageNet", flush=True)
    except Exception as exc:
        print(f"ImageNet encoder unavailable; random encoder retained: {exc}", flush=True)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(bool(args.unfreeze_encoder))
    if args.init_checkpoint:
        initial = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=True
        )
        model.load_state_dict(initial["model"], strict=True)
        print(f"initialized model state from {args.init_checkpoint}", flush=True)

    encoder_parameters = [
        parameter for parameter in model.encoder.parameters()
        if parameter.requires_grad
    ]
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in encoder_ids
    ]
    trainable_parameters = head_parameters + encoder_parameters
    parameter_groups = [{
        "params": head_parameters,
        "lr": float(args.lr),
    }]
    if encoder_parameters:
        parameter_groups.append({
            "params": encoder_parameters,
            "lr": float(args.lr) * float(args.encoder_lr_scale),
        })
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=0.05,
    )
    warmup_epochs = max(0, int(args.warmup_epochs))

    def lr_scale(epoch_index: int) -> float:
        if warmup_epochs and epoch_index < warmup_epochs:
            return max(0.05, (epoch_index + 1) / warmup_epochs)
        progress = (epoch_index - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_score = (-1.0, -1.0)
    best_validation_metrics: dict[str, float] = {}
    epochs_without_improvement = 0
    metrics_rows = []
    step_metrics_rows = []
    checkpoint_config = {
        "encoder": "mit_b3",
        "hidden_dim": 256,
        "n_queries": 12,
        "dec_layers": 3,
        "training_data": (
            "governed L1 calibration + versioned synthetic charts"
            if args.synthetic_dir and governance_snapshot
            else "L1 calibration + persisted synthetic charts"
            if args.synthetic_dir
            else "governed L1 calibration only"
            if governance_snapshot
            else "L1 calibration + in-memory synthetic rerender"
        ),
        "synthetic_dirs": [str(path) for path in (args.synthetic_dir or [])],
        "initialized_from": str(args.init_checkpoint) if args.init_checkpoint else None,
        "train_panels": len(train_records),
        "val_panels": len(val_records),
        "synthetic_count": len(synthetic),
        "synthetic_limit": int(args.synthetic_limit),
        "pseudo_manifests": [
            str(path) for path in args.pseudo_manifest
        ],
        "pseudo_count": len(pseudo_labels),
        "official_checkpoint": False,
        "inference_head": args.inference_head,
        "aux_loss_weight": args.aux_weight,
        "query_loss_weight": args.query_weight,
        "objectness_loss_weight": args.objectness_weight,
        "unfreeze_encoder": bool(args.unfreeze_encoder),
        "encoder_lr_scale": float(args.encoder_lr_scale),
        "loss_mode": args.loss_mode,
        "real_weight": float(args.real_weight),
        "selection_metric": args.selection_metric,
        "governance_dataset": (
            str(args.governance_dataset) if args.governance_dataset else None
        ),
        "dataset_usage_snapshot_digest": (
            governance_snapshot["snapshot_digest"] if governance_snapshot else None
        ),
        "synthetic_usage_snapshot_digest": (
            synthetic_usage_snapshot["snapshot_digest"]
            if synthetic_usage_snapshot
            else None
        ),
        "initial_checkpoint_sha256": (
            sha256_file(args.init_checkpoint) if args.init_checkpoint else None
        ),
    }
    write_json(
        args.output / "training_run.json",
        {
            "created_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat(),
            "command": " ".join([sys.executable, *sys.argv]),
            "seed": int(args.seed),
            "device": str(device),
            "epochs": int(args.epochs),
            "selection_metric": args.selection_metric,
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
            "initial_checkpoint": (
                {
                    "path": str(args.init_checkpoint.resolve()),
                    "sha256": checkpoint_config["initial_checkpoint_sha256"],
                }
                if args.init_checkpoint
                else None
            ),
        },
    )
    _write_progress(args.output, {
        "stage": "starting",
        "progress": 0.0,
        "epoch": 0,
        "epochs": int(args.epochs),
        "train_panels": len(train_records),
        "val_panels": len(val_records),
        "pseudo_panels": len(pseudo_labels),
        "timestamp": time.time(),
    })
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.eval()
        epoch_loss = 0.0
        steps = 0
        started = time.perf_counter()
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            target = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(image)
                query_probability = (
                    output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
                )
                aux_probability = output["aux_logits"].sigmoid()
            query_loss = _loss(query_probability.float(), target.float())
            aux_loss = _loss(aux_probability.float(), target.float())
            objectness_target = torch.ones_like(output["objectness_logits"].float())
            objectness_loss = F.binary_cross_entropy_with_logits(
                output["objectness_logits"].float(), objectness_target
            )
            if args.loss_mode == "official_iou":
                binary_target = target.float()
                probability = F.interpolate(
                    query_probability.float(),
                    size=binary_target.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                intersection = (
                    probability * binary_target
                ).flatten(1).sum(dim=1)
                union = (
                    probability + binary_target
                    - probability * binary_target
                ).flatten(1).sum(dim=1)
                per_sample = 1.0 - (
                    intersection + 1e-6
                ) / (union + 1e-6)
                source = batch["source"].to(device).float()
                sample_weight = torch.where(
                    source > 0.5,
                    torch.full_like(source, float(args.real_weight)),
                    torch.ones_like(source),
                )
                loss = (
                    per_sample * sample_weight
                ).sum() / sample_weight.sum().clamp_min(1.0)
            else:
                loss = (
                    float(args.aux_weight) * aux_loss
                    + float(args.query_weight) * query_loss
                    + float(args.objectness_weight) * objectness_loss
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.detach())
            steps += 1
            if steps % 50 == 0:
                _write_progress(args.output, {
                    "stage": "training",
                    "progress": (
                        (epoch - 1) + steps / max(1, len(train_loader))
                    ) / max(1, int(args.epochs)),
                    "epoch": epoch,
                    "epochs": int(args.epochs),
                    "step": steps,
                    "steps_per_epoch": len(train_loader),
                    "train_loss": epoch_loss / steps,
                    "timestamp": time.time(),
                })
                print(
                    f"epoch {epoch}/{args.epochs} step {steps}/{len(train_loader)} "
                    f"loss={epoch_loss/steps:.4f}",
                    flush=True,
                )
            if (
                int(args.eval_every_steps) > 0
                and steps % int(args.eval_every_steps) == 0
            ):
                step_eval = evaluate(
                    model,
                    val_loader,
                    device,
                    inference_head=args.inference_head,
                )
                step_lr = evaluate_validation_lr05(
                    model,
                    val_records,
                    device,
                    args.image_size,
                    0.25,
                    args.inference_head,
                )
                step_row = {
                    "epoch": epoch,
                    "step": steps,
                    "train_loss": epoch_loss / max(1, steps),
                    **step_eval,
                    "val_oracle_lr05": step_lr,
                }
                step_metrics_rows.append(step_row)
                print("STEP_VALIDATION", json.dumps(step_row), flush=True)
                with (args.output / "step_metrics.csv").open(
                    "w", newline=""
                ) as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=list(step_metrics_rows[0]),
                    )
                    writer.writeheader()
                    writer.writerows(step_metrics_rows)
                step_score = _selection_score(
                    step_row,
                    args.selection_metric,
                )
                step_payload = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "config": checkpoint_config,
                    "metrics": step_row,
                    "best_score": {
                        "selection_metric": args.selection_metric,
                        "primary": max(best_score[0], step_score[0]),
                        "secondary": max(best_score[1], step_score[1]),
                    },
                }
                torch.save(step_payload, args.output / "last.pt")
                if step_score > best_score:
                    best_score = step_score
                    best_validation_metrics = {
                        key: float(value)
                        for key, value in step_row.items()
                        if key
                        in {
                            "iou",
                            "precision",
                            "recall",
                            "f1",
                            "val_oracle_lr05",
                        }
                    }
                    torch.save(
                        step_payload,
                        args.output
                        / "mask2foremer_l1_q12_d3_h256_best.pt",
                    )
                model.train()
                model.encoder.eval()
        scheduler.step()
        metrics = evaluate(
            model, val_loader, device, inference_head=args.inference_head
        )
        validation_lr05 = evaluate_validation_lr05(
            model,
            val_records,
            device,
            args.image_size,
            0.25,
            args.inference_head,
        )
        row = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(steps, 1),
            **metrics,
            "val_oracle_lr05": validation_lr05,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - started,
        }
        metrics_rows.append(row)
        print("VALIDATION", json.dumps(row), flush=True)
        with (args.output / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metrics_rows[0]))
            writer.writeheader()
            writer.writerows(metrics_rows)
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "config": checkpoint_config,
            "metrics": metrics,
            "best_score": {
                "selection_metric": args.selection_metric,
                "primary": max(
                    best_score[0],
                    _selection_score(row, args.selection_metric)[0],
                ),
                "secondary": max(
                    best_score[1],
                    _selection_score(row, args.selection_metric)[1],
                ),
            },
        }
        torch.save(payload, args.output / "last.pt")
        current_score = _selection_score(row, args.selection_metric)
        if current_score > best_score:
            best_score = current_score
            best_validation_metrics = {
                key: float(value)
                for key, value in row.items()
                if key
                in {
                    "iou",
                    "precision",
                    "recall",
                    "f1",
                    "val_oracle_lr05",
                }
            }
            epochs_without_improvement = 0
            torch.save(payload, args.output / "mask2foremer_l1_q12_d3_h256_best.pt")
        else:
            epochs_without_improvement += 1
        _write_progress(args.output, {
            "stage": "epoch_complete",
            "progress": epoch / max(1, int(args.epochs)),
            "epoch": epoch,
            "epochs": int(args.epochs),
            "metrics": row,
            "selection_metric": args.selection_metric,
            "best_selection_score": list(best_score),
            "best_validation_metrics": best_validation_metrics,
            "timestamp": time.time(),
        })
        if (
            epoch >= int(args.min_epochs)
            and epochs_without_improvement >= int(args.patience)
        ):
            print(
                f"early stop at epoch {epoch}: no validation LR improvement "
                f"for {epochs_without_improvement} epochs",
                flush=True,
            )
            break
    print(
        f"finished selection_metric={args.selection_metric} "
        f"score={best_score} best_validation={best_validation_metrics}",
        flush=True,
    )
    _write_progress(args.output, {
        "stage": "finished",
        "progress": 1.0,
        "epoch": len(metrics_rows),
        "epochs": int(args.epochs),
        "selection_metric": args.selection_metric,
        "best_selection_score": list(best_score),
        "best_validation_metrics": best_validation_metrics,
        "timestamp": time.time(),
    })


if __name__ == "__main__":
    main()
