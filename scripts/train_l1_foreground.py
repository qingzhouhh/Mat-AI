#!/usr/bin/env python3
"""Fast MatCurvs-compatible foreground baseline trained from L1 calibration."""
from __future__ import annotations

import argparse
import csv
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


def _plot_crop(image: np.ndarray, annotation: dict) -> tuple[int, int, int, int]:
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
            cv2.LINE_AA,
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
        for line in annotation.get("lines", {}).values():
            points = [
                (point["pixel"][0] - x0, point["pixel"][1] - y0)
                for point in line.get("points", [])
                if "pixel" in point
            ]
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
            for line in annotation.get("lines", {}).values():
                points = [
                    (
                        (point["pixel"][0] - x0) / width,
                        1.0 - (point["pixel"][1] - y0) / height,
                    )
                    for point in line.get("points", [])
                    if "pixel" in point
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
    """Consume pre-generated charts with exact ordered-polyline annotations."""

    def __init__(self, annotation_paths: list[Path], image_size: int) -> None:
        self.annotation_paths = list(annotation_paths)
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.annotation_paths)

    def __getitem__(self, index):
        annotation_path = self.annotation_paths[index]
        annotation = _load_annotation(annotation_path)
        image_path = annotation_path.parent / annotation["image_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read synthetic image: {image_path}")
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for line in annotation.get("lines", {}).values():
            mask_path = line.get("mask_path")
            line_mask = None
            if mask_path:
                line_mask = cv2.imread(
                    str(annotation_path.parent / mask_path),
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


def _collect_synthetic_paths(directories: list[Path]) -> list[Path]:
    paths = []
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
        with torch.autocast("cuda", dtype=torch.float16):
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
        cv2.polylines(mask, [array], False, 1, thickness, cv2.LINE_AA)
    return mask.astype(bool)


def _mask_iou(first, second):
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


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
        with torch.autocast("cuda", dtype=torch.float16):
            probability = _predict_probability(model, tensor, inference_head)
        probability = F.interpolate(
            probability,
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].float().cpu().numpy()
        foreground = probability >= threshold
        gt_points = [
            [tuple(map(float, point["pixel"])) for point in line.get("points", [])]
            for line in annotation.get("lines", {}).values()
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

    train_records, val_records, val_articles = _split_records(
        args.data_root,
        args.data_root / "leakage_clean_hold.txt",
        args.seed,
        0.20,
    )
    print(f"train panels={len(train_records)} val panels={len(val_records)}", flush=True)
    print(f"val articles={len(val_articles)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "split.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "train": [record["stem"] for record in train_records],
                "val": [record["stem"] for record in val_records],
                "val_articles": val_articles,
                "ignored_hold": str(args.data_root / "leakage_clean_hold.txt"),
            },
            indent=2,
        )
    )

    real_train = L1RealDataset(train_records, args.image_size, args.real_repeats, True)
    real_val = L1RealDataset(val_records, args.image_size, 1, False)
    if args.synthetic_dir:
        synthetic_paths = _collect_synthetic_paths(args.synthetic_dir)
        if args.synthetic_limit > 0:
            synthetic_paths = synthetic_paths[: args.synthetic_limit]
        synthetic = PersistedSyntheticDataset(synthetic_paths, args.image_size)
        print(f"persisted synthetic charts={len(synthetic)}", flush=True)
    else:
        synthetic = L1SyntheticDataset(
            train_records, args.image_size, args.synthetic_count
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score = (-1.0, -1.0)
    epochs_without_improvement = 0
    metrics_rows = []
    step_metrics_rows = []
    checkpoint_config = {
        "encoder": "mit_b3",
        "hidden_dim": 256,
        "n_queries": 12,
        "dec_layers": 3,
        "training_data": (
            "L1 calibration + persisted synthetic charts"
            if args.synthetic_dir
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
    }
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
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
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
                step_score = (step_lr, float(step_eval["iou"]))
                step_payload = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "config": checkpoint_config,
                    "metrics": step_row,
                    "best_score": {
                        "val_oracle_lr05": max(best_score[0], step_lr),
                        "binary_iou": max(best_score[1], step_eval["iou"]),
                    },
                }
                torch.save(step_payload, args.output / "last.pt")
                if step_score > best_score:
                    best_score = step_score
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
                "val_oracle_lr05": max(best_score[0], validation_lr05),
                "binary_iou": max(best_score[1], metrics["iou"]),
            },
        }
        torch.save(payload, args.output / "last.pt")
        current_score = (validation_lr05, float(metrics["iou"]))
        if current_score > best_score:
            best_score = current_score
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
            "best_val_oracle_lr05": best_score[0],
            "best_binary_iou": best_score[1],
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
        f"finished best_val_lr05={best_score[0]:.4f} "
        f"best_binary_iou={best_score[1]:.4f}",
        flush=True,
    )
    _write_progress(args.output, {
        "stage": "finished",
        "progress": 1.0,
        "epoch": len(metrics_rows),
        "epochs": int(args.epochs),
        "best_val_oracle_lr05": best_score[0],
        "best_binary_iou": best_score[1],
        "timestamp": time.time(),
    })


if __name__ == "__main__":
    main()
