"""Governed embedding and centerline evaluation on locked dataset views."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from matcurvs_patch.data_governance.contracts import read_json, sha256_file
from matcurvs_patch.model_optimization.contracts import (
    EVALUATION_SPLIT_NAMES,
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import load_governed_dataset
from matcurvs_patch.model_optimization.foreground import (
    MEAN,
    STD,
    count_annotation_curves,
    plot_crop_rect,
)
from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _rasterize(points: Sequence[Sequence[float]], shape: tuple[int, int], thickness: int) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(points) < 2:
        return mask.astype(bool)
    array = np.rint(np.asarray(points, dtype=np.float64)).astype(np.int32)
    cv2.polylines(
        mask,
        [array.reshape((-1, 1, 2))],
        False,
        1,
        max(1, int(thickness)),
        cv2.LINE_8,
    )
    return mask.astype(bool)


def _annotation_curve_points(
    annotation: Mapping[str, Any],
) -> list[list[tuple[float, float]]]:
    """Read curve points from normalized or legacy annotation payloads."""
    curves: list[list[tuple[float, float]]] = []
    normalized = annotation.get("curves")
    if isinstance(normalized, Sequence) and not isinstance(normalized, (str, bytes)):
        for curve in normalized:
            if not isinstance(curve, Mapping):
                continue
            raw_points = curve.get("pixel_points")
            if not isinstance(raw_points, Sequence):
                continue
            points = [
                (float(point[0]), float(point[1]))
                for point in raw_points
                if isinstance(point, Sequence)
                and not isinstance(point, (str, bytes))
                and len(point) >= 2
            ]
            if len(points) >= 2:
                curves.append(points)
        return curves

    legacy = annotation.get("lines")
    if isinstance(legacy, Mapping):
        for line in legacy.values():
            if not isinstance(line, Mapping):
                continue
            points = [
                (float(point["pixel"][0]), float(point["pixel"][1]))
                for point in line.get("points") or []
                if isinstance(point, Mapping)
                and isinstance(point.get("pixel"), Sequence)
                and len(point["pixel"]) >= 2
            ]
            if len(points) >= 2:
                curves.append(points)
    return curves


def _annotation_crop_rect(
    annotation: Mapping[str, Any],
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Resolve a panel crop from normalized or legacy axis metadata."""
    if isinstance(annotation.get("axis"), Mapping):
        return plot_crop_rect(annotation, width=width, height=height)
    axes = annotation.get("axis_detection")
    if not isinstance(axes, Mapping):
        return 0, 0, width, height
    xline = axes.get("x_axis_line")
    yline = axes.get("y_axis_line")
    if not xline or not yline:
        return 0, 0, width, height
    xs = [float(xline[0]), float(xline[2]), float(yline[0]), float(yline[2])]
    ys = [float(xline[1]), float(xline[3]), float(yline[1]), float(yline[3])]
    left = max(0, min(width - 2, int(math.floor(min(xs)))))
    top = max(0, min(height - 2, int(math.floor(min(ys)))))
    right = max(left + 2, min(width, int(math.ceil(max(xs)))))
    bottom = max(top + 2, min(height, int(math.ceil(max(ys)))))
    return left, top, right, bottom


def _curve_masks(
    annotation: Mapping[str, Any],
    *,
    crop_rect: tuple[int, int, int, int],
    thickness: int,
) -> list[np.ndarray]:
    left, top, right, bottom = crop_rect
    shape = (bottom - top, right - left)
    masks: list[np.ndarray] = []
    for raw_points in _annotation_curve_points(annotation):
        points = [
            (float(point[0]) - left, float(point[1]) - top)
            for point in raw_points
        ]
        masks.append(_rasterize(points, shape, thickness))
    return masks


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    union = int(np.logical_or(first, second).sum())
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _polyline_iou_matrix(
    truth_masks: Sequence[np.ndarray],
    predictions: Sequence[np.ndarray],
) -> list[float]:
    if not truth_masks or not predictions:
        return []
    from scipy.optimize import linear_sum_assignment

    matrix = np.asarray(
        [[_mask_iou(truth, predicted) for predicted in predictions] for truth in truth_masks],
        dtype=np.float64,
    )
    rows, columns = linear_sum_assignment(-matrix)
    return [float(matrix[row, column]) for row, column in zip(rows, columns)]


def _centerline_metrics(
    probability: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    from scipy.ndimage import distance_transform_edt

    predicted = probability >= 0.5
    intersection = int(np.logical_and(predicted, target).sum())
    precision = intersection / max(1, int(predicted.sum()))
    recall = intersection / max(1, int(target.sum()))
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    chamfer = 0.0
    if predicted.any() and target.any():
        distance_to_target = distance_transform_edt(~target)
        distance_to_prediction = distance_transform_edt(~predicted)
        chamfer = 0.5 * float(
            distance_to_target[predicted].mean()
            + distance_to_prediction[target].mean()
        )
    else:
        chamfer = float("nan")
    return {
        "centerline_precision": float(precision),
        "centerline_recall": float(recall),
        "centerline_f1": float(f1),
        "centerline_chamfer_px": float(chamfer),
    }


def _load_model(checkpoint: str | Path, *, device: str) -> tuple[Any, dict[str, Any], str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ModelOptimizationError(
            "embedding_dependency_missing",
            "torch is required to evaluate embedding checkpoints",
        ) from exc

    ensure_matcurvs_import_path()
    from matcurvs_patch.embedding_model import (
        EmbeddingCenterlineMask2Former,
        IndependentEmbeddingCenterlineModel,
        PrecisionEmbeddingCenterlineModel,
    )

    path = Path(checkpoint).resolve()
    if not path.is_file():
        raise ModelOptimizationError(
            "embedding_checkpoint_missing",
            f"missing checkpoint: {path}",
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("model"), Mapping):
        raise ModelOptimizationError(
            "embedding_checkpoint_invalid",
            "checkpoint does not contain a model state dictionary",
        )
    config = dict(payload.get("config") or {})
    model_class = (
        PrecisionEmbeddingCenterlineModel
        if config.get("precision_decoder")
        else (
            IndependentEmbeddingCenterlineModel
            if config.get("independent_embedding_decoder")
            else EmbeddingCenterlineMask2Former
        )
    )
    model = model_class(
        encoder_name=str(config.get("encoder") or "mit_b3"),
        hidden_dim=int(config.get("hidden_dim") or 256),
        n_queries=int(config.get("n_queries") or 12),
        dec_layers=int(config.get("dec_layers") or 3),
        embedding_dim=int(config.get("embedding_dim") or 8),
    )
    try:
        model.load_state_dict(payload["model"], strict=False)
    except (RuntimeError, ValueError) as exc:
        raise ModelOptimizationError(
            "embedding_checkpoint_incompatible",
            f"checkpoint does not match the embedding model: {exc}",
        ) from exc
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)
    model = model.to(device_obj).eval()
    return model, config, sha256_file(path), device_obj


def _probability(output: Mapping[str, Any], mode: str) -> Any:
    import torch.nn.functional as F

    query = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
    if mode == "precision" and "precision_logits" in output:
        probability = output["precision_logits"].sigmoid()
    elif mode == "aux":
        probability = output["aux_logits"].sigmoid()
    elif mode == "fused":
        probability = 0.5 * query + 0.5 * output["aux_logits"].sigmoid()
    else:
        probability = query
    return probability


def _infer(
    model: Any,
    crop: np.ndarray,
    *,
    image_size: int,
    device: Any,
    foreground_mode: str,
) -> dict[str, np.ndarray]:
    import torch
    import torch.nn.functional as F

    rgb = cv2.cvtColor(
        cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(
        device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        output = model(tensor)
    probability = _probability(output, foreground_mode)
    height, width = crop.shape[:2]
    foreground = F.interpolate(
        probability.float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()
    embeddings = F.interpolate(
        output["embeddings"].float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0].cpu().numpy()
    centerline = F.interpolate(
        output["centerline_logits"].float().sigmoid(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()
    return {
        "foreground_probability": foreground,
        "embeddings": embeddings,
        "centerline_probability": centerline,
    }


def _panel_metrics(
    *,
    sample_id: str,
    paper_id: str,
    difficulty_tags: Sequence[str],
    crop: np.ndarray,
    annotation: Mapping[str, Any],
    crop_rect: tuple[int, int, int, int],
    prediction: Mapping[str, np.ndarray],
    foreground_threshold: float,
) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    truth_masks = _curve_masks(
        annotation,
        crop_rect=crop_rect,
        thickness=5,
    )
    centerlines = _curve_masks(
        annotation,
        crop_rect=crop_rect,
        thickness=1,
    )
    centerline_target = np.logical_or.reduce(centerlines) if centerlines else np.zeros(crop.shape[:2], dtype=bool)
    overlap = np.zeros(crop.shape[:2], dtype=np.uint8)
    primary_target = np.full(crop.shape[:2], -1, dtype=np.int16)
    for index, mask in enumerate(truth_masks):
        overlap += mask.astype(np.uint8)
        primary_target[mask & (primary_target < 0)] = index
    primary_target[overlap > 1] = -1
    foreground_truth = overlap > 0

    centerline = _centerline_metrics(
        prediction["centerline_probability"],
        centerline_target,
    )
    foreground = prediction["foreground_probability"] >= float(foreground_threshold)
    foreground_intersection = int(np.logical_and(foreground, foreground_truth).sum())
    foreground_union = int(np.logical_or(foreground, foreground_truth).sum())
    foreground_iou = foreground_intersection / max(1, foreground_union)
    foreground_recall = foreground_intersection / max(1, int(foreground_truth.sum()))
    k = len(truth_masks)
    result: dict[str, Any] = {
        "sample_id": sample_id,
        "paper_id": paper_id,
        "difficulty_tags": list(difficulty_tags),
        "curve_count": k,
        "embedding_lr05": 0.0,
        "embedding_lr06": 0.0,
        "embedding_lr07": 0.0,
        "mean_matched_iou": 0.0,
        "instance_purity": 0.0,
        "instance_pixel_coverage": 0.0,
        "foreground_iou": float(foreground_iou),
        "foreground_recall": float(foreground_recall),
        **centerline,
    }
    ys, xs = np.where(foreground)
    if k == 0:
        return result
    if len(xs) < max(50, k * 10) or len(np.unique(xs + ys * crop.shape[1])) < k:
        return result
    features = prediction["embeddings"][:, ys, xs].T
    if len(np.unique(features, axis=0)) < k:
        return result
    try:
        labels = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(features)
    except ValueError:
        return result
    cluster_masks = []
    predictions = []
    ensure_matcurvs_import_path()
    from matdeplot.polyline import mask_to_polyline

    for cluster_index in range(k):
        cluster = np.zeros(crop.shape[:2], dtype=bool)
        selected = labels == cluster_index
        cluster[ys[selected], xs[selected]] = True
        cluster_masks.append(cluster)
        points = [
            (float(x), float(y))
            for x, y in mask_to_polyline(cluster.astype(np.uint8))
        ]
        predictions.append(_rasterize(points, crop.shape, 5))
    matched = _polyline_iou_matrix(truth_masks, predictions)
    if matched:
        result["mean_matched_iou"] = float(np.mean(matched))
        result["embedding_lr05"] = float(sum(value >= 0.5 for value in matched) / k)
        result["embedding_lr06"] = float(sum(value >= 0.6 for value in matched) / k)
        result["embedding_lr07"] = float(sum(value >= 0.7 for value in matched) / k)
    coverages = []
    for target in truth_masks:
        area = max(1, int(target.sum()))
        coverages.append(max(float(np.logical_and(target, cluster).sum() / area) for cluster in cluster_masks))
    result["instance_pixel_coverage"] = float(np.mean(coverages)) if coverages else 0.0
    labels_at_pixels = primary_target[ys, xs]
    valid = labels_at_pixels >= 0
    if valid.any():
        correct = 0
        for cluster_index in np.unique(labels[valid]):
            selected = labels[valid] == cluster_index
            if selected.any():
                counts = np.bincount(labels_at_pixels[valid][selected])
                correct += int(counts.max())
        result["instance_purity"] = float(correct / max(1, int(valid.sum())))
    if k > 1 and len(features) >= 20:
        rng = np.random.default_rng(42)
        sample = rng.choice(len(features), min(2000, len(features)), replace=False)
        sampled_labels = labels[sample]
        if len(np.unique(sampled_labels)) > 1:
            result["embedding_silhouette"] = float(
                silhouette_score(
                    features[sample],
                    sampled_labels,
                    sample_size=min(1000, len(sample)),
                    random_state=42,
                )
            )
    return result


def _mean_metric(rows: Sequence[Mapping[str, Any]], name: str) -> float:
    values = [
        float(row[name])
        for row in rows
        if isinstance(row.get(name), (int, float))
        and math.isfinite(float(row[name]))
    ]
    return float(np.mean(values)) if values else 0.0


def _subset_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        for tag in row.get("difficulty_tags") or []:
            buckets[str(tag)].append(row)
    result: dict[str, dict[str, float | int]] = {}
    for tag, subset in sorted(buckets.items()):
        result[tag] = {
            "samples": len(subset),
            "embedding_lr05": _mean_metric(subset, "embedding_lr05"),
            "centerline_f1": _mean_metric(subset, "centerline_f1"),
            "instance_purity": _mean_metric(subset, "instance_purity"),
        }
    return result


def summarize_embedding_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Aggregate panel rows using the shared embedding/centerline metric names."""
    return {
        "embedding_lr05": _mean_metric(rows, "embedding_lr05"),
        "embedding_lr06": _mean_metric(rows, "embedding_lr06"),
        "embedding_lr07": _mean_metric(rows, "embedding_lr07"),
        "mean_matched_iou": _mean_metric(rows, "mean_matched_iou"),
        "instance_purity": _mean_metric(rows, "instance_purity"),
        "instance_pixel_coverage": _mean_metric(rows, "instance_pixel_coverage"),
        "centerline_f1": _mean_metric(rows, "centerline_f1"),
        "centerline_precision": _mean_metric(rows, "centerline_precision"),
        "centerline_recall": _mean_metric(rows, "centerline_recall"),
        "centerline_chamfer_px": _mean_metric(rows, "centerline_chamfer_px"),
        "foreground_iou": _mean_metric(rows, "foreground_iou"),
        "foreground_recall": _mean_metric(rows, "foreground_recall"),
    }


def _evaluate_record(
    model: Any,
    record: Mapping[str, Any],
    *,
    image_size: int,
    foreground_threshold: float,
    foreground_mode: str,
    device: Any,
) -> tuple[dict[str, Any], np.ndarray]:
    image_path = Path(record["image_path"])
    annotation_path = Path(record["annotation_path"])
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ModelOptimizationError(
            "embedding_image_unreadable",
            f"cannot read image for {record.get('sample_id')}: {image_path}",
        )
    annotation = read_json(annotation_path)
    if not isinstance(annotation, Mapping):
        raise ModelOptimizationError(
            "embedding_annotation_invalid",
            f"annotation must be an object: {record.get('sample_id')}",
        )
    crop_rect = _annotation_crop_rect(
        annotation,
        width=image.shape[1],
        height=image.shape[0],
    )
    left, top, right, bottom = crop_rect
    crop = image[top:bottom, left:right]
    prediction = _infer(
        model,
        crop,
        image_size=int(image_size),
        device=device,
        foreground_mode=foreground_mode,
    )
    metrics = _panel_metrics(
        sample_id=str(record.get("sample_id") or image_path.stem),
        paper_id=str(record.get("paper_id") or record.get("article") or ""),
        difficulty_tags=record.get("difficulty_tags") or [],
        crop=crop,
        annotation=annotation,
        crop_rect=crop_rect,
        prediction=prediction,
        foreground_threshold=foreground_threshold,
    )
    return metrics, crop


def validate_embedding_records(
    model: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    image_size: int,
    foreground_threshold: float = 0.25,
    foreground_mode: str = "query",
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate validation records with the same path used for final reports."""
    if not records:
        raise ModelOptimizationError(
            "embedding_validation_empty",
            "validation requires at least one governed record",
        )
    model.eval()
    device = next(model.parameters()).device
    rows = [
        _evaluate_record(
            model,
            record,
            image_size=image_size,
            foreground_threshold=foreground_threshold,
            foreground_mode=foreground_mode,
            device=device,
        )[0]
        for record in records
    ]
    return summarize_embedding_rows(rows), rows


def evaluate_embedding_centerline(
    *,
    dataset_dir: str | Path,
    checkpoint: str | Path,
    split: str = "holdout",
    image_size: int = 640,
    foreground_threshold: float = 0.25,
    foreground_mode: str = "query",
    device: str = "auto",
    gpu_integrity: str = "not_checked",
    seed: int = 0,
    command: str = "",
    warm_repeat: bool = False,
    verify_dataset: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    import torch

    view = load_governed_dataset(
        dataset_dir,
        "embedding_centerline",
        splits=(split,),
        verify_dataset=verify_dataset,
    )
    normalized_split = next(iter(view.rows_by_split))
    model, model_config, checkpoint_sha256, device_obj = _load_model(
        checkpoint,
        device=device,
    )
    rows: list[dict[str, Any]] = []
    cold: list[float] = []
    warm: list[float] = []
    cached: list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = []
    for row in view.records(normalized_split):
        image_path = view.image_path(row)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ModelOptimizationError(
                "embedding_image_unreadable",
                f"cannot read image for {row.get('sample_id')}: {image_path}",
            )
        annotation = read_json(view.normalized_annotation_path(row))
        if not isinstance(annotation, Mapping):
            raise ModelOptimizationError(
                "embedding_annotation_invalid",
                f"annotation must be an object: {row.get('sample_id')}",
            )
        crop_rect = _annotation_crop_rect(
            annotation,
            width=image.shape[1],
            height=image.shape[0],
        )
        left, top, right, bottom = crop_rect
        crop = image[top:bottom, left:right]
        if device_obj.type == "cuda":
            torch.cuda.synchronize(device_obj)
        started = time.perf_counter()
        prediction = _infer(
            model,
            crop,
            image_size=int(image_size),
            device=device_obj,
            foreground_mode=foreground_mode,
        )
        if device_obj.type == "cuda":
            torch.cuda.synchronize(device_obj)
        latency_ms = (time.perf_counter() - started) * 1000.0
        cold.append(latency_ms)
        metrics = _panel_metrics(
            sample_id=str(row["sample_id"]),
            paper_id=str(row.get("paper_id") or ""),
            difficulty_tags=row.get("difficulty_tags") or [],
            crop=crop,
            annotation=annotation,
            crop_rect=crop_rect,
            prediction=prediction,
            foreground_threshold=foreground_threshold,
        )
        metrics["cold_latency_ms"] = latency_ms
        rows.append(metrics)
        if warm_repeat:
            cached.append((metrics, crop, prediction))

    if warm_repeat:
        for metrics, crop, _ in cached:
            if device_obj.type == "cuda":
                torch.cuda.synchronize(device_obj)
            started = time.perf_counter()
            _infer(
                model,
                crop,
                image_size=int(image_size),
                device=device_obj,
                foreground_mode=foreground_mode,
            )
            if device_obj.type == "cuda":
                torch.cuda.synchronize(device_obj)
            warm.append((time.perf_counter() - started) * 1000.0)

    metrics = summarize_embedding_rows(rows)
    total_curves = sum(int(row["curve_count"]) for row in rows)
    evaluation_split = EVALUATION_SPLIT_NAMES[normalized_split]
    evaluation_id = (
        f"embedding-centerline-{Path(checkpoint).name}-{checkpoint_sha256[:12]}-"
        f"{view.dataset_id}-{view.dataset_version}-{evaluation_split}-"
        f"{view.sample_manifest_sha256[:12]}"
    )
    latency = {
        "cold_p50": float(np.percentile(cold, 50)) if cold else None,
        "cold_p95": float(np.percentile(cold, 95)) if cold else None,
        "warm_p50": float(np.percentile(warm, 50)) if warm else None,
        "warm_p95": float(np.percentile(warm, 95)) if warm else None,
    }
    report = {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": evaluation_id,
        "dataset": {
            "id": view.dataset_id,
            "version": view.dataset_version,
            "split": evaluation_split,
            "locked": evaluation_split == "holdout",
            "tuning_allowed": evaluation_split != "holdout",
            "manifest_sha256": view.sample_manifest_sha256,
            "usage_snapshot_digest": view.snapshot_digest,
            "counts": {
                "panels": len(rows),
                "curves": total_curves,
                "papers": len({row["paper_id"] for row in rows if row["paper_id"]}),
            },
        },
        "settings": {
            "mode": "oracle_k",
            "coordinate_space": "pixel",
            "scale": "fixed",
            "cache": "cold",
            "seeds": [int(seed)],
            "code_commit": "working-tree",
            "image_size": int(image_size),
            "foreground_threshold": float(foreground_threshold),
            "foreground_mode": foreground_mode,
            "embedding_clustering": "KMeans(n_init=5,random_state=42)",
            "matching": "hungarian",
            "profile": "governed_embedding_centerline_v1",
        },
        "tasks": {
            "embedding_centerline": {
                "status": "evaluated",
                "metrics": metrics,
                "hard_subsets": _subset_metrics(rows),
                "metric_note": "Oracle-K panel metrics; Auto-K is evaluated separately.",
            }
        },
        "performance": {
            "gpu_integrity": gpu_integrity,
            "latency_ms": latency,
        },
        "provenance": {
            "command": command or "evaluate_embedding_centerline",
            "generated_at": utc_now_iso(),
            "checkpoint_path": str(Path(checkpoint).resolve()),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_file": Path(checkpoint).name,
            "model_config": model_config,
            "dataset_usage_snapshot": view.snapshot(),
        },
    }
    return report, rows, view.snapshot()
