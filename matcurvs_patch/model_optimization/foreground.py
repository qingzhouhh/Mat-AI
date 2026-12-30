"""Governed foreground segmentation evaluation and model loading."""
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
from matcurvs_patch.model_optimization.dataset import (
    GovernedDatasetView,
    load_governed_dataset,
)
from matcurvs_patch.model_optimization.metrics import (
    aggregate_binary_mask_counts,
    binary_mask_counts,
    foreground_metrics_from_counts,
    thin_line_recall,
)
from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path


MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clamped_rect(
    values: Sequence[float],
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [float(value) for value in values[:4]]
    left = max(0, min(width - 2, int(math.floor(min(x0, x1)))))
    top = max(0, min(height - 2, int(math.floor(min(y0, y1)))))
    right = max(left + 2, min(width, int(math.ceil(max(x0, x1)))))
    bottom = max(top + 2, min(height, int(math.ceil(max(y0, y1)))))
    return left, top, right, bottom


def plot_crop_rect(
    annotation: Mapping[str, Any],
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Resolve the canonical plot crop from normalized axis annotations."""
    axis = annotation.get("axis")
    if isinstance(axis, Mapping):
        boxes = axis.get("plot_boxes")
        if isinstance(boxes, Sequence) and not isinstance(boxes, (str, bytes)):
            for box in boxes:
                if isinstance(box, Sequence) and len(box) >= 4:
                    return _clamped_rect(box, width=width, height=height)

        coordinates: list[float] = []
        for key in ("x_axis_line", "y_axis_line"):
            line = axis.get(key)
            if isinstance(line, Sequence) and len(line) >= 4:
                coordinates.extend(float(value) for value in line[:4])
        if len(coordinates) >= 8:
            xs = coordinates[0::2]
            ys = coordinates[1::2]
            return _clamped_rect(
                [min(xs), min(ys), max(xs), max(ys)],
                width=width,
                height=height,
            )
    return 0, 0, width, height


def rasterize_annotation_curves(
    annotation: Mapping[str, Any],
    *,
    crop_rect: tuple[int, int, int, int],
    thickness: int,
) -> np.ndarray:
    """Rasterize normalized pixel polylines into the plot crop."""
    left, top, right, bottom = crop_rect
    mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
    for curve in annotation.get("curves") or []:
        if not isinstance(curve, Mapping):
            continue
        points = curve.get("pixel_points")
        if not isinstance(points, Sequence) or len(points) < 2:
            continue
        local_points = []
        for point in points:
            if not isinstance(point, Sequence) or len(point) < 2:
                continue
            local_points.append([
                float(point[0]) - left,
                float(point[1]) - top,
            ])
        if len(local_points) < 2:
            continue
        array = np.rint(np.asarray(local_points, dtype=np.float64)).astype(np.int32)
        cv2.polylines(
            mask,
            [array.reshape((-1, 1, 2))],
            False,
            1,
            max(1, int(thickness)),
            cv2.LINE_8,
        )
    return mask.astype(bool)


def count_annotation_curves(annotation: Mapping[str, Any]) -> int:
    return sum(
        1
        for curve in annotation.get("curves") or []
        if isinstance(curve, Mapping)
        and isinstance(curve.get("pixel_points"), Sequence)
        and len(curve.get("pixel_points") or []) >= 2
    )


def _checkpoint_state(payload: Any) -> tuple[Mapping[str, Any], dict[str, Any]]:
    if isinstance(payload, Mapping):
        state = payload.get("model") or payload.get("state_dict")
        if isinstance(state, Mapping):
            config = payload.get("config")
            return state, dict(config) if isinstance(config, Mapping) else {}
        if payload and all(isinstance(value, (str, int, float, bool, list, dict, type(None), bytes)) or hasattr(value, "shape") for value in payload.values()):
            return payload, {}
    raise ModelOptimizationError(
        "foreground_checkpoint_invalid",
        "checkpoint does not contain a state_dict",
    )


def load_foreground_model(
    checkpoint: str | Path,
    *,
    device: str = "auto",
) -> tuple[Any, dict[str, Any], str]:
    """Build the project foreground model and load one checkpoint safely."""
    try:
        import torch
        import segmentation_models_pytorch as smp  # noqa: F401
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ModelOptimizationError(
            "foreground_dependency_missing",
            "torch and segmentation_models_pytorch are required",
        ) from exc

    ensure_matcurvs_import_path()
    try:
        from matdeplot.foreground import Mask2FormerStyleModel
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ModelOptimizationError(
            "matdeplot_unavailable",
            "matdeplot is required to rebuild the foreground model",
        ) from exc

    path = Path(checkpoint).resolve()
    if not path.is_file():
        raise ModelOptimizationError(
            "foreground_checkpoint_missing",
            f"missing checkpoint: {path}",
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state_dict, config = _checkpoint_state(payload)
    model_config = {
        "encoder": str(config.get("encoder") or "mit_b3"),
        "hidden_dim": int(config.get("hidden_dim") or 256),
        "n_queries": int(config.get("n_queries") or 12),
        "dec_layers": int(config.get("dec_layers") or 3),
    }
    model = Mask2FormerStyleModel(
        encoder_name=model_config["encoder"],
        hidden_dim=model_config["hidden_dim"],
        n_queries=model_config["n_queries"],
        dec_layers=model_config["dec_layers"],
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, ValueError) as exc:
        raise ModelOptimizationError(
            "foreground_checkpoint_incompatible",
            f"checkpoint does not match the foreground model: {exc}",
        ) from exc
    if device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = str(device)
    model = model.to(torch.device(device_name)).eval()
    return model, model_config, sha256_file(path)


def _prediction_probability(
    model: Any,
    crop: np.ndarray,
    *,
    image_size: int,
    device: Any,
    inference_head: str,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    resized = cv2.resize(
        crop,
        (int(image_size), int(image_size)),
        interpolation=cv2.INTER_LINEAR,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = model(tensor)
        else:
            output = model(tensor)
        query = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
        if inference_head == "query":
            probability = query
        elif inference_head == "aux":
            probability = output["aux_logits"].sigmoid()
        elif inference_head == "fused":
            probability = 0.5 * query + 0.5 * output["aux_logits"].sigmoid()
        else:
            raise ModelOptimizationError(
                "foreground_inference_head_invalid",
                f"unsupported inference head: {inference_head!r}",
            )
        probability = F.interpolate(
            probability.float(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    return probability.detach().cpu().numpy()


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _aggregate_sample_metrics(
    samples: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, float]]:
    counts = aggregate_binary_mask_counts(
        [sample["counts"] for sample in samples]
    )
    micro_metrics = foreground_metrics_from_counts(counts)
    macro_keys = ("iou", "precision", "recall", "f1", "background_false_positive")
    macro_metrics = {
        f"macro_{key}": float(np.mean([sample[key] for sample in samples]))
        for key in macro_keys
    }
    micro_metrics.update(macro_metrics)
    micro_metrics["thin_line_recall"] = float(
        np.mean([sample["thin_line_recall"] for sample in samples])
    )
    return micro_metrics, {**counts, **micro_metrics}


def _subset_metrics(
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        buckets["all"].append(sample)
        for tag in sample.get("difficulty_tags") or []:
            buckets[str(tag)].append(sample)
    result: dict[str, dict[str, float]] = {}
    for name, rows in sorted(buckets.items()):
        metrics, _ = _aggregate_sample_metrics(rows)
        result[name] = {
            "samples": float(len(rows)),
            **metrics,
        }
    return result


def evaluate_foreground_checkpoint(
    *,
    dataset_dir: str | Path,
    checkpoint: str | Path,
    split: str = "holdout",
    image_size: int = 640,
    threshold: float = 0.5,
    inference_head: str = "fused",
    device: str = "auto",
    gpu_integrity: str = "not_checked",
    seed: int = 0,
    command: str = "",
    warm_repeat: bool = False,
    verify_dataset: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one foreground checkpoint on a governed split."""
    import torch

    view = load_governed_dataset(
        dataset_dir,
        "foreground",
        splits=(split,),
        verify_dataset=verify_dataset,
    )
    normalized_split = next(iter(view.rows_by_split))
    rows = view.records(normalized_split)
    model, model_config, checkpoint_sha256 = load_foreground_model(
        checkpoint,
        device=device,
    )
    device_obj = next(model.parameters()).device

    cached: list[dict[str, Any]] = []
    cold_latencies: list[float] = []
    warm_latencies: list[float] = []
    samples: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        image_path = view.image_path(row)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ModelOptimizationError(
                "foreground_image_unreadable",
                f"cannot read image for {sample_id}: {image_path}",
            )
        annotation_path = view.normalized_annotation_path(row)
        annotation = read_json(annotation_path)
        if not isinstance(annotation, Mapping):
            raise ModelOptimizationError(
                "foreground_annotation_invalid",
                f"annotation is not an object for {sample_id}",
            )
        height, width = image.shape[:2]
        crop_rect = plot_crop_rect(annotation, width=width, height=height)
        left, top, right, bottom = crop_rect
        crop = image[top:bottom, left:right]
        truth_mask = rasterize_annotation_curves(
            annotation,
            crop_rect=crop_rect,
            thickness=3,
        )
        thin_truth = rasterize_annotation_curves(
            annotation,
            crop_rect=crop_rect,
            thickness=1,
        )
        started = time.perf_counter()
        probability = _prediction_probability(
            model,
            crop,
            image_size=image_size,
            device=device_obj,
            inference_head=inference_head,
        )
        prediction = probability >= float(threshold)
        cold_latency_ms = (time.perf_counter() - started) * 1000.0
        cold_latencies.append(cold_latency_ms)
        counts = binary_mask_counts(prediction, truth_mask)
        metrics = foreground_metrics_from_counts(counts)
        thin_recall = thin_line_recall(prediction, thin_truth)
        tags = sorted(str(tag) for tag in row.get("difficulty_tags") or [])
        sample_result = {
            "sample_id": sample_id,
            "paper_id": str(row.get("paper_id") or ""),
            "curve_count": count_annotation_curves(annotation),
            "difficulty_tags": tags,
            "image_width": width,
            "image_height": height,
            "crop_rect": [left, top, right, bottom],
            "cold_latency_ms": cold_latency_ms,
            "thin_line_recall": thin_recall,
            "counts": counts,
            **metrics,
        }
        samples.append(sample_result)
        if warm_repeat:
            cached.append({
                "crop": crop,
                "truth_mask": truth_mask,
                "thin_truth": thin_truth,
                "sample": sample_result,
            })
        elif not warm_repeat:
            pass

    if warm_repeat:
        for item in cached:
            started = time.perf_counter()
            probability = _prediction_probability(
                model,
                item["crop"],
                image_size=image_size,
                device=device_obj,
                inference_head=inference_head,
            )
            warm_latencies.append((time.perf_counter() - started) * 1000.0)
            prediction = probability >= float(threshold)
            # Keep warm-cache output consistent without silently mixing metrics.
            warm_counts = binary_mask_counts(prediction, item["truth_mask"])
            item["sample"]["warm_counts"] = warm_counts

    metrics, counts = _aggregate_sample_metrics(samples)
    hard_subsets = _subset_metrics(samples)
    evaluation_split = EVALUATION_SPLIT_NAMES[normalized_split]
    total_curves = sum(int(sample["curve_count"]) for sample in samples)
    evaluation_id = (
        f"foreground-{Path(checkpoint).stem}-{checkpoint_sha256[:12]}-"
        f"{view.dataset_version}-"
        f"{normalized_split}-{view.dataset_digest[:12]}"
    )
    task_report = {
        "status": "evaluated",
        "metrics": metrics,
        "aggregation": {
            "required_metrics": "micro_mask",
            "thin_line_recall": "macro_panel_skeleton_recall",
            "macro_metrics": "macro_panel",
        },
        "counts": counts,
        "threshold": float(threshold),
        "mask_thickness": 3,
        "thin_line_thickness": 1,
        "hard_subsets": hard_subsets,
    }
    report: dict[str, Any] = {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": evaluation_id,
        "dataset": {
            "id": view.dataset_id,
            "version": view.dataset_version,
            "split": evaluation_split,
            "manifest_sha256": view.sample_manifest_sha256,
            "locked": normalized_split == "holdout",
            "tuning_allowed": normalized_split == "val",
            "counts": {
                "panels": len(samples),
                "curves": total_curves,
                "papers": len({
                    str(row.get(view.group_key) or row.get("group_id") or "")
                    for row in rows
                }),
            },
        },
        "settings": {
            "mode": "not_applicable",
            "coordinate_space": "pixel",
            "scale": "native",
            "cache": "cold",
            "image_size": int(image_size),
            "threshold": float(threshold),
            "inference_head": inference_head,
            "seeds": [int(seed)],
            "code_commit": None,
        },
        "tasks": {"foreground": task_report},
        "performance": {
            "gpu_integrity": str(gpu_integrity),
            "latency_ms": {
                "cold_p50": _percentile(cold_latencies, 50),
                "cold_p95": _percentile(cold_latencies, 95),
                "warm_p50": _percentile(warm_latencies, 50),
                "warm_p95": _percentile(warm_latencies, 95),
            },
        },
        "provenance": {
            "command": command or "evaluate_foreground_checkpoint",
            "generated_at": utc_now_iso(),
            "checkpoint": {
                "path": str(Path(checkpoint).resolve()),
                "sha256": checkpoint_sha256,
            },
            "model_config": model_config,
            "dataset_usage_snapshot_digest": view.snapshot_digest,
            "dataset_usage_snapshot": view.snapshot(),
            "manufacturer_note": (
                "Metrics are image-derived foreground-mask metrics, not curve LR "
                "or end-to-end trajectory accuracy."
            ),
        },
    }
    return report, samples, view.snapshot()
