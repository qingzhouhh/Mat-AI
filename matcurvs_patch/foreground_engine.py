"""Inference adapter for the L1-trained MatCurvs foreground alternative."""
# ##20261210 qing.zhou [OFFICIAL-DIFF] [FALLBACK]
# 这是公开 L1 数据训练的替代 foreground，不是缺失的官方 v11_raw40k 权重。
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from matcurvs_patch.lite_engine import confidence, detect_plot_area
from matcurvs_patch.curve_tracer import component_traces
from matcurvs_patch.inference_runtime import (
    MODEL_INFERENCE_LOCK,
    evict_cuda_caches,
    register_cuda_cache_evictor,
)
from matcurvs_patch.runtime.gpu_manager import GPU_RUNTIME
from matcurvs_patch.runtime.model_runtime import (
    load_torch_checkpoint,
    record_model_cache_hit,
)

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path

ensure_matcurvs_import_path()

from matdeplot.foreground import Mask2FormerStyleModel  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402

MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}
_CUDA_CACHE_OWNER = "foreground_mask2former"
_FOREGROUND_CUDA_MIN_FREE_GIB = 5.0


def _evict_model_cache() -> int:
    """Drop cached foreground models so another MatCurvs model can use VRAM."""
    count = len(_CACHE)
    _CACHE.clear()
    return count


def _ensure_cuda_capacity_for_foreground() -> None:
    if not GPU_RUNTIME.available():
        return
    if GPU_RUNTIME.free_gib() >= _FOREGROUND_CUDA_MIN_FREE_GIB:
        return
    evict_cuda_caches(keep={_CUDA_CACHE_OWNER})
    free_gib = GPU_RUNTIME.free_gib()
    if free_gib < _FOREGROUND_CUDA_MIN_FREE_GIB:
        raise RuntimeError(
            "insufficient_cuda_memory_for_foreground: "
            f"requires about {_FOREGROUND_CUDA_MIN_FREE_GIB:.1f} GiB free; "
            f"only {free_gib:.1f} GiB available after cache eviction"
        )


register_cuda_cache_evictor(_CUDA_CACHE_OWNER, _evict_model_cache)


def _load_model(checkpoint: Path) -> tuple[Any, dict[str, Any]]:
    key = str(checkpoint.resolve())
    if key in _CACHE:
        record_model_cache_hit(
            model_id="matcurvs-foreground-hybrid",
            source=checkpoint,
            device="cpu",
            adapter="torch_checkpoint",
            cache_key=key,
            metadata={"format": "torch_weights_only"},
        )
        return _CACHE[key]
    with MODEL_INFERENCE_LOCK:
        if key in _CACHE:
            record_model_cache_hit(
                model_id="matcurvs-foreground-hybrid",
                source=checkpoint,
                device="cpu",
                adapter="torch_checkpoint",
                cache_key=key,
                metadata={"format": "torch_weights_only"},
            )
            return _CACHE[key]
        payload, _ = load_torch_checkpoint(
            checkpoint,
            model_id="matcurvs-foreground-hybrid",
            map_location="cpu",
        )
        config = payload.get("config", {})
        model = Mask2FormerStyleModel(
            encoder_name=config.get("encoder", "mit_b3"),
            hidden_dim=int(config.get("hidden_dim", 256)),
            n_queries=int(config.get("n_queries", 12)),
            dec_layers=int(config.get("dec_layers", 3)),
        )
        model.load_state_dict(payload["model"], strict=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            _ensure_cuda_capacity_for_foreground()
        model.to(device).eval()
        _CACHE[key] = (model, config)
        return model, config


def _predict(
    model,
    crop: np.ndarray,
    image_size: int = 640,
    threshold: float = 0.25,
    inference_head: str = "query",
):
    device = next(model.parameters()).device
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = (rgb - MEAN) / STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(
        device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        output = model(tensor)
        query_probability = output["mask_logits"].sigmoid().amax(dim=1, keepdim=True)
        if inference_head == "aux":
            probability = output["aux_logits"].sigmoid()
        elif inference_head == "fused":
            probability = 0.5 * query_probability + 0.5 * output["aux_logits"].sigmoid()
        else:
            probability = query_probability
    probability = F.interpolate(
        probability,
        size=crop.shape[:2],
        mode="bilinear",
        align_corners=False,
    )
    probability = probability[0, 0].float().cpu().numpy()
    return probability, probability >= float(threshold)


def _separate(
    crop: np.ndarray,
    foreground: np.ndarray,
    k: int,
    spatial_weight: float = 0.5,
) -> list[np.ndarray]:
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
            StandardScaler().fit_transform(coords) * float(spatial_weight),
        ],
        axis=1,
    )
    if np.unique(features, axis=0).shape[0] < k:
        return []
    labels = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(features)
    masks = []
    for index in range(k):
        mask = np.zeros((height, width), dtype=np.uint8)
        selected = labels == index
        mask[ys[selected], xs[selected]] = 1
        masks.append(mask)
    return masks


def extract(
    image_path: str,
    checkpoint: str,
    n_curves: int,
    threshold: float = 0.25,
    image_size: int = 640,
    spatial_weight: float = 0.5,
    separation_mode: str = "adaptive",
    exclude_boxes: list[list[float]] | None = None,
) -> dict[str, Any]:
    source = Path(image_path)
    checkpoint_path = Path(checkpoint)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(str(source))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(str(checkpoint_path))
    x0, y0, x1, y1 = detect_plot_area(image)
    crop = image[y0:y1, x0:x1]
    # ##20261217 qing.zhou [PROJECT-ONLY] [STABILITY]
    # Streamable HTTP 工具调用可并发进入线程池；模型缓存与 CUDA forward
    # 必须与同进程的 Axis YOLO 共用同一把锁，避免 CUDA misaligned address。
    with MODEL_INFERENCE_LOCK:
        model, config = _load_model(checkpoint_path)
        probability, foreground = _predict(
            model,
            crop,
            image_size=int(image_size),
            threshold=float(threshold),
            inference_head=str(config.get("inference_head", "query")),
        )
    excluded_boxes = []
    for box in exclude_boxes or []:
        if len(box) != 4:
            continue
        local_x0 = max(0, int(round(float(box[0]) - x0)))
        local_y0 = max(0, int(round(float(box[1]) - y0)))
        local_x1 = min(crop.shape[1], int(round(float(box[2]) - x0)))
        local_y1 = min(crop.shape[0], int(round(float(box[3]) - y0)))
        if local_x1 <= local_x0 or local_y1 <= local_y0:
            continue
        probability[local_y0:local_y1, local_x0:local_x1] = 0.0
        foreground[local_y0:local_y1, local_x0:local_x1] = False
        excluded_boxes.append([
            local_x0,
            local_y0,
            local_x1,
            local_y1,
        ])
    curves = []
    component_candidates = component_traces(
        probability,
        max(1, int(n_curves)),
        threshold=float(threshold),
    )
    use_components = (
        separation_mode == "components"
        or (
            separation_mode == "adaptive"
            and int(n_curves) >= 3
            and len(component_candidates) >= math.ceil(0.75 * int(n_curves))
        )
    )
    if use_components:
        for index, trace in enumerate(component_candidates):
            local = [(float(x), float(y)) for x, y in trace]
            if len(local) < 8:
                continue
            sampled = []
            for x, y in local:
                xi = min(crop.shape[1] - 1, max(0, int(round(x))))
                yi = min(crop.shape[0] - 1, max(0, int(round(y))))
                sampled.append(float(probability[yi, xi]))
            global_points = [[float(x + x0), float(y + y0)] for x, y in local]
            curves.append(
                {
                    "curve_index": index,
                    "pixel_points": global_points,
                    "real_points": [],
                    "points": global_points,
                    "confidence": round(float(np.mean(sampled)), 6),
                }
            )
        separation_route = "components"
    else:
        masks = _separate(
            crop,
            foreground,
            max(1, int(n_curves)),
            spatial_weight=float(spatial_weight),
        )
        for index, mask in enumerate(masks):
            points = mask_to_polyline(mask)
            if len(points) < 8:
                continue
            global_points = [[float(x + x0), float(y + y0)] for x, y in points]
            local = [(float(x), float(y)) for x, y in points]
            curves.append(
                {
                    "curve_index": index,
                    "pixel_points": global_points,
                    "real_points": [],
                    "points": global_points,
                    "confidence": confidence(local, crop.shape[:2]),
                }
            )
        separation_route = "kmeans"
    if not curves:
        raise RuntimeError("trained foreground produced no usable curves")
    return {
        "curves": curves,
        "metadata": {
            "engine": "matcurvs_trained_foreground",
            "checkpoint": str(checkpoint_path),
            "official_checkpoint": bool(config.get("official_checkpoint", False)),
            "foreground_threshold": float(threshold),
            "spatial_weight": float(spatial_weight),
            "separation_route": separation_route,
            "separation_mode": separation_mode,
            "component_candidates": len(component_candidates),
            "foreground_fraction": float(foreground.mean()),
            "legend_boxes_excluded": excluded_boxes,
            "plot_area": [int(x0), int(y0), int(x1), int(y1)],
            "calibration": {
                "synthetic_ticks_used": True,
                "ocr_available": False,
                "method": "pixel_only_normalized",
                "note": "trained foreground alternative; axis calibration is separate",
            },
        },
    }
