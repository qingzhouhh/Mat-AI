"""High-precision curve extraction with seeded hysteresis and embedding fusion."""
# ##20261212 qing.zhou [OFFICIAL-DIFF] [EXPERIMENTAL]
# precision/embedding 候选不能绕过曲线数、ink support 和坐标门禁。
from __future__ import annotations

import json
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path  # noqa: E402

ensure_matcurvs_import_path()

from matcurvs_patch.embedding_model import IndependentEmbeddingCenterlineModel  # noqa: E402
from matcurvs_patch.inference_runtime import (  # noqa: E402
    MODEL_INFERENCE_LOCK,
    cuda_context_poisoned,
    cuda_last_error,
    evict_cuda_caches,
    register_cuda_cache_evictor,
)
from matcurvs_patch.lite_engine import confidence, detect_plot_area  # noqa: E402
from matcurvs_patch.runtime.gpu_manager import GPU_RUNTIME  # noqa: E402
from matcurvs_patch.runtime.model_runtime import (  # noqa: E402
    load_torch_checkpoint,
    record_model_cache_hit,
)
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.train_l1_embedding import MEAN, STD, _rasterize  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "training_runs/l1_instance_embedding_v2_6e/embedding_best.pt"
DEFAULT_TRAIN_MANIFEST = ROOT / "data/model_datasets/l1_instance_v2/train_manifest.json"
_MODEL_CACHE: dict[tuple[str, str], IndependentEmbeddingCenterlineModel] = {}
_FRACTION_CACHE: dict[str, dict[int, float]] = {}
_CUDA_CACHE_OWNER = "precision_embedding"
_PRECISION_CUDA_MIN_FREE_GIB = 4.5


def _evict_cuda_model_cache() -> int:
    """Drop CUDA precision models while keeping any CPU fallback cached."""
    keys = [key for key in _MODEL_CACHE if key[1] == "cuda"]
    for key in keys:
        _MODEL_CACHE.pop(key, None)
    return len(keys)


def _ensure_cuda_capacity_for_precision() -> None:
    """Swap out sibling MatCurvs models when the shared GPU is too full."""
    if not GPU_RUNTIME.available():
        return
    if GPU_RUNTIME.free_gib() >= _PRECISION_CUDA_MIN_FREE_GIB:
        return
    evict_cuda_caches(keep={_CUDA_CACHE_OWNER})
    free_gib = GPU_RUNTIME.free_gib()
    if free_gib < _PRECISION_CUDA_MIN_FREE_GIB:
        raise RuntimeError(
            "insufficient_cuda_memory_for_precision: "
            f"requires about {_PRECISION_CUDA_MIN_FREE_GIB:.1f} GiB free; "
            f"only {free_gib:.1f} GiB available after cache eviction"
        )


register_cuda_cache_evictor(_CUDA_CACHE_OWNER, _evict_cuda_model_cache)


def _load_model(
    checkpoint: Path,
    device: str = "cuda",
) -> IndependentEmbeddingCenterlineModel:
    key = str(checkpoint.resolve())
    resolved_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    cache_key = (key, resolved_device)
    # ##20261217 qing.zhou [PROJECT-ONLY] [STABILITY]
    # 模型装载与 CUDA 前向必须和 Axis YOLO / foreground 共用进程级锁，
    # 否则 Streamable HTTP 并发请求会在同一 CUDA context 上触发
    # misaligned address。
    with MODEL_INFERENCE_LOCK:
        if cache_key in _MODEL_CACHE:
            record_model_cache_hit(
                model_id="matcurvs-instance-embedding",
                source=checkpoint,
                device="cpu",
                adapter="torch_checkpoint",
                cache_key=key,
                metadata={
                    "format": "torch_weights_only",
                    "inference_device": resolved_device,
                },
            )
        if cache_key not in _MODEL_CACHE:
            payload, _ = load_torch_checkpoint(
                checkpoint,
                model_id="matcurvs-instance-embedding",
                map_location="cpu",
            )
            model = IndependentEmbeddingCenterlineModel(
                embedding_dim=int(payload.get("config", {}).get("embedding_dim", 16))
            )
            model.load_state_dict(payload["model"])
            if resolved_device == "cuda":
                _ensure_cuda_capacity_for_precision()
            model.to(resolved_device).eval()
            _MODEL_CACHE[cache_key] = model
    return _MODEL_CACHE[cache_key]


def _embedding_forward(
    model: IndependentEmbeddingCenterlineModel,
    rgb: np.ndarray,
    crop_shape: tuple[int, int],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """执行一次 query/embedding 前向；CUDA 失败时由调用方显式降级 CPU。"""
    tensor = torch.from_numpy(
        rgb.transpose(2, 0, 1)
    ).unsqueeze(0).to(device)
    autocast = (
        torch.autocast("cuda", dtype=torch.float16)
        if device == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        output = model(tensor)
    query = F.interpolate(
        output["mask_logits"].sigmoid().amax(dim=1, keepdim=True),
        size=crop_shape,
        mode="bilinear",
        align_corners=False,
    )[0, 0].float().cpu().numpy()
    embeddings = F.interpolate(
        output["embeddings"].float(),
        size=crop_shape,
        mode="bilinear",
        align_corners=False,
    )[0].cpu().numpy()
    return query, embeddings


def _query_embeddings_with_fallback(
    rgb: np.ndarray,
    crop_shape: tuple[int, int],
    checkpoint_path: Path,
) -> tuple[np.ndarray, np.ndarray, str, str | None]:
    """Run embedding inference with a controlled CPU fallback.

    ##20261219 qing.zhou [PROJECT-ONLY] [STABILITY]
    `extract_query_embedding` already recovered from a poisoned CUDA kernel by
    retrying on CPU, but `extract` duplicated the forward path without that
    recovery. A single CUDA misaligned-address error therefore turned the
    precision tool into a hard failure. Keep both paths on one implementation.
    """
    poisoned = cuda_context_poisoned()
    inference_device = (
        "cuda"
        if torch.cuda.is_available() and not poisoned
        else "cpu"
    )
    devices = [inference_device]
    if inference_device == "cuda":
        devices.append("cpu")
    cuda_error: str | None = (
        cuda_last_error() or "cuda_context_poisoned"
        if poisoned
        else None
    )
    for device in devices:
        try:
            with MODEL_INFERENCE_LOCK:
                model = _load_model(checkpoint_path, device)
                query, embeddings = _embedding_forward(
                    model,
                    rgb,
                    crop_shape,
                    device,
                )
            return query, embeddings, device, cuda_error
        except RuntimeError as exc:
            if device != "cuda":
                raise
            cuda_error = f"{type(exc).__name__}: {exc}"
            with MODEL_INFERENCE_LOCK:
                _evict_cuda_model_cache()
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    raise RuntimeError(cuda_error or "instance embedding inference failed")


def warmup_embedding_model(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
) -> dict[str, Any]:
    """Load the configured instance model during service startup."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    _load_model(path)
    return {
        "checkpoint": str(path),
        "device": "cuda",
        "loaded": True,
    }


def _target_fractions(manifest_path: Path) -> dict[int, float]:
    key = str(manifest_path.resolve())
    if key not in _FRACTION_CACHE:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        values = defaultdict(list)
        for panel in manifest["panels"]:
            image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
            x0, y0, x1, y1 = panel["crop_box"]
            crop = image[y0:y1, x0:x1]
            union = np.zeros(crop.shape[:2], dtype=bool)
            for instance in panel["instances"]:
                union |= _rasterize(
                    [tuple(point) for point in instance["polyline"]],
                    crop.shape,
                    thickness=5,
                ) > 0
            values[panel["instance_count"]].append(float(union.mean()))
        _FRACTION_CACHE[key] = {
            count: float(np.median(samples))
            for count, samples in values.items()
        }
    return _FRACTION_CACHE[key]


def extract(
    image_path: str,
    n_curves: int,
    checkpoint: str | None = None,
    train_manifest: str | None = None,
    image_size: int = 640,
    seed_ratio: float = 0.5,
    low_threshold: float = 0.2,
) -> dict[str, Any]:
    source = Path(image_path)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(source)
    checkpoint_path = Path(checkpoint or DEFAULT_CHECKPOINT)
    manifest_path = Path(train_manifest or DEFAULT_TRAIN_MANIFEST)
    x0, y0, x1, y1 = detect_plot_area(image)
    crop = image[y0:y1, x0:x1]
    rgb = cv2.cvtColor(
        cv2.resize(crop, (image_size, image_size)),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    query, embeddings, inference_device, cuda_fallback = (
        _query_embeddings_with_fallback(
            rgb,
            crop.shape[:2],
            checkpoint_path,
        )
    )
    fractions = _target_fractions(manifest_path)
    target_fraction = fractions.get(
        int(n_curves),
        float(np.mean(list(fractions.values()))),
    )
    seed_threshold = float(
        np.quantile(query, 1.0 - target_fraction * float(seed_ratio))
    )
    seeds = (query >= seed_threshold).astype(np.uint8)
    low = (query >= float(low_threshold)).astype(np.uint8)
    _, labels_map = cv2.connectedComponents(low, connectivity=8)
    selected = np.unique(labels_map[seeds > 0])
    selected = selected[selected > 0]
    foreground = np.isin(labels_map, selected)
    ys, xs = np.where(foreground)
    k = max(1, int(n_curves))
    if len(xs) < max(50, k * 10):
        raise RuntimeError("high-precision foreground too small")
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    height, width = crop.shape[:2]
    spatial = np.column_stack([xs / width, ys / height]).astype(np.float32)
    features = np.concatenate([
        embeddings[:, ys, xs].T.astype(np.float32),
        StandardScaler().fit_transform(lab[ys, xs].astype(np.float32)),
        StandardScaler().fit_transform(spatial) * 0.5,
    ], axis=1)
    cluster_labels = KMeans(
        n_clusters=k,
        n_init=5,
        random_state=42,
    ).fit_predict(features)
    curves = []
    for index in range(k):
        cluster = np.zeros(crop.shape[:2], dtype=np.uint8)
        cluster[ys[cluster_labels == index], xs[cluster_labels == index]] = 1
        points = mask_to_polyline(cluster)
        if len(points) < 8:
            continue
        global_points = [[float(x + x0), float(y + y0)] for x, y in points]
        curves.append({
            "curve_index": index,
            "pixel_points": global_points,
            "real_points": [],
            "points": global_points,
            "confidence": confidence(points, crop.shape[:2]),
        })
    if not curves:
        raise RuntimeError("high-precision extraction produced no curves")
    return {
        "curves": curves,
        "metadata": {
            "engine": "matcurvs_precision_hysteresis",
            "checkpoint": str(checkpoint_path),
            "foreground_threshold": float(low_threshold),
            "seed_threshold": seed_threshold,
            "seed_ratio": float(seed_ratio),
            "target_fraction": target_fraction,
            "plot_area": [int(x0), int(y0), int(x1), int(y1)],
            "coordinate_space": "pixel",
            "quality_profile": "precision_first",
            "inference_device": inference_device,
            "cuda_fallback": cuda_fallback,
        },
    }


def extract_query_embedding(
    image_path: str,
    n_curves: int,
    checkpoint: str | None = None,
    image_size: int = 640,
    foreground_threshold: float = 0.7,
    plot_area: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Extract query foreground plus embedding KMeans, matching offline eval."""
    source = Path(image_path)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(source)
    checkpoint_path = Path(checkpoint or DEFAULT_CHECKPOINT)
    if plot_area is None:
        x0, y0, x1, y1 = detect_plot_area(image)
    else:
        x0, y0, x1, y1 = [int(value) for value in plot_area]
    crop = image[y0:y1, x0:x1]
    rgb = cv2.cvtColor(
        cv2.resize(crop, (image_size, image_size)),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    # ##20261217 qing.zhou [PROJECT-ONLY] [STABILITY]
    # 高并发批处理时，同一进程里的实例路由、Axis YOLO、foreground 和
    # VLM 可能交错进入 CUDA。除统一加锁外，CUDA 前向若报错则进行受控
    # 同步/清缓存并回退 CPU，避免单次内核错误让整条实例路由直接失效。
    query, embeddings, inference_device, cuda_error = (
        _query_embeddings_with_fallback(
            rgb,
            crop.shape[:2],
            checkpoint_path,
        )
    )
    foreground = query >= float(foreground_threshold)
    ys, xs = np.where(foreground)
    k = max(1, int(n_curves))
    if len(xs) < max(50, k * 10):
        raise RuntimeError("instance foreground too small")
    features = embeddings[:, ys, xs].T.astype(np.float32)
    if np.unique(features, axis=0).shape[0] < k:
        raise RuntimeError("instance embedding feature count is smaller than K")
    labels = KMeans(
        n_clusters=k,
        n_init=5,
        random_state=42,
    ).fit_predict(features)
    curves = []
    cluster_sizes = []
    for index in range(k):
        cluster = np.zeros(crop.shape[:2], np.uint8)
        cluster[ys[labels == index], xs[labels == index]] = 1
        cluster_sizes.append(int(cluster.sum()))
        points = mask_to_polyline(cluster)
        if len(points) < 8:
            continue
        global_points = [
            [float(x + x0), float(y + y0)]
            for x, y in points
        ]
        curves.append({
            "curve_index": index,
            "pixel_points": global_points,
            "real_points": [],
            "points": global_points,
            "confidence": confidence(points, crop.shape[:2]),
        })
    if not curves:
        raise RuntimeError("instance query/embedding extraction produced no curves")
    return {
        "curves": curves,
        "metadata": {
            "engine": "matcurvs_query_embedding",
            "checkpoint": str(checkpoint_path),
            "foreground_threshold": float(foreground_threshold),
            "plot_area": [int(x0), int(y0), int(x1), int(y1)],
            "coordinate_space": "pixel",
            "cluster_sizes": cluster_sizes,
            "quality_profile": "instance_candidate",
            "inference_device": inference_device,
            "cuda_fallback": bool(cuda_error and inference_device == "cpu"),
            "cuda_error": cuda_error,
        },
    }
