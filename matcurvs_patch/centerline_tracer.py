"""Centerline-first curve tracing with embedding-based instance assignment."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

try:
    from skimage.morphology import skeletonize
except ImportError:  # pragma: no cover
    skeletonize = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path  # noqa: E402

ensure_matcurvs_import_path()

from matcurvs_patch.centerline_model import HighResolutionCenterlineModel  # noqa: E402
from matcurvs_patch.embedding_model import (  # noqa: E402
    HighResCenterlineEmbeddingModel,
    IndependentEmbeddingCenterlineModel,
)
from matcurvs_patch.inference_runtime import (  # noqa: E402
    MODEL_INFERENCE_LOCK,
    evict_cuda_caches,
    register_cuda_cache_evictor,
)
from matcurvs_patch.lite_engine import confidence, detect_plot_area  # noqa: E402
from matdeplot.polyline import mask_to_polyline  # noqa: E402
from scripts.train_l1_embedding import MEAN, STD  # noqa: E402

DEFAULT_CENTERLINE_CHECKPOINT = (
    ROOT / "training_runs/l1_centerline_hr_corrected_v1_6e/centerline_best.pt"
)
DEFAULT_EMBEDDING_CHECKPOINT = (
    ROOT / "training_runs/l1_instance_embedding_v2_6e/embedding_best.pt"
)
_MODEL_CACHE: dict[tuple[str, str], torch.nn.Module] = {}
_CUDA_CACHE_OWNER = "centerline_tracer"
_CENTERLINE_CUDA_MIN_FREE_GIB = 5.0
_GIB = 1024.0 ** 3


def _evict_model_cache() -> int:
    count = len(_MODEL_CACHE)
    _MODEL_CACHE.clear()
    return count


def _ensure_cuda_capacity_for_centerline() -> None:
    if not torch.cuda.is_available():
        return
    free_bytes, _ = torch.cuda.mem_get_info()
    if float(free_bytes) / _GIB >= _CENTERLINE_CUDA_MIN_FREE_GIB:
        return
    evict_cuda_caches(keep={_CUDA_CACHE_OWNER})
    free_bytes, _ = torch.cuda.mem_get_info()
    free_gib = float(free_bytes) / _GIB
    if free_gib < _CENTERLINE_CUDA_MIN_FREE_GIB:
        raise RuntimeError(
            "insufficient_cuda_memory_for_centerline: "
            f"requires about {_CENTERLINE_CUDA_MIN_FREE_GIB:.1f} GiB free; "
            f"only {free_gib:.1f} GiB available after cache eviction"
        )


register_cuda_cache_evictor(_CUDA_CACHE_OWNER, _evict_model_cache)


def _load_model(kind: str, checkpoint: Path) -> torch.nn.Module:
    key = (kind, str(checkpoint.resolve()))
    with MODEL_INFERENCE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if kind == "centerline":
            if payload.get("config", {}).get("combined_checkpoint"):
                model = HighResCenterlineEmbeddingModel(
                    embedding_dim=int(
                        payload.get("config", {}).get("embedding_dim", 16)
                    ),
                    centerline_width=int(
                        payload.get("config", {}).get("centerline_width", 64)
                    ),
                )
            else:
                model = HighResolutionCenterlineModel(
                    centerline_width=int(
                        payload.get("config", {}).get("centerline_width", 64)
                    )
                )
        elif kind == "embedding":
            model = IndependentEmbeddingCenterlineModel(
                embedding_dim=int(
                    payload.get("config", {}).get("embedding_dim", 16)
                )
            )
        else:
            raise ValueError(kind)
        model.load_state_dict(payload["model"], strict=False)
        _ensure_cuda_capacity_for_centerline()
        model.to("cuda").eval()
        _MODEL_CACHE[key] = model
        return model


def _input_tensor(crop: np.ndarray, image_size: int) -> torch.Tensor:
    rgb = cv2.cvtColor(
        cv2.resize(crop, (image_size, image_size)),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(
        rgb.transpose(2, 0, 1)
    ).unsqueeze(0).cuda()


@torch.inference_mode()
def prepare_outputs(
    image_path: str,
    centerline_checkpoint: str | None = None,
    embedding_checkpoint: str | None = None,
    image_size: int = 640,
    crop_box: list[int] | tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    source = Path(image_path)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(source)
    if crop_box is None:
        x0, y0, x1, y1 = detect_plot_area(image)
    else:
        x0, y0, x1, y1 = [int(value) for value in crop_box]
    crop = image[y0:y1, x0:x1]
    with MODEL_INFERENCE_LOCK:
        tensor = _input_tensor(crop, image_size)
        centerline_model = _load_model(
            "centerline",
            Path(centerline_checkpoint or DEFAULT_CENTERLINE_CHECKPOINT),
        )
        embedding_model = (
            centerline_model
            if isinstance(centerline_model, HighResCenterlineEmbeddingModel)
            else _load_model(
                "embedding",
                Path(embedding_checkpoint or DEFAULT_EMBEDDING_CHECKPOINT),
            )
        )
        with torch.autocast("cuda", dtype=torch.float16):
            centerline_output = centerline_model(tensor)
            embedding_output = (
                centerline_output
                if embedding_model is centerline_model
                else embedding_model(tensor)
            )
        centerline = F.interpolate(
            centerline_output["centerline_logits"].float().sigmoid(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        query = F.interpolate(
            embedding_output["mask_logits"].float().sigmoid().amax(
                dim=1, keepdim=True
            ),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        embeddings = F.interpolate(
            embedding_output["embeddings"].float(),
            size=crop.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0].cpu().numpy()
    return {
        "crop": crop,
        "centerline": centerline,
        "foreground": query,
        "embeddings": embeddings,
        "plot_box": [int(x0), int(y0), int(x1), int(y1)],
    }


def _centerline_pixels(
    centerline: np.ndarray,
    threshold: float,
    foreground: np.ndarray,
) -> np.ndarray:
    mask = centerline >= float(threshold)
    if skeletonize is not None and mask.any():
        mask = skeletonize(mask)
    else:
        mask = mask.astype(np.uint8)
    if foreground is not None:
        nearby_ink = cv2.dilate(
            (foreground >= 0.25).astype(np.uint8),
            np.ones((5, 5), np.uint8),
        ) > 0
        mask &= nearby_ink
    return mask


def _repair_ordered_points(
    points: list[tuple[float, float]],
    shape: tuple[int, int],
) -> list[tuple[float, float]]:
    """Fill one ordered y value per x and remove isolated trajectory spikes."""
    if len(points) < 4:
        return points
    values = np.asarray(points, dtype=np.float32)
    values = values[np.isfinite(values).all(axis=1)]
    if len(values) < 4:
        return []
    x_values = np.rint(values[:, 0]).astype(np.int32)
    unique_x = np.unique(x_values)
    y_values = np.asarray([
        float(np.median(values[x_values == x, 1]))
        for x in unique_x
    ], dtype=np.float32)
    full_x = np.arange(unique_x.min(), unique_x.max() + 1, dtype=np.float32)
    full_y = np.interp(
        full_x,
        unique_x.astype(np.float32),
        y_values,
    ).astype(np.float32)
    if len(full_y) >= 7:
        padded = np.pad(full_y, (3, 3), mode="edge")
        local_median = np.median(
            np.lib.stride_tricks.sliding_window_view(padded, 7),
            axis=1,
        )
        threshold = max(12.0, 0.08 * float(shape[0]))
        spikes = np.abs(full_y - local_median) > threshold
        full_y[spikes] = local_median[spikes]
    return [
        (float(x), float(y))
        for x, y in zip(full_x[::2], full_y[::2])
    ]


def trace_from_outputs(
    prepared: dict[str, Any],
    n_curves: int,
    centerline_threshold: float = 0.35,
    feature_mode: str = "embedding+color+spatial",
    seed_mode: str = "centerline",
    foreground_threshold: float = 0.4,
) -> dict[str, Any]:
    crop = prepared["crop"]
    if seed_mode == "centerline":
        pixels = _centerline_pixels(
            prepared["centerline"],
            centerline_threshold,
            prepared["foreground"],
        )
    elif seed_mode == "foreground":
        pixels = prepared["foreground"] >= float(foreground_threshold)
    else:
        raise ValueError(f"unsupported seed_mode: {seed_mode}")
    ys, xs = np.where(pixels)
    k = max(1, int(n_curves))
    if len(xs) < max(40, k * 8):
        raise RuntimeError("centerline produced too few pixels")
    parts = [prepared["embeddings"][:, ys, xs].T.astype(np.float32)]
    if "color" in feature_mode:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        parts.append(StandardScaler().fit_transform(
            lab[ys, xs].astype(np.float32)
        ))
    if "spatial" in feature_mode:
        height, width = crop.shape[:2]
        spatial = np.column_stack([
            xs / width,
            ys / height,
        ]).astype(np.float32)
        parts.append(StandardScaler().fit_transform(spatial) * 0.5)
    cluster_labels = KMeans(
        n_clusters=k,
        n_init=8,
        random_state=42,
    ).fit_predict(np.concatenate(parts, axis=1))
    x0, y0, _, _ = prepared["plot_box"]
    curves = []
    for index in range(k):
        selected = cluster_labels == index
        cluster = np.zeros(crop.shape[:2], np.uint8)
        cluster[ys[selected], xs[selected]] = 1
        if seed_mode == "foreground":
            centerline_near = (
                prepared["centerline"] >= float(centerline_threshold) * 0.5
            )
            centerline_cluster = cluster.astype(bool) & centerline_near
            if centerline_cluster.sum() >= max(6, int(0.25 * selected.sum())):
                cluster = centerline_cluster.astype(np.uint8)
        points = mask_to_polyline(cluster, minimum_length=6, sample_every=1)
        points = _repair_ordered_points(points, crop.shape[:2])
        if len(points) < 6:
            continue
        global_points = [
            [float(x + x0), float(y + y0)] for x, y in points
        ]
        curves.append({
            "curve_index": index,
            "pixel_points": global_points,
            "real_points": [],
            "points": global_points,
            "confidence": confidence(points, crop.shape[:2]),
        })
    return {
        "curves": curves,
        "metadata": {
            "engine": "centerline_embedding_tracer",
            "centerline_threshold": float(centerline_threshold),
            "seed_mode": seed_mode,
            "foreground_threshold": float(foreground_threshold),
            "feature_mode": feature_mode,
            "requested_curve_count": k,
            "recovered_curve_count": len(curves),
            "coordinate_space": "pixel",
            "plot_area": prepared["plot_box"],
            "quality_profile": "centerline_first",
        },
    }


def extract(
    image_path: str,
    n_curves: int,
    centerline_checkpoint: str | None = None,
    embedding_checkpoint: str | None = None,
    image_size: int = 640,
    centerline_threshold: float = 0.35,
) -> dict[str, Any]:
    prepared = prepare_outputs(
        image_path,
        centerline_checkpoint=centerline_checkpoint,
        embedding_checkpoint=embedding_checkpoint,
        image_size=image_size,
    )
    return trace_from_outputs(
        prepared,
        n_curves,
        centerline_threshold=centerline_threshold,
    )
