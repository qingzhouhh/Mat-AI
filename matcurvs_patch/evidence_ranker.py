"""曲线候选的通用结构特征、同迹判定与可审计排序模型。

本模块只使用图像本身和候选点序列，不读取文件名、哈希、GT 或固定坐标。
融合候选来自不同引擎时，仅凭“是否压到墨迹”很容易把轴线、基线、跨峰桥接
线或另一条相邻曲线当成更优候选。这里补充与引擎无关的结构证据，并提供一个
可从 JSON 加载的轻量线性排序器；模型不可用时由调用方回退到原有规则。
"""
# ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE-RANKER]
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from matcurvs_patch.runtime.model_runtime import load_json_model


EVIDENCE_FEATURE_VERSION = "evidence-ranker-v2"

# 特征顺序固定并随模型 JSON 一同保存。改动特征时递增版本，避免旧模型
# 在不知情的情况下按错误列顺序推理。
EVIDENCE_FEATURE_NAMES: tuple[str, ...] = (
    "support1",
    "support2",
    "span",
    "xcov",
    "cnt",
    "text",
    "legend",
    "outside",
    "border",
    "gap",
    "jump",
    "marker",
    "column_density",
    "sample_support",
    "ink_explained_fraction",
    "ink_above_contrast",
    "unsupported_fraction",
    "longest_unsupported",
    "raw_gap_fraction",
    "core_offset",
    "core_p75_offset",
    "core_darkness",
    "color_consistency",
    "color_ink_density",
    "color_dispersion",
    "vertical_activity",
    "above_signal",
    "flat_above_interaction",
    "near_bottom",
    "x_efficiency",
    "jaggedness",
    "thin_center_error",
    "origin_baseline",
    "origin_lite",
    "origin_marker",
)


def _finite_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    """过滤非有限点，返回 N×2 浮点数组。"""
    values: list[list[float]] = []
    for point in points or []:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            values.append([x, y])
    if not values:
        return np.empty((0, 2), dtype=float)
    return np.asarray(values, dtype=float)


def _collapse_by_x(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按整数像素列折叠轨迹，返回严格递增 x 与对应中位 y。"""
    if len(array) == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=float)
    x_round = np.rint(array[:, 0]).astype(int)
    order = np.argsort(x_round, kind="mergesort")
    xs = x_round[order]
    ys = array[order, 1]
    starts = np.r_[0, np.flatnonzero(np.diff(xs)) + 1]
    counts = np.diff(np.r_[starts, len(xs)])
    unique_x = xs[starts]
    median_y = np.add.reduceat(ys, starts) / np.maximum(counts, 1)
    return unique_x, median_y


def _sliding_median(values: np.ndarray, window: int = 5) -> np.ndarray:
    """小窗口中位滤波，避免为新特征引入 scipy 依赖。"""
    if len(values) < window:
        return values.copy()
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(view, axis=1)


def _normalized_lab(
    bgr_values: np.ndarray,
    *,
    to_float: bool = True,
) -> np.ndarray:
    """把 BGR 转为 OpenCV Lab；距离近似归一化到 0–255。"""
    if bgr_values.size == 0:
        return np.empty((0, 3), dtype=float if to_float else np.uint8)
    pixels = np.clip(np.rint(bgr_values), 0, 255).astype(np.uint8)
    if pixels.ndim == 1:
        pixels = pixels.reshape(1, 1, 3)
    elif pixels.ndim == 2:
        pixels = pixels.reshape(-1, 1, 3)
    lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return lab.astype(float if to_float else np.uint8)


def prepare_evidence_feature_context(
    image: np.ndarray,
    plot_area: Sequence[float],
    *,
    foreground: np.ndarray,
    clean_foreground: np.ndarray,
    roi_left: int,
    roi_top: int,
) -> dict[str, Any]:
    """一次性准备候选结构特征需要的 ROI、颜色和列统计，避免逐候重复计算。"""
    if image is None or getattr(image, "ndim", 0) != 3:
        raise ValueError("image must be a BGR image")
    height, width = image.shape[:2]
    x0, y0, x1, y1 = (float(value) for value in plot_area[:4])
    x0 = max(0.0, min(float(width - 1), x0))
    y0 = max(0.0, min(float(height - 1), y0))
    x1 = max(x0 + 1.0, min(float(width - 1), x1))
    y1 = max(y0 + 1.0, min(float(height - 1), y1))

    roi_left = max(0, int(roi_left))
    roi_top = max(0, int(roi_top))
    roi_height = min(int(image.shape[0]) - roi_top, int(clean_foreground.shape[0]))
    roi_width = min(int(image.shape[1]) - roi_left, int(clean_foreground.shape[1]))
    if roi_height <= 0 or roi_width <= 0:
        raise ValueError("invalid evidence ROI")
    roi = image[roi_top:roi_top + roi_height, roi_left:roi_left + roi_width]
    clean_mask = np.asarray(
        clean_foreground[:roi_height, :roi_width],
        dtype=bool,
    )
    raw_mask = np.asarray(
        foreground[:roi_height, :roi_width],
        dtype=bool,
    )

    background_bgr = np.median(roi.reshape(-1, 3), axis=0).astype(float)
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    ink_strength = np.max(
        np.abs(roi.astype(np.float32) - background_bgr.astype(np.float32)),
        axis=2,
    )
    distance_to_clean = cv2.distanceTransform(
        (~clean_mask).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )
    clean_rows, clean_cols = np.nonzero(clean_mask)

    # 细线列的纵向中心只使用纵向墨迹较薄的列；厚填充谱和跨峰竖线不参与，
    # 避免把真实峰形误当成“偏离线芯”。
    column_center = np.full(roi_width, np.nan, dtype=float)
    column_thickness = np.zeros(roi_width, dtype=float)
    thin_limit = max(8, int(round((y1 - y0) * 0.025)))
    for column in range(max(0, int(math.floor(x0)) - roi_left),
                        min(roi_width, int(math.ceil(x1)) - roi_left + 1)):
        rows = np.flatnonzero(clean_mask[:, column])
        column_thickness[column] = float(len(rows))
        if 1 <= len(rows) <= thin_limit:
            column_center[column] = float(np.median(rows))

    return {
        "image_height": int(height),
        "image_width": int(width),
        "plot_area": [x0, y0, x1, y1],
        "plot_width": max(1.0, x1 - x0),
        "plot_height": max(1.0, y1 - y0),
        "roi_left": roi_left,
        "roi_top": roi_top,
        "roi_width": int(roi_width),
        "roi_height": int(roi_height),
        "background_bgr": background_bgr,
        "gray_roi": gray_roi,
        "lab_roi": lab_roi,
        "ink_strength": ink_strength,
        "raw_mask": raw_mask,
        "clean_mask": clean_mask,
        "distance_to_clean": distance_to_clean,
        "clean_rows": clean_rows.astype(float),
        "clean_cols": clean_cols.astype(float),
        "column_center": column_center,
        "column_thickness": column_thickness,
    }


def _sample_local_ink_color(
    context: Mapping[str, Any],
    x: int,
    y: int,
    *,
    radius: int,
) -> np.ndarray | None:
    """在候选点附近选择最强墨迹像素，作为该点的颜色样本。"""
    roi_h = int(context["roi_height"])
    roi_w = int(context["roi_width"])
    strength = context["ink_strength"]
    lab = context["lab_roi"]
    y0 = max(0, y - radius)
    y1 = min(roi_h, y + radius + 1)
    x0 = max(0, x - min(2, radius))
    x1 = min(roi_w, x + min(2, radius) + 1)
    if y1 <= y0 or x1 <= x0:
        return None
    patch_strength = strength[y0:y1, x0:x1]
    index = int(np.argmax(patch_strength))
    if float(patch_strength.ravel()[index]) < 28.0:
        return None
    patch_lab = lab[y0:y1, x0:x1].reshape(-1, 3)
    return patch_lab[index].astype(float)


def _candidate_color_and_core_features(
    context: Mapping[str, Any],
    sample_x: np.ndarray,
    sample_y: np.ndarray,
    *,
    marker_radius: int = 0,
) -> tuple[dict[str, float], list[float]]:
    """计算线芯居中、颜色一致性和候选主色。"""
    if len(sample_x) == 0:
        return {
            "core_offset": 0.5,
            "core_p75_offset": 0.5,
            "core_darkness": 0.5,
            "color_consistency": 0.5,
            "color_ink_density": 0.5,
            "color_dispersion": 0.5,
        }, [0.0, 128.0, 128.0]

    # 最多 48 个均匀样本即可稳定估计颜色与线芯，同时控制融合耗时。
    take = np.unique(np.linspace(0, len(sample_x) - 1,
                                 min(len(sample_x), 48)).astype(int))
    xs = sample_x[take]
    ys = sample_y[take]
    roi_h = int(context["roi_height"])
    roi_w = int(context["roi_width"])
    clean_mask = context["clean_mask"]
    strength = context["ink_strength"]
    lab_roi = context["lab_roi"]
    radius_y = max(4, int(marker_radius)) if marker_radius else 5
    radius_x = max(2, int(round(marker_radius * 0.5))) if marker_radius else 1

    sampled_colors: list[np.ndarray] = []
    for x, y in zip(xs, ys):
        color = _sample_local_ink_color(
            context,
            int(x),
            int(y),
            radius=radius_y if marker_radius else 2,
        )
        if color is not None:
            sampled_colors.append(color)
    if sampled_colors:
        color_array = np.asarray(sampled_colors, dtype=float)
        median_lab = np.median(color_array, axis=0)
        color_distances = np.linalg.norm(color_array - median_lab, axis=1)
        color_dispersion = float(np.clip(
            np.median(color_distances) / 40.0,
            0.0,
            1.0,
        ))
    else:
        median_lab = np.asarray([0.0, 128.0, 128.0], dtype=float)
        color_distances = np.asarray([], dtype=float)
        color_dispersion = 1.0

    offsets: list[float] = []
    darkness_ratios: list[float] = []
    color_matches: list[float] = []
    ink_hits: list[float] = []
    for x, y in zip(xs, ys):
        x = int(np.clip(round(float(x)), 0, roi_w - 1))
        y = int(np.clip(round(float(y)), 0, roi_h - 1))
        y0 = max(0, y - radius_y)
        y1 = min(roi_h, y + radius_y + 1)
        x0 = max(0, x - radius_x)
        x1 = min(roi_w, x + radius_x + 1)
        if y1 <= y0 or x1 <= x0:
            ink_hits.append(0.0)
            continue
        mask_patch = clean_mask[y0:y1, x0:x1]
        if not bool(mask_patch.any()):
            ink_hits.append(0.0)
            continue
        strength_patch = strength[y0:y1, x0:x1]
        lab_patch = lab_roi[y0:y1, x0:x1]
        rows, cols = np.nonzero(mask_patch)
        weights = np.maximum(0.0, strength_patch[rows, cols].astype(float))
        if float(weights.sum()) <= 1e-6:
            ink_hits.append(0.0)
            continue
        if marker_radius:
            centroid_y = y0 + float(np.sum((rows + 0.5) * weights) / weights.sum())
            centroid_x = x0 + float(np.sum((cols + 0.5) * weights) / weights.sum())
            offsets.append(float(math.hypot(centroid_x - x, centroid_y - y)))
        else:
            centroid_y = y0 + float(np.sum(rows * weights) / weights.sum())
            offsets.append(abs(float(centroid_y - y)))

        local_max = max(1.0, float(strength_patch.max()))
        center_strength = float(strength[y, x])
        if marker_radius:
            # 空心 marker 中心天然是背景，改用局部环上中位强度。
            ring_strength = float(np.median(weights))
            darkness_ratios.append(float(np.clip(
                ring_strength / local_max,
                0.0,
                1.0,
            )))
        else:
            darkness_ratios.append(float(np.clip(
                center_strength / local_max,
                0.0,
                1.0,
            )))

        pixel_lab = lab_patch[rows, cols].astype(float)
        distances = np.linalg.norm(pixel_lab - median_lab, axis=1)
        color_matches.append(float(distances.min() <= 28.0))
        ink_hits.append(1.0)

    if offsets:
        core_offset = float(np.clip(np.median(offsets) / 3.0, 0.0, 1.0))
        core_p75 = float(np.clip(
            np.quantile(np.asarray(offsets, dtype=float), 0.75) / 5.0,
            0.0,
            1.0,
        ))
    else:
        core_offset = 1.0
        core_p75 = 1.0
    return {
        "core_offset": core_offset,
        "core_p75_offset": core_p75,
        "core_darkness": (
            float(np.median(darkness_ratios)) if darkness_ratios else 0.0
        ),
        "color_consistency": (
            float(np.mean(color_matches)) if color_matches else 0.0
        ),
        "color_ink_density": (
            float(np.mean(ink_hits)) if ink_hits else 0.0
        ),
        "color_dispersion": color_dispersion,
    }, [float(value) for value in median_lab]


def _ink_explained_fraction(
    context: Mapping[str, Any],
    points: np.ndarray,
) -> float:
    """计算候选轨迹走廊覆盖了整图多少前景墨迹。

    旧特征只衡量“候选点是否压到墨迹”（precision），无法区分真实主曲线与
    覆盖全宽但位于底部的基线：二者都可能每点都有墨迹。这里按轨迹周围固定
    像素走廊计算前景召回率，让一条穿越主要峰形/墨迹的轨迹自然比贴底短线
    解释更多图像证据。计算只依赖当前图与候选点，不读取文件名或样本标识。
    """
    if len(points) < 1:
        return 0.0
    clean_mask = np.asarray(context["clean_mask"], dtype=bool)
    ink_total = int(clean_mask.sum())
    if ink_total <= 0:
        return 0.0
    roi_h = int(context["roi_height"])
    roi_w = int(context["roi_width"])
    plot_height = float(context["plot_height"])
    corridor = np.zeros((roi_h, roi_w), dtype=np.uint8)
    polyline = np.rint(points[:, :2]).astype(np.int32)
    polyline[:, 0] = np.clip(polyline[:, 0], 0, max(0, roi_w - 1))
    polyline[:, 1] = np.clip(polyline[:, 1], 0, max(0, roi_h - 1))
    # 线宽对应人工评测的 5 px 线宽并留少量定位容差；过宽会把相邻曲线算进来。
    thickness = max(5, min(13, int(round(plot_height * 0.045))))
    if thickness % 2 == 0:
        thickness += 1
    if len(polyline) >= 2:
        cv2.polylines(
            corridor,
            [polyline.reshape((-1, 1, 2))],
            False,
            1,
            thickness,
            cv2.LINE_8,
        )
    else:
        cv2.circle(
            corridor,
            (int(polyline[0, 0]), int(polyline[0, 1])),
            thickness // 2,
            1,
            -1,
        )
    explained = int((corridor.astype(bool) & clean_mask).sum())
    return float(np.clip(explained / max(1, ink_total), 0.0, 1.0))


def augment_evidence_features(
    existing_features: Mapping[str, float] | None,
    points: Sequence[Sequence[float]],
    context: Mapping[str, Any],
    *,
    origin: str,
    is_marker: bool = False,
    marker_diameter: float = 0.0,
) -> tuple[dict[str, float], list[float]]:
    """在既有前景证据上追加结构与颜色特征，返回特征字典和主色 Lab。"""
    features = {
        name: float((existing_features or {}).get(name) or 0.0)
        for name in EVIDENCE_FEATURE_NAMES
    }
    array = _finite_points(points)
    if len(array) < 2:
        return features, [0.0, 128.0, 128.0]

    roi_left = int(context["roi_left"])
    roi_top = int(context["roi_top"])
    plot_x0, plot_y0, plot_x1, plot_y1 = context["plot_area"]
    plot_width = float(context["plot_width"])
    plot_height = float(context["plot_height"])
    roi_w = int(context["roi_width"])
    roi_h = int(context["roi_height"])
    array_roi = array - np.asarray([float(roi_left), float(roi_top)])
    unique_x, median_y = _collapse_by_x(array_roi)
    if len(unique_x) < 1:
        return features, [0.0, 128.0, 128.0]

    x_span = float(unique_x[-1] - unique_x[0]) if len(unique_x) > 1 else 0.0
    span_ratio = float(np.clip(x_span / plot_width, 0.0, 1.0))
    column_density = float(np.clip(
        len(unique_x) / max(1.0, x_span + 1.0),
        0.0,
        1.0,
    ))
    vertical_activity = float(np.clip(
        np.ptp(median_y) / plot_height if len(median_y) > 1 else 0.0,
        0.0,
        1.0,
    ))

    raw_dx = np.diff(array_roi[:, 0])
    abs_dx = np.abs(raw_dx)
    x_efficiency = float(np.clip(
        abs(float(array_roi[-1, 0] - array_roi[0, 0]))
        / max(1e-6, float(abs_dx.sum())),
        0.0,
        1.0,
    )) if len(abs_dx) else 1.0

    gap_limit = max(8.0, plot_width * 0.025)
    gap_lengths = np.diff(unique_x)
    large_gaps = gap_lengths[gap_lengths > gap_limit]
    raw_gap_fraction = float(np.clip(
        float(large_gaps.sum()) / max(1.0, x_span),
        0.0,
        1.0,
    )) if len(large_gaps) else 0.0

    sample_count = min(96, max(16, int(round(x_span)) if x_span > 0 else 16))
    sample_x = np.linspace(unique_x[0], unique_x[-1], sample_count)
    sample_y = np.interp(sample_x, unique_x, median_y)
    sample_xi = np.clip(np.rint(sample_x).astype(int), 0, roi_w - 1)
    sample_yi = np.clip(np.rint(sample_y).astype(int), 0, roi_h - 1)
    distance_to_clean = context["distance_to_clean"]
    sample_distances = distance_to_clean[sample_yi, sample_xi].astype(float)
    sample_support = float(np.mean(np.exp(-0.5 * (sample_distances / 1.5) ** 2)))
    unsupported = sample_distances > 2.0
    unsupported_fraction = float(np.mean(unsupported)) if len(unsupported) else 1.0
    if bool(unsupported.any()):
        padded = np.r_[False, unsupported, False]
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        longest = int(np.max(edges[1::2] - edges[::2]))
    else:
        longest = 0
    longest_unsupported = float(longest / max(1, len(sample_distances)))

    regular_x = np.linspace(unique_x[0], unique_x[-1],
                            min(160, max(12, len(unique_x))))
    regular_y = np.interp(regular_x, unique_x, median_y)
    smooth_y = _sliding_median(regular_y, 5)
    jaggedness = float(np.clip(
        np.median(np.abs(regular_y - smooth_y)) / max(1.5, plot_height * 0.008),
        0.0,
        1.0,
    ))

    # 细线列中心误差：仅使用墨迹厚度合理的列，避免填充谱和竖峰干扰。
    column_center = context["column_center"]
    thin_offsets: list[float] = []
    for x, y in zip(sample_xi[::2], sample_y[::2]):
        center = float(column_center[int(x)])
        if np.isfinite(center):
            thin_offsets.append(abs(center - float(y)))
    thin_center_error = (
        float(np.clip(np.median(thin_offsets) / 4.0, 0.0, 1.0))
        if thin_offsets else 0.5
    )

    clean_rows = context["clean_rows"]
    clean_cols = context["clean_cols"]
    if len(clean_cols):
        fg_candidate_y = np.interp(clean_cols, unique_x, median_y)
        above = clean_rows < (fg_candidate_y - max(6.0, plot_height * 0.04))
        above_signal = float(np.clip(np.mean(above), 0.0, 1.0))
    else:
        above_signal = 0.0
    ink_explained_fraction = _ink_explained_fraction(context, array_roi)
    flat_weight = math.exp(-0.5 * (vertical_activity / 0.08) ** 2)
    flat_above_interaction = float(flat_weight * above_signal)
    near_bottom = float(np.mean(
        median_y > (plot_y1 - roi_top - plot_height * 0.12)
    ))

    marker_radius = (
        int(np.clip(round(float(marker_diameter) * 0.75), 4, 14))
        if is_marker and marker_diameter > 0 else 0
    )
    color_core, color_lab = _candidate_color_and_core_features(
        context,
        sample_x,
        sample_y,
        marker_radius=marker_radius,
    )
    features.update(color_core)
    features.update({
        "span": span_ratio,
        "column_density": column_density,
        "sample_support": sample_support,
        "ink_explained_fraction": ink_explained_fraction,
        # 真正的曲线应同时“解释主要墨迹”且“上方没有留下大面积未解释墨迹”。
        "ink_above_contrast": (
            ink_explained_fraction * (1.0 - above_signal)
        ),
        "unsupported_fraction": unsupported_fraction,
        "longest_unsupported": longest_unsupported,
        "raw_gap_fraction": raw_gap_fraction,
        "vertical_activity": vertical_activity,
        "above_signal": above_signal,
        "flat_above_interaction": flat_above_interaction,
        "near_bottom": near_bottom,
        "x_efficiency": x_efficiency,
        "jaggedness": jaggedness,
        "thin_center_error": thin_center_error,
        "origin_baseline": 1.0 if str(origin) == "baseline" else 0.0,
        # 同一 lite 引擎可能生成“清理横线”和“保留横线”两个候选版本；
        # 两者都应保留 lite 来源语义，避免模型把变体误当成第三个引擎。
        "origin_lite": 1.0 if str(origin).startswith("lite") else 0.0,
        "origin_marker": 1.0 if is_marker else 0.0,
    })
    return features, color_lab


def load_evidence_ranker(path: str | Path | None) -> dict[str, Any] | None:
    """加载轻量 JSON 排序模型；缺失或格式不符时返回 None 以触发规则回退。"""
    if not path:
        return None
    model_path = Path(str(path))
    if not model_path.is_file():
        return None
    try:
        model, _ = load_json_model(
            model_path,
            model_id="evidence-fusion-ranker-v3",
        )
    except (OSError, ValueError):
        return None
    if not isinstance(model, dict):
        return None
    if model.get("schema_version") != EVIDENCE_FEATURE_VERSION:
        return None
    coefficients = model.get("coefficients")
    names = model.get("feature_names")
    if not isinstance(coefficients, (list, tuple)):
        return None
    if not isinstance(names, (list, tuple)) or len(names) != len(coefficients):
        return None
    # 特征顺序是模型契约的一部分；名称相同但顺序被改动时必须拒绝加载，
    # 否则线性权重会静默乘到错误的语义特征上。
    if tuple(str(name) for name in names) != EVIDENCE_FEATURE_NAMES:
        return None
    for key in ("means", "scales"):
        vector = model.get(key)
        if not isinstance(vector, (list, tuple)) or len(vector) != len(names):
            return None
        if not all(math.isfinite(float(value)) for value in vector):
            return None
    intercept = model.get("intercept", 0.0)
    if intercept is None:
        intercept = 0.0
    if not all(
        math.isfinite(float(value))
        for value in (*coefficients, intercept)
    ):
        return None
    return model


def score_evidence_candidate(
    model: Mapping[str, Any],
    features: Mapping[str, float],
) -> float:
    """用线性模型给出候选的预测质量分；输出裁剪到 0–1 便于跨候选比较。"""
    names = list(model.get("feature_names") or [])
    coefficients = list(model.get("coefficients") or [])
    means = list(model.get("means") or [0.0] * len(names))
    scales = list(model.get("scales") or [1.0] * len(names))
    value = float(model.get("intercept") or 0.0)
    for name, coefficient, mean, scale in zip(
        names,
        coefficients,
        means,
        scales,
    ):
        scale_value = float(scale) if abs(float(scale)) > 1e-12 else 1.0
        normalized = (float(features.get(name) or 0.0) - float(mean)) / scale_value
        value += float(coefficient) * normalized
    output = str(model.get("output") or "identity")
    if output == "sigmoid":
        value = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, value))))
    return float(np.clip(value, 0.0, 1.0))


def lab_distance(
    left: Sequence[float] | None,
    right: Sequence[float] | None,
) -> float:
    """计算两个候选主色的 Lab 距离；缺色时返回较大不确定值。"""
    if not left or not right or len(left) < 3 or len(right) < 3:
        return 255.0
    return float(np.linalg.norm(
        np.asarray(left[:3], dtype=float)
        - np.asarray(right[:3], dtype=float)
    ))


def candidates_are_same_trace(
    foreground_iou: float,
    color_distance: float,
    *,
    same_origin: bool,
    marker_mismatch: bool = False,
    dedup_iou: float = 0.42,
) -> bool:
    """判断两个候选是否在描述同一条曲线，而不是两条近邻异色曲线。

    旧规则只看前景 IoU，遇到黑色/红色两条几乎重合的真实曲线时会把它们
    误判为重复。这里要求空间高度重合且颜色也接近；仅当路径几乎完全一致
    （IoU≥0.82）时才忽略颜色。空心 marker 中心链与连续骨架属于同一曲线
    的不同表示，颜色接近时使用略低的 IoU 阈值。
    """
    spatial = float(foreground_iou)
    if spatial >= 0.82:
        return True
    if marker_mismatch and spatial >= 0.45 and color_distance < 42.0:
        return True
    if spatial < float(dedup_iou):
        return False
    if color_distance < 30.0:
        return True
    # 同引擎一般不应对同一条轨迹给出两个仅轻微偏移的版本。
    if same_origin and spatial >= 0.62 and color_distance < 48.0:
        return True
    return False


def model_feature_matrix(
    candidates: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """把候选特征转为固定列顺序矩阵，供离线训练和回归测试使用。"""
    rows = []
    for candidate in candidates:
        features = candidate.get("features") or {}
        rows.append([
            float(features.get(name) or 0.0)
            for name in EVIDENCE_FEATURE_NAMES
        ])
    return np.asarray(rows, dtype=float).reshape(
        (len(rows), len(EVIDENCE_FEATURE_NAMES))
    )
