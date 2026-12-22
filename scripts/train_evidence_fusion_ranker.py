#!/usr/bin/env python3
"""构建通用曲线候选数据并训练轻量证据排序器。

本脚本只使用 L1 calibration 的 94 个训练面板（68 篇论文），不读取 val20
或 Hold-90 的标注。流程是：

1. 通过生产同一套 Plottracer / trained-foreground 与 lite 候选生成逻辑，
   获得同图多引擎候选；
2. 复用 ``matcurvs_patch.evidence_ranker`` 的结构、颜色和墨迹证据特征；
3. 以候选轨迹对人工曲线的最大像素 IoU 作为质量标签；
4. 按论文分组做交叉验证，比较旧确定性权重与 Ridge/Logistic 线性排序器；
5. 导出可加载的 JSON 模型，供运行时在模型存在时启用、缺失时自动回退。

脚本不按文件名、图片哈希或固定坐标做特判。导出模型只保存通用特征权重和
训练口径，不保存任何图片或逐样本规则。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers import matcurvs_tool as mt  # noqa: E402
from matcurvs_patch.evidence_ranker import (  # noqa: E402
    EVIDENCE_FEATURE_NAMES,
    EVIDENCE_FEATURE_VERSION,
    candidates_are_same_trace,
    lab_distance,
    model_feature_matrix,
)


DEFAULT_DATA_ROOT = Path("/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1")
DEFAULT_TRAIN_MANIFEST = (
    ROOT / "data" / "model_datasets" / "l1_instance_v2" / "train_manifest.json"
)
DEFAULT_OUTPUT = (
    ROOT / "data" / "models" / "evidence_fusion_ranker_v3.json"
)
DEFAULT_DATASET = (
    ROOT / "data" / "model_datasets" / "evidence_fusion_v3" / "train_candidates.json"
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """原子写入 JSON，避免长任务中断后留下半个文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _paper_id(panel_id: str) -> str:
    """L1 面板 ID 的前 64 位为论文 SHA，后缀为面板序号。"""
    return panel_id.rsplit("_", 1)[0]


def _rasterize(points: list[list[float]], shape: tuple[int, int]) -> np.ndarray:
    """按评测协议以 5 px 线宽栅格化曲线。"""
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) < 2:
        return mask.astype(bool)
    polyline = np.rint(np.asarray(points, dtype=float)).astype(np.int32)
    polyline = polyline.reshape((-1, 1, 2))
    cv2.polylines(
        mask,
        [polyline],
        False,
        1,
        5,
        cv2.LINE_AA,
    )
    return mask.astype(bool)


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    """计算两个布尔栅格的前景 IoU。"""
    union = int((first | second).sum())
    if union == 0:
        return 0.0
    return float((first & second).sum() / union)


def _ground_truth_masks(
    annotation: dict[str, Any],
    shape: tuple[int, int],
) -> list[np.ndarray]:
    """把 L1 人工曲线转成与评测一致的像素 mask。"""
    masks: list[np.ndarray] = []
    for line in (annotation.get("lines") or {}).values():
        points = [
            [float(point["pixel"][0]), float(point["pixel"][1])]
            for point in line.get("points") or []
            if isinstance(point, dict) and "pixel" in point
        ]
        masks.append(_rasterize(points, shape))
    return masks


def _load_manifest_panels(path: Path) -> list[dict[str, Any]]:
    """读取训练 manifest 中的面板记录。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    panels = payload.get("panels") if isinstance(payload, dict) else payload
    return [panel for panel in panels or [] if isinstance(panel, dict)]


def _extract_baseline(
    image_path: str,
    expected_count: int,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """按生产优先顺序提取非 lite 基线候选。"""
    from matcurvs_patch.plottracer_adapter import (
        axis_yolo_reference,
        extract_with_plottracer,
        plot_area_reference,
        should_remove_grid,
    )

    binary = str(cfg.get("plottracer_bin") or "")
    service_socket = str(cfg.get("plottracer_service_socket") or "")
    errors: list[str] = []

    def _check(extracted: dict[str, Any], mode: str) -> list[dict[str, Any]]:
        quality = mt._plottracer_quality(image_path, extracted, expected_count)
        if not quality.get("passed"):
            raise RuntimeError(
                f"{mode}_quality={quality.get('reasons')}"
            )
        return list(extracted.get("curves") or [])

    try:
        extracted = extract_with_plottracer(
            image_path,
            n_curves=expected_count,
            binary=binary,
            timeout=18,
            service_socket=service_socket,
        )
        return _check(extracted, "plottracer_auto"), "plottracer", errors
    except Exception as exc:
        errors.append(f"plottracer_auto:{type(exc).__name__}")

    try:
        reference = axis_yolo_reference(image_path)
        extracted = extract_with_plottracer(
            image_path,
            n_curves=expected_count,
            binary=binary,
            timeout=18,
            service_socket=service_socket,
            reference_points=reference["reference_points"],
            locations=reference["locations"],
        )
        return _check(extracted, "plottracer_axis"), "plottracer_axis_rescue", errors
    except Exception as exc:
        errors.append(f"plottracer_axis:{type(exc).__name__}")

    try:
        reference = plot_area_reference(image_path)
        decision = should_remove_grid(image_path, reference["plot_area"])
        extracted = extract_with_plottracer(
            image_path,
            n_curves=expected_count,
            binary=binary,
            timeout=18,
            service_socket=service_socket,
            reference_points=reference["reference_points"],
            locations=reference["locations"],
            extra_args=["--remove-grid"] if decision["remove_grid"] else None,
        )
        return _check(extracted, "plottracer_plot"), "plottracer_plot_area", errors
    except Exception as exc:
        errors.append(f"plottracer_plot:{type(exc).__name__}")

    checkpoint = Path(str(cfg.get("foreground_checkpoint") or ""))
    if checkpoint.is_file():
        try:
            from matcurvs_patch.foreground_engine import extract as foreground_extract

            with mt.MODEL_INFERENCE_LOCK:
                trained = foreground_extract(
                    image_path,
                    checkpoint=str(checkpoint),
                    n_curves=expected_count,
                    threshold=float(cfg.get("foreground_threshold", 0.3)),
                    spatial_weight=float(cfg.get("foreground_spatial_weight", 1.0)),
                    separation_mode=str(cfg.get("separation_mode", "adaptive")),
                )
            curves = list(trained.get("curves") or [])
            quality = mt._trained_foreground_quality(curves, expected_count)
            if quality.get("passed"):
                return curves, "trained_foreground", errors
            errors.append(f"foreground_quality={quality.get('reasons')}")
        except Exception as exc:
            errors.append(f"foreground:{type(exc).__name__}")
    return [], "none", errors


def _candidate_gt_ious(
    points: list[list[float]],
    gt_masks: list[np.ndarray],
    shape: tuple[int, int],
) -> list[float]:
    """计算单个候选对所有人工曲线的前景 IoU。"""
    mask = _rasterize(points, shape)
    return [_iou(mask, ground_truth) for ground_truth in gt_masks]


def _pairwise_matrices(
    candidates: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造与生产融合完全一致的覆盖、IoU 和同迹矩阵。"""
    count = len(candidates)
    overlap = np.zeros((count, count), dtype=float)
    foreground_iou = np.zeros((count, count), dtype=float)
    duplicate = np.zeros((count, count), dtype=bool)
    masks = [np.asarray(item["foreground_mask"], dtype=bool) for item in candidates]
    for left_index, left_mask in enumerate(masks):
        left_area = int(left_mask.sum())
        for right_index, right_mask in enumerate(masks):
            if left_index == right_index:
                overlap[left_index, right_index] = 1.0
                foreground_iou[left_index, right_index] = 1.0
                duplicate[left_index, right_index] = True
                continue
            intersection = int((left_mask & right_mask).sum())
            overlap[left_index, right_index] = (
                intersection / left_area if left_area else 0.0
            )
            union = int((left_mask | right_mask).sum())
            foreground_iou[left_index, right_index] = (
                intersection / union if union else 0.0
            )
    for left_index, left in enumerate(candidates):
        for right_index in range(left_index + 1, count):
            right = candidates[right_index]
            same = candidates_are_same_trace(
                float(foreground_iou[left_index, right_index]),
                lab_distance(left.get("color_lab"), right.get("color_lab")),
                same_origin=(left.get("origin") == right.get("origin")),
                marker_mismatch=bool(
                    bool(left.get("is_marker")) != bool(right.get("is_marker"))
                ),
                dedup_iou=mt._EVIDENCE_FUSION_DEDUP_IOU,
            )
            duplicate[left_index, right_index] = same
            duplicate[right_index, left_index] = same
    return overlap, foreground_iou, duplicate


def _collect_panel(
    panel: dict[str, Any],
    cfg: dict[str, Any],
    data_root: Path,
) -> dict[str, Any] | None:
    """为单个训练面板收集基线与 lite 候选及逐候选 GT IoU。"""
    image_id = str(panel.get("image_id") or "")
    image_path = data_root / "images" / f"{image_id}.jpg"
    annotation_path = data_root / "annotations" / f"{image_id}.json"
    if not image_path.is_file() or not annotation_path.is_file():
        return None
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    gt_masks = _ground_truth_masks(annotation, image.shape[:2])
    expected_count = len(gt_masks)
    if expected_count < 1:
        return None

    baseline, baseline_engine, baseline_errors = _extract_baseline(
        str(image_path),
        expected_count,
        cfg,
    )

    try:
        semantics = mt._image_semantics(str(image_path), cfg, None)
    except Exception:
        semantics = {"available": False}
    params = {
        "image_path": str(image_path),
        "curve_count": expected_count,
        "pixel_only": True,
    }
    try:
        bundle = mt._lite_candidate_bundle(
            params,
            cfg,
            cached_count=expected_count,
            semantic_preflight=semantics,
        )
    except Exception as exc:
        return {
            "image_id": image_id,
            "paper_id": _paper_id(image_id),
            "n_gt": expected_count,
            "status": "no_lite",
            "baseline_engine": baseline_engine,
            "baseline_errors": baseline_errors,
            "lite_error": f"{type(exc).__name__}: {exc}",
            "candidates": [],
        }
    lite_curves = list((bundle or {}).get("curves") or [])
    runner_preserve_curves = list(
        (bundle or {}).get("runner_preserve_curves") or []
    )
    hollow_curves = list((bundle or {}).get("hollow_curves") or [])
    stacked_panel_curves = list(
        (bundle or {}).get("stacked_panel_curves") or []
    )
    if not (lite_curves or hollow_curves or stacked_panel_curves):
        return {
            "image_id": image_id,
            "paper_id": _paper_id(image_id),
            "n_gt": expected_count,
            "status": "no_lite_candidates",
            "baseline_engine": baseline_engine,
            "baseline_errors": baseline_errors,
            "candidates": [],
        }

    extra: dict[str, list[dict[str, Any]]] = {}
    if lite_curves:
        extra["lite"] = lite_curves
    if runner_preserve_curves:
        extra["lite_keep_runners"] = runner_preserve_curves
    if hollow_curves:
        extra["hollow_marker"] = hollow_curves
    # 堆叠面板拆分是生产证据融合的一类正式候选。训练集若只收集 lite 与
    # Plottracer，模型会永远学不到如何看待 stacked_panel 候选，因此这里
    # 保持与线上相同的候选来源集合。
    if stacked_panel_curves:
        extra["stacked_panel"] = stacked_panel_curves
    sink: list[dict[str, Any]] = []
    try:
        _, fusion_report = mt._fuse_curve_candidates(
            str(image_path),
            baseline,
            extra,
            expected_count,
            text_boxes=bundle.get("text_boxes") or [],
            legend_boxes=bundle.get("semantic_legend_boxes") or [],
            plot_area=bundle.get("plot_area") or [],
            candidate_sink=sink,
        )
    except Exception as exc:
        return {
            "image_id": image_id,
            "paper_id": _paper_id(image_id),
            "n_gt": expected_count,
            "status": "fusion_failed",
            "baseline_engine": baseline_engine,
            "fusion_error": f"{type(exc).__name__}: {exc}",
            "candidates": [],
        }
    if len(sink) < 2:
        return None

    overlap, foreground_iou, duplicate = _pairwise_matrices(sink)
    serialized: list[dict[str, Any]] = []
    for index, candidate in enumerate(sink):
        gt_ious = _candidate_gt_ious(
            list(candidate.get("points") or []),
            gt_masks,
            image.shape[:2],
        )
        serialized.append({
            "origin": str(candidate.get("origin") or ""),
            "index": int(candidate.get("index") or 0),
            "is_marker": bool(candidate.get("is_marker")),
            "color_lab": [round(float(v), 4) for v in candidate.get("color_lab") or []],
            "features": {
                name: round(float((candidate.get("features") or {}).get(name) or 0.0), 6)
                for name in EVIDENCE_FEATURE_NAMES
            },
            "gt_ious": [round(float(value), 6) for value in gt_ious],
            "gt_iou_max": round(max(gt_ious) if gt_ious else 0.0, 6),
        })
    return {
        "image_id": image_id,
        "paper_id": _paper_id(image_id),
        "n_gt": expected_count,
        "status": "ok",
        "baseline_engine": baseline_engine,
        "baseline_errors": baseline_errors,
        "extra_counts": {
            key: len(value) for key, value in extra.items()
        },
        "candidates": serialized,
        "overlap": overlap.tolist(),
        "foreground_iou": foreground_iou.tolist(),
        "duplicate_matrix": duplicate.tolist(),
        "fusion_report": fusion_report,
    }


def _collect_dataset(
    manifests: list[dict[str, Any]],
    cfg: dict[str, Any],
    data_root: Path,
    output: Path,
    resume: bool,
) -> dict[str, Any]:
    """运行候选收集并逐面板落盘，支持中断后续跑。"""
    existing: dict[str, dict[str, Any]] = {}
    if resume and output.is_file():
        payload = json.loads(output.read_text(encoding="utf-8"))
        existing = {
            str(item["image_id"]): item
            for item in payload.get("panels") or []
            if isinstance(item, dict) and item.get("image_id")
        }
    panels: list[dict[str, Any]] = []
    for position, manifest_panel in enumerate(manifests, start=1):
        image_id = str(manifest_panel.get("image_id") or "")
        if not image_id:
            continue
        if image_id in existing:
            panels.append(existing[image_id])
            continue
        started = time.perf_counter()
        result = _collect_panel(manifest_panel, cfg, data_root)
        if result is not None:
            result["latency_seconds"] = round(time.perf_counter() - started, 3)
            panels.append(result)
            existing[image_id] = result
        payload = {
            "schema_version": "evidence-candidates-v1",
            "feature_version": EVIDENCE_FEATURE_VERSION,
            "data_root": str(data_root),
            "panels": panels,
        }
        _atomic_json(output, payload)
        status = result.get("status") if result else "skipped"
        count = len(result.get("candidates") or []) if result else 0
        print(
            f"[{position}/{len(manifests)}] {image_id[:12]} "
            f"status={status} candidates={count} "
            f"{time.perf_counter() - started:.2f}s",
            flush=True,
        )
    return payload


def _candidate_dicts(panel: dict[str, Any]) -> list[dict[str, Any]]:
    """为选择函数提供最小候选字典。"""
    return [{"features": item["features"]} for item in panel["candidates"]]


def _evaluate_selector(
    panels: list[dict[str, Any]],
    score_values_fn: Callable[[list[dict[str, Any]], int], list[float] | None],
) -> dict[str, Any]:
    """用生产贪心选择器评估给定候选打分器。"""
    matched_counts = {"lr05": 0, "lr06": 0, "lr07": 0}
    total_gt = 0
    panel_ious: list[float] = []
    panel_rows: list[dict[str, Any]] = []
    for panel in panels:
        candidates = _candidate_dicts(panel)
        expected = int(panel["n_gt"])
        scores = score_values_fn(panel["candidates"], expected)
        selected, fused_score = mt._select_evidence_candidates(
            candidates,
            np.asarray(panel["overlap"], dtype=float),
            np.asarray(panel["foreground_iou"], dtype=float),
            expected,
            score_values=scores,
            duplicate_matrix=np.asarray(panel["duplicate_matrix"], dtype=bool),
        )
        # 与线上融合保持一致：若基线已拥有 K 条，且融合候选综合分没有超过
        # 基线，则保留基线。交叉验证必须模拟这一步，否则会高估模型收益。
        baseline_indices = [
            index
            for index, candidate in enumerate(panel["candidates"])
            if candidate.get("origin") == "baseline"
        ]
        if len(baseline_indices) >= expected:
            baseline_selected, baseline_score = mt._select_evidence_candidates(
                candidates,
                np.asarray(panel["overlap"], dtype=float),
                np.asarray(panel["foreground_iou"], dtype=float),
                expected,
                pool=baseline_indices,
                score_values=scores,
                duplicate_matrix=np.asarray(panel["duplicate_matrix"], dtype=bool),
            )
            extra_selected = any(
                panel["candidates"][index].get("origin") != "baseline"
                for index in selected
            )
            if not extra_selected or fused_score <= baseline_score:
                selected = baseline_selected
        gt_ious = [panel["candidates"][index]["gt_ious"] for index in selected]
        if gt_ious:
            matrix = np.asarray(gt_ious, dtype=float)
            rows, columns = linear_sum_assignment(-matrix)
            matched = [float(matrix[row, column]) for row, column in zip(rows, columns)]
        else:
            matched = []
        matched += [0.0] * max(0, expected - len(matched))
        panel_ious.append(float(np.mean(matched)) if matched else 0.0)
        for key, threshold in (("lr05", 0.5), ("lr06", 0.6), ("lr07", 0.7)):
            matched_counts[key] += sum(value >= threshold for value in matched)
        total_gt += expected
        panel_rows.append({
            "image_id": panel["image_id"],
            "selected": selected,
            "matched_ious": [round(float(value), 6) for value in matched],
        })
    return {
        "panels": len(panels),
        "curves": total_gt,
        "mean_matched_iou": round(float(np.mean(panel_ious)) if panel_ious else 0.0, 6),
        "curve_weighted_lr05": round(matched_counts["lr05"] / max(1, total_gt), 6),
        "curve_weighted_lr06": round(matched_counts["lr06"] / max(1, total_gt), 6),
        "curve_weighted_lr07": round(matched_counts["lr07"] / max(1, total_gt), 6),
        "panel_rows": panel_rows,
    }


def _fit_linear_model(
    rows: list[tuple[list[float], float, float]],
    *,
    kind: str,
    strength: float,
) -> dict[str, Any]:
    """拟合标准化后的 Ridge 或 Logistic 线性模型。"""
    features = np.asarray([row[0] for row in rows], dtype=float)
    labels = np.asarray([row[1] for row in rows], dtype=float)
    weights = np.asarray([row[2] for row in rows], dtype=float)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    if kind == "ridge":
        estimator = Ridge(alpha=float(strength))
        estimator.fit(scaled, labels, sample_weight=weights)
        coefficients = estimator.coef_
        intercept = float(estimator.intercept_)
        output = "identity"
    elif kind == "logistic":
        binary = (labels >= 0.5).astype(int)
        if len(np.unique(binary)) < 2:
            raise ValueError("logistic labels contain only one class")
        estimator = LogisticRegression(
            C=float(strength),
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )
        estimator.fit(scaled, binary, sample_weight=weights)
        coefficients = estimator.coef_[0]
        intercept = float(estimator.intercept_[0])
        output = "sigmoid"
    else:
        raise ValueError(f"unsupported model kind: {kind}")
    return {
        "schema_version": EVIDENCE_FEATURE_VERSION,
        "model_type": kind,
        "feature_names": list(EVIDENCE_FEATURE_NAMES),
        "means": [float(value) for value in scaler.mean_],
        "scales": [float(value) for value in scaler.scale_],
        "coefficients": [float(value) for value in coefficients],
        "intercept": intercept,
        "output": output,
        "hyperparameters": {"strength": float(strength)},
    }


def _model_score_fn(
    model: dict[str, Any],
) -> Callable[[list[dict[str, Any]], int], list[float]]:
    """把模型 JSON 包装成生产同款打分回调。"""
    from matcurvs_patch.evidence_ranker import score_evidence_candidate

    return lambda candidates, _expected: [
        score_evidence_candidate(model, item["features"])
        for item in candidates
    ]


def _train_rows(panels: list[dict[str, Any]]) -> list[tuple[list[float], float, float]]:
    """展开候选行，并让每个面板总权重为 1，避免多候选图支配训练。"""
    rows: list[tuple[list[float], float, float]] = []
    for panel in panels:
        candidates = panel.get("candidates") or []
        if not candidates:
            continue
        weight = 1.0 / len(candidates)
        for item in candidates:
            vector = [float(item["features"].get(name) or 0.0) for name in EVIDENCE_FEATURE_NAMES]
            rows.append((vector, float(item.get("gt_iou_max") or 0.0), weight))
    return rows


def _cross_validate(
    panels: list[dict[str, Any]],
    *,
    folds: int,
) -> dict[str, Any]:
    """按论文分组比较旧规则与线性模型，避免文章样式泄漏。"""
    groups = np.asarray([str(panel["paper_id"]) for panel in panels])
    unique_groups = sorted(set(groups.tolist()))
    fold_count = max(2, min(int(folds), len(unique_groups)))
    splitter = GroupKFold(n_splits=fold_count)
    variants: list[tuple[str, str, float]] = [
        ("ridge_a0.1", "ridge", 0.1),
        ("ridge_a1", "ridge", 1.0),
        ("ridge_a10", "ridge", 10.0),
        ("ridge_a100", "ridge", 100.0),
        ("logistic_c0.1", "logistic", 0.1),
        ("logistic_c1", "logistic", 1.0),
        ("logistic_c10", "logistic", 10.0),
    ]
    results: dict[str, dict[str, Any]] = {}
    old_result = _evaluate_selector(
        panels,
        lambda candidates, _expected: [
            mt._evidence_candidate_score(item["features"])
            for item in candidates
        ],
    )
    results["old_rule"] = {
        key: value for key, value in old_result.items() if key != "panel_rows"
    }

    for name, kind, strength in variants:
        fold_rows: list[list[dict[str, Any]]] = [[] for _ in range(fold_count)]
        for fold_index, (train_indices, valid_indices) in enumerate(
            splitter.split(np.zeros(len(panels)), groups=groups)
        ):
            train_panels = [panels[int(index)] for index in train_indices]
            valid_panels = [panels[int(index)] for index in valid_indices]
            rows = _train_rows(train_panels)
            try:
                model = _fit_linear_model(rows, kind=kind, strength=strength)
            except ValueError:
                continue
            evaluated = _evaluate_selector(valid_panels, _model_score_fn(model))
            fold_rows[fold_index].append(evaluated)
        panel_rows = [
            row
            for fold in fold_rows
            for result in fold
            for row in result.get("panel_rows") or []
        ]
        if not panel_rows:
            continue
        total_gt = sum(int(panel["n_gt"]) for panel in panels)
        all_ious = [
            float(value)
            for row in panel_rows
            for value in row.get("matched_ious") or []
        ]
        matched_counts = {
            f"lr{int(threshold * 10):02d}": sum(value >= threshold for value in all_ious)
            for threshold in (0.5, 0.6, 0.7)
        }
        results[name] = {
            "panels": len(panel_rows),
            "curves": total_gt,
            "mean_matched_iou": round(float(np.mean(all_ious)) if all_ious else 0.0, 6),
            "curve_weighted_lr05": round(matched_counts["lr05"] / max(1, total_gt), 6),
            "curve_weighted_lr06": round(matched_counts["lr06"] / max(1, total_gt), 6),
            "curve_weighted_lr07": round(matched_counts["lr07"] / max(1, total_gt), 6),
        }
    return results


def _calibrate_accept_threshold(
    panels: list[dict[str, Any]],
    *,
    kind: str,
    strength: float,
    folds: int,
) -> dict[str, Any]:
    """在论文分组 OOF 预测上校准“是否可直接接受 lite”的保守阈值。

    早退路径拒绝一条候选只会多走一次更强的 Plottracer/foreground 链路；
    错误接受则会直接把低质量轨迹返回给用户。因此这里使用 F0.5（更重视
    精确率）选择阈值，并要求召回率不低于 0.50，避免阈值高到所有图都回退。
    """
    groups = np.asarray([str(panel["paper_id"]) for panel in panels])
    unique_groups = sorted(set(groups.tolist()))
    fold_count = max(2, min(int(folds), len(unique_groups)))
    splitter = GroupKFold(n_splits=fold_count)
    oof_scores: list[float] = []
    labels: list[int] = []
    for train_indices, valid_indices in splitter.split(
        np.zeros(len(panels)),
        groups=groups,
    ):
        train_panels = [panels[int(index)] for index in train_indices]
        valid_panels = [panels[int(index)] for index in valid_indices]
        rows = _train_rows(train_panels)
        try:
            model = _fit_linear_model(rows, kind=kind, strength=strength)
        except ValueError:
            continue
        score_fn = _model_score_fn(model)
        for panel in valid_panels:
            scores = score_fn(panel["candidates"], int(panel["n_gt"]))
            for candidate, score in zip(panel["candidates"], scores):
                oof_scores.append(float(score))
                labels.append(int(float(candidate.get("gt_iou_max") or 0.0) >= 0.5))
    if not oof_scores or len(set(labels)) < 2:
        return {
            "threshold": None,
            "reason": "insufficient_oof_scores",
            "candidates": len(oof_scores),
        }
    score_array = np.asarray(oof_scores, dtype=float)
    label_array = np.asarray(labels, dtype=bool)
    best: dict[str, Any] = {
        "threshold": 0.5,
        "f0_5": -1.0,
        "precision": 0.0,
        "recall": 0.0,
    }
    for threshold in np.linspace(0.05, 0.90, 86):
        accepted = score_array >= float(threshold)
        tp = int((accepted & label_array).sum())
        fp = int((accepted & ~label_array).sum())
        fn = int((~accepted & label_array).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        if recall < 0.50:
            continue
        beta_squared = 0.25
        f_score = (
            (1.0 + beta_squared) * precision * recall
            / max(1e-9, beta_squared * precision + recall)
        )
        if f_score > float(best["f0_5"]):
            best = {
                "threshold": round(float(threshold), 6),
                "f0_5": round(float(f_score), 6),
                "precision": round(float(precision), 6),
                "recall": round(float(recall), 6),
            }
    return {
        **best,
        "reason": "maximize_oof_f0_5_with_recall_floor_0.50",
        "candidates": len(oof_scores),
        "positive_candidates": int(label_array.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-panels", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="复用已有候选数据集，只重跑交叉验证和模型导出",
    )
    args = parser.parse_args()

    cfg = mt._load_cfg()
    if args.train_only and args.dataset.is_file():
        payload = json.loads(args.dataset.read_text(encoding="utf-8"))
        if payload.get("feature_version") != EVIDENCE_FEATURE_VERSION:
            raise RuntimeError(
                "candidate dataset feature_version does not match current feature schema"
            )
    else:
        manifests = _load_manifest_panels(args.train_manifest)
        if args.max_panels > 0:
            manifests = manifests[: args.max_panels]
        payload = _collect_dataset(
            manifests,
            cfg,
            args.data_root,
            args.dataset,
            args.resume,
        )

    panels = [
        panel
        for panel in payload.get("panels") or []
        if panel.get("status") == "ok" and len(panel.get("candidates") or []) >= 2
    ]
    if not panels:
        raise RuntimeError("no multi-candidate training panels were collected")
    cv_results = _cross_validate(panels, folds=args.folds)
    candidates = [
        name
        for name in cv_results
        if name != "old_rule"
    ]
    if not candidates:
        raise RuntimeError("all linear model variants failed cross-validation")
    best_name = max(
        candidates,
        key=lambda name: (
            cv_results[name]["curve_weighted_lr05"],
            cv_results[name]["mean_matched_iou"],
            cv_results[name]["curve_weighted_lr06"],
        ),
    )
    variant = next(
        item for item in (
            ("ridge_a0.1", "ridge", 0.1),
            ("ridge_a1", "ridge", 1.0),
            ("ridge_a10", "ridge", 10.0),
            ("ridge_a100", "ridge", 100.0),
            ("logistic_c0.1", "logistic", 0.1),
            ("logistic_c1", "logistic", 1.0),
            ("logistic_c10", "logistic", 10.0),
        )
        if item[0] == best_name
    )
    model = _fit_linear_model(
        _train_rows(panels),
        kind=variant[1],
        strength=variant[2],
    )
    gate = _calibrate_accept_threshold(
        panels,
        kind=variant[1],
        strength=variant[2],
        folds=args.folds,
    )
    model.update({
        "trained_panels": len(panels),
        "trained_papers": len({panel["paper_id"] for panel in panels}),
        "training_candidates": sum(len(panel["candidates"]) for panel in panels),
        "selection_weight": float(mt._EVIDENCE_FUSION_ALPHA),
        "dedup_iou": float(mt._EVIDENCE_FUSION_DEDUP_IOU),
        "cross_validation": {
            "method": "GroupKFold by paper_id",
            "groups": len({panel["paper_id"] for panel in panels}),
            "folds": max(
                2,
                min(args.folds, len({panel["paper_id"] for panel in panels})),
            ),
            "results": cv_results,
            "selected_variant": best_name,
        },
        "accept_score_threshold": gate.get("threshold"),
        "accept_threshold_policy": gate.get("reason"),
        "accept_threshold_metrics": gate,
        "label": "max foreground IoU against manual L1 curve",
        "feature_policy": "image-derived candidate structure and colour evidence only",
    })
    _atomic_json(args.output, model)
    print(json.dumps({
        "output": str(args.output),
        "panels": len(panels),
        "papers": model["trained_papers"],
        "candidates": model["training_candidates"],
        "selected_variant": best_name,
        "cv": cv_results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
