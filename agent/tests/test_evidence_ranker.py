from __future__ import annotations

import json

import cv2
import numpy as np

from mcp_servers.matcurvs_tool import (
    _detection_box_xyxy,
    _fuse_curve_candidates,
)
from matcurvs_patch.evidence_ranker import (
    EVIDENCE_FEATURE_NAMES,
    EVIDENCE_FEATURE_VERSION,
    augment_evidence_features,
    candidates_are_same_trace,
    load_evidence_ranker,
    prepare_evidence_feature_context,
    score_evidence_candidate,
)
from matcurvs_patch.lite_engine import (
    _remove_edge_axis_runners,
    _strip_straight_horizontal_runners,
    detect_plot_area,
    detect_stacked_panel_boxes,
    extract_stacked_panels,
)


def _points_at_y(y: float, *, step: int = 4) -> list[list[float]]:
    """生成覆盖绘图区横向范围的测试轨迹。"""
    return [[float(x), float(y)] for x in range(30, 611, step)]


def test_detection_box_rejects_oversized_or_invalid_ocr_regions() -> None:
    """大面积 OCR 误检不能进入文字掩膜并擦除真实曲线。"""
    good = {
        "bbox": [[20, 20], [120, 20], [120, 44], [20, 44]],
    }
    huge = {
        "bbox": [[0, 0], [1000, 0], [1000, 700], [0, 700]],
    }
    wide = {
        "bbox": [[0, 0], [1000, 0], [1000, 300], [0, 300]],
    }
    invalid = {
        "bbox": [[float("nan"), 0], [100, 0], [100, 20], [0, 20]],
    }

    assert _detection_box_xyxy(good, 1000, 700) == (20, 20, 120, 44)
    assert _detection_box_xyxy(huge, 1000, 700) is None
    assert _detection_box_xyxy(wide, 1000, 700) is None
    assert _detection_box_xyxy(invalid, 1000, 700) is None


def test_structure_features_separate_ink_curve_from_baseline_candidate() -> None:
    """结构特征应让贴线和错误基线产生可区分信号。"""
    image = np.full((320, 640, 3), 255, dtype=np.uint8)
    # 用一条起伏蓝色曲线提供通用墨迹证据；底部不放墨迹。
    for x in range(30, 611, 2):
        phase = (x - 30) / 580.0
        y = int(round(210 - 130 * (0.5 - 0.5 * np.cos(phase * 4 * np.pi))))
        cv2.circle(image, (x, y), 2, (210, 60, 20), -1)
    background = np.median(image.reshape(-1, 3), axis=0)
    foreground = np.max(
        np.abs(image.astype(np.float32) - background.astype(np.float32)),
        axis=2,
    ) > 18.0
    clean = foreground.copy()
    context = prepare_evidence_feature_context(
        image,
        [20, 20, 620, 280],
        foreground=foreground,
        clean_foreground=clean,
        roi_left=20,
        roi_top=20,
    )

    true_points: list[list[float]] = []
    for x in range(30, 611, 4):
        phase = (x - 30) / 580.0
        y = 210 - 130 * (0.5 - 0.5 * np.cos(phase * 4 * np.pi))
        true_points.append([float(x), float(y)])
    baseline_points = _points_at_y(276.0)

    true_features, _ = augment_evidence_features(
        {},
        true_points,
        context,
        origin="lite",
    )
    baseline_features, _ = augment_evidence_features(
        {},
        baseline_points,
        context,
        origin="baseline",
    )

    assert true_features["sample_support"] > baseline_features["sample_support"]
    assert (
        true_features["ink_explained_fraction"]
        > baseline_features["ink_explained_fraction"]
    )
    assert true_features["unsupported_fraction"] < baseline_features["unsupported_fraction"]
    assert baseline_features["above_signal"] > true_features["above_signal"]
    assert baseline_features["near_bottom"] > true_features["near_bottom"]


def test_colour_aware_dedup_keeps_nearby_but_distinct_traces() -> None:
    """空间接近但颜色明显不同的两条真实曲线不能按旧 IoU 规则误去重。"""
    assert candidates_are_same_trace(0.50, 12.0, same_origin=False)
    assert not candidates_are_same_trace(0.50, 90.0, same_origin=False)
    assert candidates_are_same_trace(0.83, 90.0, same_origin=False)


def test_fusion_preserves_two_close_different_colour_curves(tmp_path) -> None:
    """融合阶段必须保留近邻异色真实曲线，即使它们的前景栅格高度重合。"""
    image = np.full((300, 640, 3), 255, dtype=np.uint8)
    cv2.line(image, (30, 90), (610, 90), (200, 40, 20), 4)
    cv2.line(image, (30, 94), (610, 94), (20, 40, 200), 4)
    image_path = tmp_path / "close_colours.png"
    cv2.imwrite(str(image_path), image)

    baseline = [{"points": _points_at_y(165.0)}, {"points": _points_at_y(205.0)}]
    lite = [{"points": _points_at_y(90.0)}, {"points": _points_at_y(94.0)}]
    fused, report = _fuse_curve_candidates(
        str(image_path),
        baseline,
        {"lite": lite},
        2,
        plot_area=[20, 20, 620, 280],
    )

    assert len(fused) == 2
    assert report["selected_origins"] == ["lite", "lite"]
    assert sorted(round(curve["points"][0][1]) for curve in fused) == [90, 94]


def test_ranker_missing_falls_back_to_rule_report(tmp_path) -> None:
    """模型文件缺失时必须保持旧规则可用并明确记录回退原因。"""
    image = np.full((300, 640, 3), 255, dtype=np.uint8)
    cv2.line(image, (30, 80), (610, 80), (20, 20, 200), 4)
    image_path = tmp_path / "fallback.png"
    cv2.imwrite(str(image_path), image)
    baseline = [{"points": _points_at_y(150.0)}]
    lite = [{"points": _points_at_y(80.0)}]

    fused, report = _fuse_curve_candidates(
        str(image_path),
        baseline,
        {"lite": lite},
        1,
        plot_area=[20, 20, 620, 280],
        ranker_model=None,
        ranker_requested=True,
    )

    assert len(fused) == 1
    assert fused[0]["points"][0][1] == 80.0
    assert report["ranker_requested"] is True
    assert report["ranker_used"] is False
    assert report["ranker_reason"] == "model_unavailable"


def test_linear_ranker_model_is_loaded_and_scored(tmp_path) -> None:
    """轻量 JSON 模型按固定特征顺序推理，输出限定在 0–1。"""
    model_path = tmp_path / "ranker.json"
    feature_names = list(EVIDENCE_FEATURE_NAMES)
    coefficients = [0.0] * len(feature_names)
    coefficients[feature_names.index("sample_support")] = 1.0
    model_path.write_text(
        json.dumps({
            "schema_version": EVIDENCE_FEATURE_VERSION,
            "feature_names": feature_names,
            "means": [0.0] * len(feature_names),
            "scales": [1.0] * len(feature_names),
            "coefficients": coefficients,
            "intercept": 0.0,
            "output": "identity",
        }),
        encoding="utf-8",
    )

    model = load_evidence_ranker(model_path)
    assert model is not None
    score = score_evidence_candidate(model, {"sample_support": 0.8})
    assert score == 0.8
    assert load_evidence_ranker(tmp_path / "missing.json") is None


def test_detect_plot_area_keeps_open_axis_span() -> None:
    """开放坐标轴图不能只返回内部墨迹投影，从而裁掉峰顶或基线。"""
    image = np.full((420, 600, 3), 255, dtype=np.uint8)
    cv2.line(image, (80, 30), (80, 360), (20, 20, 20), 3)
    cv2.line(image, (80, 360), (560, 360), (20, 20, 20), 3)
    for x in range(120, 501, 3):
        y = int(round(220 - 90 * np.sin((x - 120) / 380.0 * 4 * np.pi)))
        cv2.circle(image, (x, y), 2, (20, 20, 20), -1)

    x0, y0, x1, y1 = detect_plot_area(image)
    assert x0 <= 82 and x1 >= 558
    assert y0 <= 32 and y1 >= 358


def test_stacked_panel_detection_and_extraction(tmp_path) -> None:
    """上下堆叠共享外框的面板应按内部水平分隔线拆成独立候选。"""
    image = np.full((500, 620, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 20), (580, 480), (20, 20, 20), 2)
    cv2.line(image, (40, 250), (580, 250), (20, 20, 20), 2)
    for offset in (0, 230):
        for x in range(55, 566, 3):
            y = int(round(75 + offset - 28 * np.sin((x - 55) / 510.0 * 2 * np.pi)))
            cv2.circle(image, (x, y), 2, (20, 20, 20), -1)
    image_path = tmp_path / "stacked.png"
    cv2.imwrite(str(image_path), image)

    boxes = detect_stacked_panel_boxes(image)
    assert len(boxes) >= 2
    extracted = extract_stacked_panels(str(image_path), figure_kind="generic_curve")
    assert extracted is not None
    panel_indices = {
        int(curve.get("stacked_panel_index", -1))
        for curve in extracted.get("curves") or []
    }
    assert {0, 1}.issubset(panel_indices)


def test_horizontal_runner_strip_handles_interleaved_jpeg_baseline() -> None:
    """抗锯齿横线在单行断续、5 px 邻域带连续时也应被识别为基线。"""
    mask = np.zeros((360, 500), dtype=np.uint8)
    # 模拟 JPEG/抗锯齿：每一列基线上只有一行像素，且三行之间交错，因此
    # 单行最长连续段很短，但 5 px 纵向邻域带可形成接近全宽的连续带。
    for x in range(25, 475):
        mask[282 + (x % 3), x] = 1
    # 留下真实起伏曲线，删除基线后仍应满足宽幅曲线保护条件。
    for x in range(35, 465):
        y = int(round(150 - 55 * np.sin((x - 35) / 430.0 * 3 * np.pi)))
        mask[max(0, y - 1):min(360, y + 2), x] = 1

    cleaned, removed_rows = _strip_straight_horizontal_runners(
        mask,
        min_row_width_ratio=0.78,
        min_component_width_ratio=0.78,
    )

    assert removed_rows
    assert int(cleaned[282:285, 25:475].sum()) == 0
    assert int(cleaned[:270, 30:470].sum()) > 500


def test_horizontal_runner_strip_keeps_fragmented_baseline_next_to_separator() -> None:
    """紧贴分隔线的断续真实基线不能被 5 px 邻域带一并擦除。"""
    mask = np.zeros((320, 500), dtype=np.uint8)
    # 真实起伏曲线用于满足“删除横线后仍存在宽幅曲线”的保护条件。
    for x in range(25, 480):
        y = int(round(75 - 24 * np.sin(x / 38.0)))
        mask[y - 1:y + 2, x] = 1
    # 与分隔线仅相隔不到 5 px 的真实近水平基线：总覆盖很高，但每段都
    # 被噪声/抗锯齿打断。分隔线本身则是 4 行连续全宽直线。
    for x in range(25, 480):
        row = 174 if (x % 10) < 7 else 175
        mask[row, x] = 1
    # 将基线接上几个真实峰，确保它属于谱线组件而非可单独删除的参考横线。
    for center in (110, 250, 390):
        cv2.polylines(
            mask,
            [np.asarray([(center - 6, 174), (center, 148), (center + 6, 174)])],
            False,
            1,
            2,
        )
    mask[176:180, 20:480] = 1

    cleaned, removed_rows = _strip_straight_horizontal_runners(
        mask,
        min_row_width_ratio=0.78,
        min_component_width_ratio=0.78,
    )

    assert not ({174, 175} & set(removed_rows))
    assert int(cleaned[176:180, 20:480].sum()) == 0
    # 行 174/175 是真实数据基线，不能随分隔线一起消失。
    assert bool((cleaned[174:176, 25:480] > 0).any(axis=0).all())
    assert int(cleaned[:150, 20:480].sum()) > 500


def test_horizontal_runner_strip_keeps_only_flat_data_line() -> None:
    """图中只有一条平坦数据线时，不能因横线清理把唯一曲线删光。"""
    mask = np.zeros((240, 500), dtype=np.uint8)
    mask[120:123, 20:480] = 1

    cleaned, removed_rows = _strip_straight_horizontal_runners(
        mask,
        min_row_width_ratio=0.78,
        min_component_width_ratio=0.78,
    )

    assert not removed_rows
    assert np.array_equal(cleaned, mask)


def test_horizontal_runner_strip_removes_separator_between_real_curves() -> None:
    """有真实起伏曲线时，整宽水平分隔线应被清理而不删除数据曲线。"""
    mask = np.zeros((240, 500), dtype=np.uint8)
    mask[220, 20:481] = 1
    for base in (80, 140):
        points = [
            (20 + index, int(round(base - 18 * np.sin(index / 45.0))))
            for index in range(461)
        ]
        cv2.polylines(mask, [np.asarray(points, dtype=np.int32)], False, 1, 2)

    cleaned, removed_rows = _strip_straight_horizontal_runners(mask)

    assert 218 <= int(round(float(np.median(removed_rows)))) <= 222
    assert int(cleaned[217:224, 20:481].sum()) == 0
    assert int(cleaned[55:165, 20:481].sum()) > 1000


def test_edge_axis_cleanup_preserves_broad_peaked_trace() -> None:
    """贴近底边的宽幅峰值黑线不能被当成独立横轴擦除。"""
    mask = np.zeros((240, 500), dtype=np.uint8)
    cv2.line(mask, (20, 220), (440, 220), 1, 1)
    # 与真实宽幅曲线断开的小段轴线仍应被清除。
    cv2.line(mask, (466, 220), (495, 220), 1, 1)
    for x in (120, 250, 380):
        cv2.line(mask, (x, 220), (x, 160), 1, 3)
    support = mask.copy()
    support[220, 20:500] = 1
    for base in (80, 140):
        points = [
            (20 + index, int(round(base - 18 * np.sin(index / 45.0))))
            for index in range(461)
        ]
        cv2.polylines(
            support,
            [np.asarray(points, dtype=np.int32)],
            False,
            1,
            2,
        )

    cleaned, removed_rows = _remove_edge_axis_runners(
        mask,
        support_mask=support,
    )

    assert removed_rows
    assert np.array_equal(cleaned[:, :445], mask[:, :445])
    assert int(cleaned[217:224, 466:496].sum()) == 0
