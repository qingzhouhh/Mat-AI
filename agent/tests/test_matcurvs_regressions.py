from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from mcp_servers import matcurvs_tool as matcurvs_tool_module

from matcurvs_patch.characterization_priors import summarize_eis_curves
from matcurvs_patch.lite_engine import (
    _chromatic_mask,
    _hollow_marker_chain,
    _is_discrete_marker_profile,
    _is_fragmented_annotation_mask,
    _is_non_curve_network_component,
    _is_schematic_diagram_mask,
    _marker_only_profile,
    _reassign_marker_connectors,
    _remove_edge_axis_runners,
    _split_eis_luminance_masks,
    _suppress_dark_edge_fringes,
    _suppress_light_gray_in_dark_components,
    extract as lite_extract,
    merge_duplicate_curves,
)
from mcp_servers.matcurvs_tool import (
    _dominant_chromatic_class,
    _EVIDENCE_FUSION_MIN_SCORE_GAIN,
    _evidence_candidate_score,
    _filter_curve_fragments,
    _fuse_baseline_with_lite_candidates,
    _fuse_curve_candidates,
    _legend_color_class,
    _lite_marker_exclusion_boxes,
    _looks_like_material_label,
    _overlay_color,
    _prefer_clustered_legend_candidates,
    _select_evidence_candidates,
    _summarize_curve_list,
)
from agent.api import PUBLIC_PATHS, app


def test_light_gray_watermark_is_removed_but_pure_gray_curve_remains() -> None:
    gray = np.full((120, 180), 255, dtype=np.uint8)
    # 深色主曲线
    cv2.line(gray, (8, 82), (170, 82), 20, 3)
    # 与主曲线接触的宽浅灰水印；只有远离核心的笔画应被删除。
    cv2.line(gray, (84, 82), (84, 22), 215, 8)
    foreground = gray < 248

    cleaned = _suppress_light_gray_in_dark_components(foreground, gray)

    watermark_only = (gray >= 190) & (gray < 248)
    far_watermark = watermark_only.copy()
    far_watermark[70:95, :] = False
    assert int((cleaned & far_watermark).sum()) == 0
    # 核心 2 px 内的抗锯齿光晕需要保留，避免把相邻彩色曲线切碎。
    assert int((cleaned & watermark_only).sum()) > 0
    assert int((cleaned & (gray < 160)).sum()) > 200

    pure_gray = np.full((60, 100), 255, dtype=np.uint8)
    cv2.line(pure_gray, (5, 30), (95, 30), 215, 4)
    preserved = _suppress_light_gray_in_dark_components(
        pure_gray < 248,
        pure_gray,
    )
    assert int(preserved.sum()) == int((pure_gray < 248).sum())


def test_marker_only_profile_recovers_centres_without_connecting_them() -> None:
    mask = np.zeros((240, 420), dtype=np.uint8)
    centres = [(30 + index * 24, 170 - index * 5) for index in range(14)]
    for x, y in centres:
        cv2.circle(mask, (x, y), 5, 1, -1)

    profile = _marker_only_profile(mask)

    assert profile["marker_like"] is True
    assert profile["compact_components"] >= 10
    assert 10 <= len(profile["points"]) <= 18
    # marker-only 输出是离散中心点，不能生成每个 x 列都存在的连续骨架点。
    assert len(profile["points"]) < profile["x_span"]


def test_eis_schematic_mask_is_removed_only_for_eis_figures() -> None:
    mask = np.zeros((220, 260), dtype=np.uint8)
    mask[30:32, 30:230] = 1
    for x in (90, 170):
        mask[30:62, x:x + 2] = 1
        mask[60:62, x:x + 35] = 1
    mask[30:62, 90:92] = 1

    assert _is_schematic_diagram_mask(mask, "eis_spectrum") is True
    assert _is_schematic_diagram_mask(mask, "xps_spectrum") is False


def test_network_component_guard_preserves_wide_data_region() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # 小型多孔网络/晶格插图仍应被组件清理识别；拓扑相同但横跨大半绘图区
    # 的连通域可能是真实数据曲线与标注粘连，不能在这里整组误删。
    def lattice(
        x0: int,
        y0: int,
        cols: int,
        rows: int,
        cell_x: int,
        cell_y: int,
    ) -> np.ndarray:
        mask = np.zeros((400, 600), dtype=np.uint8)
        x1 = x0 + cols * cell_x
        y1 = y0 + rows * cell_y
        for col in range(cols + 1):
            x = x0 + col * cell_x
            mask[y0:y1 + 1, x:x + 2] = 1
        for row in range(rows + 1):
            y = y0 + row * cell_y
            mask[y:y + 2, x0:x1 + 1] = 1
        return mask

    compact = lattice(210, 100, 3, 4, 50, 35)
    wide = lattice(140, 100, 5, 3, 60, 45)

    assert _is_non_curve_network_component(compact) is True
    assert _is_non_curve_network_component(wide) is False


def test_eis_luminance_split_recovers_dark_and_light_curves() -> None:
    roi = np.full((200, 240, 3), 255, dtype=np.uint8)
    dark_ys = [
        int(round(78 + 5 * np.sin(x / 18.0)))
        for x in range(18, 222)
    ]
    light_ys = [
        int(round(135 + 5 * np.cos(x / 20.0)))
        for x in range(18, 222)
    ]
    for x, y in zip(range(18, 222), dark_ys):
        roi[y:y + 3, x, :] = 25
    for x, y in zip(range(18, 222), light_ys):
        roi[y:y + 2, x, :] = 165
    mask = ((roi[:, :, 0] < 230).astype(np.uint8))

    parts = _split_eis_luminance_masks(roi, [mask], target=2)

    assert len(parts) == 2
    dark_mean = float(np.where(parts[0] > 0)[0].mean())
    light_mean = float(np.where(parts[1] > 0)[0].mean())
    assert dark_mean < 110.0
    assert light_mean > 125.0
    # 暗线膨胀只用于去掉抗锯齿粘连，不能把亮线整段删掉。
    assert int(parts[1].sum()) > 250


def test_eis_luminance_split_does_not_split_single_antialiased_curve() -> None:
    roi = np.full((120, 220, 3), 255, dtype=np.uint8)
    roi[58:60, 15:205, :] = 20
    roi[60:61, 15:205, :] = 165
    mask = ((roi[:, :, 0] < 230).astype(np.uint8))

    parts = _split_eis_luminance_masks(roi, [mask], target=2)

    assert len(parts) == 1
    assert int(parts[0].sum()) == int(mask.sum())


def test_stacked_colour_spectrum_keeps_black_curve_instead_of_divider(
    tmp_path,
) -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 多色堆叠谱的黑线会与子图分隔线进入同一个无彩色掩膜；必须清掉分隔线
    # 并保留真实黑线，否则 lite 路径会因为少一条曲线而被整体放弃。
    image = np.full((360, 520, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (30, 16), (490, 330), (20, 20, 20), 2)
    cv2.line(image, (30, 118), (490, 118), (20, 20, 20), 2)
    cv2.line(image, (30, 225), (490, 225), (20, 20, 20), 2)
    # 模拟 JPEG 在分隔线端点留下的短竖钩。
    cv2.line(image, (35, 224), (35, 230), (20, 20, 20), 2)
    xs = np.arange(36, 486)
    curves = [
        ((80 + 12 * np.sin((xs - 36) / 35)).astype(int), (20, 20, 230)),
        ((180 + 10 * np.sin((xs - 36) / 30 + 0.6)).astype(int), (230, 50, 20)),
        ((292 + 8 * np.cos((xs - 36) / 42)).astype(int), (20, 20, 20)),
    ]
    for ys, color in curves:
        points = np.column_stack([xs, ys]).astype(np.int32)
        cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
    path = tmp_path / "stacked-colour-curves.png"
    cv2.imwrite(str(path), image)

    result = lite_extract(str(path), n_curves=3, figure_kind="xrd_pattern")

    assert len(result["curves"]) == 3
    medians = sorted(
        float(np.median([point[1] for point in curve["points"]]))
        for curve in result["curves"]
    )
    assert medians[0] < 100.0
    assert 130.0 < medians[1] < 205.0
    assert medians[2] > 250.0
    black_curve = max(
        result["curves"],
        key=lambda curve: float(np.median([point[1] for point in curve["points"]])),
    )
    assert min(float(point[1]) for point in black_curve["points"]) > 250.0
    # 两个分隔线行不应作为零起伏曲线出现在输出中。
    assert all(abs(value - 118.0) > 8.0 for value in medians)
    assert all(abs(value - 225.0) > 8.0 for value in medians)


def test_overlay_uses_high_contrast_colour_for_dark_curves() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 黑色/灰色曲线若叠加同样的深色，用户视觉上会认为“没有提取到”。
    for color_class in ("black", "gray"):
        color = _overlay_color(0, color_class)
        assert max(color) >= 180
        assert color not in {(38, 42, 42), (100, 105, 105)}


def test_isolated_schematic_text_does_not_steal_eis_legend_binding() -> None:
    candidates = [
        {"text": "CsL", "center_y": 130.5},
        {"text": "After10 cycles", "center_y": 525.0},
        {"text": "After 20 cycles", "center_y": 553.0},
    ]

    filtered = _prefer_clustered_legend_candidates(
        candidates,
        2,
        651,
        enabled=True,
    )

    assert [item["text"] for item in filtered] == [
        "After10 cycles",
        "After 20 cycles",
    ]
    assert _prefer_clustered_legend_candidates(
        candidates,
        2,
        651,
        enabled=False,
    ) == candidates


def test_dense_marker_chain_is_resampled_into_discrete_centres() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 密集重叠 marker 会粘成一个长连通域；不能只靠 Gaussian 峰值，否则会
    # 留下稀疏缺口，也不能把整条链输出成连续线。
    mask = np.zeros((240, 600), dtype=np.uint8)
    for index in range(34):
        cv2.circle(
            mask,
            (30 + index * 6, 150 - index * 3),
            6,
            1,
            -1,
        )
    for index in range(10):
        cv2.circle(
            mask,
            (300 + index * 27, 100 - index * 5),
            6,
            1,
            -1,
        )

    profile = _marker_only_profile(mask)

    assert profile["marker_like"] is True
    assert profile["dense_chain_points_added"] > 0
    dense_points = [
        point for point in profile["points"] if point[0] < 240
    ]
    assert min(point[0] for point in dense_points) < 45
    assert max(point[0] for point in dense_points) > 185
    assert len(profile["points"]) < profile["x_span"]


def test_solid_color_swatch_is_not_expanded_as_dense_marker_chain() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 图例色块包围盒接近实心，不能被误认为密集 marker 链并沿中心补点。
    mask = np.zeros((240, 600), dtype=np.uint8)
    for index in range(10):
        cv2.circle(mask, (40 + index * 50, 100), 6, 1, -1)
    mask[20:80, 450:520] = 1

    profile = _marker_only_profile(mask)

    assert profile["marker_like"] is True
    assert profile["dense_chain_points_added"] == 0


def test_mixed_case_numbered_sample_label_is_accepted() -> None:
    assert _looks_like_material_label("RNaP-4")
    assert _looks_like_material_label("sample_A1")
    assert _looks_like_material_label("TiO2-B")
    assert not _looks_like_material_label("Fe2p")


def test_near_black_jpeg_pixels_are_not_treated_as_chromatic() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # BGR=(5,0,1) 在 HSV 中可能得到极高饱和度，但视觉上仍是黑色；
    # 应依据真实通道差把它留在中性色组，避免黑色曲线被拆成假彩线。
    bgr = np.asarray(
        [[[5, 0, 1], [0, 0, 140], [22, 22, 22]]],
        dtype=np.uint8,
    )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    chromatic = _chromatic_mask(bgr, hsv)

    assert not bool(chromatic[0, 0])
    assert bool(chromatic[0, 1])
    assert not bool(chromatic[0, 2])


def test_dark_edge_fringes_rejoin_black_but_strong_color_is_preserved() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 暗黑核心旁的 JPEG 低色度彩边应归回黑色组，真正的高色度红线不能受影响。
    image = np.full((60, 130, 3), 255, dtype=np.uint8)
    cv2.line(image, (50, 4), (50, 56), (3, 2, 1), 5)
    image[8:52, 46] = (23, 4, 0)
    cv2.line(image, (100, 4), (100, 56), (0, 0, 150), 5)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = gray < 245
    chromatic = _chromatic_mask(image, hsv)

    cleaned, fringe = _suppress_dark_edge_fringes(
        image,
        hsv,
        gray,
        foreground,
        chromatic,
    )

    assert int(fringe[:, 46].sum()) > 0
    assert not bool((cleaned & fringe).any())
    assert bool(cleaned[10:50, 100].all())


def test_dark_colored_curve_core_does_not_trigger_black_fringe_cleanup() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 深蓝/深紫线芯虽然灰度低，但有明显色度，不能被当成黑色核心；否则
    # 其抗锯齿彩边会落入黑色组并生成额外的假曲线。
    image = np.full((70, 120, 3), 255, dtype=np.uint8)
    cv2.line(image, (50, 5), (50, 64), (120, 20, 10), 5)
    image[8:61, 46] = (170, 100, 90)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = gray < 245
    chromatic = _chromatic_mask(image, hsv)

    cleaned, fringe = _suppress_dark_edge_fringes(
        image,
        hsv,
        gray,
        foreground,
        chromatic,
    )

    assert not bool(fringe.any())
    assert np.array_equal(cleaned, chromatic)


def test_dominant_color_rejects_jpeg_fringes_and_accepts_real_swatch() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 只有少量低色度彩边时不能把黑色图例/曲线覆盖成彩色；真实彩色 swatch 仍要识别。
    fringe_pixels = np.asarray(
        [[3, 2, 1]] * 20 + [[22, 0, 2]] * 6 + [[5, 18, 0]] * 4,
        dtype=float,
    )
    red_pixels = np.tile(np.asarray([[0, 0, 180]], dtype=float), (12, 1))

    assert _dominant_chromatic_class(fringe_pixels) is None
    assert _dominant_chromatic_class(red_pixels) == "red"


def test_legend_swatch_color_wins_over_nearby_black_axis() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 图例左侧裁剪框可能同时包含黑色坐标轴和真实红色色块，不能因黑线数量
    # 更多就把图例归成黑色。
    image = np.full((60, 160, 3), 255, dtype=np.uint8)
    cv2.line(image, (10, 0), (10, 59), (0, 0, 0), 2)
    cv2.rectangle(image, (17, 20), (25, 28), (0, 0, 220), -1)

    color_class = _legend_color_class(
        image,
        [[30, 20], [78, 20], [78, 29], [30, 29]],
    )

    assert color_class == "red"


def test_marker_connector_is_reassigned_to_its_colored_marker_series() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 同一彩色 marker 系列之间的细连接线若被分进黑色簇，应归回彩点组；
    # 迁移使用的是原本存在的前景像素，不会凭空补出白色背景连线。
    height, width = 180, 360
    centres = [
        (40 + index * 42, 145 - index * 12)
        for index in range(7)
    ]
    marker_mask = np.zeros((height, width), dtype=np.uint8)
    for x, y in centres:
        cv2.circle(marker_mask, (x, y), 4, 1, -1)
    connector_mask = np.zeros((height, width), dtype=np.uint8)
    for previous, current in zip(centres, centres[1:]):
        cv2.line(connector_mask, previous, current, 1, 2)

    colored_mask = marker_mask.astype(bool)
    moved = _reassign_marker_connectors(
        [marker_mask, connector_mask],
        colored_mask,
    )

    assert int(moved[1].sum()) == 0
    assert int(moved[0].sum()) > int(marker_mask.sum())


def test_colored_ocr_label_adds_left_marker_exclusion_band() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 图例文字左侧的 marker swatch 不参与曲线/marker 计数；彩色 OCR 标签
    # 即使没有写入 phase_legend，也应生成向左扩展的排除带。
    boxes = _lite_marker_exclusion_boxes(
        {
            "text_detections": [
                {
                    "text": "LMNOmic",
                    "bbox": [[110, 30], [180, 30], [180, 48], [110, 48]],
                    "color_class": "red",
                }
            ]
        },
        [],
        400,
        240,
    )

    assert len(boxes) == 1
    assert boxes[0][0] < 110
    assert boxes[0][2] >= 180


def test_warburg_linear_plot_is_not_reported_as_nyquist() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # Z'–ω^-0.5 是 EIS 衍生 Warburg 线性图，不能套用 Nyquist 的 Rs/Rct 语义。
    curves = [
        {
            "label": "LMNO",
            "trace_kind": "continuous_curve",
            "coordinate_space": "real",
            "real_points": [[0.2, 8.0], [0.8, 12.0], [1.4, 17.5]],
        },
        {
            "label": "LMNOmic",
            "trace_kind": "continuous_curve",
            "coordinate_space": "real",
            "real_points": [[0.2, 5.0], [0.8, 8.0], [1.4, 11.0]],
        },
    ]

    result = summarize_eis_curves(
        curves,
        {
            "coordinate_space": "real",
            "x_axis_calibrated": True,
            "y_axis_calibrated": True,
        },
        axis_titles=["ω^-0.5 (rad^0.5 S^-0.5)", "Z' (Ω)"],
    )

    assert result["plot_type"] == "warburg_linear"
    assert result["curves"][0]["x_unit"] == "rad^0.5 S^-0.5"
    assert any("Warburg" in item for item in result["quantitative_limits"])
    assert "high_frequency_intercept" not in result


def test_eis_marker_only_suppresses_continuous_crossing_claims() -> None:
    curves = [
        {
            "label": "RNaP-4",
            "trace_kind": "marker_only",
            "marker_count": 12,
            "coordinate_space": "real",
            "real_points": [[5.0 + i * 1.1, 3.0 + i * 3.5] for i in range(12)],
        },
        {
            "label": "RNaP-1",
            "trace_kind": "marker_only",
            "marker_count": 10,
            "coordinate_space": "real",
            "real_points": [[6.0 + i * 1.2, 2.0 + i * 4.0] for i in range(10)],
        },
    ]
    result = summarize_eis_curves(
        curves,
        {"coordinate_space": "real", "y_axis_calibrated": True},
    )

    assert result["trace_geometry"] == "marker_only"
    assert result["geometry_comparisons"] == []
    assert result["geometric_comparison_available"] is False
    assert any("离散 marker" in item for item in result["quantitative_limits"])


def test_spectral_annotation_fragments_are_rejected_generically() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 一维谱图里的短彩线/稀疏彩线若来自峰名文字、箭头或参考虚线，不能
    # 作为独立样品曲线保留；按几何与置信度组合判断，不使用图片名特判。
    main = {
        "confidence": 0.95,
        "colored_fraction": 1.0,
        "pixel_coordinates": [
            [index, 150 - 30 * np.sin(index / 24.0)]
            for index in range(300)
        ],
    }
    short_guide = {
        "confidence": 0.64,
        "colored_fraction": 1.0,
        "pixel_coordinates": [
            *([ [100 + index, 300 - index] for index in range(36) ]),
            *([ [160 + index, 260 + index * 0.4] for index in range(30) ]),
        ],
    }
    kept, rejected = _filter_curve_fragments(
        [main, short_guide],
        figure_kind="xps_spectrum",
        image_height=400,
    )
    assert len(kept) == 1
    assert rejected

    sparse_annotation = {
        "confidence": 0.58,
        "colored_fraction": 1.0,
        "pixel_coordinates": [
            *([ [100 + index, 300 - index * 0.2] for index in range(30) ]),
            *([ [210 + index, 220 - index * 0.2] for index in range(30) ]),
        ],
    }
    kept, rejected = _filter_curve_fragments(
        [main, sparse_annotation],
        figure_kind="raman_spectrum",
        image_height=400,
    )
    assert len(kept) == 1
    assert rejected


def test_xps_duplicate_fit_envelope_does_not_inflate_curve_count() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # XPS 分峰同时绘制实验/总包络和只覆盖左半段的总拟合线时，两条线逐列
    # 近似重合；后者不应被算成新的独立曲线。真实的窄拟合组分必须保留。
    def envelope_y(x: float) -> float:
        return (
            230.0
            - 145.0 * np.exp(-((x - 160.0) / 22.0) ** 2)
            - 34.0 * np.exp(-((x - 128.0) / 18.0) ** 2)
        )

    envelope = {
        "label": "envelope",
        "confidence": 0.97,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), float(envelope_y(x))]
            for x in range(0, 241)
        ],
    }
    duplicate_fit = {
        "label": "total_fit",
        "confidence": 0.75,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), float(envelope_y(x) + 2.0)]
            for x in range(30, 181)
        ],
    }
    component_a = {
        "label": "component_a",
        "confidence": 0.72,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), float(envelope_y(x) + 70.0)]
            for x in range(95, 195)
        ],
    }
    component_b = {
        "label": "component_b",
        "confidence": 0.68,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), 230.0 - 38.0 * np.exp(-((x - 128.0) / 13.0) ** 2)]
            for x in range(90, 170)
        ],
    }
    flat_baseline = {
        "label": "fit_baseline",
        "confidence": 0.86,
        "colored_fraction": 0.0,
        "pixel_points": [
            [float(x), 230.0]
            for x in range(20, 221)
        ],
    }

    kept, rejected = _filter_curve_fragments(
        [envelope, duplicate_fit, component_a, component_b, flat_baseline],
        figure_kind="xps_deconvolution",
        image_height=400,
    )

    assert {curve["label"] for curve in kept} == {
        "envelope",
        "component_a",
        "component_b",
    }
    reasons = {item["reason"] for item in rejected}
    assert reasons == {"duplicate_xps_envelope", "xps_fit_baseline"}


def test_low_confidence_overlap_fragment_is_not_counted_as_extra_spectrum() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 两条近重合 XAFS 谱线遮挡后，混色/抗锯齿可能留下低置信且稀疏的
    # 局部残段。它若逐列落在已有谱线并集上且没有独有峰区，不能多计一条。
    def spectrum_y(x: float) -> float:
        return (
            250.0
            - 70.0 * np.exp(-((x - 100.0) / 18.0) ** 2)
            - 44.0 * np.exp(-((x - 190.0) / 22.0) ** 2)
        )

    first = {
        "label": "first",
        "confidence": 0.92,
        "colored_fraction": 1.0,
        "points": [
            [float(x), float(spectrum_y(x))]
            for x in range(0, 261)
        ],
    }
    second = {
        "label": "second",
        "confidence": 0.88,
        "colored_fraction": 1.0,
        "points": [
            [float(x), float(spectrum_y(x) + 1.5)]
            for x in range(20, 281)
        ],
    }
    overlap_fragment = {
        "label": "overlap_fragment",
        "confidence": 0.63,
        "colored_fraction": 1.0,
        "points": [
            *[[float(x), float(spectrum_y(x) + 1.0)] for x in range(30, 71)],
            *[[float(x), float(spectrum_y(x) + 1.0)] for x in range(130, 171)],
        ],
    }

    kept, rejected = _filter_curve_fragments(
        [first, second, overlap_fragment],
        figure_kind="xafs_rspace",
        image_height=440,
    )

    assert [curve["label"] for curve in kept] == ["first", "second"]
    assert [item["reason"] for item in rejected] == [
        "redundant_overlap_fragment"
    ]


def test_equal_span_measured_and_calculated_curves_are_both_kept() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # Rietveld 的实测与计算曲线本来就会高度重合；两者跨度、点数与质量
    # 接近，不属于“短而弱的重复包络/残段”，必须全部保留。
    first = {
        "label": "Exp",
        "confidence": 0.91,
        "pixel_points": [
            [float(x), 160.0 - 80.0 * np.exp(-((x - 160.0) / 24.0) ** 2)]
            for x in range(0, 301)
        ],
    }
    second = {
        "label": "Sim",
        "confidence": 0.90,
        "pixel_points": [
            [float(x), 161.0 - 79.0 * np.exp(-((x - 160.0) / 24.0) ** 2)]
            for x in range(0, 301)
        ],
    }

    kept, rejected = _filter_curve_fragments(
        [first, second],
        figure_kind="xrd_pattern",
        image_height=400,
    )

    assert [curve["label"] for curve in kept] == ["Exp", "Sim"]
    assert rejected == []


def test_sparse_axis_composite_is_rejected_even_with_placeholder_confidence() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # Plottracer 的退化曲线可能固定给 0.8 置信度；坐标轴和标注拼出的
    # 稀疏全跨度轨迹仍应按列覆盖、长缺口和连续段长度剔除。
    curves = [
        {
            "confidence": 0.95,
            "colored_fraction": 1.0,
            "pixel_coordinates": [[x, 200 - 80 * np.sin(x / 30.0)] for x in range(360)],
        },
        {
            "confidence": 0.8,
            "colored_fraction": 0.0,
            "pixel_coordinates": [
                *([[x, 40] for x in range(10, 23)]),
                *([[x, 360] for x in range(70, 78)]),
                *([[x, 300] for x in range(140, 148)]),
                *([[x, 30 + (x - 280) * 0.4] for x in range(280, 290)]),
                *([[x, 370 - (x - 340) * 0.3] for x in range(340, 348)]),
                [359, 80],
            ],
        },
    ]
    kept, rejected = _filter_curve_fragments(
        curves,
        figure_kind="xafs_rspace",
        image_height=400,
    )
    assert len(kept) == 1
    assert rejected[0]["reason"] == "axis_or_annotation_composite"


def test_studio_shell_is_public_but_business_api_is_not() -> None:
    assert "/studio" in PUBLIC_PATHS
    assert "/v1/chat" not in PUBLIC_PATHS


def test_api_mode_allows_studio_shell_and_requires_key_for_v1(monkeypatch) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_REQUIRE_AUTH", "true")
    monkeypatch.setenv("MATERIAL_AGENT_API_KEY", "test-secret")
    monkeypatch.delenv("MATERIAL_AGENT_API_KEYS_JSON", raising=False)
    client = TestClient(app)

    assert client.get("/studio").status_code == 200
    assert client.get("/v1/operations").status_code == 401
    response = client.get(
        "/v1/operations",
        headers={"X-API-Key": "test-secret"},
    )
    assert response.status_code == 200


def test_marker_exclusion_ignores_colored_single_digit_ocr() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 彩色数据点被 OCR 读成单个数字时，不能向左扩展 marker 排除框。
    semantics = {
        "phase_legend": [],
        "text_detections": [
            {
                "text": "1",
                "cleaned_text": "1",
                "color_class": "red",
                "bbox": [[263, 449], [276, 449], [276, 463], [263, 463]],
            },
            {
                "text": "Overcharge Cycling",
                "cleaned_text": "Overcharge Cycling",
                "color_class": "red",
                "bbox": [[167, 165], [410, 165], [410, 191], [167, 191]],
            },
        ],
    }

    boxes = _lite_marker_exclusion_boxes(semantics, [], 751, 571)

    assert len(boxes) == 1
    assert boxes[0][0] < 167
    assert not any(
        box[0] <= 269 <= box[2] and box[1] <= 456 <= box[3]
        for box in boxes
    )


def test_edge_axis_cleanup_removes_axis_but_preserves_flat_curve() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 边缘长横线只在有真实残余曲线时才按坐标轴清理；图内平坦数据线保留。
    mask = np.zeros((200, 300), dtype=np.uint8)
    xs = np.arange(20, 280)
    curved = np.column_stack([
        xs,
        (45 + 15 * np.sin(xs / 20.0)).astype(int),
    ]).astype(np.int32)
    cv2.polylines(mask, [curved], False, 1, thickness=2)
    mask[148:151, 30:270] = 1
    mask[188:191, :] = 1

    cleaned, rows = _remove_edge_axis_runners(
        mask,
        support_mask=mask,
    )

    assert 189 in rows
    assert int(cleaned[187:193, :].sum()) == 0
    assert int(cleaned[148:151, 30:270].sum()) == 3 * 240
    assert int(cleaned[40:70, 20:280].sum()) > 100


def test_colored_occluded_multirun_trace_survives_fragment_filter() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 被其他曲线遮挡的彩色曲线会断成两段；有颜色与连续段证据时不能误删。
    main_points = [[float(x), 40.0 + (x % 17)] for x in range(800)]
    second_points = [[float(x), 90.0 + (x % 13)] for x in range(700)]
    occluded_points = [
        [float(x), 130.0 + x * 0.02] for x in range(0, 101)
    ] + [
        [float(x), 150.0 + x * 0.02] for x in range(200, 251)
    ]
    curves = [
        {"points": main_points, "confidence": 0.98},
        {"points": second_points, "confidence": 0.92},
        {
            "points": occluded_points,
            "confidence": 0.63,
            "colored_fraction": 0.98,
            "color_signature": [150.0, 110.0, 90.0],
        },
    ]

    kept, rejected = _filter_curve_fragments(
        curves,
        figure_kind="energy_curve",
        image_height=400,
    )

    assert len(kept) == 3
    assert rejected == []


def test_axis_or_annotation_composite_trace_is_rejected() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 坐标轴、箭头和面板标注可能拼成跨全图但极稀疏的假曲线。
    main_points = [[float(x), 100.0 + (x % 11)] for x in range(500)]
    axis_points = []
    for start in (20, 140, 260, 380):
        axis_points.extend(
            [float(start + offset), 50.0 + (offset % 4)]
            for offset in range(50)
        )
        axis_points.append([float(start + 60), 950.0])
    curves = [
        {"points": main_points, "confidence": 0.96, "colored_fraction": 1.0},
        {
            "points": axis_points,
            "confidence": 0.63,
            "colored_fraction": 0.0,
            "color_signature": [15.0, 128.0, 128.0],
        },
    ]

    kept, rejected = _filter_curve_fragments(
        curves,
        figure_kind="eis_spectrum",
        image_height=1000,
    )

    assert len(kept) == 1
    assert rejected[0]["reason"] == "axis_or_annotation_composite"


def test_antialiased_axis_edge_hook_is_rejected_but_interior_peak_survives() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # JPEG 抗锯齿会让底轴在 0.5px 内抖动，不能只靠单一 y 值重复率判断。
    # “几乎全在中位线 + 远端点只在轨迹边缘小范围集中”应识别为轴残段；
    # 平坦真实曲线上的内部窄峰不靠边集中，必须保留。
    main_a = {
        "confidence": 0.96,
        "colored_fraction": 1.0,
        "pixel_points": [[float(x), 150.0 + 30.0 * np.sin(x / 30.0)] for x in range(380)],
    }
    main_b = {
        "confidence": 0.94,
        "colored_fraction": 1.0,
        "pixel_points": [[float(x), 220.0 + 24.0 * np.cos(x / 34.0)] for x in range(380)],
    }
    fake_axis = {
        "confidence": 0.99,
        "colored_fraction": 0.0,
        "pixel_points": [
            *[[57.0 + x, 319.2 + (0.25 if x % 2 else -0.25)] for x in range(382)],
            [436.0, 286.0],
            [437.0, 287.0],
            [438.0, 290.0],
        ],
    }
    kept, rejected = _filter_curve_fragments(
        [main_a, main_b, fake_axis],
        figure_kind="xps_spectrum",
        image_height=380,
    )
    assert [curve["confidence"] for curve in kept] == [0.96, 0.94]
    assert [item["reason"] for item in rejected] == ["sparse_axis_excursion"]

    interior_peak = {
        "confidence": 0.93,
        "colored_fraction": 1.0,
        "pixel_points": [
            *[[x, 300.0 + (0.3 if x % 2 else -0.3)] for x in range(400)],
            *[[200.0 + offset, 300.0 - 0.8 * offset] for offset in range(12)],
            *[[211.0 + offset, 290.4 + 0.8 * offset] for offset in range(12)],
        ],
    }
    kept_peak, rejected_peak = _filter_curve_fragments(
        [main_a, main_b, interior_peak],
        figure_kind="xps_spectrum",
        image_height=380,
    )
    assert len(kept_peak) == 3
    assert rejected_peak == []


def test_colored_dotted_trace_survives_fragment_topology_filter() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 彩色虚线/点划线在组件清理后会碎成多段；只要原始颜色掩膜横跨绘图区，
    # 就不能因为清理后的碎片数而丢掉真实曲线。低原始列覆盖的彩色注释仍删。
    dotted_fragments = {
        "pixels": 691,
        "components": 22,
        "column_coverage": 0.63,
        "largest_width_ratio": 0.066,
        "largest_width_over_xspan": 0.082,
        "xspan_ratio": 0.802,
        "yspan_ratio": 0.68,
    }
    colored_trace = {
        "colored_fraction": 1.0,
        "column_coverage": 0.91,
        "compact_components": 55,
        "marker_like": False,
    }
    sparse_colored_words = {
        "colored_fraction": 1.0,
        "column_coverage": 0.31,
        "compact_components": 12,
        "marker_like": False,
    }

    assert _is_fragmented_annotation_mask(dotted_fragments, colored_trace) is False
    assert (
        _is_fragmented_annotation_mask(dotted_fragments, sparse_colored_words)
        is True
    )


def test_axis_with_edge_hook_is_rejected_when_far_fraction_slightly_exceeds_three_percent() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 底轴与左端短竖轴粘连时，离群点可略超 3%；只要绝大多数点仍贴近水平
    # 中位线，且全部离群点集中在轨迹边缘，就必须按轴残段删除。
    main = {
        "label": "main",
        "confidence": 0.96,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), 150.0 + 35.0 * np.sin(x / 38.0)]
            for x in range(500)
        ],
    }
    axis_with_left_hook = {
        "label": "axis_hook",
        "confidence": 0.98,
        "colored_fraction": 0.0,
        "pixel_points": (
            [[3.0, float(y)] for y in range(230, 374, 8)]
            + [[float(x), 373.0 + (0.3 if x % 2 else -0.3)] for x in range(3, 499)]
        ),
    }

    kept, rejected = _filter_curve_fragments(
        [main, axis_with_left_hook],
        figure_kind="generic_curve",
        image_height=468,
    )

    assert [curve["label"] for curve in kept] == ["main"]
    assert [item["reason"] for item in rejected] == ["sparse_axis_excursion"]


def test_fragmented_low_confidence_inset_composite_is_rejected() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 插图/参考棒基线与晶体轮廓串成的低置信轨迹会同时出现重复基线、
    # 长横缺口和大尺度回跳；高置信真实曲线不应被同一规则误删。
    main = {
        "label": "main",
        "confidence": 0.90,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), 80.0 - 25.0 * np.sin(x / 22.0)]
            for x in range(10, 411)
        ],
    }
    run_lengths = [60, 20, 18, 26, 18, 24, 20, 10]
    candidate_points: list[list[float]] = []
    cursor = 148
    point_index = 0
    for run_index, run_length in enumerate(run_lengths):
        if run_index == 5:
            cursor += 36
        elif run_index:
            cursor += 2
        for _ in range(run_length):
            # 大部分点落在重复基线；周期性大回跳模拟插图轮廓和参考棒。
            y = 145.0
            if point_index % 9 == 3:
                y = 35.0
            candidate_points.append([float(cursor), float(y)])
            cursor += 1
            point_index += 1
    inset_composite = {
        "label": "inset_composite",
        "confidence": 0.55,
        "colored_fraction": 1.0,
        "pixel_points": candidate_points,
    }
    reliable_jagged_spectrum = {
        **inset_composite,
        "label": "reliable_jagged_spectrum",
        "confidence": 0.80,
    }

    kept, rejected = _filter_curve_fragments(
        [main, inset_composite, reliable_jagged_spectrum],
        figure_kind="generic_curve",
        image_height=168,
    )

    assert {curve["label"] for curve in kept} == {
        "main",
        "reliable_jagged_spectrum",
    }
    assert [item["reason"] for item in rejected] == [
        "fragmented_inset_composite"
    ]


def test_fusion_prefilters_axis_hook_and_flat_separator_candidates(tmp_path) -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 假轴残段和近水平分隔线必须在融合打分前被剔除，不能靠整宽覆盖
    # 抢占名额后再触发整次融合回滚。
    image = _thin_image_with_rows([
        (70, (20, 20, 220)),
        (150, (20, 180, 20)),
        (235, (220, 80, 20)),
    ])
    image_path = tmp_path / "prefilter_candidates.png"
    cv2.imwrite(str(image_path), image)
    baseline = [
        {
            "points": [
                [float(x), float(y + (1.5 if (x // 20) % 2 else -1.5))]
                for x in range(30, 611, 4)
            ],
            "coordinate_space": "pixel",
        }
        for y in (70, 150, 235)
    ]
    fake_axis = {
        "points": [
            *[[56.0 + x, 20.0 + (0.2 if x % 2 else -0.2)] for x in range(371)],
            *[[422.0 + offset, 96.0 + offset * 2.0] for offset in range(5)],
        ],
        "coordinate_space": "pixel",
    }
    flat_separator = {
        "points": [[float(x), 280.0] for x in range(30, 611, 2)],
        "coordinate_space": "pixel",
    }
    sink: list[dict] = []

    fused, report = _fuse_curve_candidates(
        str(image_path),
        baseline,
        {
            "lite_keep_runners": [fake_axis],
            "lite": [flat_separator],
        },
        3,
        plot_area=[20, 20, 620, 280],
        candidate_sink=sink,
    )

    assert len(fused) == 3
    assert fused == baseline
    assert sink == []
    assert report["reason"] == "no_eligible_extra_candidates"
    assert {(item["origin"], item["reason"]) for item in report["pre_filter_rejected"]} == {
        ("lite_keep_runners", "sparse_axis_excursion"),
        ("lite", "near_flat_reference_trace"),
    }


def test_marker_bonus_is_scaled_by_visible_ring_contrast() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 规则但极浅的空心孔洞不应与高对比真实 marker 获得相同加分。
    base = {
        "support1": 0.95,
        "support2": 0.95,
        "span": 0.5,
        "xcov": 0.5,
        "cnt": 1.0,
        "marker": 0.95,
    }
    strong = _evidence_candidate_score({**base, "core_darkness": 1.0})
    pale = _evidence_candidate_score({**base, "core_darkness": 0.45})
    continuous = _evidence_candidate_score({**base, "marker": 0.0})

    assert strong > continuous
    assert strong - pale > 0.02


def test_sparse_composite_cannot_outrank_supported_short_curve() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 跨图框、插图和文字碎片的稀疏复合轨迹可能在前景支撑和覆盖上得分很高，
    # 但列密度、采样支持、颜色一致性和未支持比例明确显示它并不是连续曲线。
    # 该规则必须让真实短曲线在融合前胜出，而不是事后把 K 条删成 K-1 条。
    clean_short = {
        "support1": 1.0,
        "support2": 1.0,
        "span": 0.14,
        "xcov": 0.16,
        "cnt": 0.29,
        "column_density": 1.0,
        "sample_support": 1.0,
        "ink_explained_fraction": 0.386,
        "color_consistency": 1.0,
        "unsupported_fraction": 0.0,
    }
    clean_long = {
        "support1": 1.0,
        "support2": 1.0,
        "span": 0.40,
        "xcov": 0.42,
        "cnt": 0.80,
        "column_density": 1.0,
        "sample_support": 1.0,
        "ink_explained_fraction": 0.345,
        "color_consistency": 0.875,
        "unsupported_fraction": 0.0,
    }
    sparse_composite = {
        "support1": 0.983,
        "support2": 1.0,
        "span": 0.89,
        "xcov": 0.344,
        "cnt": 0.371,
        "column_density": 0.208,
        "sample_support": 0.462,
        "ink_explained_fraction": 0.209,
        "color_consistency": 0.304,
        "unsupported_fraction": 0.50,
        "legend": 0.102,
    }
    candidates = [
        {"features": clean_short},
        {"features": clean_long},
        {"features": clean_long},
        {"features": sparse_composite},
    ]
    overlap = np.asarray([
        [1.0, 0.0, 0.0, 0.189],
        [0.0, 1.0, 0.95, 0.047],
        [0.0, 0.963, 1.0, 0.029],
        [0.323, 0.047, 0.047, 1.0],
    ], dtype=float)
    foreground_iou = np.asarray([
        [1.0, 0.0, 0.0, 0.135],
        [0.0, 1.0, 0.917, 0.018],
        [0.0, 0.917, 1.0, 0.018],
        [0.135, 0.018, 0.018, 1.0],
    ], dtype=float)
    duplicate = np.asarray([
        [True, False, False, False],
        [False, True, True, False],
        [False, True, True, False],
        [False, False, False, True],
    ], dtype=bool)

    selected, _ = _select_evidence_candidates(
        candidates,
        overlap,
        foreground_iou,
        expected_count=2,
        duplicate_matrix=duplicate,
    )

    assert 3 not in selected
    assert 0 in selected
    assert len(selected) == 2
    assert (
        _evidence_candidate_score(sparse_composite)
        < _evidence_candidate_score(clean_short)
    )


def test_moderate_quality_curve_keeps_advantage_over_weaker_baseline() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 连续曲线在列覆盖、采样支持和颜色一致性上可能有正常波动，但远未达到
    # “碎片拼接”的异常尺度。融合规则不能把这些轻微缺口当成低质量证据，
    # 否则真实曲线会被较弱的短基线反向挤出，重现 Hold-90 的 false negative。
    weaker_baseline = {
        "support1": 0.841,
        "support2": 0.906,
        "span": 0.927,
        "xcov": 0.922,
        "cnt": 1.0,
        "column_density": 0.700,
        "sample_support": 0.851,
        "unsupported_fraction": 0.094,
        "color_consistency": 0.761,
        "gap": 0.003,
        "jump": 0.0,
    }
    supported_curve = {
        "support1": 0.912,
        "support2": 0.961,
        "span": 0.770,
        "xcov": 0.594,
        "cnt": 1.0,
        "column_density": 0.710,
        "sample_support": 0.813,
        "unsupported_fraction": 0.115,
        "color_consistency": 0.643,
        "gap": 0.011,
        "jump": 0.022,
    }
    candidates = [
        {"features": weaker_baseline},
        {"features": supported_curve},
    ]
    overlap = np.eye(2, dtype=float)
    foreground_iou = np.eye(2, dtype=float)
    duplicate = np.eye(2, dtype=bool)

    selected, _ = _select_evidence_candidates(
        candidates,
        overlap,
        foreground_iou,
        expected_count=1,
        duplicate_matrix=duplicate,
    )

    assert _evidence_candidate_score(supported_curve) > _evidence_candidate_score(
        weaker_baseline
    )
    assert selected == [1]


def test_complete_continuous_curve_gets_small_evidence_advantage() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # 一条曲线逐列覆盖 50%（但仍贴着墨迹）与一条完整曲线证据接近时，
    # 完整性应提供足够的正向证据跨越最小替换余量；加分只处理连续候选，
    # 且不能压过明显的文字、图例或越界扣分。
    partial_trace = {
        "support1": 0.97843,
        "support2": 0.99377,
        "span": 0.99071,
        "xcov": 1.0,
        "cnt": 0.99381,
        "column_density": 0.50078,
        "sample_support": 0.97510,
        "unsupported_fraction": 0.0,
        "color_consistency": 0.93617,
        "vertical_activity": 0.64,
        "gap": 0.0,
        "jump": 0.00625,
        "text": 0.00312,
        "border": 0.00312,
    }
    complete_trace = {
        "support1": 0.99826,
        "support2": 1.0,
        "span": 0.97678,
        "xcov": 1.0,
        "cnt": 1.0,
        "column_density": 1.0,
        "sample_support": 0.96852,
        "unsupported_fraction": 0.03125,
        "color_consistency": 0.97917,
        "vertical_activity": 0.80,
        "gap": 0.0,
        "jump": 0.00475,
        "text": 0.04272,
    }

    score_delta = (
        _evidence_candidate_score(complete_trace)
        - _evidence_candidate_score(partial_trace)
    )

    assert score_delta >= _EVIDENCE_FUSION_MIN_SCORE_GAIN
    assert score_delta <= 0.005


def test_gray_filled_dark_and_mid_curves_are_not_merged() -> None:
    # ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    # 深色轮廓与中灰填充亮度不同，不能被当作同一条抗锯齿重复曲线合并。
    points = [[float(x), 50.0 + x * 0.1] for x in range(20)]
    curves = [
        {
            "points": points,
            "color_signature": [18.0, 128.0, 128.0],
            "confidence": 0.9,
        },
        {
            "points": points,
            "color_signature": [148.0, 128.0, 128.0],
            "confidence": 0.9,
        },
    ]

    merged, count = merge_duplicate_curves(curves, (200, 300))

    assert count == 0
    assert len(merged) == 2


def test_hollow_marker_chain_ignores_mixed_scale_decoy_holes() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 同一颜色掩膜可能同时含 marker 大孔、文字/坐标轴小孔；不能因为少量
    # 异尺度孔洞就把完整的空心 marker 链整体判为不规则。
    mask = np.zeros((220, 640), dtype=np.uint8)
    centre_count = 18
    for index in range(centre_count):
        x = 30 + index * 32
        y = int(round(112 + 14 * np.sin(index / 3.0)))
        cv2.rectangle(mask, (x - 9, y - 9), (x + 9, y + 9), 1, 2)
    # 构造与真实 marker 中心交错的小尺度孔洞，模拟 OCR/轴线残孔。
    for index in range(16):
        x = 38 + index * 35
        y = 25 if index % 2 == 0 else 195
        cv2.rectangle(mask, (x - 4, y - 4), (x + 4, y + 4), 1, 1)

    chain = _hollow_marker_chain(mask)

    assert chain is not None
    assert centre_count - 1 <= chain["point_count"] <= centre_count + 1
    assert chain["span_px"] > 500
    assert chain["gap_cv"] < 0.15
    assert chain["area_cv"] < 0.25


def test_hollow_marker_chain_rejects_random_holes_and_excluded_regions() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 只有闭合孔洞还不够：位置随机或落在 OCR 排除框内的孔洞不能冒充曲线。
    rng = np.random.default_rng(20261218)
    mask = np.zeros((240, 640), dtype=np.uint8)
    xs = np.sort(rng.integers(15, 625, size=30))
    ys = rng.integers(15, 225, size=30)
    for x, y in zip(xs, ys):
        cv2.circle(mask, (int(x), int(y)), 5, 1, 2)

    assert _hollow_marker_chain(mask) is None

    regular = np.zeros((220, 640), dtype=np.uint8)
    for index in range(18):
        x = 30 + index * 32
        cv2.rectangle(regular, (x - 9, 100), (x + 9, 118), 1, 2)

    assert _hollow_marker_chain(
        regular,
        exclude_boxes=[[0, 0, 640, 220]],
    ) is None


def _thin_image_with_rows(
    rows: list[tuple[int, tuple[int, int, int]]],
    *,
    width: int = 640,
    height: int = 300,
) -> np.ndarray:
    """生成用于融合测试的白底彩色水平线图。"""
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    for y, color in rows:
        cv2.line(image, (30, y), (610, y), color, 4)
    return image


def _horizontal_trace(y: float, *, step: int = 4) -> list[list[float]]:
    return [[float(x), float(y)] for x in range(30, 611, step)]


def test_evidence_fusion_prefers_ink_supported_candidates_and_deduplicates(
    tmp_path,
) -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 融合只依据同图前景证据，不读文件名；正确贴合墨迹的候选应替换空白
    # 基线，高度重合的重复候选要去重，最终仍严格输出 K 条。
    image = _thin_image_with_rows([
        (70, (20, 20, 220)),
        (150, (20, 180, 20)),
        (235, (220, 80, 20)),
    ])
    image_path = tmp_path / "fusion.png"
    cv2.imwrite(str(image_path), image)
    baseline = [
        {"points": _horizontal_trace(120)},
        {"points": _horizontal_trace(185)},
        {"points": _horizontal_trace(265)},
    ]
    correct = [
        {"points": _horizontal_trace(70)},
        {"points": _horizontal_trace(150)},
        {"points": _horizontal_trace(235)},
    ]
    duplicate = {"points": _horizontal_trace(71)}

    fused, report = _fuse_curve_candidates(
        str(image_path),
        baseline,
        {"lite": correct + [duplicate]},
        3,
        plot_area=[20, 20, 620, 280],
    )

    assert len(fused) == 3
    assert report["applied"] is True
    assert report["selected_origins"] == ["lite", "lite", "lite"]
    selected_y = sorted(round(curve["points"][0][1]) for curve in fused)
    assert selected_y == [70, 150, 235]


def test_evidence_selection_rejects_near_duplicate_foreground_candidates() -> None:
    # 不同曲线必须占据可区分的前景足迹；前景 IoU=0.45 的近似重复候选不能
    # 同时挤进 K 个名额，否则堆叠谱图会重复一条并漏掉另一条。
    candidates = [
        {"features": {"support1": 1.0}},
        {"features": {"support1": 1.05}},
        {"features": {"support1": 0.55}},
    ]
    overlap = np.array([
        [1.0, 0.5, 0.0],
        [0.5, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    foreground_iou = np.array([
        [1.0, 0.45, 0.0],
        [0.45, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    selected, _ = _select_evidence_candidates(
        candidates,
        overlap,
        foreground_iou,
        2,
    )

    assert len(selected) == 2
    assert 0 not in selected
    assert 2 in selected


def test_evidence_fusion_keeps_baseline_when_baseline_is_better(tmp_path) -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 额外候选综合证据不高于基线时应原样保留基线，避免为了换引擎而换引擎。
    image = _thin_image_with_rows([
        (70, (20, 20, 220)),
        (150, (20, 180, 20)),
        (235, (220, 80, 20)),
    ])
    image_path = tmp_path / "baseline_better.png"
    cv2.imwrite(str(image_path), image)
    baseline = [
        {"points": _horizontal_trace(70)},
        {"points": _horizontal_trace(150)},
        {"points": _horizontal_trace(235)},
    ]
    wrong = [
        {"points": _horizontal_trace(120)},
        {"points": _horizontal_trace(185)},
        {"points": _horizontal_trace(265)},
    ]

    fused, report = _fuse_curve_candidates(
        str(image_path),
        baseline,
        {"lite": wrong},
        3,
        plot_area=[20, 20, 620, 280],
    )

    assert fused == baseline
    assert report["applied"] is False
    assert report["reason"] == "baseline_retained"


def test_fusion_quality_gate_rejects_flat_event_line_but_allows_real_trace() -> None:
    # ##20261219 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # 融合替换门只比较同图轨迹结构，不依赖图型或文件名。完整基线已经
    # 满足 K 条时，既贴近底轴又几乎没有纵向起伏的轨迹即使覆盖列很多，
    # 也不能替换真实谱线；图中间的正常水平曲线和空心 marker 仍可通过。
    shared = {
        "sample_support": 0.96,
        "xcov": 0.91,
        "color_consistency": 0.88,
        "gap": 0.0,
    }
    flat_bottom_line = {
        **shared,
        "vertical_activity": 0.045,
        "near_bottom": 0.95,
    }
    midplot_flat_curve = {
        **shared,
        "vertical_activity": 0.0,
        "near_bottom": 0.0,
    }
    real_spectrum = {
        **shared,
        "vertical_activity": 0.35,
        "near_bottom": 0.95,
    }

    failures = matcurvs_tool_module._lite_fusion_replacement_quality_failures(
        flat_bottom_line,
    )
    assert [item["feature"] for item in failures] == [
        "vertical_activity+near_bottom"
    ]
    assert failures[0]["reason"] == "flat_trace_at_plot_bottom"
    assert (
        matcurvs_tool_module._lite_fusion_replacement_quality_failures(
            midplot_flat_curve,
        )
        == []
    )
    assert (
        matcurvs_tool_module._lite_fusion_replacement_quality_failures(
            real_spectrum,
        )
        == []
    )
    assert (
        matcurvs_tool_module._lite_fusion_replacement_quality_failures(
            flat_bottom_line,
            is_marker=True,
        )
        == []
    )


def test_evidence_fusion_prefers_regular_hollow_marker_centres(tmp_path) -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 规则空心 marker 的中心链不应因正常离散间距被当成“大缺口”，也不应
    # 被沿外轮廓的锯齿骨架挤掉；最终保持 marker-only 语义和离散中心点。
    height, width = 300, 640
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    centers_by_row = []
    for row, (y, color) in enumerate([
        (70, (20, 20, 220)),
        (150, (20, 180, 20)),
        (235, (220, 80, 20)),
    ]):
        # 先画细连接线，再画空心圆 marker；真实图中二者常同时存在。
        cv2.line(image, (28, y), (612, y), color, 2)
        centres = []
        for index in range(18):
            x = 30 + index * 32
            centres.append([float(x), float(y)])
            cv2.circle(image, (x, y), 8, color, 2)
        centers_by_row.append(centres)
    image_path = tmp_path / "hollow_marker_fusion.png"
    cv2.imwrite(str(image_path), image)

    # 基线模拟连续骨架：沿每条中心附近给出密集点，但缺少 marker 结构证据。
    baseline = [
        {"points": [[float(x), float(y)] for x in range(30, 611, 2)]}
        for y in (70, 150, 235)
    ]
    hollow = [
        {
            "points": centres,
            "pixel_points": centres,
            "sample_mode": "hollow_markers",
            "trace_kind": "marker_only",
            "color_signature": [120.0, 128.0, 128.0],
            "hollow_marker_evidence": {
                "point_count": len(centres),
                "span_px": 544.0,
                "gap_cv": 0.01,
                "area_cv": 0.02,
                "median_gap_px": 32.0,
                "marker_diameter_px": 16.0,
                "regularity": 0.99,
            },
        }
        for centres in centers_by_row
    ]

    fused, report = _fuse_curve_candidates(
        str(image_path),
        baseline,
        {"hollow_marker": hollow},
        3,
        plot_area=[20, 20, 620, 280],
    )

    assert len(fused) == 3
    assert report["selected_origins"] == [
        "hollow_marker",
        "hollow_marker",
        "hollow_marker",
    ]
    assert all(curve.get("trace_kind") == "marker_only" for curve in fused)
    assert all(len(curve["points"]) == 18 for curve in fused)


def test_summarize_curve_list_keeps_hollow_marker_evidence() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 导出摘要必须保留小体积的 marker 自检证据，便于前端解释为何曲线是
    # 离散中心链，而不是把内部证据整块丢掉。
    points = [[float(x), 80.0] for x in range(20, 220, 20)]
    evidence = {
        "point_count": len(points),
        "span_px": 180.0,
        "gap_cv": 0.01,
        "area_cv": 0.02,
        "regularity": 0.99,
    }
    summarized = _summarize_curve_list(
        [{
            "pixel_points": points,
            "points": points,
            "trace_kind": "marker_only",
            "sample_mode": "hollow_markers",
            "hollow_marker_evidence": evidence,
        }],
        {"coordinate_space": "pixel"},
    )

    assert summarized[0]["trace_kind"] == "marker_only"
    assert summarized[0]["hollow_marker_evidence"] == evidence


def test_evidence_fusion_can_be_disabled() -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 关闭融合开关时必须完全跳过额外 lite 候选，保证评测消融可复现。
    baseline = [{"points": [[0.0, 0.0], [10.0, 10.0]]}]

    fused, report, elapsed = _fuse_baseline_with_lite_candidates(
        {"image_path": "unused.png"},
        {"use_evidence_fusion": False},
        baseline,
        cached_count=1,
        semantic_preflight=None,
    )

    assert fused == baseline
    assert report["reason"] == "disabled"
    assert report["applied"] is False
    assert elapsed == 0.0


def test_evidence_fusion_harmonizes_mixed_coordinate_spaces(tmp_path) -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # Plottracer 基线和 lite 候选可以同时在栅格像素上比较，但不能把
    # real/normalized_manual 与 pixel 混写进同一份最终曲线结果。
    image = _thin_image_with_rows([
        (70, (20, 20, 220)),
        (150, (20, 180, 20)),
        (235, (220, 80, 20)),
    ])
    image_path = tmp_path / "mixed_coordinates.png"
    cv2.imwrite(str(image_path), image)
    baseline = []
    for y in (70, 150):
        pixel = _horizontal_trace(y)
        baseline.append({
            "points": pixel,
            "pixel_points": pixel,
            "real_points": [[float(x) * 0.1, 1.0] for x in range(len(pixel))],
            "coordinate_space": "real",
        })
    lite = [{
        "points": _horizontal_trace(235),
        "pixel_points": _horizontal_trace(235),
        "coordinate_space": "pixel",
    }]

    fused, report = _fuse_curve_candidates(
        str(image_path),
        baseline,
        {"lite": lite},
        3,
        plot_area=[20, 20, 620, 280],
    )

    assert len(fused) == 3
    assert report["applied"] is True
    assert report["coordinate_space_harmonized"] is True
    assert {curve.get("coordinate_space") for curve in fused} == {"pixel"}
    assert all(curve.get("real_points") == [] for curve in fused)


def test_evidence_fusion_rolls_back_when_selection_fails_post_filter(
    tmp_path,
    monkeypatch,
) -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 融合先选满 K 条、下游过滤再删掉碎片，会直接破坏曲线数契约；这种情况
    # 必须整次回滚到基线，而不是返回少于 K 条的结果。
    image = np.full((300, 640, 3), 255, dtype=np.uint8)
    cv2.line(image, (30, 70), (610, 70), (20, 20, 220), 4)
    # 只画一小段醒目的彩色短线，模拟会被通用碎片过滤删除的候选。
    cv2.line(image, (30, 220), (80, 220), (20, 180, 20), 4)
    image_path = tmp_path / "post_filter_guard.png"
    cv2.imwrite(str(image_path), image)

    baseline = [
        {"points": _horizontal_trace(70), "coordinate_space": "pixel"},
        {"points": _horizontal_trace(150), "coordinate_space": "pixel"},
    ]
    fragment = {
        "points": [[float(x), 220.0] for x in range(30, 81, 2)],
        "pixel_points": [[float(x), 220.0] for x in range(30, 81, 2)],
        "coordinate_space": "pixel",
        "confidence": 0.58,
        "colored_fraction": 1.0,
    }
    monkeypatch.setattr(
        matcurvs_tool_module,
        "_lite_candidate_bundle",
        lambda *args, **kwargs: {
            "curves": [fragment],
            "hollow_curves": [],
            "plot_area": [20, 20, 620, 280],
            "pre_kind": "generic_curve",
            "pre_image": image,
            "text_boxes": [],
            "semantic_legend_boxes": [],
        },
    )
    # 本用例只验证“融合先选入、下游碎片过滤再删除”时的回滚职责；
    # 前置结构质量门另有独立用例覆盖。这里隔离质量门，避免短碎片在进入
    # 融合选择前就被拦截，导致回滚分支不再被测到。
    monkeypatch.setattr(
        matcurvs_tool_module,
        "_continuous_curve_quality_failures",
        lambda *args, **kwargs: [],
    )

    fused, report, _ = _fuse_baseline_with_lite_candidates(
        {"image_path": str(image_path)},
        {"use_evidence_fusion": True},
        baseline,
        cached_count=2,
        semantic_preflight={},
    )

    assert len(fused) == 2
    assert fused == baseline
    assert report["applied"] is False
    assert report["reason"] == "post_filter_rollback"


def test_lite_early_route_quality_gate_is_not_a_dead_branch(
    tmp_path,
    monkeypatch,
) -> None:
    # ##20261218 qing.zhou [PROJECT-ONLY] [TEST]
    # 早退质量门曾经因初始 enabled=False 而永远不会执行，使低前景支持
    # 的 lite 轨迹仍能跳过完整链路。本用例锁定门禁确实被调用并拒绝候选。
    image = np.full((120, 240, 3), 255, dtype=np.uint8)
    image_path = tmp_path / "early_gate.png"
    cv2.imwrite(str(image_path), image)
    curve = {
        "points": [[20.0, 50.0], [100.0, 55.0], [200.0, 52.0]],
        "pixel_points": [[20.0, 50.0], [100.0, 55.0], [200.0, 52.0]],
        "coordinate_space": "pixel",
        "confidence": 0.9,
    }
    bundle = {
        "lite": {"curves": [curve], "metadata": {}},
        "curves": [curve],
        "runner_preserve_curves": [],
        "hollow_curves": [],
        "stacked_panel_curves": [],
        "plot_area": [10, 10, 220, 100],
        "pre_kind": "xrd_pattern",
        "pre_image": image,
        "semantic_preflight": {"available": True, "figure_kind": "xrd_pattern"},
        "trace_geometry": "continuous_curve",
        "reference_geometry": {},
        "trace_seconds": 0.01,
        "text_boxes": [],
        "semantic_legend_boxes": [],
    }
    probe_calls: list[list[dict]] = []
    quality_calls: list[dict] = []

    def fake_route_probe(image_path_arg, curves_arg, **kwargs):
        probe_calls.append(curves_arg)
        return {
            id(current_curve): {
                "sample_support": 0.20,
                "column_density": 0.90,
                "xcov": 0.90,
                "color_consistency": 0.90,
                "gap": 0.0,
                "ink_explained_fraction": 0.20,
            }
            for current_curve in curves_arg
        }

    def spy_quality_failures(features, limits, *, is_marker=False):
        quality_calls.append(dict(features))
        return [{"feature": "sample_support", "reason": "below_min"}]

    monkeypatch.setattr(
        matcurvs_tool_module,
        "_route_quality_features_for_curves",
        fake_route_probe,
    )
    monkeypatch.setattr(
        matcurvs_tool_module,
        "_try_real_axis_calibration",
        lambda image_path_arg, curves_arg, cfg, semantics=None: (curves_arg, {}),
    )
    monkeypatch.setattr(
        matcurvs_tool_module,
        "_continuous_curve_quality_failures",
        spy_quality_failures,
    )

    result = matcurvs_tool_module._try_lite_extraction(
        {
            "image_path": str(image_path),
            "curve_count_source": "auto",
            "pixel_only": True,
            "curve_count": 1,
            "marker_hints": None,
            "output_id": "early_gate_test",
        },
        {"use_evidence_fusion": False, "use_evidence_ranker": False},
        output_root=tmp_path / "out",
        run_id="early_gate_test",
        cached_count=1,
        semantic_preflight=bundle["semantic_preflight"],
        trajectory_cache=None,
        attempts=0,
        progress_file=None,
        stage_timings={},
        enforce_ranker_gate=True,
        precomputed_bundle=bundle,
    )

    assert result is None
    assert len(probe_calls) == 1
    assert len(quality_calls) == 1
    assert quality_calls[0]["sample_support"] == 0.20


def test_lite_marker_quality_exemption_requires_hollow_ring_evidence() -> None:
    # 实心 marker/EIS 离散点虽使用 trace_kind=marker_only，但没有空心环
    # 证据，仍必须接受连续结构质量检查；只有真实空心 marker 才能豁免。
    solid_marker = {
        "trace_kind": "marker_only",
        "sample_mode": "markers",
    }
    hollow_without_evidence = {
        "trace_kind": "marker_only",
        "sample_mode": "hollow_markers",
        "hollow_marker_evidence": {},
    }
    hollow_with_evidence = {
        "trace_kind": "marker_only",
        "sample_mode": "hollow_markers",
        "hollow_marker_evidence": {
            "marker_diameter_px": 5.0,
            "regularity": 0.9,
        },
    }

    assert matcurvs_tool_module._curve_is_hollow_marker(solid_marker) is False
    assert (
        matcurvs_tool_module._curve_is_hollow_marker(hollow_without_evidence)
        is False
    )
    assert matcurvs_tool_module._curve_is_hollow_marker(hollow_with_evidence)


def _write_synthetic_marker_plot(
    path,
    *,
    mode: str,
) -> np.ndarray:
    """生成无文字图例的干净图框，隔离 marker/连续轨迹路由行为。"""
    image = np.full((360, 640, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (30, 20), (610, 330), (20, 20, 20), 2)
    if mode == "scatter":
        for index in range(10):
            x = 55 + index * 58
            y = 280 - int(180 * (index / 9.0) ** 1.2)
            cv2.circle(image, (x, y), 7, (20, 20, 230), -1, cv2.LINE_AA)
    elif mode == "dotted":
        for index in range(75):
            x = int(round(45 + index * 7.5))
            y = int(round(170 + 65 * np.sin(index / 9.0)))
            cv2.circle(image, (x, y), 2, (20, 150, 20), -1, cv2.LINE_AA)
    elif mode == "mixed":
        xs = np.arange(45, 600)
        ys = (180 + 50 * np.sin((xs - 45) / 75)).astype(int)
        polyline = np.column_stack([xs, ys]).astype(np.int32)
        cv2.polylines(image, [polyline], False, (20, 20, 20), 2, cv2.LINE_AA)
        for index in range(12):
            cv2.circle(
                image,
                (55 + index * 48, 70 + index * 3),
                6,
                (20, 20, 230),
                -1,
                cv2.LINE_AA,
            )
    else:
        raise ValueError(mode)
    cv2.imwrite(str(path), image)
    return image


def test_lite_extract_pure_scatter_uses_discrete_marker_path(tmp_path) -> None:
    # ##20261219 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # 纯散点图不能先被骨架强行连线；每个 marker 是独立连通块，最终只
    # 返回离散中心，并明示其与连续骨架不同的分割路径。
    path = tmp_path / "pure_scatter.png"
    _write_synthetic_marker_plot(path, mode="scatter")

    for figure_kind in ("scatter_plot", "generic_curve"):
        result = lite_extract(
            str(path),
            n_curves=1,
            figure_kind=figure_kind,
        )

        metadata = result["metadata"]
        assert metadata["trace_geometry"] == "marker_only"
        assert metadata["segmentation_paths"]["marker_only"] == (
            "discrete_marker_components"
        )
        assert len(result["curves"]) == 1
        curve = result["curves"][0]
        assert curve["trace_kind"] == "marker_only"
        assert curve["segmentation_path"] == "discrete_marker_components"
        assert curve["marker_count"] == len(curve["points"]) == 10
        assert curve["marker_diameter_px"] >= 10.0
        assert curve["marker_median_gap_px"] > 20.0
        assert curve["marker_geometry"]["compact_components"] >= 10


def test_lite_extract_dotted_curve_stays_on_continuous_path(tmp_path) -> None:
    # 点线虽有低列覆盖，但点径小且间距密集，属于连续采样样式，不能因
    # generic/scatter 路由被误判为离散 marker-only 图。
    path = tmp_path / "dotted_curve.png"
    _write_synthetic_marker_plot(path, mode="dotted")

    result = lite_extract(
        str(path),
        n_curves=1,
        figure_kind="generic_curve",
    )

    assert result["metadata"]["trace_geometry"] == "continuous_curve"
    assert len(result["curves"]) == 1
    curve = result["curves"][0]
    assert curve.get("trace_kind") != "marker_only"
    assert curve["segmentation_path"] == "continuous_skeleton"
    assert len(curve["points"]) > 100


def test_dense_vertical_strokes_do_not_pass_as_discrete_markers() -> None:
    # ##20261220 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # A real Hold90 regression exposed dense vertical strokes with centres only
    # 1 px apart.  They were previously accepted as "strong" markers solely
    # because the diameter and x-span looked plausible, producing a zigzag
    # between the plot's top and bottom borders.  Discrete markers must have
    # physical centre-to-centre separation relative to their own diameter.
    dense = {
        "marker_like": True,
        "x_span": 300,
        "peak_count": 149,
        "compact_components": 30,
        "column_coverage": 0.7571,
        "max_column_gap": 7,
        "marker_diameter_px": 6.0,
        "median_gap_px": 1.0,
        "largest_component_x_fraction": 0.1893,
    }
    sparse = {
        "marker_like": True,
        "x_span": 300,
        "peak_count": 18,
        "compact_components": 10,
        "column_coverage": 0.3115,
        "max_column_gap": 392,
        "marker_diameter_px": 11.0,
        "median_gap_px": 13.0,
        "largest_component_x_fraction": 0.0192,
    }
    assert not _is_discrete_marker_profile(
        dense,
        figure_kind="generic_curve",
        roi_width=360,
        roi_height=340,
    )
    assert _is_discrete_marker_profile(
        sparse,
        figure_kind="generic_curve",
        roi_width=360,
        roi_height=340,
    )


def test_generic_curve_keeps_strong_route_before_lite_fast_path() -> None:
    # ##20261220 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # Generic charts can be continuous spectra, sticks or marker plots.  An
    # explicit scatter chart may use lite-first, but generic_curve must let the
    # full Plottracer/evidence chain run before accepting a lite result.
    generic = {
        "available": True,
        "figure_kind": "generic_curve",
        "axis_tick_hints": {"bottom_numeric_ticks": 7},
    }
    scatter = {
        "available": True,
        "figure_kind": "scatter_plot",
        "axis_tick_hints": {"bottom_numeric_ticks": 7},
    }
    cfg = {"use_lite_engine": True}
    assert not matcurvs_tool_module._should_prefer_lite_engine(
        generic,
        2,
        cfg,
    )
    assert matcurvs_tool_module._should_prefer_lite_engine(
        scatter,
        2,
        cfg,
    )


def test_ambiguous_marker_charts_require_full_evidence_chain() -> None:
    # ##20261220 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # Marker-like lite output is fast-pathable only for explicit scatter charts.
    # EIS/generic/XPS charts may contain dense curves misread as markers, so the
    # lite candidate must go through Plottracer/evidence fusion before delivery.
    markers = [{
        "trace_kind": "marker_only",
        "sample_mode": "markers",
        "pixel_points": [[1.0, 1.0], [2.0, 2.0]],
    }]
    assert matcurvs_tool_module._lite_marker_early_route_allowed(
        "scatter_plot",
        markers,
    )
    assert not matcurvs_tool_module._lite_marker_early_route_allowed(
        "eis_spectrum",
        markers,
    )
    assert not matcurvs_tool_module._lite_marker_early_route_allowed(
        "generic_curve",
        markers,
    )


def test_lite_extract_mixed_curve_and_markers_uses_independent_paths(
    tmp_path,
) -> None:
    # 同一张图允许一条连续曲线和一组离散彩色 marker 并行存在；两条
    # 轨迹分别走骨架与连通块中心路径，不能互相覆盖或强连。
    path = tmp_path / "mixed_curve_markers.png"
    _write_synthetic_marker_plot(path, mode="mixed")

    result = lite_extract(
        str(path),
        n_curves=2,
        figure_kind="generic_curve",
    )

    assert result["metadata"]["trace_geometry"] == "mixed_curve_and_marker"
    assert len(result["curves"]) == 2
    paths = {
        curve["segmentation_path"]: curve
        for curve in result["curves"]
    }
    assert set(paths) == {
        "continuous_skeleton",
        "discrete_marker_components",
    }
    assert len(paths["continuous_skeleton"]["points"]) > 400
    assert paths["discrete_marker_components"]["trace_kind"] == "marker_only"
    assert len(paths["discrete_marker_components"]["points"]) == 12


def test_curve_completeness_exempts_only_marker_segmentation() -> None:
    wide_continuous = {
        "trace_kind": "continuous_curve",
        "pixel_points": [[float(x), 100.0] for x in range(100)],
    }
    marker_points = [[20.0 + index * 2.0, 80.0] for index in range(6)]
    marker_only = {
        "trace_kind": "marker_only",
        "pixel_points": marker_points,
    }

    marker_report = matcurvs_tool_module._curve_completeness([
        wide_continuous,
        marker_only,
    ])
    assert marker_report["passed"] is True

    narrow_continuous = {
        "trace_kind": "continuous_curve",
        "pixel_points": marker_points,
    }
    continuous_report = matcurvs_tool_module._curve_completeness([
        wide_continuous,
        narrow_continuous,
    ])
    assert continuous_report["passed"] is False
    reasons = set(continuous_report["issues"][0]["reasons"])
    assert {"insufficient_points", "insufficient_x_coverage"} <= reasons


def test_evidence_fusion_accepts_solid_marker_candidate(tmp_path) -> None:
    # 回归此前 marker 分支引用未定义 x_bins 的 UnboundLocalError；融合还
    # 必须把实心 marker 的规则度特征带入候选池，而非只支持空心环。
    from matcurvs_patch.lite_engine import detect_plot_area

    path = tmp_path / "fusion_solid_markers.png"
    image = _write_synthetic_marker_plot(path, mode="scatter")
    plot_area = list(detect_plot_area(image))
    lite = lite_extract(
        str(path),
        n_curves=1,
        figure_kind="scatter_plot",
    )
    curves = []
    for source in lite["curves"]:
        curve = dict(source)
        points = [
            [point[0] + plot_area[0], point[1] + plot_area[1]]
            for point in source["points"]
        ]
        curve.update({
            "points": points,
            "pixel_points": points,
            "pixel_coordinates": points,
        })
        curves.append(curve)
    sink: list[dict] = []

    fused, report = _fuse_curve_candidates(
        str(path),
        [],
        {"lite": curves},
        1,
        plot_area=plot_area,
        candidate_sink=sink,
        assess_baseline=True,
    )

    assert len(fused) == 1
    assert fused[0]["trace_kind"] == "marker_only"
    assert report["selected_origins"] == ["lite"]
    assert len(sink) == 1
    assert sink[0]["is_marker"] is True
    assert sink[0]["features"]["marker"] >= 0.8
