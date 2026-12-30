from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from mcp_servers import matcurvs_tool
from matcurvs_patch import lite_engine


def test_numpy_values_are_json_serializable_for_plottracer_exports() -> None:
    payload = {
        "plot_area": np.int64(12),
        "points": np.asarray([[1, 2]], dtype=np.int32),
    }
    encoded = json.dumps(payload, default=matcurvs_tool._json_default)
    assert json.loads(encoded) == {
        "plot_area": 12,
        "points": [[1, 2]],
    }


def test_stacked_trace_clamps_boundary_predictions_inside_image() -> None:
    height, width = 24, 96
    for edge_y in (0, height - 1):
        runs = [
            [np.arange(edge_y, edge_y + 1)]
            for _ in range(width)
        ]
        result = lite_engine._trace_stacked_run_path(
            (height, width),
            runs,
            vertical_bias=0.0,
            trace_side="upper",
        )
        assert result is not None
        mask, _excluded = result
        ys, xs = np.nonzero(mask)
        assert len(xs) > 0
        assert int(ys.min()) >= 0
        assert int(ys.max()) < height
        assert int(xs.min()) == 0
        assert int(xs.max()) == width - 1


def test_exported_pixel_points_stabilize_half_pixel_jitter_only() -> None:
    """Final export removes sub-0.01 px jitter but keeps calibrated real points."""
    raw_pixels = [
        [9.500010, 78.500010],
        [9.499990, 78.499990],
    ]
    real_points = [
        [91.23456789, 0.11223344],
        [91.98765432, 0.55667788],
    ]
    payload = {
        "curves": [{
            "pixel_points": raw_pixels,
            "pixel_coordinates": raw_pixels,
            "points": raw_pixels,
            "real_points": real_points,
        }],
    }

    stabilized = matcurvs_tool._stabilize_exported_pixel_coordinates(payload)
    curve = stabilized["curves"][0]

    assert curve["pixel_points"] == [[9.5, 78.5], [9.5, 78.5]]
    assert curve["pixel_coordinates"] == [[9.5, 78.5], [9.5, 78.5]]
    assert curve["points"] == [[9.5, 78.5], [9.5, 78.5]]
    assert curve["real_points"] == real_points


def test_rietveld_template_detection_uses_semantic_labels() -> None:
    assert matcurvs_tool._looks_like_rietveld_refinement({
        "labels": ["Sim", "Exp", "Difference", "Observed Reflections"],
    }) is True
    assert matcurvs_tool._looks_like_rietveld_refinement({
        "labels": ["PVDF", "Nafion", "PVA"],
    }) is False


def test_empty_curve_clusters_are_rejected() -> None:
    with pytest.raises(RuntimeError, match="without coordinate points"):
        matcurvs_tool._require_nonempty_curve_points(
            [
                {
                    "label": "curve_1",
                    "stats": {"n": 0},
                    "pixel_points": [],
                }
            ],
            "matcurvs_lite",
        )


def test_sparse_curve_is_flagged_but_complete_curves_are_retained() -> None:
    quality = matcurvs_tool._require_nonempty_curve_points(
        [
            {
                "label": "curve_1",
                "stats": {"n": 360},
                "x_real_y_pixel_points": [
                    [x, 10 + x / 100]
                    for x in range(360)
                ],
            },
            {
                "label": "curve_2",
                "stats": {"n": 9},
                "x_real_y_pixel_points": [
                    [x, 20 + x]
                    for x in range(9)
                ],
            },
            {
                "label": "curve_3",
                "stats": {"n": 350},
                "x_real_y_pixel_points": [
                    [x, 30 + x / 100]
                    for x in range(350)
                ],
            },
        ],
        "plottracer",
    )
    assert quality["passed"] is False
    assert quality["issues"][0]["label"] == "curve_2"
    assert "insufficient_points" in quality["issues"][0]["reasons"]
    assert "insufficient_x_coverage" in quality["issues"][0]["reasons"]


def test_series_labels_are_bound_by_curve_proximity_not_legend_order() -> None:
    curves = [
        {"x_real_y_pixel_points": [[10, 100], [20, 102], [30, 98]]},
        {"x_real_y_pixel_points": [[10, 60], [20, 62], [30, 58]]},
        {"x_real_y_pixel_points": [[10, 20], [20, 22], [30, 18]]},
    ]
    detections = [
        {
            "text": "SnO2@TiO2/GNRs",
            "bbox": [[20, 18], [100, 18], [100, 28], [20, 28]],
            "center_x": 60,
            "center_y": 23,
            "width": 400,
            "height": 120,
            "ocr_score": 0.77,
        },
        {
            "text": "SnO2@TiO2",
            "bbox": [[20, 58], [100, 58], [100, 68], [20, 68]],
            "center_x": 60,
            "center_y": 63,
            "width": 400,
            "height": 120,
            "ocr_score": 0.70,
        },
        {
            "text": "SnO2",
            "bbox": [[20, 98], [100, 98], [100, 108], [20, 108]],
            "center_x": 60,
            "center_y": 103,
            "width": 400,
            "height": 120,
            "ocr_score": 0.72,
        },
    ]

    bindings, _ = matcurvs_tool._bind_series_labels(
        detections,
        curves,
        120,
    )

    assert [item["series"] for item in bindings] == [
        "SnO2@TiO2/GNRs",
        "SnO2@TiO2",
        "SnO2",
    ]
    assert [item["curve_index"] for item in bindings] == [3, 2, 1]
    assert all(item["binding_confidence"] >= 0.55 for item in bindings)


def test_stacked_legend_uses_row_order_when_legend_is_above_plot() -> None:
    curves = [
        {"pixel_points": [[0, 110], [100, 105]]},
        {"pixel_points": [[0, 170], [100, 165]]},
        {"pixel_points": [[0, 220], [100, 215]]},
        {"pixel_points": [[0, 270], [100, 265]]},
    ]
    detections = [
        {
            "text": label,
            "center_x": 120,
            "center_y": y,
            "width": 500,
            "bbox": [[80, y - 8], [160, y - 8], [160, y + 8], [80, y + 8]],
            "ocr_score": 0.99,
        }
        for label, y in (
            ("PVDF", 20),
            ("Nafion", 40),
            ("PVA", 60),
            ("Pristine", 80),
        )
    ]
    bindings = matcurvs_tool._bind_series_by_row_order(
        detections,
        curves,
        320,
    )
    assert [item["series"] for item in bindings] == [
        "PVDF", "Nafion", "PVA", "Pristine"
    ]
    assert [item["curve_index"] for item in bindings] == [1, 2, 3, 4]


def test_material_label_normalization_repairs_common_ocr_errors() -> None:
    assert matcurvs_tool._normalize_material_label(
        "SnO2@TiO,/GNRS"
    ) == "SnO2@TiO2/GNRs"
    assert matcurvs_tool._normalize_material_label(
        "SnO2@Ti_{2}"
    ) == "SnO2@TiO2"
    assert matcurvs_tool._normalize_material_label("SnO,/CNTs/Gr") == (
        "SnO2/CNTs/Gr"
    )
    assert matcurvs_tool._normalize_material_label("SnO{2}") == "SnO2"
    for label in ("PVDF", "Nafion", "PVA", "Pristine"):
        assert matcurvs_tool._looks_like_material_label(label) is True


def test_cropped_raman_axis_fragment_is_not_a_series_label() -> None:
    assert matcurvs_tool._looks_like_axis_title("Raman sh") is True
    assert matcurvs_tool._spectrum_type_from_text(
        "Intensity (a.u.) Raman sh"
    ) == ("Raman", "cm^-1")
    candidates = matcurvs_tool._series_color_candidates(
        [
            {
                "text": "Raman sh",
                "cleaned_text": "Raman sh",
                "color_class": "black",
            },
            {
                "text": "SnO,/Gr",
                "cleaned_text": "SnO,/Gr",
                "color_class": "black",
            },
        ]
    )
    assert [item["text"] for item in candidates] == ["SnO,/Gr"]


def test_scientific_axis_titles_route_to_systematic_chart_families() -> None:
    """轴标题解析应覆盖 EIS/GCD/XRD/XPS/XAFS，且不把 Wavenumber 武断判成 FTIR。"""
    assert matcurvs_tool._looks_like_axis_title("Zreal (Ω)") is True
    assert matcurvs_tool._spectrum_type_from_text("Zreal (Ω)") == ("EIS", "ohm")
    assert matcurvs_tool._spectrum_type_from_text(
        "Time/s Potential/V Current direction"
    ) == ("GCD", None)
    assert matcurvs_tool._spectrum_type_from_text(
        "Wavenumber (cm^-1)"
    ) == (None, "cm^-1")
    assert matcurvs_tool._spectrum_type_from_text(
        "Wavenumber (cm^-1) D band G band I_D/I_G"
    ) == ("Raman", "cm^-1")


def _semantic_box(
    center_x: float,
    center_y: float,
    *,
    half_width: float = 28.0,
    half_height: float = 8.0,
) -> list[list[float]]:
    """构造 OCR 中心框，便于语义解析单测不依赖真实模型输出。"""
    return [
        [center_x - half_width, center_y - half_height],
        [center_x + half_width, center_y - half_height],
        [center_x + half_width, center_y + half_height],
        [center_x - half_width, center_y + half_height],
    ]


def _image_semantics_from_rows(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[tuple[str, float, float]],
) -> dict:
    """在隔离缓存中跑一遍语义解析，固定图像尺寸避免依赖真实样本。"""
    image_path = tmp_path / "semantic-case.png"
    image = np.full((500, 640, 3), 255, dtype=np.uint8)
    assert matcurvs_tool.cv2.imwrite(str(image_path), image)
    monkeypatch.setenv("MATCURVS_CACHE_ROOT", str(tmp_path / "cache"))
    payload = {
        "texts": [text for text, _, _ in rows],
        "scores": [0.98 for _ in rows],
        "boxes": [
            _semantic_box(center_x, center_y)
            for _, center_x, center_y in rows
        ],
    }
    monkeypatch.setattr(
        matcurvs_tool,
        "_persistent_ocr_payload",
        lambda *_args, **_kwargs: payload,
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_run_rapid_ocr_payload",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_recover_left_vertical_axis_titles",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_recover_right_legend_ocr",
        lambda *_args, **_kwargs: None,
    )
    return matcurvs_tool._image_semantics(
        str(image_path),
        matcurvs_tool._load_cfg(),
    )


@pytest.mark.parametrize(
    ("rows", "expected_technique", "expected_unit", "expected_kind"),
    [
        (
            [
                ("Sputtering time (s)", 320, 450),
                ("Atomic Concentration (%)", 50, 250),
            ],
            "XPS",
            None,
            "xps_depth_profile",
        ),
        (
            [
                ("Omega (arcsec)", 320, 450),
                ("FWHM (arcsec)", 50, 250),
            ],
            "XRD",
            "arcsec",
            "xrd_rocking_curve",
        ),
        (
            [
                ("R (Å)", 320, 450),
                ("|χ(R)| (Å^-4)", 50, 250),
            ],
            "XAFS",
            "Å",
            "xafs_rspace",
        ),
        (
            [
                ("Energy (eV)", 320, 450),
                ("Normalized absorption", 50, 250),
            ],
            "XAFS",
            "eV",
            "xafs_spectrum",
        ),
        (
            [
                ("Zreal (Ω)", 320, 450),
                ("Zimag (Ω)", 50, 250),
            ],
            "EIS",
            "ohm",
            "eis_spectrum",
        ),
        # ##20261219 qing.zhou [PROJECT-ONLY] [TEST]
        # 波长轴 + 透过率/反射率必须进入 UV-Vis 的独立方向语义，而不是
        # 被 FTIR 或 Generic 抢走。
        (
            [
                ("Wavelength (nm)", 320, 450),
                ("Transmittance (%)", 50, 250),
            ],
            "UV-Vis",
            "nm",
            "uv_vis_transmittance",
        ),
        (
            [
                ("Wavelength (nm)", 320, 450),
                ("Reflectance (%)", 50, 250),
            ],
            "UV-Vis",
            "nm",
            "uv_vis_reflectance",
        ),
    ],
)
def test_specialized_axis_titles_set_figure_kind(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[tuple[str, float, float]],
    expected_technique: str,
    expected_unit: str | None,
    expected_kind: str,
) -> None:
    """专业图型只依赖通用轴标题组合，不按文件名或样本特判。"""
    semantics = _image_semantics_from_rows(tmp_path, monkeypatch, rows)
    assert semantics["technique"] == expected_technique
    assert semantics["axis_unit"] == expected_unit
    assert semantics["figure_kind"] == expected_kind


def test_local_axis_titles_ignore_residual_neighbor_panel_theta(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """相邻 panel 残留的 2θ 不能覆盖当前图的 Wavenumber/Transmittance。"""
    semantics = _image_semantics_from_rows(
        tmp_path,
        monkeypatch,
        [
            ("Wavenumber (cm^-1)", 320, 450),
            ("Transmittance (%)", 50, 250),
            ("2theta (degree)", 320, 30),
        ],
    )
    assert semantics["technique"] == "FTIR"
    assert semantics["figure_kind"] == "ftir_transmittance"
    assert "2theta (degree)" not in semantics["local_axis_titles"]
    assert "2theta (degree)" in semantics["axis_titles"]


def test_rotated_vertical_axis_ocr_maps_back_to_original_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """竖排轴标题旋转 OCR 后必须还原到原图的像素坐标。"""
    image = np.full((200, 300, 3), 255, dtype=np.uint8)

    def fake_ocr(
        *_args,
        upscale: float = 1.0,
        **_kwargs,
    ) -> dict:
        assert upscale == pytest.approx(2.0)
        # 原图框 x=30..50、y=20..60，顺时针旋转并放大 2 倍后的坐标框。
        return {
            "texts": ["Intensity (a.u.)"],
            "scores": [0.91],
            "boxes": [[[278, 60], [358, 60], [358, 100], [278, 100]]],
        }

    monkeypatch.setattr(matcurvs_tool, "_persistent_ocr_payload", fake_ocr)
    recovered = matcurvs_tool._recover_left_vertical_axis_titles(
        image,
        matcurvs_tool._load_cfg(),
        {},
    )
    assert recovered is not None
    assert recovered["texts"] == ["Intensity (a.u.)"]
    box = recovered["boxes"][0]
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    assert min(xs) == pytest.approx(30.0)
    assert max(xs) == pytest.approx(50.0)
    assert min(ys) == pytest.approx(20.0)
    assert max(ys) == pytest.approx(60.0)


def test_right_legend_ocr_maps_back_to_full_image_and_allows_single_element(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """右侧图例放大 OCR 需要恢复全图坐标，并允许 C/O/F 单字母元素。"""
    image = np.full((200, 400, 3), 255, dtype=np.uint8)

    def fake_ocr(
        *_args,
        upscale: float = 1.0,
        **_kwargs,
    ) -> dict:
        assert upscale == pytest.approx(2.0)
        return {
            "texts": ["F"],
            "scores": [0.88],
            "boxes": [[[100, 140], [140, 140], [140, 180], [100, 180]]],
        }

    monkeypatch.setattr(matcurvs_tool, "_persistent_ocr_payload", fake_ocr)
    recovered = matcurvs_tool._recover_right_legend_ocr(
        image,
        matcurvs_tool._load_cfg(),
        {},
    )
    assert recovered is not None
    assert recovered["texts"] == ["F"]
    box = recovered["boxes"][0]
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    assert min(xs) == pytest.approx(322.0)
    assert max(xs) == pytest.approx(342.0)
    assert min(ys) == pytest.approx(70.0)
    assert max(ys) == pytest.approx(90.0)


def test_single_letter_elements_only_enter_legend_candidates_on_right_side() -> None:
    """左侧轴变量 C 不能当样品，右侧图例中的 C/O/F 才允许进入配色候选。"""
    detections = [
        {
            "text": "C",
            "cleaned_text": "C",
            "width": 600,
            "height": 400,
            "center_x": 80,
            "center_y": 200,
            "color_class": "black",
            "ocr_score": 0.98,
        },
        {
            "text": "C",
            "cleaned_text": "C",
            "width": 600,
            "height": 400,
            "center_x": 520,
            "center_y": 100,
            "color_class": "black",
            "ocr_score": 0.96,
        },
        {
            "text": "F",
            "cleaned_text": "F",
            "width": 600,
            "height": 400,
            "center_x": 520,
            "center_y": 140,
            "color_class": "green",
            "ocr_score": 0.94,
        },
    ]
    candidates = matcurvs_tool._series_color_candidates(detections)
    assert [item["text"] for item in candidates] == ["C", "F"]


def test_curve_fragment_filter_removes_short_trace_and_flat_reference() -> None:
    """碎片过滤按跨度和置信度工作，不依赖任何样本名称。"""
    full_a = {
        "label": "curve_1",
        "confidence": 0.90,
        "pixel_points": [[x, 100 + (x % 20)] for x in range(0, 300, 10)],
    }
    full_b = {
        "label": "curve_2",
        "confidence": 0.88,
        "pixel_points": [[x, 220 - (x % 20)] for x in range(0, 300, 10)],
    }
    short = {
        "label": "fragment",
        "confidence": 0.40,
        "pixel_points": [[x, 160] for x in range(40, 55, 2)],
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [full_a, full_b, short],
        figure_kind="xrd_pattern",
        image_height=500,
    )
    assert [curve["label"] for curve in kept] == ["curve_1", "curve_2"]
    assert rejected[0]["reason"] == "low_confidence_short_fragment"

    flat_a = {
        "label": "flat_1",
        "confidence": 0.90,
        "pixel_points": [[x, 300] for x in range(0, 300, 10)],
    }
    flat_b = {
        "label": "flat_2",
        "confidence": 0.90,
        "pixel_points": [[x, 310] for x in range(0, 300, 10)],
    }
    kept_flat, rejected_flat = matcurvs_tool._filter_curve_fragments(
        [full_a, full_b, flat_a, flat_b],
        figure_kind="xrd_pattern",
        image_height=500,
    )
    assert [curve["label"] for curve in kept_flat] == ["curve_1", "curve_2"]
    assert {item["reason"] for item in rejected_flat} == {
        "near_flat_reference_trace"
    }

    xps_kept, xps_rejected = matcurvs_tool._filter_curve_fragments(
        [full_a, full_b, short, flat_a],
        figure_kind="xps_deconvolution",
        image_height=500,
    )
    # XPS 分峰不再整体绕过质量过滤：低置信短碎片和严格水平基线会被清理，
    # 两条真实谱线继续保留。
    assert [curve["label"] for curve in xps_kept] == ["curve_1", "curve_2"]
    assert {item["reason"] for item in xps_rejected} == {
        "low_confidence_short_fragment",
        "near_flat_reference_trace",
    }
    assert matcurvs_tool._spectrum_type_from_text(
        "20 (deg.) Intensity"
    ) == ("XRD", "degree")
    assert matcurvs_tool._spectrum_type_from_text(
        "Two Theta Intensity"
    ) == ("XRD", "degree")
    assert matcurvs_tool._spectrum_type_from_text(
        "Energy (eV) O 1s C 1s"
    ) == ("XPS", "eV")
    assert matcurvs_tool._spectrum_type_from_text(
        "Energy (eV) Normalized absorption"
    ) == ("XAFS", "eV")


def test_plottracer_legend_mask_runs_small_detector_on_cpu(
    tmp_path,
    monkeypatch,
) -> None:
    """可选图例检测必须固定到 CPU，避免长驻进程的 GPU 推理阻塞。"""
    pytest.importorskip("matdeplot")
    image = tmp_path / "chart.png"
    image.write_bytes(b"fake-image")
    checkpoint = tmp_path / "legend.pt"
    checkpoint.write_bytes(b"fake-checkpoint")
    captured = {}

    def _fake_predict_boxes(
        image_path,
        model_checkpoint,
        confidence,
        device=None,
    ):
        captured["device"] = device
        captured["checkpoint"] = str(model_checkpoint)
        return []

    monkeypatch.setattr(
        "matdeplot.detectors._predict_boxes",
        _fake_predict_boxes,
    )
    result = matcurvs_tool._plottracer_legend_masks(
        str(image),
        {
            "use_legend_mask": True,
            "legend_checkpoint": str(checkpoint),
            "legend_mask_confidence": 0.3,
        },
    )

    assert result["status"] == "ok"
    assert captured["device"] == "cpu"


def test_cropped_tick_label_is_recovered_from_regular_spacing() -> None:
    mapping = {
        "kind": "linear",
        "coefficients": [2.2791961125961873, 671.415893767383],
        "ticks": [
            {"pixel": 56.5, "value": 800.0},
            {"pixel": 144.0, "value": 1000.0},
            {"pixel": 232.0, "value": 1200.0},
        ],
    }
    diagnostics = {
        "robust_tick_filter": {
            "rejected_ticks": [
                {"pixel": 309.0, "value": 140.0},
            ],
        },
    }
    repaired = matcurvs_tool._recover_cropped_linear_tick(
        mapping,
        diagnostics,
    )
    assert [tick["value"] for tick in repaired["ticks"]] == [
        800.0,
        1000.0,
        1200.0,
        1400.0,
    ]
    assert repaired["ticks"][-1]["pixel"] == pytest.approx(319.75)
    assert diagnostics["cropped_tick_recovery"]["recovered_value"] == 1400.0


def test_tool_progress_file_is_bounded_and_atomic(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        matcurvs_tool,
        "TOOL_PROGRESS_ROOT",
        tmp_path,
    )
    progress_file = tmp_path / "trace.json"
    matcurvs_tool._write_tool_progress(
        str(progress_file),
        stage="curve_tracing",
        label="正在追踪曲线轨迹",
        progress=0.25,
    )
    payload = json.loads(progress_file.read_text(encoding="utf-8"))
    assert payload["stage"] == "curve_tracing"
    assert payload["detail"] == "正在追踪曲线轨迹"
    assert payload["progress"] == 0.25

    outside = tmp_path.parent / "outside-progress.json"
    matcurvs_tool._write_tool_progress(
        str(outside),
        stage="blocked",
        label="不允许写入",
        progress=0.5,
    )
    assert not outside.exists()


def test_axis_tick_hint_skips_auto_axis_without_y_numbers() -> None:
    detections = [
        {
            "text": text,
            "center_x": x,
            "center_y": y,
        }
        for text, x, y in (
            ("800", 56, 414),
            ("1000", 144, 414),
            ("1200", 232, 414),
        )
    ]
    hints = matcurvs_tool._numeric_axis_tick_hints(
        detections,
        width=326,
        height=463,
    )
    assert hints["bottom_numeric_ticks"] == 3
    assert hints["left_numeric_ticks"] == 0
    assert hints["automatic_axis_plausible"] is False

    detections.extend([
        {"text": "0", "center_x": 35, "center_y": 170},
        {"text": "1", "center_x": 35, "center_y": 125},
        {"text": "2", "center_x": 35, "center_y": 80},
    ])
    hints = matcurvs_tool._numeric_axis_tick_hints(
        detections,
        width=326,
        height=463,
    )
    assert hints["left_numeric_ticks"] == 3
    assert hints["automatic_axis_plausible"] is True


def test_isolated_cache_namespace_disables_global_count_cache(
    tmp_path,
    monkeypatch,
) -> None:
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image-content")
    cache_file = tmp_path / "counts.csv"
    cache_file.write_text(
        "image_id,curve_count\n"
        f"{image.stem},3\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MATCURVS_CACHE_ROOT", str(tmp_path / "cold"))
    assert matcurvs_tool._cached_curve_count(
        str(image),
        {"cache_file": str(cache_file)},
    ) is None


def test_plottracer_quality_requires_count_points_and_coverage() -> None:
    image = (
        "/tmp/matcurvs_l1/images/"
        "00d86d25771a672c3247badbeeda4e07fa8b644cd552780d082eae9db93396fb_1.jpg"
    )
    extracted = {
        "curves": [
            {"pixel_points": [[10, 20], [110, 30]]},
            {"pixel_points": [[10, 30], [100, 40]]},
        ]
    }
    quality = matcurvs_tool._plottracer_quality(image, extracted, 2)
    assert not quality["passed"]
    assert "insufficient_points" in quality["reasons"]


def test_legend_grouping_merges_same_row_fragments_but_keeps_stacked_entries() -> None:
    """图例分组只合并同一行 OCR 碎片，不能把上下排列的同色图例误合并。

    ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    """
    semantics = {
        "image_height": 500,
        "label_color_candidates": [
            {
                "text": "Delithiated",
                "color_class": "blue",
                "center_y": 40,
                "bbox": [[20, 32], [80, 32], [80, 48], [20, 48]],
            },
            {
                "text": "LIA",
                "color_class": "blue",
                "center_y": 41,
                "bbox": [[86, 33], [116, 33], [116, 47], [86, 47]],
            },
            {
                "text": "LC-NMC",
                "color_class": "gray",
                "center_y": 80,
                "bbox": [[20, 72], [80, 72], [80, 88], [20, 88]],
            },
            {
                "text": "30 cycles",
                "color_class": "gray",
                "center_y": 110,
                "bbox": [[20, 102], [90, 102], [90, 118], [20, 118]],
            },
        ],
    }
    count, labels = matcurvs_tool._semantic_legend_group_count(semantics)
    assert count == 3
    assert labels == ["Delithiated LIA", "LC-NMC", "30 cycle"]


def test_deterministic_count_prefers_independent_pixel_tracks(
    tmp_path,
    monkeypatch,
) -> None:
    """图例漏识别时，独立像素轨迹应覆盖低可靠图例数量。

    ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    """
    image = tmp_path / "synthetic.jpg"
    image.write_bytes(b"not-decoded-by-mocked-engine")
    monkeypatch.setattr(
        cv2,
        "imread",
        lambda *args, **kwargs: np.zeros((300, 400, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        lite_engine,
        "extract",
        lambda *args, **kwargs: {
            "curves": [
                {
                    "label": "track_1",
                    "confidence": 0.92,
                    "pixel_points": [[x, 80 + x % 20] for x in range(0, 360)],
                },
                {
                    "label": "track_2",
                    "confidence": 0.90,
                    "pixel_points": [[x, 180 + x % 25] for x in range(0, 360)],
                },
            ]
        },
    )
    semantics = {
        "figure_kind": "energy_curve",
        "technique": "GCD",
        "image_height": 300,
        "label_color_candidates": [
            {
                "text": "Sample A",
                "color_class": "gray",
                "center_y": 20,
                "bbox": [[10, 12], [90, 12], [90, 28], [10, 28]],
            }
        ],
    }
    count, resolution = matcurvs_tool._deterministic_curve_count(
        str(image),
        {},
        semantics,
    )
    assert count == 2
    assert resolution["source"] == "independent_lite_tracks"
    assert resolution["legend_candidate"] == 1


def test_reference_stick_geometry_identifies_unlabeled_xrd_pattern() -> None:
    """无轴标题 XRD 可由成组、覆盖充分的 PDF 参考棒几何证据识别。

    ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    """
    strong = matcurvs_tool._reference_stick_geometry_evidence({
        "metadata": {
            "plot_area": [0, 0, 400, 250],
            "reference_stick_patterns": [{
                "stick_count": 20,
                "x_span_px": 220,
                "continuous_baseline": True,
            }],
        }
    })
    assert strong["detected"] is True
    assert strong["technique"] == "XRD"
    assert strong["x_span_ratio"] == pytest.approx(0.55)

    periodic_wave_like = matcurvs_tool._reference_stick_geometry_evidence({
        "metadata": {
            "plot_area": [0, 0, 400, 250],
            "reference_stick_patterns": [{
                "stick_count": 12,
                "x_span_px": 320,
                "continuous_baseline": True,
            }],
        }
    })
    assert periodic_wave_like["detected"] is False

    weak = matcurvs_tool._reference_stick_geometry_evidence({
        "metadata": {
            "plot_area": [0, 0, 400, 250],
            "reference_stick_patterns": [{
                "stick_count": 2,
                "x_span_px": 20,
            }],
        }
    })
    assert weak["detected"] is False
    assert weak["technique"] is None


def test_cached_reference_stick_geometry_preserves_xrd_semantics() -> None:
    """缓存命中必须从保存的参考棒图案重建 XRD 几何证据。"""
    patterns = [{
        "stick_count": 25,
        "x_span_px": 260.0,
        "continuous_baseline": True,
    }]
    geometry = matcurvs_tool._reference_stick_geometry_from_data({
        "reference_stick_patterns": patterns,
        "plot_area": [20.0, 10.0, 400.0, 300.0],
        "provenance": {},
    })
    assert geometry["detected"] is True
    assert geometry["technique"] == "XRD"
    assert geometry["reason"] == "aligned_reference_stick_pattern"

    semantics = matcurvs_tool._apply_reference_stick_geometry_hint(
        {"figure_kind": "generic_curve", "technique": "Generic"},
        geometry,
    )
    assert semantics["figure_kind"] == "xrd_pattern"
    assert semantics["technique"] == "XRD"
    assert semantics["technique_source"] == "reference_stick_geometry"


def test_trained_foreground_quality_rejects_missing_curves() -> None:
    """前景救援结果少于独立轨迹数时必须回退，不能把少曲线结果当成功。

    ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    """
    quality = matcurvs_tool._trained_foreground_quality(
        [{
            "label": "curve_1",
            "pixel_points": [[x, 20 + x] for x in range(20)],
        }],
        expected_curves=2,
    )
    assert quality["passed"] is False
    assert quality["reasons"] == ["curve_count=1/2"]


def test_count_consensus_uses_minimum_when_models_disagree(monkeypatch) -> None:
    def fake_count(image_path, model, **kwargs):
        value = 4 if model.startswith("qwen2.5") else 3
        return {
            "status": "ok",
            "result": {
                "curve_count": value,
                "latency_seconds": 0.1,
            },
        }

    monkeypatch.setattr(matcurvs_tool, "count_chart_curves", fake_count)
    result = matcurvs_tool.count_chart_curves_consensus("chart.jpg")
    assert result["status"] == "degraded"
    assert result["result"]["curve_count"] == 3
    assert result["result"]["models_agree"] is False
    assert result["result"]["review_required"] is True


def test_count_consensus_lr_policy_prefers_verifier(monkeypatch) -> None:
    def fake_count(image_path, model, **kwargs):
        value = 4 if model.startswith("qwen2.5") else 3
        return {
            "status": "ok",
            "result": {
                "curve_count": value,
                "latency_seconds": 0.1,
            },
        }

    monkeypatch.setattr(matcurvs_tool, "count_chart_curves", fake_count)
    result = matcurvs_tool.count_chart_curves_consensus(
        "chart.jpg",
        selection_policy="lr",
    )
    assert result["result"]["curve_count"] == 3
    assert result["result"]["selection_policy"] == "agreement_or_prefer_verifier_for_lr"


def test_cached_curve_count_reads_cache_not_binary_image(tmp_path) -> None:
    image = tmp_path / "chart.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0binary")
    cache = tmp_path / "counts.csv"
    cache.write_text(
        "image_id,qwen25_k\r\nchart,3\r\n",
        encoding="utf-8",
    )
    assert matcurvs_tool._cached_curve_count(
        str(image),
        {"cache_file": str(cache)},
    ) == 3


def test_fallback_exports_preserve_physical_x_and_pixel_y(tmp_path) -> None:
    payload = {
        "n_curves": 1,
        "curves": [{
            "label": "1",
            "coordinate_space": "x_real_y_pixel",
            "real_points": [[105.9, -173.5], [105.8, -174.0]],
            "pixel_points": [[63.5, 173.5], [64.5, 174.0]],
        }],
    }
    exported = matcurvs_tool._write_curve_exports(
        tmp_path / "curves",
        image_path="chart.jpg",
        data=payload,
        semantics={
            "available": True,
            "technique": "XPS",
            "orbital": "Si 2p",
            "axis_titles": ["Binding Energy(eV)"],
            "labels": ["nano-Si", "Si/C"],
        },
    )
    assert exported["extraction_file"].endswith("extraction.json")
    assert exported["csv_file"].endswith(".csv")
    assert exported["excel_file"].endswith(".xlsx")
    with open(exported["csv_file"], encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["x_real"]) == 105.9
    assert float(row["pixel_y"]) == 173.5
    assert row["coordinate_space"] == "x_real_y_pixel"


def test_curve_summary_uses_real_x_and_positive_pixel_y() -> None:
    curves = matcurvs_tool._summarize_curve_list(
        [{
            "label": "1",
            "coordinate_space": "x_real_y_pixel",
            "real_points": [[105.9, -173.5], [93.1, -181.0]],
            "pixel_points": [[63.5, 173.5], [432.5, 181.0]],
        }],
        {"coordinate_space": "x_real_y_pixel"},
    )
    stats = curves[0]["stats"]
    assert stats["x_min"] == 93.1
    assert stats["x_max"] == 105.9
    assert stats["y_min"] == 173.5
    assert stats["y_max"] == 181.0
    assert curves[0]["real_points"] == []
    assert curves[0]["x_real_y_pixel_points"][0] == [105.9, 173.5]


def test_curve_summary_accepts_cached_coupled_points() -> None:
    curves = matcurvs_tool._summarize_curve_list(
        [{
            "label": "1",
            "coordinate_space": "x_real_y_pixel",
            "x_real_y_pixel_points": [[105.9, 173.5], [93.1, 181.0]],
            "pixel_points": [[63.5, 173.5], [432.5, 181.0]],
        }],
        {"coordinate_space": "x_real_y_pixel"},
    )
    assert curves[0]["stats"]["n"] == 2
    assert curves[0]["stats"]["x_max"] == 105.9


def test_curve_summary_accepts_lite_point_aliases() -> None:
    curves = matcurvs_tool._summarize_curve_list(
        [{
            "coordinate_space": "pixel",
            "points": [[10.0, 50.0], [20.0, 45.0]],
            "pixel_coordinates": [[10.0, 50.0], [20.0, 45.0]],
        }],
        {"coordinate_space": "pixel"},
    )
    assert curves[0]["stats"]["n"] == 2
    assert curves[0]["pixel_points"] == [[10.0, 50.0], [20.0, 45.0]]


def test_calibration_mapping_preserves_pixel_points_and_coupled_x() -> None:
    calibration = {
        "x": {
            "kind": "linear",
            "coefficients": [2.0, 526.0],
            "ticks": [
                {"pixel": 0.0, "value": 526.0},
                {"pixel": 1.0, "value": 528.0},
                {"pixel": 2.0, "value": 530.0},
                {"pixel": 3.0, "value": 532.0},
            ],
        },
        "y": {"kind": "unavailable", "coefficients": [], "ticks": []},
        "diagnostics": {
            "x": {"synthetic_ticks_used": False},
            "y": {"synthetic_ticks_used": True},
        },
    }
    mapped, space = matcurvs_tool._map_curves_to_calibration(
        [{
            "points": [[1.0, 100.0], [2.0, 80.0]],
            "pixel_coordinates": [[1.0, 100.0], [2.0, 80.0]],
            "confidence": 0.9,
        }],
        calibration,
    )
    assert space == "x_real_y_pixel"
    curve = mapped[0]
    assert curve["pixel_points"] == [[1.0, 100.0], [2.0, 80.0]]
    assert curve["x_real_y_pixel_points"] == [[528.0, 100.0], [530.0, 80.0]]


def test_component_filter_does_not_add_background_or_drop_tall_peak() -> None:
    mask = np.zeros((160, 120), dtype=np.uint8)
    rows = np.arange(120)
    curve_y = (135 - 110 * np.exp(-((rows - 60) / 24.0) ** 2)).astype(int)
    points = np.column_stack([rows, curve_y]).astype(np.int32)
    cv2.polylines(mask, [points], False, 1, thickness=3, lineType=cv2.LINE_8)
    filtered = lite_engine.filter_components(mask, min_span_ratio=0.2)
    assert filtered.sum() > 0
    assert np.all(filtered <= mask)


def test_component_filter_drops_rectangular_and_triangular_legend_swatches() -> None:
    """紧邻图例文字的矩形/三角形符号不能进入曲线或 fallback 掩膜。"""
    mask = np.zeros((160, 620), dtype=np.uint8)
    curve = np.column_stack([
        np.arange(30, 590),
        (95 + 2 * np.sin(np.arange(30, 590) / 30.0)).astype(int),
    ]).astype(np.int32)
    cv2.polylines(mask, [curve], False, 1, thickness=2)
    # 矩形色块。
    mask[30:40, 480:489] = 1
    # 三角形色块。
    triangle = np.asarray([[480, 58], [490, 58], [485, 49]], dtype=np.int32)
    cv2.fillConvexPoly(mask, triangle, 1)
    exclude_boxes = [
        [494.0, 25.0, 565.0, 44.0],
        [494.0, 45.0, 565.0, 64.0],
    ]
    filtered = lite_engine.filter_components(
        mask,
        min_span_ratio=0.2,
        exclude_boxes=exclude_boxes,
    )
    assert int(filtered[30:40, 480:489].sum()) == 0
    assert int(filtered[49:59, 480:491].sum()) == 0
    assert int(filtered[90:101, 100:500].sum()) > 0
    assert np.all(filtered <= mask)


def test_skeleton_keeps_thin_noisy_curve_interior_and_filled_edge() -> None:
    """普通谱线不能因竖直噪声跳到包络边缘；面积填充谱仍取上边界。"""
    mask = np.zeros((140, 180), dtype=np.uint8)
    mask[70:72, 20:160] = 1
    mask[45:96, 90] = 1
    points = lite_engine.skeleton_curve(mask, min_coverage=0.1, trace_side="upper")
    by_x = {int(round(x)): float(y) for x, y in points}
    assert 50.0 < by_x[90] < 75.0
    assert 69.0 <= by_x[40] <= 71.0

    filled = np.zeros((140, 180), dtype=np.uint8)
    filled[50:111, 20:160] = 1
    filled_points = lite_engine.skeleton_curve(
        filled,
        min_coverage=0.1,
        trace_side="upper",
    )
    filled_y = [y for x, y in filled_points if 30 <= x <= 150]
    assert filled_y
    assert float(np.median(filled_y)) == pytest.approx(50.0, abs=1.0)


def test_skeleton_rejects_filled_trace_when_thick_runs_have_unstable_endpoints() -> None:
    """厚噪声列不能被误判成面积填充谱。

    真实填充谱的下端沿固定基线延展；普通噪声曲线的上、下端会一起随局部
    走势漂移。旧逻辑只看列厚度，会把这种噪声列取到最上沿，造成整体抬升。
    """
    mask = np.zeros((160, 180), dtype=np.uint8)
    xs = np.arange(20, 160)
    centers = 80.0 + 24.0 * np.sin((xs - 20) / 9.0)
    for x, center in zip(xs, centers):
        top = int(round(center - 12.0))
        bottom = int(round(center + 12.0))
        mask[max(0, top):min(mask.shape[0], bottom + 1), int(x)] = 1

    points = lite_engine.skeleton_curve(
        mask,
        min_coverage=0.1,
        trace_side="upper",
    )
    by_x = {int(round(x)): float(y) for x, y in points}
    sample_x = int(xs[np.argmax(centers)])
    # 列内 40% 分位应位于 24 px 线宽内部，而不是跳到最上沿。
    assert by_x[sample_x] - float(centers[np.argmax(centers)]) > -8.0


def test_component_reference_joins_occluded_segments_and_drops_arrow() -> None:
    """Marker/文字打断的同色断段应聚合，远离主轨迹的箭头不能进入参考。"""
    mask = np.zeros((120, 220), dtype=np.uint8)
    for left, right in ((15, 70), (72, 125), (127, 180)):
        mask[60:62, left:right] = 1
    mask[100:104, 185:209] = 1
    mask[97:107, 204:210] = 1

    reference, selected, component_count = (
        lite_engine._component_reference_trace(mask)
    )

    assert selected is not None and component_count >= 4
    for column in (20, 80, 150):
        assert reference[column] == pytest.approx(60.5, abs=0.5)
        assert selected[60:62, column].any()
    assert not selected[:, 190:].any()


def test_component_reference_gate_rejects_stacked_traces() -> None:
    """同一连通域跨越上下两条曲线且中间大段为空时，不能接管参考。"""
    mask = np.zeros((150, 220), dtype=np.uint8)
    mask[50:53, 20:181] = 1
    mask[90:93, 20:181] = 1
    mask[50:93, 160:163] = 1
    single_values = np.full(mask.shape[1], np.nan, dtype=float)
    for column in range(mask.shape[1]):
        runs = lite_engine._column_runs(np.where(mask[:, column] > 0)[0])
        if len(runs) == 1:
            single_values[column] = float(np.median(runs[0]))
    reference, selected, component_count = (
        lite_engine._component_reference_trace(mask)
    )

    use_component, report = lite_engine._component_reference_gate(
        single_values,
        reference,
        selected,
        component_count,
    )

    assert use_component is False
    assert report["reason"] == "component_is_not_a_filled_trace"
    assert report["component_fill"] < 0.50


def test_component_reference_gate_replaces_arrow_driven_old_reference() -> None:
    """旧单段列只来自同色箭头时，应切到真正连续的弧形主轨迹。"""
    mask = np.zeros((150, 260), dtype=np.uint8)
    mask[67:69, 20:161] = 1
    mask[71:73, 20:161] = 1
    mask[67:73, 20:23] = 1
    mask[67:73, 158:161] = 1
    mask[125:129, 185:230] = 1
    mask[122:132, 225:231] = 1
    single_values = np.full(mask.shape[1], np.nan, dtype=float)
    for column in range(mask.shape[1]):
        runs = lite_engine._column_runs(np.where(mask[:, column] > 0)[0])
        if len(runs) == 1:
            single_values[column] = float(np.median(runs[0]))
    reference, selected, component_count = (
        lite_engine._component_reference_trace(mask)
    )

    use_component, report = lite_engine._component_reference_gate(
        single_values,
        reference,
        selected,
        component_count,
    )
    points = lite_engine.skeleton_curve(mask, min_coverage=0.1)

    assert use_component is True
    assert report["component_fill"] >= 0.50
    assert points
    assert max(float(x) for x, _ in points) <= 160.0
    assert 67.0 <= {int(round(x)): y for x, y in points}[90] <= 73.0


def test_skeleton_keeps_wavy_filled_trace_top_boundary() -> None:
    """真实面积填充谱即使顶部起伏，也应沿固定基线识别并取上边界。"""
    mask = np.zeros((160, 180), dtype=np.uint8)
    xs = np.arange(20, 160)
    tops = (72.0 + 30.0 * np.sin((xs - 20) / 18.0)).astype(int)
    for x, top in zip(xs, tops):
        mask[max(0, int(top)):126, int(x)] = 1

    points = lite_engine.skeleton_curve(
        mask,
        min_coverage=0.1,
        trace_side="upper",
    )
    by_x = {int(round(x)): float(y) for x, y in points}
    sample_x = int(xs[np.argmin(tops)])
    assert by_x[sample_x] == pytest.approx(float(tops[np.argmin(tops)]), abs=2.0)


def test_straight_horizontal_runner_is_removed_and_reports_its_row() -> None:
    """堆叠子图分隔线应被移除，并把真实中线行号返回给调用方审计。"""
    mask = np.zeros((160, 320), dtype=np.uint8)
    xs = np.arange(10, 315)
    curve = np.column_stack([
        xs,
        (70.0 + 9.0 * np.sin((xs - 10) / 22.0)).astype(int),
    ]).astype(np.int32)
    cv2.polylines(mask, [curve], False, 1, thickness=2)
    mask[129:132, :] = 1

    cleaned, rows = lite_engine._strip_straight_horizontal_runners(mask)

    assert rows == [130]
    assert int(cleaned[129:132, :].sum()) == 0
    assert int(cleaned[50:100, 20:300].sum()) > 0
    assert np.all(cleaned <= mask)


def test_straight_horizontal_runner_is_kept_when_it_is_the_only_trace() -> None:
    """整图只有一条真实平坦谱时，不能把数据本身误删成空图。"""
    mask = np.zeros((120, 240), dtype=np.uint8)
    mask[60:63, :] = 1

    cleaned, rows = lite_engine._strip_straight_horizontal_runners(mask)

    assert rows == []
    assert np.array_equal(cleaned, mask)


def test_stacked_monochrome_curves_split_by_connected_trajectory() -> None:
    """上下堆叠曲线的 x 投影必然重叠，但两条独立轨迹不能被 y 全局切碎。"""
    mask = np.zeros((200, 300), dtype=np.uint8)
    xs = np.arange(20, 281)
    upper = np.column_stack([
        xs,
        (52.0 + 8.0 * np.sin((xs - 20) / 18.0)).astype(int),
    ]).astype(np.int32)
    lower = np.column_stack([
        xs,
        (138.0 - 7.0 * np.sin((xs - 20) / 20.0)).astype(int),
    ]).astype(np.int32)
    cv2.polylines(mask, [upper], False, 1, thickness=2)
    cv2.polylines(mask, [lower], False, 1, thickness=2)

    parts = lite_engine._split_stacked_monochrome_mask(mask, target=2)

    assert parts is not None and len(parts) == 2
    upper_ys = np.flatnonzero(parts[0].any(axis=1))
    lower_ys = np.flatnonzero(parts[1].any(axis=1))
    assert float(upper_ys.max()) < 80.0
    assert float(lower_ys.min()) > 110.0
    assert float(parts[0].sum()) > 400.0
    assert float(parts[1].sum()) > 400.0


def test_intersecting_stacked_curves_split_by_run_tracks() -> None:
    """两条同色谱线在峰处相交成一个连通域时，应保持上下两条完整轨迹。"""
    mask = np.zeros((200, 300), dtype=np.uint8)
    xs = np.arange(20, 281)
    top_ys = (88.0 - 12.0 * np.exp(-((xs - 150.0) / 14.0) ** 2)).astype(int)
    bottom_ys = (154.0 - 112.0 * np.exp(-((xs - 150.0) / 11.0) ** 2)).astype(int)
    top_curve = np.column_stack([xs, top_ys]).astype(np.int32)
    bottom_curve = np.column_stack([xs, bottom_ys]).astype(np.int32)
    cv2.polylines(mask, [top_curve], False, 1, thickness=2)
    cv2.polylines(mask, [bottom_curve], False, 1, thickness=2)

    parts = lite_engine._split_stacked_monochrome_mask(mask, target=2)

    assert parts is not None and len(parts) == 2
    # 轨迹掩膜保留峰坡的真实竖直笔画；直接对全部像素求均值会被峰坡
    # 像素数加权（下方原始栅格均值只有约 125.4），不能代表曲线中心。
    # 按列取中位 y 后再求均值，才对应两条曲线的位置。
    center_means = sorted(
        float(np.mean([
            np.median(np.where(part[:, x] > 0)[0])
            for x in range(part.shape[1])
            if np.any(part[:, x] > 0)
        ]))
        for part in parts
    )
    assert center_means[0] < 110.0
    assert center_means[1] > 130.0
    # 远离交叉峰的位置必须分别落在各自的基线附近。
    assert int(parts[0][70:101, 80:111].sum()) > 0
    assert int(parts[1][140:161, 80:111].sum()) > 0


def test_run_track_split_rejects_a_single_trace() -> None:
    """只有一条曲线时不能为了凑目标数拆成上下两份。"""
    mask = np.zeros((160, 260), dtype=np.uint8)
    xs = np.arange(20, 241)
    curve = np.column_stack([
        xs,
        (80.0 + 8.0 * np.sin((xs - 20) / 18.0)).astype(int),
    ]).astype(np.int32)
    cv2.polylines(mask, [curve], False, 1, thickness=2)
    assert lite_engine._split_stacked_run_tracks(mask) is None


def test_skeleton_restores_supported_steep_peak_but_not_single_column_noise() -> None:
    """连续多列支撑的尖峰取峰顶；孤立竖直列只保留线内分位，不跳到极值。"""
    supported = np.zeros((160, 180), dtype=np.uint8)
    supported[120:122, 20:160] = 1
    supported[38:121, 89:92] = 1
    supported_points = lite_engine.skeleton_curve(
        supported,
        min_coverage=0.1,
        trace_side="upper",
    )
    supported_by_x = {int(round(x)): float(y) for x, y in supported_points}
    assert supported_by_x[90] == pytest.approx(38.0, abs=1.0)

    isolated = np.zeros((160, 180), dtype=np.uint8)
    isolated[120:122, 20:160] = 1
    isolated[30:121, 90] = 1
    isolated_points = lite_engine.skeleton_curve(
        isolated,
        min_coverage=0.1,
        trace_side="upper",
    )
    isolated_by_x = {int(round(x)): float(y) for x, y in isolated_points}
    assert 55.0 <= isolated_by_x[90] <= 80.0
    assert isolated_by_x[90] > 45.0


def test_skeleton_does_not_snap_steep_slope_to_vertical_extreme() -> None:
    """陡峭峰坡上的长竖段不是峰尖，应沿真实线中心而不是跳到线段上沿。"""
    mask = np.zeros((180, 220), dtype=np.uint8)
    polyline = np.asarray([
        [20, 25],
        [35, 25],
        [85, 140],
        [185, 140],
    ], dtype=np.int32)
    cv2.polylines(mask, [polyline], False, 1, thickness=7)

    points = lite_engine.skeleton_curve(
        mask,
        min_coverage=0.1,
        trace_side="upper",
    )
    by_x = {int(round(x)): float(y) for x, y in points}
    assert by_x[40] < by_x[60] < by_x[80]
    for x in (45, 55, 65, 75):
        run = np.where(mask[:, x] > 0)[0]
        assert by_x[x] > float(run.min()) + 5.0


def test_skeleton_keeps_curve_continuity_against_boxed_text_run(monkeypatch) -> None:
    # ##20261219 qing.zhou [PROJECT-ONLY] [TEST] [GENERALIZABLE]
    # 峰区多列同时含有标注文字和曲线时，插值参考可能被远端高竖段带向
    # 文字高度。OCR 框内候选只有在找不到框外连续段时才能接管；上一列
    # 已确认的框外曲线在本列仍有相接墨迹时，应继续沿曲线而不是跳进文字。
    monkeypatch.setattr(
        lite_engine,
        "_component_reference_gate",
        lambda *args, **kwargs: (False, {"accepted": False}),
    )
    mask = np.zeros((180, 100), dtype=np.uint8)
    mask[150:153, 5:96] = 1
    mask[40:44, 30:56] = 1
    mask[0:66, 56] = 1

    points = lite_engine.skeleton_curve(
        mask,
        min_coverage=0.1,
        trace_side="upper",
        exclude_boxes=[[28.0, 36.0, 57.0, 48.0]],
    )
    by_x = {int(round(x)): float(y) for x, y in points}
    for x in range(30, 55):
        assert by_x[x] > 120.0


def test_faint_frame_antialias_row_is_removed_but_dark_curve_is_kept() -> None:
    """图框浅灰残行应清理；贴边真实深色谱线必须保留。"""
    faint = np.full((90, 120, 3), 255, dtype=np.uint8)
    faint[3, :, :] = 240
    cleared_rows, _ = lite_engine._clear_frame_antialias_residuals(
        faint,
        [2],
        [],
    )
    assert cleared_rows == [3]
    assert int(faint[3].min()) == 255

    dark_curve = np.full((90, 120, 3), 255, dtype=np.uint8)
    dark_curve[3, 8:112, :] = 25
    cleared_rows, _ = lite_engine._clear_frame_antialias_residuals(
        dark_curve,
        [2],
        [],
    )
    assert cleared_rows == []
    assert int(dark_curve[3, 60, 0]) == 25


def test_split_axis_digit_ocr_is_merged_before_calibration() -> None:
    """OCR 把 10/20/30/80 拆成单字符时，必须恢复多位数刻度而非拟合 1~8。"""
    def axis_detection(text: str, cx: float, cy: float = 875.0) -> dict:
        return {
            "text": text,
            "cleaned_text": text,
            "bbox": [cx - 9.0, cy - 10.0, cx + 9.0, cy + 10.0],
            "center_x": cx,
            "center_y": cy,
            "ocr_score": 0.95,
        }

    detections = [
        axis_detection("1", 34.5, 875.5),
        axis_detection("0", 59.5, 875.0),
        axis_detection("2", 172.0, 875.0),
        axis_detection("0", 197.5, 875.0),
        axis_detection("3", 308.5, 875.0),
        axis_detection("0", 336.0, 875.0),
        axis_detection("8", 999.5, 874.5),
        axis_detection("0", 1023.0, 874.5),
    ]
    fit = matcurvs_tool._calibrate_x_from_semantic_ticks(
        SimpleNamespace(x_axis=(55.0, 858.0, 1020.0, 858.0)),
        (1100, 1060, 3),
        {"available": True, "text_detections": detections},
        technique="XRD",
        plot_area=(55.0, 0.0, 1020.0, 858.0),
    )
    assert fit is not None
    values = sorted(float(tick["value"]) for tick in fit["mapping"]["ticks"])
    assert values == [10.0, 20.0, 30.0, 80.0]
    assert len(fit["diagnostics"]["split_tick_merges"]) == 4
    assert fit["quality"]["normalized_residual"] < 0.01


def test_uniform_single_digit_ticks_are_not_merged() -> None:
    """等间距单数字刻度（0,2,4,6,8）不能被误合并成两位数。"""
    detections = [
        {
            "text": text,
            "cleaned_text": text,
            "bbox": [cx - 5.0, 865.0, cx + 5.0, 885.0],
            "center_x": cx,
            "center_y": 875.0,
            "ocr_score": 0.95,
        }
        for text, cx in zip(["0", "2", "4", "6", "8"], [60, 160, 260, 360, 460])
    ]
    fit = matcurvs_tool._calibrate_x_from_semantic_ticks(
        SimpleNamespace(x_axis=(40.0, 858.0, 500.0, 858.0)),
        (1100, 560, 3),
        {"available": True, "text_detections": detections},
        technique="Generic",
        plot_area=(40.0, 0.0, 500.0, 858.0),
    )
    assert fit is not None
    values = sorted(float(tick["value"]) for tick in fit["mapping"]["ticks"])
    assert values == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert fit["diagnostics"]["split_tick_merges"] == []


def test_axis_reliable_rejects_high_linearization_residual() -> None:
    mapping = {"kind": "linear", "coefficients": [0.1, 0.0], "ticks": []}
    diagnostics = {"synthetic_ticks_used": False}
    bad = {
        "calibrated": True,
        "confidence": 0.93,
        "tick_count": 4,
        "normalized_residual": 0.02,
    }
    good = {**bad, "normalized_residual": 0.004}
    assert matcurvs_tool._axis_reliable(mapping, bad, diagnostics) is False
    assert matcurvs_tool._axis_reliable(mapping, good, diagnostics) is True


def test_axis_reliable_accepts_certified_two_endpoint_linear_mapping() -> None:
    slope = 10.0 / 546.0
    intercept = -62.0 * slope
    mapping = {
        "kind": "linear",
        "coefficients": [slope, intercept],
        "ticks": [
            {"pixel": 62.0, "value": 0.0},
            {"pixel": 608.0, "value": 10.0},
        ],
    }
    quality = matcurvs_tool._axis_mapping_quality(mapping)
    uncertified = {"synthetic_ticks_used": False, "robust_tick_filter": {}}
    certified = {
        "synthetic_ticks_used": False,
        "robust_tick_filter": {
            "selected_tick_count": 2,
            "two_tick_endpoint_certified": True,
            "reason": "two_tick_endpoint_linear_certified",
        },
    }

    assert matcurvs_tool._axis_reliable(mapping, quality, uncertified) is False
    assert matcurvs_tool._axis_reliable(mapping, quality, certified) is True


def test_spectrum_peak_analysis_reports_binding_energy() -> None:
    x = np.linspace(94.0, 106.0, 240)
    y = -(
        np.exp(-0.5 * ((x - 99.5) / 0.45) ** 2)
        + 0.35 * np.exp(-0.5 * ((x - 103.0) / 0.7) ** 2)
    )
    curves = [{
        "label": "1",
        "coordinate_space": "x_real_y_pixel",
        "x_real_y_pixel_points": [
            [float(xv), float(yv)] for xv, yv in zip(x, y)
        ],
    }]
    analysis = matcurvs_tool._analyze_spectrum_peaks(
        curves,
        {
            "technique": "XPS",
            "axis_unit": "eV",
            "series_labels": ["Si/C"],
        },
    )
    peaks = analysis[0]["peaks"]
    assert analysis[0]["series"] == "Si/C"
    assert any(abs(peak["binding_energy_eV"] - 99.5) < 0.2 for peak in peaks)


def test_raman_peak_analysis_uses_raman_shift_unit() -> None:
    x = np.linspace(200.0, 1200.0, 300)
    y = -(
        np.exp(-0.5 * ((x - 280.0) / 20.0) ** 2)
        + 0.7 * np.exp(-0.5 * ((x - 400.0) / 18.0) ** 2)
        + 0.8 * np.exp(-0.5 * ((x - 980.0) / 25.0) ** 2)
    )
    curves = [{
        "label": "1",
        "coordinate_space": "x_real_y_pixel",
        "x_real_y_pixel_points": [
            [float(xv), float(yv)] for xv, yv in zip(x, y)
        ],
    }]
    analysis = matcurvs_tool._analyze_spectrum_peaks(
        curves,
        {
            "technique": "Raman",
            "axis_unit": "cm^-1",
            "series_labels": ["Urchin-VS4"],
        },
    )
    peak = analysis[0]["peaks"][0]
    assert peak["peak_unit"] == "cm^-1"
    assert "raman_shift_cm1" in peak
    assert "binding_energy_eV" not in peak


def test_rietveld_ocr_roles_support_aliases_and_chinese_labels() -> None:
    for text in ("Simulated", "Calculated", "Ycalc", "模拟谱"):
        assert matcurvs_tool._rietveld_role_from_text(text) == "Sim"
    for text in ("Experimental", "Observed", "Yobs", "实验谱"):
        assert matcurvs_tool._rietveld_role_from_text(text) == "Exp"
    for text in ("Difference", "Residual", "差谱", "残差"):
        assert matcurvs_tool._rietveld_role_from_text(text) == "Difference"
    for text in ("Observed Reflections", "Bragg ticks", "反射位置"):
        assert matcurvs_tool._rietveld_role_from_text(text) == "Reflections"


def test_rietveld_role_binding_does_not_hardcode_blue_red_green() -> None:
    roles = [
        {
            "role": "Sim",
            "text": "Sim",
            "center_x": 30,
            "center_y": 20,
            "color_class": "green",
            "color_bgr": (40.0, 185.0, 45.0),
            "ocr_score": 0.95,
        },
        {
            "role": "Exp",
            "text": "Exp",
            "center_x": 30,
            "center_y": 45,
            "color_class": "blue",
            "color_bgr": (210.0, 45.0, 45.0),
            "ocr_score": 0.94,
        },
        {
            "role": "Difference",
            "text": "Difference",
            "center_x": 30,
            "center_y": 70,
            "color_class": "red",
            "color_bgr": (40.0, 40.0, 220.0),
            "ocr_score": 0.93,
        },
    ]
    candidates = [
        {
            "label": "curve_1",
            "color_class": "red",
            "color_bgr": (40.0, 40.0, 220.0),
            "median_y": 160.0,
            "confidence": 0.80,
            "pixel_points": [[0, 160], [10, 161], [20, 160]],
        },
        {
            "label": "curve_2",
            "color_class": "blue",
            "color_bgr": (210.0, 45.0, 45.0),
            "median_y": 100.0,
            "confidence": 0.80,
            "pixel_points": [[0, 100], [10, 101], [20, 99]],
        },
        {
            "label": "curve_3",
            "color_class": "green",
            "color_bgr": (40.0, 185.0, 45.0),
            "median_y": 70.0,
            "confidence": 0.80,
            "pixel_points": [[0, 70], [10, 71], [20, 69]],
        },
    ]
    bindings = matcurvs_tool._bind_rietveld_roles(candidates, roles)
    by_label = {item["label"]: item for item in bindings}
    assert set(by_label) == {"Sim", "Exp", "Difference"}
    assert by_label["Sim"]["color_class"] == "green"
    assert by_label["Exp"]["color_class"] == "blue"
    assert by_label["Difference"]["color_class"] == "red"
    assert all(
        item["role_binding"]["color_match"] is True
        for item in bindings
    )


def test_same_colour_mask_can_trace_multiple_curves() -> None:
    image = np.full((220, 360, 3), 255, dtype=np.uint8)
    mask = np.zeros((220, 360), dtype=np.uint8)
    xs = np.arange(35, 325)
    upper = np.rint(68 + 10 * np.sin(xs / 28.0)).astype(int)
    lower = np.rint(145 + 8 * np.cos(xs / 31.0)).astype(int)
    for x, y in zip(xs, upper):
        image[max(0, y - 1):y + 2, int(x)] = (210, 45, 45)
        mask[max(0, y - 1):y + 2, int(x)] = 255
    for x, y in zip(xs, lower):
        image[max(0, y - 1):y + 2, int(x)] = (210, 45, 45)
        mask[max(0, y - 1):y + 2, int(x)] = 255
    tracks = matcurvs_tool._trace_mask_tracks(
        image,
        mask,
        (20, 20, 340, 195),
        family="blue",
        expected_count=2,
        max_tracks=4,
        color_group_id="color_group_1",
    )
    assert len(tracks) == 2
    medians = sorted(float(item["median_y"]) for item in tracks)
    assert medians[0] < 90
    assert medians[1] > 125
    assert all(
        item["dedupe_method"] == "x_aligned_curve_similarity"
        for item in tracks
    )


def test_single_role_trace_does_not_split_overlapping_peak_runs() -> None:
    # ##20261221 qing.zhou [PROJECT-ONLY] [TEST]
    # 一个已知单曲线颜色组遇到陡峰时，同列 apex/body 两个像素簇不能生成
    # 伪第二轨迹。旧逻辑会让 apex 分支抢走后续高平台，导致主轨迹半途截断。
    image = np.full((220, 360, 3), 255, dtype=np.uint8)
    mask = np.zeros((220, 360), dtype=np.uint8)
    frame = (20, 20, 340, 195)
    for x in range(30, 260):
        mask[150:152, x] = 255
        image[150:152, x] = (200, 60, 60)
    for start in range(100, 260, 20):
        for x in range(start, start + 5):
            mask[110:112, x] = 255
            image[110:112, x] = (200, 60, 60)
        mask[150:152, start] = 255
        image[150:152, start] = (200, 60, 60)
    for x in range(260, 330):
        mask[110:112, x] = 255
        image[110:112, x] = (200, 60, 60)

    tracks = matcurvs_tool._trace_mask_tracks(
        image,
        mask,
        frame,
        family="red",
        expected_count=1,
        max_tracks=4,
        color_group_id="color_group_1",
    )

    assert len(tracks) == 1
    points = np.asarray(tracks[0]["pixel_points"], dtype=float)
    assert float(points[:, 0].min()) == 30.0
    assert float(points[:, 0].max()) == 329.0
    assert tracks[0]["observations"] == 300


def test_single_role_trace_bridges_steep_initial_drop() -> None:
    # ##20261221 qing.zhou [PROJECT-ONLY] [TEST]
    # 单角色虚线/谱线可能在起始处陡降；容量固定为 1 后应沿原轨迹跨过，
    # 而不是因 downward threshold 过小把真实曲线拆成后段新轨迹。
    image = np.full((220, 360, 3), 255, dtype=np.uint8)
    mask = np.zeros((220, 360), dtype=np.uint8)
    frame = (20, 20, 340, 195)
    mask[40:42, 30] = 255
    image[40:42, 30] = (200, 60, 60)
    for x in range(43, 300):
        mask[80:82, x] = 255
        image[80:82, x] = (200, 60, 60)

    tracks = matcurvs_tool._trace_mask_tracks(
        image,
        mask,
        frame,
        family="red",
        expected_count=1,
        max_tracks=4,
        color_group_id="color_group_1",
    )

    assert len(tracks) == 1
    points = np.asarray(tracks[0]["pixel_points"], dtype=float)
    assert float(points[:, 0].min()) == 30.0
    assert float(points[:, 0].max()) == 299.0
    assert tracks[0]["observations"] == 258


def test_opponent_colour_mask_keeps_pure_saturated_red() -> None:
    image = np.zeros((6, 6, 3), dtype=np.uint8)
    image[:, :] = (0, 0, 255)
    vector = matcurvs_tool._opponent_color_vector((0, 0, 255))
    mask = matcurvs_tool._opponent_color_mask(image, vector)
    assert int(np.count_nonzero(mask)) == 36


def test_bragg_formula_and_uncalibrated_guard() -> None:
    distance, status = matcurvs_tool._bragg_d_spacing(30.0, 1.5406)
    assert distance == pytest.approx(2.9762, abs=0.001)
    assert status == "estimated_Bragg_law"
    none_distance, none_status = matcurvs_tool._bragg_d_spacing(None, 1.5406)
    assert none_distance is None
    assert none_status == "not_computed_x_axis_uncalibrated"


def test_full_image_ocr_x_axis_fallback_recovers_linear_mapping() -> None:
    axes = SimpleNamespace(x_axis=(20.0, 180.0, 300.0, 180.0))
    detections = [
        {
            "text": str(value),
            "cleaned_text": str(value),
            "bbox": [pixel - 8, 186, pixel + 8, 198],
            "ocr_score": 0.95,
        }
        for value, pixel in ((5, 30), (10, 100), (15, 170), (20, 240))
    ]
    detections.append({
        "text": "99",
        "cleaned_text": "99",
        "bbox": [270, 100, 290, 112],
        "ocr_score": 0.99,
    })
    calibrated = matcurvs_tool._calibrate_x_from_semantic_ticks(
        axes,
        (220, 360),
        {"available": True, "text_detections": detections},
    )
    assert calibrated is not None
    mapping = calibrated["mapping"]
    assert mapping["kind"] == "linear"
    assert len(mapping["ticks"]) == 4
    assert matcurvs_tool._map_axis_value(mapping, 310.0) == pytest.approx(
        25.0,
        abs=0.2,
    )
    assert calibrated["diagnostics"]["synthetic_ticks_used"] is False
    assert calibrated["diagnostics"]["selected_method"] == "full_image_ocr_ticks"


def test_semantic_ocr_keeps_blank_detection_aligned_with_boxes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Whitespace OCR entries must not shift tick text onto another box."""
    image_path = tmp_path / "rietveld-axis.png"
    image = np.full((240, 340, 3), 255, dtype=np.uint8)
    assert matcurvs_tool.cv2.imwrite(str(image_path), image)
    monkeypatch.setenv("MATCURVS_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(
        matcurvs_tool,
        "_persistent_ocr_payload",
        lambda *_args, **_kwargs: {
            "texts": ["Sim", " ", "5", "10", "15", "2theta (degree)"],
            "scores": [0.99, 0.40, 0.99, 0.99, 0.99, 0.99],
            "boxes": [
                [[20, 20], [60, 20], [60, 30], [20, 30]],
                [[0, 0], [1, 0], [1, 1], [0, 1]],
                [[52, 180], [68, 180], [68, 195], [52, 195]],
                [[96, 180], [124, 180], [124, 195], [96, 195]],
                [[141, 180], [169, 180], [169, 195], [141, 195]],
                [[200, 210], [300, 210], [300, 225], [200, 225]],
            ],
        },
    )
    semantics = matcurvs_tool._image_semantics(
        str(image_path),
        matcurvs_tool._load_cfg(),
    )
    by_text = {
        item["text"]: item
        for item in semantics["text_detections"]
    }
    assert by_text["5"]["bbox"] == [[52, 180], [68, 180], [68, 195], [52, 195]]
    assert by_text["10"]["bbox"] == [[96, 180], [124, 180], [124, 195], [96, 195]]
    assert by_text["15"]["bbox"] == [[141, 180], [169, 180], [169, 195], [141, 195]]
    calibrated = matcurvs_tool._calibrate_x_from_semantic_ticks(
        SimpleNamespace(x_axis=(40.0, 170.0, 300.0, 170.0)),
        image.shape,
        semantics,
    )
    assert calibrated is not None
    ticks = {
        item["value"]: item["pixel"]
        for item in calibrated["mapping"]["ticks"]
    }
    assert ticks == {
        5.0: pytest.approx(60.0),
        10.0: pytest.approx(110.0),
        15.0: pytest.approx(155.0),
    }


def test_rietveld_local_hybrid_is_ok_when_x_calibrated_even_without_y_ticks() -> None:
    mapping = {
        "kind": "linear",
        "coefficients": [0.1, 0.0],
        "ticks": [
            {"pixel": 100.0, "value": 10.0},
            {"pixel": 200.0, "value": 20.0},
            {"pixel": 300.0, "value": 30.0},
        ],
    }
    data = {
        "calibration": {
            "calibrated": True,
            "x_axis_calibrated": True,
            "y_axis_calibrated": False,
            "coordinate_space": "x_real_y_pixel",
            "x": mapping,
            "x_quality": {
                "calibrated": True,
                "confidence": 0.93,
                "tick_count": 3,
            },
            "diagnostics": {
                "x": {"synthetic_ticks_used": False, "selected_tick_count": 3},
                "y": {"selected_tick_count": 0},
            },
        },
        "curve_completeness": {"passed": True},
    }
    status, reasons = matcurvs_tool._local_curve_status(
        data,
        "rietveld_semantic_hybrid",
    )
    assert status == "ok"
    assert reasons == []
    assert matcurvs_tool._curve_degradation_reasons(
        data,
        "rietveld_semantic_hybrid",
    ) == []


def test_bragg_marker_detector_finds_aligned_ticks_only() -> None:
    image = np.full((220, 360, 3), 255, dtype=np.uint8)
    for x in (80, 140, 200, 260):
        image[148:160, x - 1:x + 2] = (0, 0, 0)
    mapping = {
        "kind": "linear",
        "coefficients": [0.2, 0.0],
        "ticks": [
            {"pixel": 80.0, "value": 16.0},
            {"pixel": 140.0, "value": 28.0},
            {"pixel": 200.0, "value": 40.0},
        ],
    }
    calibration = {
        "calibrated": True,
        "x_axis_calibrated": True,
        "x": mapping,
        "x_quality": {"calibrated": True, "confidence": 0.9, "tick_count": 3},
        "diagnostics": {"x": {"synthetic_ticks_used": False}},
    }
    markers = matcurvs_tool._bragg_reflection_markers(
        image,
        (20, 20, 340, 190),
        calibration,
        semantics={"text_detections": []},
        curves=[],
        reflection_role=None,
    )
    assert len(markers) == 4
    assert [
        float(item["two_theta_degree"]) for item in markers
    ] == pytest.approx([16.1, 28.1, 40.1, 52.1], abs=0.15)
    assert all("d_spacing_angstrom" not in item for item in markers)


def test_filled_gray_spectrum_splits_without_splitting_monochrome_stack() -> None:
    """灰度填充谱拆成轮廓和中灰填充，但纯灰度掩膜不再被堆叠规则误拆。

    ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    该用例覆盖两条通用边界：填充灰谱应直接进入拆分后的双掩膜分支；
    相邻色相堆叠拆分只允许彩色像素，不能处理灰度谱。
    """
    height, width = 260, 400
    roi = np.full((height, width, 3), 255, dtype=np.uint8)
    xs = np.arange(50, 350)
    top = np.rint(90 + 30 * np.sin((xs - 50) / 40.0)).astype(int)
    for x, top_y in zip(xs, top):
        roi[top_y + 2:190, x] = 135
        roi[top_y:top_y + 3, x] = 25
    roi[190:193, 45:355] = 25

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    achromatic = (
        (gray < 190)
        & (hsv[:, :, 1] <= 32)
        & (hsv[:, :, 2] < 253)
    )
    split = lite_engine._split_filled_achromatic_mask(achromatic, gray)
    assert split is not None
    assert len(split) == 2
    assert lite_engine.separate_by_color(roi)
    masks = lite_engine.separate_by_color(roi)
    assert len(masks) == 2

    stacked = np.zeros((140, 220), dtype=np.uint8)
    columns = np.arange(15, 205)
    upper_y = np.rint(42 + 6 * np.sin(columns / 18.0)).astype(int)
    lower_y = np.rint(88 + 6 * np.cos(columns / 21.0)).astype(int)
    for x, y in zip(columns, upper_y):
        stacked[y:y + 2, x] = 1
    for x, y in zip(columns, lower_y):
        stacked[y:y + 2, x] = 1
    assert lite_engine._split_stacked_fullwidth_components(
        stacked,
        colored_support=np.zeros_like(stacked, dtype=bool),
    ) is None
    colored_parts = lite_engine._split_stacked_fullwidth_components(
        stacked,
        colored_support=stacked > 0,
    )
    assert colored_parts is not None
    assert len(colored_parts) == 2


def test_annotation_inset_and_reference_stick_rules_are_shape_based() -> None:
    """注释箭头、密实插图与贴底参考棒按几何结构识别，不依赖样本名称。"""
    height, width = 220, 320
    annotation = np.zeros((height, width), dtype=np.uint8)
    text = np.zeros((height, width), dtype=bool)
    annotation[18:58, 18:168] = 1
    text[18:58, 18:168] = True
    annotation[90:93, 110:190] = 1
    annotation[140:143, 30:100] = 1
    assert lite_engine._is_annotation_dominant_mask(annotation, text) is True
    annotation[90:125, 110:190] = 1
    assert lite_engine._is_annotation_dominant_mask(annotation, text) is False

    inset = np.zeros((height, width), dtype=np.uint8)
    for y in (28, 58):
        for x in (30, 58):
            inset[y:y + 20, x:x + 20] = 1
    assert lite_engine._is_dense_inset_mask(inset) is True
    thin = np.zeros((height, width), dtype=np.uint8)
    for offset in (30, 70, 110, 150):
        for x in range(offset, offset + 28):
            y = 120 + int(round(8 * np.sin((x - offset) / 5.0)))
            thin[y:y + 2, x] = 1
    assert lite_engine._is_dense_inset_mask(thin) is False

    sticks = np.zeros((220, 220), dtype=np.uint8)
    for x in (35, 70, 105, 140, 175):
        sticks[150:190, x:x + 3] = 1
    trace = lite_engine._reference_stick_curve(sticks)
    assert trace is not None
    assert trace["stick_count"] == 5
    assert len(trace["stick_positions_px"]) == 5
    assert lite_engine._has_reference_legend(["JCPDS 15-0206"]) is True
    assert lite_engine._has_reference_legend(["Sample A", "Sample B"]) is False


def test_fragment_filter_preserves_multi_run_partial_curve() -> None:
    """部分遮挡但含两段连续轨迹的真实曲线应保留，稀疏注释碎片应删除。

    ##20261217 qing.zhou [PROJECT-ONLY] [TEST]
    这里同时覆盖新增的“第二长连续段”条件与坐标轴离群跳跃规则，防止把
    多色重叠谱中的短真实曲线误删，也防止残余坐标轴被计为独立曲线。
    """
    full_a = {
        "label": "curve_1",
        "confidence": 0.92,
        "pixel_points": [[x, 90 + (x % 24)] for x in range(0, 501, 2)],
    }
    full_b = {
        "label": "curve_2",
        "confidence": 0.90,
        "pixel_points": [[x, 250 - (x % 30)] for x in range(0, 501, 2)],
    }
    partial_y = [
        [x, 120 + (x - 100) % 90] for x in range(100, 161)
    ] + [
        [x, 210 + (x - 300) % 85] for x in range(300, 371)
    ]
    partial = {
        "label": "partial",
        "confidence": 0.66,
        "pixel_points": partial_y,
    }
    sparse_annotation = {
        "label": "annotation",
        "confidence": 0.65,
        "pixel_points": (
            [[x, 165 + (x % 7)] for x in range(100, 171)]
            + [[x, 140] for x in (205, 245, 285, 325, 365)]
        ),
    }
    axis_excursion = {
        "label": "axis",
        "confidence": 0.90,
        "pixel_points": (
            [[x, 400] for x in range(0, 501, 2)]
            + [[0, 40], [200, 35], [500, 45]]
        ),
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [full_a, full_b, partial, sparse_annotation, axis_excursion],
        figure_kind="energy_curve",
        image_height=500,
    )
    assert [curve["label"] for curve in kept] == [
        "curve_1",
        "curve_2",
        "partial",
    ]
    reasons = {item["reason"] for item in rejected}
    assert reasons == {
        "sparse_low_confidence_trace",
        "sparse_axis_excursion",
    }


def test_filter_removes_xps_fit_baseline_and_strict_flat_reference() -> None:
    """XPS 拟合基线和严格水平参考线均不应当作独立化学曲线。"""
    component_a = {
        "label": "component_a",
        "confidence": 0.90,
        "pixel_points": [[x, 120 + int(70 * abs(np.sin(x / 35.0)))] for x in range(0, 360, 2)],
    }
    component_b = {
        "label": "component_b",
        "confidence": 0.88,
        "pixel_points": [[x, 180 + int(60 * abs(np.cos(x / 42.0)))] for x in range(0, 360, 2)],
    }
    baseline = {
        "label": "baseline",
        "confidence": 0.94,
        "pixel_points": [[x, 290] for x in range(0, 361, 2)],
    }
    xps_kept, xps_rejected = matcurvs_tool._filter_curve_fragments(
        [component_a, component_b, baseline],
        figure_kind="xps_deconvolution",
        image_height=500,
    )
    assert [curve["label"] for curve in xps_kept] == [
        "component_a",
        "component_b",
    ]
    assert [item["reason"] for item in xps_rejected] == ["xps_fit_baseline"]

    tilted = {
        "label": "tilted",
        "confidence": 0.84,
        "pixel_points": [[x, 310 + int(round(x * 0.035))] for x in range(0, 360, 2)],
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [component_a, component_b, baseline, tilted],
        figure_kind="energy_curve",
        image_height=500,
    )
    assert "baseline" not in {curve["label"] for curve in kept}
    assert "tilted" in {curve["label"] for curve in kept}
    assert any(item["reason"] == "near_flat_reference_trace" for item in rejected)


def test_semantic_y_axis_recovers_noisy_leading_digits_and_real_coordinates() -> None:
    """左侧 OCR 的 0000/0001 应按等间距刻度共识恢复，而不是丢弃真实 y 轴。"""
    def detection(text: str, pixel_y: float) -> dict:
        return {
            "text": text,
            "cleaned_text": text,
            "raw_text": text,
            "bbox": [65.0, pixel_y - 6.0, 95.0, pixel_y + 6.0],
            "center_x": 80.0,
            "center_y": pixel_y,
            "ocr_score": 0.9,
        }

    semantics = {
        "available": True,
        "text_detections": [
            detection("9000", 30.0),
            detection("8000", 80.0),
            detection("7000", 130.0),
            detection("0000", 230.0),
            detection("0001", 430.0),
        ],
    }
    fit = matcurvs_tool._calibrate_y_from_semantic_ticks(
        (520, 520),
        semantics,
        (100.0, 20.0, 470.0, 470.0),
    )
    assert fit is not None
    quality = matcurvs_tool._axis_mapping_quality(fit["mapping"])
    assert matcurvs_tool._axis_reliable(
        fit["mapping"],
        quality,
        fit["diagnostics"],
    ) is True
    assert fit["diagnostics"]["y_tick_range"] == [1000.0, 9000.0]
    assert fit["diagnostics"]["y_direction"] == "decreasing"
    recovered = {
        item["raw_text"]: item["recovered_value"]
        for item in fit["diagnostics"]["recovered_tick_labels"]
    }
    assert recovered["0000"] == 5000.0
    assert recovered["0001"] == 1000.0


def test_semantic_y_axis_recovers_trailing_hyphen_and_one_missing_tick() -> None:
    """OCR 尾部连字符和单个缺刻度不应让整条清晰 y 轴作废。"""
    parsed, recovery = matcurvs_tool._parse_semantic_axis_tick("1500-")
    assert parsed == 1500.0
    assert recovery is not None
    assert recovery["method"] == "trailing_hyphen_removed"
    assert matcurvs_tool._parse_semantic_axis_tick("-500")[0] == -500.0
    assert matcurvs_tool._parse_semantic_axis_tick("1-2")[0] is None

    def detection(text: str, pixel_y: float) -> dict:
        return {
            "text": text,
            "cleaned_text": text,
            "bbox": [42.0, pixel_y - 8.0, 86.0, pixel_y + 8.0],
            "center_x": 64.0,
            "center_y": pixel_y,
            "ocr_score": 0.95,
        }

    semantics = {
        "available": True,
        "text_detections": [
            detection("2500", 67.5),
            detection("2000", 124.5),
            # 1500 被 OCR 完全漏掉，单独验证等差格点恢复。
            detection("1000", 239.0),
            detection("500", 293.0),
            detection("0", 351.5),
        ],
    }
    fit = matcurvs_tool._calibrate_y_from_semantic_ticks(
        (423, 404),
        semantics,
        (82.0, 70.0, 384.0, 353.0),
    )
    assert fit is not None
    assert fit["diagnostics"]["selected_tick_count"] == 5
    assert fit["diagnostics"]["y_tick_range"] == [0.0, 2500.0]
    assert fit["diagnostics"]["y_direction"] == "decreasing"


def test_parameter_labels_and_duplicate_subscripts_are_normalized() -> None:
    # 参数图例只在明确图例语境中启用；化学式重复下标则应无损折叠。
    assert matcurvs_tool._looks_like_material_label("x=0.0") is False
    assert matcurvs_tool._looks_like_material_label(
        "x=0.0",
        allow_parameter_label=True,
    ) is True
    assert matcurvs_tool._normalize_material_label(
        "c-ZrO₂2(21.5wt%Y2O3)"
    ) == "c-ZrO2(21.5wt%Y2O3)"


def test_ocr_merge_replaces_only_same_position_with_higher_score() -> None:
    def box(x: float, y: float) -> list[list[float]]:
        return [[x, y], [x + 80.0, y], [x + 80.0, y + 20.0], [x, y + 20.0]]

    base = {
        "texts": ["x=0.O"],
        "scores": [0.61],
        "boxes": [box(100.0, 100.0)],
    }
    higher = {
        "texts": ["x=0.0"],
        "scores": [0.93],
        "boxes": [box(100.0, 100.0)],
    }
    lower = {
        "texts": ["x=0.l"],
        "scores": [0.20],
        "boxes": [box(100.0, 100.0)],
    }
    elsewhere = {
        "texts": ["x=0.25"],
        "scores": [0.90],
        "boxes": [box(100.0, 140.0)],
    }

    merged = matcurvs_tool._merge_ocr_payloads(base, higher)
    merged = matcurvs_tool._merge_ocr_payloads(merged, lower)
    merged = matcurvs_tool._merge_ocr_payloads(merged, elsewhere)

    assert merged["texts"] == ["x=0.0", "x=0.25"]
    assert merged["scores"] == [0.93, 0.90]


def test_legend_column_filter_prefers_vertically_aligned_rows() -> None:
    def item(text: str, x: float, y: float, h: float = 30.0) -> dict:
        return {
            "text": text,
            "cleaned_text": text,
            "bbox": [[x, y], [x + 120.0, y], [x + 120.0, y + h], [x, y + h]],
            "center_x": x + 60.0,
            "center_y": y + h / 2.0,
        }

    candidates = [
        item("c-ZrO2(21.5wt%Y2O3)", 462.0, 40.0),
        item("t''-ZrO2(14wt%Y2O3)", 462.0, 94.0),
        item("t-ZrO2(5wt%Y2O3)", 462.0, 148.0),
        # 图内峰注释起点不同，不能混入顶置图例列。
        item("t-ZrO2", 261.0, 110.0),
        item("c-ZrO", 774.0, 45.0),
    ]

    selected = matcurvs_tool._select_aligned_legend_column(
        candidates,
        width=1027,
    )
    assert [entry["text"] for entry in selected] == [
        "c-ZrO2(21.5wt%Y2O3)",
        "t''-ZrO2(14wt%Y2O3)",
        "t-ZrO2(5wt%Y2O3)",
    ]

    # 同一行被拆成左右片段，不应当成“两行对齐图例”。
    same_row = [
        item("Y300", 300.0, 120.0, h=22.0),
        item("Y600", 300.0, 124.0, h=22.0),
    ]
    assert matcurvs_tool._select_aligned_legend_column(same_row, width=900) == same_row


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Wavelength / μm Transmittance / %", ("UV-Vis", "μm")),
        ("Wavelength /μm", ("UV-Vis", "μm")),
        ("Wavelength / nm Reflectance", ("UV-Vis", "nm")),
        ("Reflectance (%)", ("UV-Vis", None)),
        ("FTIR Reflectance (%)", ("FTIR", "cm^-1")),
        ("Wavelength / μm FTIR Transmittance", ("FTIR", "μm")),
        ("Wavenumber / cm^-1 Transmittance", ("FTIR", "cm^-1")),
    ],
)
def test_spectrum_type_distinguishes_wavelength_and_wavenumber(
    text: str,
    expected: tuple[str, str],
) -> None:
    assert matcurvs_tool._spectrum_type_from_text(text) == expected


def test_cross_curve_overlap_audit_keeps_every_peak() -> None:
    analysis = [
        {
            "curve_index": 1,
            "series": "phase_a",
            "peaks": [
                {"peak_position": 32.04},
                {"peak_position": 45.20},
            ],
        },
        {
            "curve_index": 2,
            "series": "phase_b",
            "peaks": [
                {"peak_position": 32.05},
                {"peak_position": 56.10},
            ],
        },
        {
            "curve_index": 3,
            "series": "phase_c",
            "peaks": [{"peak_position": 32.03}],
        },
    ]

    annotated = matcurvs_tool._annotate_cross_curve_peak_overlaps(
        analysis,
        "XRD",
    )

    assert len(annotated) == 3
    assert annotated[0]["peaks"][0]["overlapping_curve_indices"] == [2, 3]
    assert annotated[0]["peaks"][1]["overlapping_curve_indices"] == []
    assert annotated[1]["peaks"][0]["overlapping_curve_indices"] == [1, 3]
    assert annotated[2]["peaks"][0]["overlapping_curve_indices"] == [1, 2]
    assert [item["overlap_peak_count"] for item in annotated] == [1, 1, 1]


def test_peak_pixel_lookup_stays_on_its_own_curve() -> None:
    curve = {
        "pixel_points": [[10.0, 90.0], [20.0, 70.0], [30.0, 50.0]],
        "x_real_y_pixel_points": [[100.0, 90.0], [200.0, 70.0], [300.0, 50.0]],
    }
    assert matcurvs_tool._locate_peak_pixel(
        curve,
        {"peak_position": 205.0},
    ) == (20.0, 70.0)


def test_overlay_colors_stay_distinct_for_same_grayscale_class() -> None:
    colors = matcurvs_tool._overlay_colors_for_curves(
        ["gray", "gray", "gray", "black"]
    )
    assert len(colors) == 4
    assert len(set(colors)) == 4
    assert all(max(color) >= 180 for color in colors)


def test_stacked_track_beam_keeps_lower_curve_beside_merged_peak() -> None:
    """峰区文字密集且两线笔画重合时，下方轨迹不能被束剪枝挤掉。"""
    height, width = 240, 600
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[88:91, 20:580] = 1
    mask[178:181, 20:580] = 1
    # 峰值附近制造大量位于上方的短注释段，占满旧束搜索的全局名额。
    for x in range(190, 250):
        for y in range(8, 78, 7):
            mask[y:y + 2, x:x + 2] = 1
    # 两线在同一段长竖直峰笔画中重合，随后重新分开。
    mask[60:181, 200:230] = 1

    tracks = lite_engine._split_stacked_run_tracks(mask, target=2)
    assert tracks is not None and len(tracks) == 2
    upper, lower = tracks
    for x in (100, 195, 235, 400):
        assert float(np.median(np.where(upper[:, x] > 0)[0])) < 110.0
        assert float(np.median(np.where(lower[:, x] > 0)[0])) > 160.0


def test_dashed_stacked_tracks_wait_instead_of_borrowing_neighbor_curve() -> None:
    """虚线缺墨列应保持自身轨迹，不能临时跳到相邻实线再跳回。"""
    height, width = 240, 600
    mask = np.zeros((height, width), dtype=np.uint8)
    for x in range(20, 580):
        mask[69:72, x] = 1
        if (x // 10) % 2 == 0:
            mask[169:172, x] = 1

    tracks = lite_engine._split_stacked_run_tracks(mask, target=2)
    assert tracks is not None and len(tracks) == 2
    medians = sorted(
        float(np.median(np.where(track > 0)[0]))
        for track in tracks
    )
    assert 68.0 <= medians[0] <= 72.0
    assert 168.0 <= medians[1] <= 172.0
    # 虚线轨迹只包含真实虚线像素，不应在缺墨列借用 y≈70 的实线。
    dashed = max(tracks, key=lambda track: float(np.median(np.where(track > 0)[0])))
    assert not np.any(dashed[65:76, :] > 0)


def test_sparse_single_run_track_is_not_discarded_as_annotation_fragment() -> None:
    mask = np.zeros((200, 600), dtype=np.uint8)
    for x in range(20, 580):
        if (x // 4) % 3 != 0:
            y = int(120 + 35 * np.sin((x - 20) / 70.0))
            mask[y:y + 2, x] = 1
    # 点线只覆盖约六成列，但横跨主体且有明确起伏，应识别为可骨架化轨迹。
    assert lite_engine._is_single_run_column_trace(mask) is True


def test_line_style_binding_distinguishes_solid_dashed_and_dotted() -> None:
    image = np.full((560, 1100, 3), 255, dtype=np.uint8)
    xs = np.arange(100, 900)

    def draw_pattern(y: int, on: int, off: int) -> None:
        if off == 0:
            cv2.line(image, (int(xs[0]), y), (int(xs[-1]), y), (20, 20, 20), 2)
        else:
            for start in range(int(xs[0]), int(xs[-1]), on + off):
                end = min(int(xs[-1]), start + on)
                cv2.line(image, (start, y), (end, y), (20, 20, 20), 2)

    def draw_swatch(y: int, on: int, off: int) -> None:
        if off == 0:
            cv2.line(image, (420, y), (500, y), (20, 20, 20), 1)
        else:
            for start in range(420, 500, on + off):
                end = min(500, start + on)
                cv2.line(image, (start, y), (end, y), (20, 20, 20), 1)

    # 曲线的纵向位置故意与图例顺序不一致，避免行序碰巧答对。
    draw_pattern(190, 18, 14)  # 虚线
    draw_pattern(290, 5, 10)   # 点线
    draw_pattern(390, 999, 0)  # 实线
    draw_swatch(55, 18, 14)
    draw_swatch(101, 999, 0)
    draw_swatch(147, 5, 10)

    def detection(text: str, y: float) -> dict:
        return {
            "text": text,
            "cleaned_text": text,
            "bbox": [[510, y], [650, y], [650, y + 24], [510, y + 24]],
            "center_x": 580.0,
            "center_y": y + 12.0,
            "ocr_score": 0.95,
        }

    # 图例顺序故意与曲线列表顺序不同：上=虚线，中=实线，下=点线。
    detections = [
        detection("phase_dashed", 43.0),
        detection("phase_solid", 89.0),
        detection("phase_dotted", 135.0),
    ]
    curves = []
    # 索引顺序：实线、虚线、点线；与图例纵序不同。
    for index, y in enumerate((390, 190, 290), start=1):
        curves.append({
            "curve_index": index,
            "label": f"curve_{index}",
            "pixel_points": [[float(x), float(y)] for x in xs],
        })

    bindings = matcurvs_tool._bind_series_by_line_style(
        image,
        detections,
        curves,
    )
    assert {item["curve_index"]: item["series"] for item in bindings} == {
        1: "phase_solid",
        2: "phase_dashed",
        3: "phase_dotted",
    }


def test_large_multi_curve_overlay_is_scaled_and_written(tmp_path) -> None:
    image = np.full((1000, 2000, 3), 255, dtype=np.uint8)
    xs = np.linspace(100, 1900, 80)
    curves = []
    for index, base_y in enumerate((240.0, 420.0, 600.0), start=1):
        ys = base_y + 35.0 * np.sin((xs - 100.0) / 180.0 + index * 0.6)
        pixels = [[float(x), float(y)] for x, y in zip(xs, ys)]
        real = [[float(10.0 + (x - 100.0) / 1800.0 * 70.0), float(y)] for x, y in pixels]
        curve = {
            "curve_index": index,
            "label": f"sample_{index}",
            "pixel_points": pixels,
            "x_real_y_pixel_points": real,
        }
        curves.append(curve)
        points = np.asarray(pixels, dtype=np.int32)
        cv2.polylines(image, [points], False, (80, 80, 80), 2, cv2.LINE_AA)
    image_path = tmp_path / "large_overlay.png"
    cv2.imwrite(str(image_path), image)

    peak_analysis = [
        {
            "curve_index": index,
            "series": f"sample_{index}",
            "peaks": [{"peak_position": 45.0, "relative_intensity": 0.9}],
        }
        for index in (1, 2, 3)
    ]
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    overlay = matcurvs_tool._write_curve_overlay(
        output_dir=output_dir,
        image_path=str(image_path),
        curves=curves,
        semantics={
            "technique": "XRD",
            "figure_kind": "xrd_pattern",
            "axis_titles": ["2theta / degree"],
            "axis_unit": "degree",
            "series_bindings": [],
        },
        peak_analysis=peak_analysis,
        calibration={
            "x": {
                "ticks": [
                    {"pixel": 100.0, "value": 10.0},
                    {"pixel": 1900.0, "value": 80.0},
                ],
                "coefficients": [70.0 / 1800.0, 10.0 - 70.0 * 100.0 / 1800.0],
            }
        },
    )

    assert overlay is not None and overlay.exists()
    written = cv2.imread(str(overlay))
    assert written is not None
    assert 960 <= written.shape[1] <= 1580


def test_overlay_preview_keeps_source_plot_frame_and_calibrated_range(
    tmp_path,
) -> None:
    """下半区坐标范围必须来自原图图框，不能按曲线自身 min/max 拉伸。"""
    image = np.full((500, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (100, 50), (700, 450), (20, 20, 20), 2)
    cv2.line(image, (200, 150), (600, 150), (80, 80, 80), 2)
    image_path = tmp_path / "source_chart.png"
    cv2.imwrite(str(image_path), image)
    calibration = {
        "axis_detection": {"plot_area": [100, 50, 700, 450]},
        "x": {
            "kind": "linear",
            "coefficients": [0.1, 0.0],
            "ticks": [
                {"pixel": 100.0, "value": 10.0},
                {"pixel": 700.0, "value": 70.0},
            ],
        },
        "y": {
            "kind": "linear",
            "coefficients": [-20.0, 10000.0],
            "ticks": [
                {"pixel": 50.0, "value": 9000.0},
                {"pixel": 450.0, "value": 1000.0},
            ],
        },
        "diagnostics": {
            "x": {
                "x_plot_left_value": 10.0,
                "x_plot_right_value": 70.0,
            },
            "y": {
                "y_plot_top_value": 9000.0,
                "y_plot_bottom_value": 1000.0,
            },
        },
    }

    frame = matcurvs_tool._overlay_plot_frame(image, calibration)
    assert frame == (100, 50, 700, 450)
    assert matcurvs_tool._overlay_axis_endpoints(
        calibration,
        frame,
    ) == pytest.approx((10.0, 70.0, 9000.0, 1000.0))

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    overlay = matcurvs_tool._write_curve_overlay(
        output_dir=output_dir,
        image_path=str(image_path),
        curves=[{
            "label": "sample",
            "pixel_points": [[200.0, 150.0], [600.0, 150.0]],
        }],
        semantics={"technique": "XRD"},
        peak_analysis=[],
        calibration=calibration,
    )
    assert overlay is not None
    written = cv2.imread(str(overlay))
    assert written is not None

    # source 800x500 -> display 800x500; plot frame x=76..926, data y=586..826.
    # y=150 在源图框 50..450 中位于 25%，因此应落在约 y=646，而不是贴顶。
    band = written[625:670, 76:926]
    colored = (
        band.max(axis=2).astype(np.int16)
        - band.min(axis=2).astype(np.int16)
    ) > 80
    colored_y, colored_x = np.where(colored)
    assert colored_x.size > 100
    # x=200..600 在源图框 100..700 中只占 1/6..5/6，不能铺满整个预览宽度。
    assert 110 < int(colored_x.min()) < 190
    assert 650 < int(colored_x.max()) < 740
    assert 635 <= float(np.median(colored_y)) + 625 <= 655


def test_overlay_axis_endpoints_fit_ticks_to_source_frame() -> None:
    frame = (100, 50, 700, 450)
    calibration = {
        "x": {
            "kind": "linear",
            "ticks": [
                {"pixel": 100.0, "value": 10.0},
                {"pixel": 700.0, "value": 70.0},
            ],
        },
        "y": {
            "kind": "linear",
            "ticks": [
                {"pixel": 50.0, "value": 9000.0},
                {"pixel": 450.0, "value": 1000.0},
            ],
        },
    }
    assert matcurvs_tool._overlay_axis_endpoints(
        calibration,
        frame,
    ) == pytest.approx((10.0, 70.0, 9000.0, 1000.0))


def test_uv_vis_uses_lite_route_and_chart_peak_series() -> None:
    from agent.chart_analyzer import analyze_chart

    semantics = {
        "available": True,
        "technique": "UV-Vis",
        "figure_kind": "uv_vis_spectrum",
        "axis_tick_hints": {"bottom_numeric_ticks": 4},
    }
    assert matcurvs_tool._should_prefer_lite_engine(
        semantics,
        2,
        {"use_lite_engine": True},
        image_path=None,
    ) is True

    analysis = analyze_chart(
        {
            "semantic_context": {
                "technique": "UV-Vis",
                "figure_kind": "uv_vis_spectrum",
                "axis_unit": "μm",
            },
            "curves": [{"curve_index": 1, "label": "Y2O3镀膜后"}],
            "peak_analysis": [
                {
                    "curve_index": 1,
                    "series": "Y2O3镀膜后",
                    "peaks": [{"peak_position": 2.33, "relative_intensity": 0.3}],
                }
            ],
        },
        "分析上传的图谱",
    )
    assert analysis["chart_family"] == "UV-Vis"
    assert len(analysis["features"]["peak_series"]) == 1


def test_uv_vis_transmittance_and_reflectance_extrema_follow_direction() -> None:
    """透过率吸收带应取向下谷，反射率同时区分反射极大与极小。"""
    x = np.linspace(200.0, 800.0, 301)
    transmittance_y = (
        100.0
        + 140.0 * np.exp(-0.5 * ((x - 450.0) / 12.0) ** 2)
        + 70.0 * np.exp(-0.5 * ((x - 640.0) / 16.0) ** 2)
    )
    transmittance = matcurvs_tool._detect_peaks_for_figure(
        x,
        transmittance_y,
        technique="UV-Vis",
        figure_kind="uv_vis_transmittance",
        curve_confidence=0.8,
        axis_unit="nm",
    )
    assert [round(row["peak_position"]) for row in transmittance] == [450, 640]
    assert all(
        row["peak_kind"] == "transmittance_minimum"
        and row["feature_direction"] == "down"
        and row["peak_unit"] == "nm"
        for row in transmittance
    )

    reflectance_intensity = (
        0.25
        + 0.65 * np.exp(-0.5 * ((x - 450.0) / 22.0) ** 2)
        + 0.45 * np.exp(-0.5 * ((x - 650.0) / 25.0) ** 2)
        - 0.35 * np.exp(-0.5 * ((x - 550.0) / 18.0) ** 2)
    )
    reflectance = matcurvs_tool._detect_peaks_for_figure(
        x,
        260.0 - 200.0 * reflectance_intensity,
        technique="UV-Vis",
        figure_kind="uv_vis_reflectance",
        curve_confidence=0.8,
        axis_unit="nm",
    )
    by_direction = {
        direction: [
            round(row["peak_position"])
            for row in reflectance
            if row["feature_direction"] == direction
        ]
        for direction in ("up", "down")
    }
    assert by_direction == {"up": [450, 650], "down": [550]}
    assert matcurvs_tool._trace_side_for_figure(
        "uv_vis_transmittance"
    ) == "lower"
    assert matcurvs_tool._trace_side_for_figure(
        "uv_vis_reflectance"
    ) == "upper"


def test_line_style_binding_supports_all_patterned_curves() -> None:
    """全虚线/点线图不再要求必须有一条实线才能启用样式绑定。"""
    image = np.full((420, 1000, 3), 255, dtype=np.uint8)
    xs = np.arange(100, 900)

    def draw_pattern(y: int, on: int, off: int) -> None:
        color = (25, 25, 25)
        for start in range(int(xs[0]), int(xs[-1]), on + off):
            end = min(int(xs[-1]), start + on)
            cv2.line(image, (start, y), (end, y), color, 2)

    def draw_swatch(y: int, on: int, off: int) -> None:
        for start in range(420, 500, on + off):
            end = min(500, start + on)
            cv2.line(image, (start, y), (end, y), (25, 25, 25), 1)

    draw_pattern(180, 18, 14)  # dashed
    draw_pattern(270, 5, 10)   # dotted
    draw_swatch(55, 18, 14)
    draw_swatch(101, 5, 10)

    def detection(text: str, y: float) -> dict:
        return {
            "text": text,
            "cleaned_text": text,
            "bbox": [[510, y], [650, y], [650, y + 24], [510, y + 24]],
            "center_x": 580.0,
            "center_y": y + 12.0,
            "ocr_score": 0.95,
        }

    bindings = matcurvs_tool._bind_series_by_line_style(
        image,
        [detection("phase_dashed", 43.0), detection("phase_dotted", 89.0)],
        [
            {"curve_index": 1, "pixel_points": [[float(x), 270.0] for x in xs]},
            {"curve_index": 2, "pixel_points": [[float(x), 180.0] for x in xs]},
        ],
    )
    assert {item["curve_index"]: item["series"] for item in bindings} == {
        1: "phase_dotted",
        2: "phase_dashed",
    }


def test_line_style_binding_supports_multiple_solids_plus_patterned() -> None:
    """多条实线与虚线混排时，实线用颜色区分，虚线仍按图案绑定。"""
    image = np.full((520, 1100, 3), 255, dtype=np.uint8)
    xs = np.arange(100, 900)
    red = (30, 30, 220)
    blue = (220, 70, 30)
    black = (25, 25, 25)

    cv2.line(image, (100, 180), (900, 180), red, 2)
    cv2.line(image, (100, 250), (900, 250), blue, 2)
    for start in range(100, 900, 32):
        cv2.line(image, (start, 330), (min(900, start + 18), 330), black, 2)

    def draw_swatch(y: int, color: tuple[int, int, int], patterned: bool) -> None:
        if not patterned:
            cv2.line(image, (420, y), (500, y), color, 1)
            return
        for start in range(420, 500, 32):
            cv2.line(image, (start, y), (min(500, start + 18), y), color, 1)

    draw_swatch(55, red, False)
    draw_swatch(101, blue, False)
    draw_swatch(147, black, True)

    def detection(text: str, y: float) -> dict:
        return {
            "text": text,
            "cleaned_text": text,
            "bbox": [[510, y], [680, y], [680, y + 24], [510, y + 24]],
            "center_x": 590.0,
            "center_y": y + 12.0,
            "ocr_score": 0.95,
        }

    bindings = matcurvs_tool._bind_series_by_line_style(
        image,
        [
            detection("phase_red_solid", 43.0),
            detection("phase_blue_solid", 89.0),
            detection("phase_black_dashed", 135.0),
        ],
        [
            {"curve_index": 1, "pixel_points": [[float(x), 330.0] for x in xs]},
            {"curve_index": 2, "pixel_points": [[float(x), 250.0] for x in xs]},
            {"curve_index": 3, "pixel_points": [[float(x), 180.0] for x in xs]},
        ],
    )
    assert {item["curve_index"]: item["series"] for item in bindings} == {
        1: "phase_black_dashed",
        2: "phase_blue_solid",
        3: "phase_red_solid",
    }


def test_xrd_reference_card_dedup_and_rollback_audit_are_consistent() -> None:
    """同一 PDF 卡跨语义字段出现时只计一次，并按样品曲线数验收。"""
    semantics = {
        "technique": "XRD",
        "axis_titles": ["2θ (°)", "Intensity (a.u.)"],
        "labels": ["δ-VOPO4", "PDF#47-0951"],
        "series_labels": ["δ-VOPO4", "PDF#47-0951"],
    }
    references = matcurvs_tool._looks_like_xrd_reference_comparison(
        semantics
    )
    assert references == ["PDF#47-0951"]

    accepted = matcurvs_tool._xrd_reference_refinement_decision(
        cached_count=2,
        reference_labels=references,
        refined_count=1,
        comparison={
            "applied": True,
            "discarded_input_candidates_are_minor": True,
        },
    )
    assert accepted == {
        "accepted": True,
        "status": "applied",
        "expected_raw_count": 2,
        "expected_sample_count": 1,
        "reference_card_count": 1,
        "rollback_reason": None,
    }

    # 被减掉的不是参考碎片而是第二条真实样品曲线时，必须回滚。
    guarded = matcurvs_tool._xrd_reference_refinement_decision(
        cached_count=2,
        reference_labels=references,
        refined_count=1,
        comparison={
            "applied": True,
            "discarded_input_candidates_are_minor": False,
        },
    )
    assert guarded["accepted"] is False
    assert guarded["status"] == "rolled_back"
    assert guarded["rollback_reason"] == (
        "refined_curve_count_or_discard_audit_mismatch"
    )

    preserved = matcurvs_tool._xrd_reference_refinement_decision(
        cached_count=2,
        reference_labels=references,
        refined_count=2,
        comparison={
            "applied": True,
            "discarded_input_candidates_are_minor": False,
        },
    )
    assert preserved["accepted"] is True
    assert preserved["expected_sample_count"] == 2
    assert preserved["reference_card_count"] == 0


def test_xrd_refiner_accepts_reference_composite_but_keeps_independent_curve(
    tmp_path,
) -> None:
    """参考竖棒串成的近重合/尖峰候选可移除，独立样品曲线必须保留。"""
    image = np.full((320, 420, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (20, 15), (400, 285), (20, 20, 20), 2)
    image_path = tmp_path / "xrd_reference_compare.png"
    assert cv2.imwrite(str(image_path), image)
    xs = list(range(45, 386))
    main_points = [
        [float(x), 135.0 + 18.0 * float(np.sin((x - 45) / 24.0))]
        for x in xs
    ]
    reference_composite = [
        [
            float(x),
            main_points[index][1]
            + (48.0 if index and index % 28 == 0 else 7.0),
        ]
        for index, x in enumerate(xs)
    ]
    main = {
        "label": "sample",
        "color_class": "black",
        "pixel_points": main_points,
    }
    ref_composite = {
        "label": "PDF#47-0951",
        "color_class": "gray",
        "pixel_points": reference_composite,
    }
    calibration = {"calibrated": False, "coordinate_space": "pixel"}

    refined, comparison = matcurvs_tool._refine_xrd_reference_comparison(
        image_path=str(image_path),
        curves=[main, ref_composite],
        calibration=calibration,
        plot_area=[20, 15, 400, 285],
        reference_labels=["PDF#47-0951"],
    )
    assert len(refined) == 1
    assert comparison["discarded_input_candidates_are_minor"] is True
    decision = matcurvs_tool._xrd_reference_refinement_decision(
        cached_count=2,
        reference_labels=["PDF#47-0951"],
        refined_count=len(refined),
        comparison=comparison,
    )
    assert decision["accepted"] is True

    independent = {
        "label": "second_sample",
        "color_class": "gray",
        "pixel_points": [
            [float(x), y + 80.0]
            for x, y in zip(xs, (point[1] for point in main_points))
        ],
    }
    refined_separate, comparison_separate = (
        matcurvs_tool._refine_xrd_reference_comparison(
            image_path=str(image_path),
            curves=[main, independent],
            calibration=calibration,
            plot_area=[20, 15, 400, 285],
            reference_labels=["PDF#47-0951"],
        )
    )
    decision_separate = (
        matcurvs_tool._xrd_reference_refinement_decision(
            cached_count=2,
            reference_labels=["PDF#47-0951"],
            refined_count=len(refined_separate),
            comparison=comparison_separate,
        )
    )
    assert len(refined_separate) == 1
    assert comparison_separate["discarded_input_candidates_are_minor"] is False
    assert decision_separate["accepted"] is False


def test_sparse_spectral_marker_artifact_is_filtered_only_in_continuous_spectrum() -> None:
    """连续谱中的稀疏水平 label 点列应剔除，纯 scatter 谱保持不变。"""
    continuous = {
        "label": "sample",
        "confidence": 0.94,
        "pixel_points": [
            [float(x), 160.0 + 18.0 * float(np.sin(x / 24.0))]
            for x in range(270)
        ],
    }
    sparse_marker = {
        "label": "ocr_marker_artifact",
        "trace_kind": "marker_only",
        "confidence": 0.53,
        "pixel_points": [
            [float(x), 40.0 + (index % 2)]
            for index, x in enumerate(range(20, 261, 30))
        ],
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [continuous, sparse_marker],
        figure_kind="xrd_pattern",
        image_height=360,
    )
    assert [curve["label"] for curve in kept] == ["sample"]
    assert rejected[0]["reason"] == "sparse_spectral_marker_artifact"

    pure_scatter = {
        "label": "scatter_series",
        "trace_kind": "marker_only",
        "confidence": 0.94,
        "pixel_points": [
            [float(x), 160.0 + 18.0 * float(np.sin(x / 24.0))]
            for x in range(0, 270, 4)
        ],
    }
    kept_scatter, rejected_scatter = matcurvs_tool._filter_curve_fragments(
        [pure_scatter, sparse_marker],
        figure_kind="xrd_pattern",
        image_height=360,
    )
    assert len(kept_scatter) == 2
    assert rejected_scatter == []


def test_ocr_boxes_do_not_inflate_single_trace_structural_capacity() -> None:
    """OCR 多行文字只从容量估计中排除，不能把一条谱线拆成多条。"""
    height, width = 220, 360
    roi = np.full((height, width, 3), 255, dtype=np.uint8)
    xs = np.arange(30, 331)
    ys = np.rint(120 + 12 * np.sin((xs - 30) / 24.0)).astype(int)
    for x, y in zip(xs, ys):
        roi[max(0, y - 1):min(height, y + 2), x] = 20
    # 模拟 OCR 找到的三行数字/文字块；若直接参与容量估计，会在大量列中
    # 与主曲线形成分离的纵向 run。
    for x0 in range(30, 180, 15):
        for y0 in (24, 34, 44):
            roi[y0:y0 + 3, x0:x0 + 10] = 20

    masks = lite_engine.separate_by_color(
        roi,
        exclude_boxes=[[25.0, 18.0, 185.0, 50.0]],
    )
    assert len(masks) == 1
    assert int(masks[0].sum()) > 200


def test_attached_baseline_reference_sticks_require_reference_semantics() -> None:
    """连续基线 + 窄竖棒只在显式 JCPDS/PDF 图例下作为参考谱恢复。"""
    height, width = 220, 320
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[190:194, :] = 1
    for x in (48, 88, 128, 178, 238):
        mask[78:190, x:x + 2] = 1

    assert lite_engine._reference_stick_curve(mask) is None
    trace = lite_engine._reference_stick_curve(
        mask,
        allow_attached_baseline=True,
    )
    assert trace is not None
    assert trace["trace_kind"] == "reference_sticks"
    assert trace["detection_path"] == "attached_baseline_sticks"
    assert trace["continuous_baseline"] is True
    assert trace["stick_count"] >= 5
    assert lite_engine._has_reference_legend(
        ["β-Ga2O3 JCPDS 41-1103"]
    ) is True
    assert lite_engine._has_reference_legend(["sample A"]) is False

    # 贴底彩色参考基线不能在图框清理阶段被整行涂白，否则又会退化为
    # 孤立 marker。用内存合成图走一次完整 lite 提取链路。
    image = np.full((260, 360, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (20, 15), (340, 220), (20, 20, 20), 2)
    for x in range(30, 331):
        y = 150 - int(35 * np.exp(-((x - 150) / 18.0) ** 2))
        cv2.circle(image, (x, y), 1, (180, 70, 20), -1)
    image[213:216, 30:331] = (0, 150, 230)
    for x in (60, 110, 170, 230, 290):
        image[160:215, x:x + 2] = (0, 150, 230)
    extracted = lite_engine.extract(
        "synthetic_xrd_reference.png",
        _image=image,
        figure_kind="xrd_pattern",
        series_labels=["JCPDS 41-1103"],
    )
    references = (extracted.get("metadata") or {}).get(
        "reference_stick_patterns"
    ) or []
    assert any(
        item.get("included_as_curve")
        and item.get("continuous_baseline")
        for item in references
    )
    assert any(
        curve.get("trace_kind") == "reference_sticks"
        for curve in extracted.get("curves") or []
    )


def test_reference_sticks_use_bottom_band_when_same_colour_inset_dilutes_mask() -> None:
    """同色结构插图不能稀释贴底、成组参考棒的几何证据。"""
    height, width = 160, 320
    mask = np.zeros((height, width), dtype=np.uint8)
    # 上方同色晶格/原子示意：多个较宽小块，不属于竖棒但会把整掩膜占比拉低。
    for row in range(10, 70, 12):
        for column in range(80, 250, 18):
            cv2.circle(mask, (column, row), 5, 1, -1)
    # 底部 20 根规则窄竖棒，底端对齐，覆盖大半绘图区宽度。
    for column in range(18, 310, 15):
        mask[132:148, column:column + 2] = 1

    trace = lite_engine._reference_stick_curve(mask)
    assert trace is not None
    assert trace["trace_kind"] == "reference_sticks"
    assert trace["stick_count"] >= 18
    assert trace["pixel_fraction"] < 0.45
    assert trace["lower_band_pixel_fraction"] >= 0.55
    assert trace["x_span_px"] >= width * 0.75


def test_degraded_near_duplicate_spectral_trace_is_removed_but_stack_is_kept() -> None:
    """弱重复轨迹不能多计；纵向分离的真实堆叠谱必须保留。"""
    def spectrum_y(x: float) -> float:
        return (
            210.0
            - 70.0 * float(np.exp(-((x - 95.0) / 18.0) ** 2))
            - 48.0 * float(np.exp(-((x - 205.0) / 24.0) ** 2))
        )

    primary = {
        "label": "primary",
        "confidence": 0.95,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), spectrum_y(x) + 0.8 * float(np.sin(x / 9.0))]
            for x in range(0, 302)
        ],
    }
    degraded_duplicate = {
        "label": "degraded_duplicate",
        "confidence": 0.80,
        "colored_fraction": 1.0,
        "pixel_points": [
            [float(x), spectrum_y(x) + 0.8 * float(np.sin(x / 9.0))]
            for x in range(0, 301, 2)
        ],
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [primary, degraded_duplicate],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert [curve["label"] for curve in kept] == ["primary"]
    assert [item["reason"] for item in rejected] == [
        "degraded_duplicate_spectral_trace"
    ]

    independent_stack = {
        "label": "independent_stack",
        "confidence": 0.80,
        "colored_fraction": 0.0,
        "pixel_points": [
            [float(x), spectrum_y(x) - 85.0]
            for x in range(0, 301, 2)
        ],
    }
    kept_stack, rejected_stack = matcurvs_tool._filter_curve_fragments(
        [primary, independent_stack],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert [curve["label"] for curve in kept_stack] == [
        "primary",
        "independent_stack",
    ]
    assert rejected_stack == []


def test_equal_confidence_identical_spectral_duplicate_is_collapsed() -> None:
    """同图例占位名的近同一轨迹只计一条；不同图例/纵向堆叠仍保留。"""
    def spectrum_y(x: float) -> float:
        return (
            215.0
            - 62.0 * float(np.exp(-((x - 100.0) / 20.0) ** 2))
            - 44.0 * float(np.exp(-((x - 220.0) / 26.0) ** 2))
        )

    first = {
        "label": "样品谱",
        "confidence": 0.803,
        "pixel_points": [[float(x), spectrum_y(x)] for x in range(20, 321)],
    }
    second = {
        "label": "样品谱",
        "confidence": 0.793,
        "pixel_points": [
            [float(x), spectrum_y(x) + 0.6] for x in range(20, 321)
        ],
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [first, second],
        figure_kind="xps_spectrum",
        image_height=420,
    )
    assert len(kept) == 1
    assert kept[0]["label"] == "样品谱"
    assert [item["reason"] for item in rejected] == [
        "identical_duplicate_spectral_trace"
    ]

    # 图例身份不同，即使两条轨迹几乎重合也属于真实双系列（如 Rietveld
    # 的 Sim/Exp），不能自动合并。
    sim = dict(first, label="Sim", confidence=0.90)
    exp = dict(second, label="Exp", confidence=0.89)
    kept_distinct, rejected_distinct = matcurvs_tool._filter_curve_fragments(
        [sim, exp],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert [curve["label"] for curve in kept_distinct] == ["Sim", "Exp"]
    assert rejected_distinct == []

    # 同一占位名但纵向明显分离的堆叠谱不是重复轨迹。
    stacked = dict(
        second,
        pixel_points=[
            [float(x), spectrum_y(x) + 95.0] for x in range(20, 321)
        ],
    )
    kept_stack, rejected_stack = matcurvs_tool._filter_curve_fragments(
        [first, stacked],
        figure_kind="xps_spectrum",
        image_height=420,
    )
    assert len(kept_stack) == 2
    assert rejected_stack == []


def test_interleaving_noisy_trace_sides_merge_only_under_safe_conditions() -> None:
    """同一噪声谱被拆成上下互穿边缘时应合成一条，真实双曲线必须保留。"""
    def centre(x: float) -> float:
        return 225.0 - 0.08 * x + 19.0 * float(np.sin(x / 7.0)) + 13.0 * float(
            np.sin(x / 3.1)
        )

    xs = list(range(20, 321))
    upper = {
        "label": "1",
        "confidence": 0.80,
        "color_class": "black",
        "pixel_points": [
            [float(x), centre(x) + 5.0 * float(np.sin(x / 5.5))]
            for x in xs
        ],
    }
    lower = {
        "label": "2",
        "confidence": 0.80,
        "color_class": "black",
        "pixel_points": [
            [float(x), centre(x) - 5.0 * float(np.sin(x / 5.5))]
            for x in xs
        ],
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [upper, lower],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert len(kept) == 1
    assert [item["reason"] for item in rejected] == [
        "merged_same_source_noisy_trace"
    ]
    merge_meta = kept[0]["merged_same_source_noisy_traces"]
    assert merge_meta["source_count"] == 2
    assert merge_meta["merged_points"] == len(xs)
    assert len(kept[0]["pixel_points"]) == len(xs)

    # 稳定上下分离的真实堆叠谱不能被合并。
    stacked = {
        **lower,
        "pixel_points": [
            [float(x), point[1] + 90.0]
            for x, point in zip(xs, lower["pixel_points"])
        ],
    }
    kept_stack, rejected_stack = matcurvs_tool._filter_curve_fragments(
        [upper, stacked],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert len(kept_stack) == 2
    assert rejected_stack == []

    # 不同图例身份（Rietveld Sim/Exp）、XPS 分峰和不同已知颜色均受保护。
    sim = dict(upper, label="Sim")
    exp = dict(lower, label="Exp")
    kept_rietveld, rejected_rietveld = matcurvs_tool._filter_curve_fragments(
        [sim, exp],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert len(kept_rietveld) == 2
    assert rejected_rietveld == []

    kept_xps, rejected_xps = matcurvs_tool._filter_curve_fragments(
        [upper, lower],
        figure_kind="xps_deconvolution",
        image_height=420,
    )
    assert len(kept_xps) == 2
    assert rejected_xps == []

    red = dict(upper, color_class="red")
    blue = dict(lower, color_class="blue")
    kept_colours, rejected_colours = matcurvs_tool._filter_curve_fragments(
        [red, blue],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert len(kept_colours) == 2
    assert rejected_colours == []


def test_curve_colour_annotation_samples_source_raster_without_overwrite() -> None:
    """颜色类别应从原图像素采样，已有可信颜色不得被覆盖。"""
    image = np.full((260, 360, 3), 255, dtype=np.uint8)
    for x in range(30, 330):
        y_red = 90 + int(round(18 * np.sin(x / 24.0)))
        y_blue = 180 + int(round(18 * np.sin(x / 24.0)))
        cv2.circle(image, (x, y_red), 1, (20, 20, 220), -1)
        cv2.circle(image, (x, y_blue), 1, (220, 30, 20), -1)
    red_points = [
        [float(x), 90.0 + 18.0 * float(np.sin(x / 24.0))]
        for x in range(30, 330, 3)
    ]
    blue_points = [
        [float(x), 180.0 + 18.0 * float(np.sin(x / 24.0))]
        for x in range(30, 330, 3)
    ]
    annotated = matcurvs_tool._annotate_curve_color_classes(
        [
            {"label": "red", "pixel_points": red_points},
            {"label": "blue", "pixel_points": blue_points},
            {
                "label": "trusted",
                "pixel_points": red_points,
                "color_class": "green",
            },
        ],
        image,
    )
    assert [curve["color_class"] for curve in annotated] == [
        "red",
        "blue",
        "green",
    ]


def test_sparse_spectral_peak_fragment_merges_into_dense_baseline() -> None:
    """XRD 细峰碎片应与共区间密集基线合成一条曲线，而不是多计一条。"""
    baseline = {
        "label": "curve_2",
        "confidence": 0.80,
        "pixel_points": [
            [float(x), 220.0 + 0.8 * float(np.sin(x / 30.0))]
            for x in range(20, 621)
        ],
    }
    peak_fragment = {
        "label": "curve_1",
        "confidence": 0.80,
        "pixel_points": [
            [85.0, 196.0],
            [145.0, 181.0],
            [215.0, 188.0],
            [290.0, 174.0],
            [365.0, 192.0],
            [430.0, 169.0],
            [505.0, 185.0],
            [575.0, 195.0],
        ],
    }
    kept, rejected = matcurvs_tool._filter_curve_fragments(
        [peak_fragment, baseline],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert len(kept) == 1
    assert kept[0]["label"] == "curve_2"
    assert min(point[1] for point in kept[0]["pixel_points"]) <= 169.0
    assert [item["reason"] for item in rejected] == [
        "merged_sparse_spectral_peaks"
    ]
    audit = kept[0].get("merged_sparse_spectral_peaks") or {}
    assert audit.get("baseline_points") == len(baseline["pixel_points"])
    assert audit.get("peak_fragment_points") == len(
        peak_fragment["pixel_points"]
    )

    # 位于基线下方的独立离散轨迹不应被当成向上峰合并。
    below_baseline = dict(
        peak_fragment,
        pixel_points=[
            [float(point[0]), float(point[1]) + 65.0]
            for point in peak_fragment["pixel_points"]
        ],
    )
    kept_below, _ = matcurvs_tool._filter_curve_fragments(
        [below_baseline, baseline],
        figure_kind="xrd_pattern",
        image_height=420,
    )
    assert len(kept_below) == 2
