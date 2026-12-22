from __future__ import annotations

from agent.chart_analyzer import (
    analyze_chart,
    infer_chart_family_details,
    infer_chart_family_from_text,
)


def _curve(x, y):
    return [{
        "label": "1",
        "coordinate_space": "x_real_y_pixel",
        "x_real_y_pixel_points": [
            [float(xv), float(yv)] for xv, yv in zip(x, y)
        ],
    }]


def test_raman_question_planner_interpolates_y_at_x() -> None:
    data = {
        "curves": _curve(
            [200, 300, 400, 500],
            [10, 20, 30, 40],
        ),
        "semantic_context": {
            "technique": "Raman",
            "axis_unit": "cm^-1",
            "series_labels": ["VS4"],
        },
        "peak_analysis": [{
            "series": "VS4",
            "curve_index": 1,
            "peaks": [{
                "peak_position": 400,
                "relative_intensity": 1.0,
            }],
        }],
    }
    result = analyze_chart(data, "当 x=350 时的 y 是多少？")
    answer = result["question_plan"]["answers"][0]
    assert result["chart_family"] == "Raman"
    assert answer["task"] == "y_at_x"
    assert answer["value"] == 25.0
    assert answer["unit"] == "pixel-y"


def test_eis_analyzer_reports_high_frequency_intercept() -> None:
    data = {
        "curves": _curve(
            [5, 10, 20, 30],
            [10, 20, 15, 12],
        ),
        "semantic_context": {
            "axis_titles": ["Z' (ohm)", "Z'' (ohm)"],
            "axis_unit": "ohm",
            "series_labels": ["sample"],
        },
        "peak_analysis": [],
    }
    result = analyze_chart(data, "分析一下这个图")
    assert result["chart_family"] == "EIS"
    assert result["features"]["eis"][0]["high_frequency_intercept"] == 5.0


def test_xrd_analyzer_adds_d_spacing() -> None:
    data = {
        "curves": _curve([20, 30, 40], [1, 2, 1]),
        "semantic_context": {
            "technique": "XRD",
            "axis_unit": "degree",
            "series_labels": ["XRD"],
        },
        "peak_analysis": [{
            "series": "XRD",
            "curve_index": 1,
            "peaks": [{"peak_position": 30.0}],
        }],
    }
    result = analyze_chart(data, "分析一下这个图")
    peak = result["features"]["peak_series"][0]["peaks"][0]
    assert 2.9 < peak["d_spacing_angstrom"] < 3.1


def test_voltage_profile_caption_routes_to_gcd() -> None:
    data = {
        "caption": "Voltage profiles for Li7Ti5O12 of different sizes and capacity.",
        "curves": _curve([0.1, 0.5, 0.9], [100, 50, 20]),
        "semantic_context": {
            "axis_titles": [],
            "axis_unit": "",
            "series_labels": ["2.5 nm"],
        },
        "peak_analysis": [],
    }
    result = analyze_chart(data, "提取曲线")
    assert result["chart_family"] == "GCD"
    assert result["features"]["curve_metrics"][0]["series"] == "2.5 nm"


def test_semantic_legend_labels_override_stale_peak_series_names() -> None:
    data = {
        "caption": "Voltage profiles and capacity",
        "curves": _curve([0.1, 0.5, 0.9], [100, 50, 20]),
        "semantic_context": {
            "series_labels": ["2.5 nm", "30nm", "100 nm"],
        },
        "peak_analysis": [
            {"series": "2.5 nm 30nm 100 nm", "curve_index": 1, "peaks": []},
            {"series": "curve_2", "curve_index": 2, "peaks": []},
            {"series": "curve_3", "curve_index": 3, "peaks": []},
        ],
    }
    result = analyze_chart(data, "分析一下")
    assert result["series"] == ["2.5 nm", "30nm", "100 nm"]


def test_raman_metrics_fallback_to_band_maxima() -> None:
    data = {
        "curves": _curve(
            [1300, 1350, 1400, 1550, 1600, 1650],
            [40, 10, 30, 50, 5, 25],
        ),
        "semantic_context": {
            "technique": "Raman",
            "axis_unit": "cm^-1",
            "series_labels": ["sample"],
        },
        "peak_analysis": [],
    }
    result = analyze_chart(data, "分析一下")
    metric = result["features"]["raman"][0]
    assert metric["d_peak_cm1"] == 1350
    assert metric["g_peak_cm1"] == 1600
    assert metric["id_ig_relative"] is not None
    assert metric["d_source"] == "band_maximum"
    assert metric["g_source"] == "band_maximum"


def test_raman_dg_is_not_applicable_below_g_band() -> None:
    data = {
        "curves": _curve(
            [200, 500, 900, 1200],
            [10, 20, 15, 25],
        ),
        "semantic_context": {
            "technique": "Raman",
            "axis_unit": "cm^-1",
            "series_labels": ["VS4"],
        },
        "peak_analysis": [{
            "series": "VS4",
            "curve_index": 1,
            "peaks": [{"peak_position": 283, "relative_intensity": 1.0}],
        }],
    }
    result = analyze_chart(data, "分析一下")
    assert result["features"]["raman_dg_applicable"] is False
    assert result["features"]["raman"] == []


def test_cm_minus_one_geometry_distinguishes_raman_from_ftir() -> None:
    """仅恢复 cm^-1 时，用峰区和基线方向区分强度型 Raman 与透射型 FTIR。"""
    # 强度峰向上：多数点靠近底部基线（像素 y 较大），峰顶在较小 y。
    raman_x = [500, 1200, 1350, 1500, 1600, 1800, 2000]
    raman_y = [100, 100, 20, 100, 20, 100, 100]
    raman = {
        "calibration": {"x_tick_range": [500, 2000]},
        "curves": _curve(raman_x, raman_y),
        "semantic_context": {"axis_unit": "cm^-1"},
        "peak_analysis": [{
            "series": "sample",
            "curve_index": 1,
            "peaks": [
                {"peak_position": 1350},
                {"peak_position": 1600},
            ],
        }],
    }
    assert infer_chart_family_details(raman)["family"] == "Raman"

    # 透射谷向下：多数点靠近顶部基线（像素 y 较小），吸收谷在较大 y。
    ftir_x = [400, 1000, 1700, 2200, 2900, 3500, 4000]
    ftir_y = [10, 10, 90, 10, 90, 10, 10]
    ftir = {
        "calibration": {"x_tick_range": [400, 4000]},
        "curves": _curve(ftir_x, ftir_y),
        "semantic_context": {"axis_unit": "cm^-1"},
        "peak_analysis": [{
            "series": "sample",
            "curve_index": 1,
            "peaks": [
                {"peak_position": 1700},
                {"peak_position": 2900},
            ],
        }],
    }
    assert infer_chart_family_details(ftir)["family"] == "FTIR"


def test_wavelength_transmittance_and_reflectance_route_to_uv_vis() -> None:
    """波长证据必须压过 FTIR 的单独 transmittance 关键词。"""
    assert infer_chart_family_from_text(
        "Wavelength (nm) Transmittance (%)"
    )["family"] == "UV-Vis"
    assert infer_chart_family_from_text(
        "Wavelength (nm) Reflectance (%)"
    )["family"] == "UV-Vis"
    assert infer_chart_family_from_text("Reflectance (%)")["family"] == "UV-Vis"
    assert infer_chart_family_from_text(
        "Wavenumber (cm^-1) Transmittance (%)"
    )["family"] == "FTIR"
    assert infer_chart_family_from_text(
        "FTIR infrared transmittance near wavelength check"
    )["family"] == "FTIR"


def test_energy_axis_with_orbital_and_absorption_labels_routes_xps_or_xafs() -> None:
    """eV 轴需要结合轨道标注或吸收语义判断，不能都当普通 Energy curve。"""
    xps = {
        "calibration": {"x_tick_range": [0, 1200]},
        "curves": _curve([0, 300, 600, 900], [1, 3, 2, 1]),
        "semantic_context": {
            "axis_unit": "eV",
            "axis_titles": ["Energy (eV)"],
            "orbital_labels": ["O 1s", "C 1s"],
        },
        "peak_analysis": [],
    }
    assert infer_chart_family_details(xps)["family"] == "XPS"

    xafs = {
        "calibration": {"x_tick_range": [7000, 9000]},
        "curves": _curve([7000, 8000, 8500, 9000], [1, 2, 4, 1]),
        "semantic_context": {
            "axis_unit": "eV",
            "axis_titles": ["Energy (eV)", "Normalized absorption"],
        },
        "peak_analysis": [],
    }
    assert infer_chart_family_details(xafs)["family"] == "XAFS"


def test_quality_scores_are_exposed_for_generic_and_specialized_families() -> None:
    """所有图型都必须输出统一的可靠性字段，避免回答引用无来源数字。"""
    curves = _curve([10, 20, 30], [2, 4, 3])
    curves[0]["confidence"] = 0.80
    base = {
        "calibration": {
            "x_tick_range": [10, 30],
            "x_quality": {"confidence": 0.9255},
            "calibration_confidence": 0.86,
        },
        "curves": curves,
        "peak_analysis": [{
            "series": "sample",
            "curve_index": 1,
            "peaks": [{
                "peak_position": 20,
                "detection_confidence": 0.67,
            }],
        }],
    }

    generic = analyze_chart(
        {
            **base,
            "semantic_context": {
                "axis_titles": ["A", "B"],
                "axis_unit": "",
            },
        },
        "分析一下",
    )
    assert generic["chart_family"] == "Generic"
    assert generic["features"]["quality_scores"] == {
        "x_axis_calibration": 0.93,
        "curve_tracking": 0.80,
        "peak_detection": 0.67,
    }

    eis = analyze_chart(
        {
            **base,
            "semantic_context": {
                "axis_titles": ["Zreal (Ω)", "Zimag (Ω)"],
                "axis_unit": "ohm",
            },
        },
        "分析一下",
    )
    assert eis["chart_family"] == "EIS"
    assert eis["features"]["quality_scores"] == {
        "x_axis_calibration": 0.93,
        "curve_tracking": 0.80,
        "peak_detection": 0.67,
    }


def test_uv_vis_transmittance_keeps_absorption_band_vocabulary() -> None:
    """透过率极小值是吸收带；不能只输出一个没有物理语义的 peak_series。"""
    curves = _curve([400, 500, 600, 700], [0.8, 0.2, 0.9, 0.7])
    data = {
        "calibration": {"x_tick_range": [400, 700]},
        "curves": curves,
        "semantic_context": {
            "axis_titles": ["Wavelength (nm)", "Transmittance (%)"],
            "axis_unit": "nm",
            "figure_kind": "uv_vis_transmittance",
        },
        "peak_analysis": [{
            "series": "sample",
            "curve_index": 1,
            "peaks": [{
                "peak_position": 500,
                "peak_kind": "transmittance_minimum",
                "detection_confidence": 0.82,
            }],
        }],
    }

    result = analyze_chart(data, "提取透过率谱中的吸收带")

    assert result["chart_family"] == "UV-Vis"
    assert result["features"]["analysis_mode"] == "transmittance_minima"
    assert result["features"]["absorption_bands"][0]["series"] == "sample"
    assert result["features"]["absorption_bands"][0]["bands"][0]["peak_position"] == 500
