from __future__ import annotations

import inspect
import json

import cv2
import numpy as np
from pathlib import Path

from mcp_servers import document_tool
from mcp_servers import matcurvs_tool
from mcp_servers.curve_overlay_utils import (
    curve_overlay_pixel_points,
    overlay_colors_for_classes,
)


def _curve_with_median_y(
    y: float,
    *,
    color_class: str = "unknown",
) -> dict:
    return {
        "pixel_points": [[0.0, y], [50.0, y], [100.0, y]],
        "color_class": color_class,
    }


def test_pdf_figure_curve_public_schema_excludes_progress_callback() -> None:
    public = inspect.signature(document_tool.extract_pdf_figure_curves)
    internal = inspect.signature(document_tool._extract_pdf_figure_curves_impl)

    assert "progress_callback" not in public.parameters
    assert "progress_callback" in internal.parameters


def test_xps_state_labels_recover_ocr_spelling_without_accepting_samples() -> None:
    assert matcurvs_tool._parse_xps_component_label("Olattico") == "O lattice"
    assert matcurvs_tool._parse_xps_component_label("Oactive") == "O active"
    assert matcurvs_tool._parse_xps_component_label("O_lattice") == "O lattice"
    assert matcurvs_tool._parse_xps_component_label("O active") == "O active"
    assert matcurvs_tool._parse_xps_component_label("TiC@1200 CI2") is None
    assert matcurvs_tool._parse_xps_component_label("{TiC@1200CCI2}") is None

    candidates = [
        {"text": "O lattice", "center_x": 114.0, "center_y": 33.0},
        {"text": "O active", "center_x": 298.0, "center_y": 34.0},
    ]
    assert matcurvs_tool._looks_like_xps_deconvolution_components(
        candidates,
        (359, 445),
    ) is True

    survey_like = [
        {"text": "C 1s", "center_x": 110.0, "center_y": 40.0},
        {"text": "O 1s", "center_x": 290.0, "center_y": 42.0},
    ]
    assert matcurvs_tool._looks_like_xps_deconvolution_components(
        survey_like,
        (359, 445),
    ) is False


def test_adjacent_curve_labels_fill_binding_when_phase_legend_count_differs() -> None:
    curves = [
        _curve_with_median_y(200.0, color_class="red"),
        _curve_with_median_y(285.0, color_class="blue"),
        _curve_with_median_y(150.0, color_class="black"),
    ]
    semantics = {
        "technique": "XRD",
        "figure_kind": "xrd_pattern",
        "image_height": 360,
        "phase_legend": [
            {
                "text": "SnO2",
                "center_x": 380.0,
                "center_y": 42.0,
                "ocr_score": 0.94,
                "color_class": "gray",
            },
            {
                "text": "TiO2",
                "center_x": 380.0,
                "center_y": 70.0,
                "ocr_score": 0.92,
                "color_class": "gray",
            },
        ],
        "legend_candidates": [],
        "label_color_candidates": [],
        "text_detections": [
            {
                "text": "SnO2@TiO2/GNRs",
                "center_x": 95.0,
                "center_y": 140.0,
                "width": 500.0,
                "height": 360.0,
                "bbox": [[20, 132], [170, 132], [170, 148], [20, 148]],
                "ocr_score": 0.88,
                "color_class": "gray",
            },
            {
                "text": "SnO2@TiO2",
                "center_x": 90.0,
                "center_y": 188.0,
                "width": 500.0,
                "height": 360.0,
                "bbox": [[20, 180], [160, 180], [160, 196], [20, 196]],
                "ocr_score": 0.86,
                "color_class": "gray",
            },
            {
                "text": "SnO2",
                "center_x": 88.0,
                "center_y": 278.0,
                "width": 500.0,
                "height": 360.0,
                "bbox": [[20, 270], [120, 270], [120, 286], [20, 286]],
                "ocr_score": 0.90,
                "color_class": "blue",
            },
        ],
    }

    refreshed = matcurvs_tool._refresh_semantic_series_bindings(
        semantics,
        curves,
        None,
    )
    bindings = {
        int(item["curve_index"]): item
        for item in refreshed["series_bindings"]
    }

    assert [item["text"] for item in refreshed["phase_legend"]] == [
        "SnO2",
        "TiO2",
    ]
    assert bindings[3]["series"] == "SnO2@TiO2/GNRs"
    assert bindings[1]["series"] == "SnO2@TiO2"
    assert bindings[2]["series"] == "SnO2"
    assert all(
        item["source"] == "adjacent_curve_text"
        for item in bindings.values()
    )
    assert refreshed["label_binding_review_required"] is False


def test_multi_curve_xps_survey_binds_by_colour_and_rejects_ocr_noise() -> None:
    image = np.full((430, 540, 3), 255, dtype=np.uint8)
    curves = [
        _curve_with_median_y(300.0, color_class="red"),
        _curve_with_median_y(170.0, color_class="green"),
    ]
    detections = [
        {
            "text": "N 1s",
            "center_x": 115.0,
            "center_y": 45.0,
            "ocr_score": 0.99,
            "color_class": "gray",
        },
        {
            "text": "TiC@1200 CI2",
            "center_x": 449.0,
            "center_y": 235.0,
            "ocr_score": 0.94,
            "color_class": "red",
        },
        {
            "text": "MMn",
            "center_x": 452.0,
            "center_y": 295.0,
            "ocr_score": 0.55,
            "color_class": "red",
        },
        {
            "text": "{TiC@1200CCI2}",
            "center_x": 440.0,
            "center_y": 120.0,
            "ocr_score": 0.93,
            "color_class": "green",
        },
        {
            "text": "@550Air",
            "center_x": 405.0,
            "center_y": 138.0,
            "ocr_score": 0.99,
            "color_class": "green",
        },
    ]

    bindings = matcurvs_tool._bind_xps_survey_sample_labels(
        detections,
        curves,
        image,
        image.shape[0],
    )
    by_index = {int(item["curve_index"]): item for item in bindings}

    # 颜色对应而非 OCR 行序：红灯位于更低 y，仍绑定到红色曲线。
    assert by_index[1]["series"] == "TiC@1200 CI2"
    assert by_index[2]["series"] == "TiC@1200CCI2"
    assert by_index[2]["auxiliary_text_fragments"] == ["@550Air"]
    assert "MMn" not in {item["series"] for item in bindings}
    assert all(
        item["source"] == "xps_survey_color_proximity"
        for item in bindings
    )
    # 单曲线 survey 维持保守策略。
    assert matcurvs_tool._bind_xps_survey_sample_labels(
        detections,
        curves[:1],
        image,
        image.shape[0],
    ) == []


def test_deconvolution_roles_and_state_hints_use_peak_positions() -> None:
    xs = np.linspace(0.0, 400.0, 201)

    def gaussian(center: float, width: float, height: float) -> np.ndarray:
        return height * np.exp(-0.5 * ((xs - center) / width) ** 2)

    left = gaussian(180.0, 28.0, 95.0)
    right = gaussian(220.0, 24.0, 105.0)
    envelope = 290.0 - left - right
    curves = [
        {
            "pixel_points": [[float(x), float(y)] for x, y in zip(xs, 290.0 - left)],
            "color_class": "blue",
        },
        {
            "pixel_points": [[float(x), float(y)] for x, y in zip(xs, 290.0 - right)],
            "color_class": "red",
        },
        {
            "pixel_points": [[float(x), float(y)] for x, y in zip(xs, envelope)],
            "color_class": "black",
        },
    ]
    bindings = matcurvs_tool._deconvolution_role_bindings(curves)
    by_index = {int(item["curve_index"]): item for item in bindings}
    assert by_index[3]["series"] == "总包络"
    assert by_index[1]["series"].startswith("拟合组分")
    assert by_index[2]["series"].startswith("拟合组分")

    candidates = [
        {
            "text": "O lattice",
            "center_x": 180.0,
            "center_y": 30.0,
            "ocr_score": 0.97,
            "color_class": "black",
        },
        {
            "text": "O active",
            "center_x": 220.0,
            "center_y": 30.0,
            "ocr_score": 0.98,
            "color_class": "gray",
        },
    ]
    image = np.full((360, 460, 3), 255, dtype=np.uint8)
    attached = matcurvs_tool._attach_deconvolution_component_hints(
        bindings,
        curves,
        candidates,
        image,
    )
    attached_by_index = {
        int(item["curve_index"]): item for item in attached
    }
    assert attached_by_index[1]["component_hint"] == "O lattice"
    assert attached_by_index[2]["component_hint"] == "O active"
    assert attached_by_index[1]["component_hint_source"] == "nearest_component_peak_x"
    assert "O lattice" in attached_by_index[1]["series"]
    assert "O active" in attached_by_index[2]["series"]
    assert attached_by_index[3]["series"] == "总包络"


def test_endpoint_burst_trim_removes_axis_spine_but_keeps_real_edge_peak() -> None:
    baseline_curve = [
        [30.0, 10.0],
        [31.0, 10.0],
    ] + [
        [float(x), 256.0 - 0.1 * x]
        for x in range(32, 60)
    ]
    trimmed, front, back = matcurvs_tool._trim_curve_endpoint_artifacts(
        baseline_curve
    )
    assert (front, back) == (2, 0)
    assert min(point[1] for point in trimmed) > 200.0

    edge_peak = [
        [float(x), float(y)]
        for x, y in [
            (0, 70), (1, 74), (2, 82), (3, 95), (4, 114),
            (5, 138), (6, 165), (7, 190), (8, 210), (9, 225),
            (10, 236), (11, 244), (12, 249),
        ]
    ]
    _, edge_front, _ = matcurvs_tool._trim_curve_endpoint_artifacts(edge_peak)
    assert edge_front == 0


def test_endpoint_burst_trim_keeps_staircase_steep_start() -> None:
    """A genuine flat-then-steep start must not be mistaken for a frame spine."""
    staircase = (
        [[58.5, 102.5], [59.5, 103.5], [60.5, 104.0], [61.5, 104.5]]
        + [[62.5, 116.5], [63.5, 118.0], [64.5, 119.0], [65.5, 118.0]]
        + [
            [float(x), 134.0 + 0.05 * (x - 75)]
            for x in range(75, 180)
        ]
    )
    trimmed, front, back = matcurvs_tool._trim_curve_endpoint_artifacts(
        staircase
    )
    assert (front, back) == (0, 0)
    assert len(trimmed) == len(staircase)
    assert trimmed[0] == staircase[0]


def test_normalize_curve_pixel_fields_is_idempotent(monkeypatch) -> None:
    calls: list[int] = []

    def fake_trim(points, **kwargs):
        calls.append(len(points))
        return list(points[1:]), 1, 0

    monkeypatch.setattr(
        matcurvs_tool,
        "_trim_curve_endpoint_artifacts",
        fake_trim,
    )
    curve = {
        "pixel_points": [[float(x), float(x)] for x in range(20)],
        "coordinate_space": "pixel",
    }
    first = matcurvs_tool._normalize_curve_pixel_fields(curve)
    second = matcurvs_tool._normalize_curve_pixel_fields(first)

    assert calls == [20]
    assert len(first["pixel_points"]) == 19
    assert second["pixel_points"] == first["pixel_points"]
    assert second["endpoint_artifacts_trimmed"] == {"front": 1, "back": 0}
    assert second["pixel_fields_normalized"] is True


def test_summarize_curve_list_preserves_endpoint_trim_audit() -> None:
    audit = {"front": 2, "back": 1}
    summarized = matcurvs_tool._summarize_curve_list(
        [
            {
                "coordinate_space": "pixel",
                "pixel_points": [[10.0, 20.0], [11.0, 21.0]],
                "endpoint_artifacts_trimmed": audit,
            }
        ],
        {"coordinate_space": "pixel"},
    )
    assert summarized[0]["endpoint_artifacts_trimmed"] == audit


def test_summarize_curve_list_preserves_teleport_repair_audit() -> None:
    audit = {
        "applied": True,
        "original_points": 335,
        "repaired_points": 370,
        "dropped_points": 63,
        "bridged_gaps": 2,
        "interpolated_points": 98,
    }
    summarized = matcurvs_tool._summarize_curve_list(
        [
            {
                "coordinate_space": "x_real_y_pixel",
                "x_real_y_pixel_points": [[526.0, 10.0], [527.0, 12.0]],
                "pixel_points": [[310.0, 10.0], [311.0, 12.0]],
                "teleport_repair": audit,
            }
        ],
        {"coordinate_space": "x_real_y_pixel"},
    )

    assert summarized[0]["teleport_repair"] == audit


def test_reference_cards_are_never_bound_as_sample_series() -> None:
    assert matcurvs_tool._looks_like_material_label("Fe (PDF#06-0696)") is False
    assert matcurvs_tool._looks_like_material_label("(PDF#19-0629)") is False
    assert matcurvs_tool._looks_like_material_label("JCPDS 73-2134") is False
    assert matcurvs_tool._looks_like_material_label("Commercial FeO") is True
    assert matcurvs_tool._looks_like_material_label("BCCR@Fe") is True
    assert matcurvs_tool._looks_like_material_label("BCCR") is True

    curves = [
        {
            "pixel_points": [[40.0, y], [320.0, y]],
            "color_class": color_class,
        }
        for y, color_class in ((80.0, "red"), (170.0, "blue"), (250.0, "cyan"))
    ]
    detections = [
        {
            "text": "BCCR@Fe",
            "center_x": 360.0,
            "center_y": 80.0,
            "width": 420.0,
            "height": 360.0,
            "ocr_score": 0.95,
            "color_class": "gray",
        },
        {
            "text": "Commercial FeO",
            "center_x": 360.0,
            "center_y": 170.0,
            "width": 420.0,
            "height": 360.0,
            "ocr_score": 0.95,
            "color_class": "gray",
        },
        {
            "text": "BCCR",
            "center_x": 360.0,
            "center_y": 250.0,
            "width": 420.0,
            "height": 360.0,
            "ocr_score": 0.95,
            "color_class": "gray",
        },
        {
            "text": "Fe (PDF#06-0696)",
            "center_x": 340.0,
            "center_y": 305.0,
            "width": 420.0,
            "height": 360.0,
            "ocr_score": 0.95,
            "color_class": "gray",
        },
        {
            "text": "(PDF#19-0629)",
            "center_x": 360.0,
            "center_y": 325.0,
            "width": 420.0,
            "height": 360.0,
            "ocr_score": 0.95,
            "color_class": "gray",
        },
    ]
    semantics = {
        "technique": "XRD",
        "figure_kind": "xrd_pattern",
        "image_width": 420,
        "image_height": 360,
        "phase_legend": detections,
        "legend_candidates": detections,
        "text_detections": detections,
    }

    refreshed = matcurvs_tool._refresh_semantic_series_bindings(
        semantics,
        curves,
        None,
    )
    bindings = {
        int(item["curve_index"]): item
        for item in refreshed["series_bindings"]
    }
    assert [item["text"] for item in refreshed["reference_cards"]] == [
        "Fe (PDF#06-0696)",
        "(PDF#19-0629)",
    ]
    assert [item["text"] for item in refreshed["phase_legend"]] == [
        "BCCR@Fe",
        "Commercial FeO",
        "BCCR",
    ]
    assert {index: item["series"] for index, item in bindings.items()} == {
        1: "BCCR@Fe",
        2: "Commercial FeO",
        3: "BCCR",
    }
    assert all(
        item["source"] == "adjacent_curve_text"
        for item in bindings.values()
    )
    assert refreshed["series_labels"] == [
        "BCCR@Fe",
        "Commercial FeO",
        "BCCR",
    ]
    assert "Fe (PDF#06-0696)" not in refreshed["series_labels"]


def test_xrd_reference_comparison_preserves_readable_card_text() -> None:
    references = matcurvs_tool._looks_like_xrd_reference_comparison({
        "technique": "XRD",
        "axis_titles": ["2θ (°)", "Intensity (a.u.)"],
        "labels": [
            "BCCR@Fe",
            "Fe (PDF#06-0696)",
            "(PDF#19-0629)",
            "JCPDS 73-2134",
        ],
        "reference_cards": [
            {"text": "Fe (PDF#06-0696)", "card_id": "PDF#06-0696"},
            {"text": "(PDF#19-0629)", "card_id": "PDF#19-0629"},
        ],
    })
    assert references == [
        "Fe (PDF#06-0696)",
        "(PDF#19-0629)",
        "JCPDS 73-2134",
    ]


def test_overlay_coordinate_resolution_handles_pixel_normalized_and_real() -> None:
    frame = (10.0, 20.0, 110.0, 220.0)
    pixel_points, pixel_source = curve_overlay_pixel_points(
        {"pixel_points": [[25.0, 60.0], [75.0, 140.0]]},
        (240, 120),
        plot_frame=frame,
    )
    assert pixel_source == "pixel_native"
    assert pixel_points == [[25.0, 60.0], [75.0, 140.0]]

    normalized_points, normalized_source = curve_overlay_pixel_points(
        {
            "coordinate_space": "normalized_manual",
            "pixel_points": [[0.0, 0.0], [1.0, 1.0]],
        },
        (240, 120),
        plot_frame=frame,
    )
    assert normalized_source == "normalized_to_plot_frame"
    assert normalized_points == [[10.0, 20.0], [110.0, 220.0]]

    real_points, real_source = curve_overlay_pixel_points(
        {
            "coordinate_space": "real",
            "real_points": [[10.0, 20.0], [70.0, 80.0]],
        },
        (240, 120),
        calibration={
            "x": {"coefficients": [0.5, 0.0], "kind": "linear"},
            "y": {"coefficients": [2.0, 0.0], "kind": "linear"},
        },
    )
    assert real_source == "real_xy_to_pixel"
    assert real_points == [[20.0, 10.0], [140.0, 40.0]]

    unavailable_points, unavailable_source = curve_overlay_pixel_points(
        {"coordinate_space": "real", "real_points": [[10.0, 20.0], [20.0, 30.0]]},
        (240, 120),
    )
    assert unavailable_points == []
    assert unavailable_source == "real_curve_inverse_calibration_unavailable"

    colors = overlay_colors_for_classes(["black", "black", "black"])
    assert len(colors) == 3
    assert len(set(colors)) == 3


def test_quantitative_panel_gate_rejects_only_axisless_schematics() -> None:
    schematic = {
        "status": "degraded",
        "result": {
            "curves": [{"pixel_points": [[0, 0], [10, 10]]}],
            "semantic_context": {
                "available": True,
                "axis_tick_hints": {
                    "left_numeric_ticks": 0,
                    "bottom_numeric_ticks": 0,
                    "automatic_axis_plausible": False,
                },
            },
            "calibration": {
                "calibrated": False,
                "x_axis_calibrated": False,
                "y_axis_calibrated": False,
            },
        },
    }
    skip, evidence = document_tool._quantitative_panel_gate(schematic)
    assert skip is True
    assert evidence["reason"] == "no_numeric_axis_ticks_or_calibration"

    quantitative = {
        "status": "degraded",
        "result": {
            "curves": [{"pixel_points": [[0, 0], [10, 10]]}],
            "semantic_context": {
                "available": True,
                "axis_tick_hints": {
                    "left_numeric_ticks": 4,
                    "bottom_numeric_ticks": 5,
                    "automatic_axis_plausible": True,
                },
            },
            "calibration": {
                "calibrated": False,
                "x_axis_calibrated": True,
                "y_axis_calibrated": False,
            },
        },
    }
    skip, evidence = document_tool._quantitative_panel_gate(quantitative)
    assert skip is False
    assert evidence["reason"] == "quantitative_axis_evidence_present"


def test_pdf_panel_gate_removes_fake_artifacts_but_keeps_real_chart(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "panel.png"
    image = np.full((180, 260, 3), 255, dtype=np.uint8)
    cv2.line(image, (20, 40), (220, 40), (0, 0, 220), 2)
    assert cv2.imwrite(str(image_path), image)

    figure = {
        "figure_id": "f1",
        "label": "Figure 1",
        "page": 1,
        "caption": "Schematic illustration and line chart",
        "source_kind": "raster_panel",
        "line_panels": [{"panel_id": "fake"}, {"panel_id": "real"}],
        "panels": [
            {
                "panel_id": "fake",
                "path": str(image_path),
                "classification": {"chart_type": "line_chart", "confidence": 0.95},
            },
            {
                "panel_id": "real",
                "path": str(image_path),
                "classification": {"chart_type": "line_chart", "confidence": 0.95},
            },
        ],
    }

    def fake_extraction(image_path, curve_count=0, output_id="", **kwargs):
        is_real = output_id == "real"
        return {
            "status": "degraded",
            "source": "fake_extractor",
            "result": {
                "n_curves": 1,
                "curves": [
                    {
                        "label": "curve_1",
                        "pixel_points": [[20.0, 40.0], [220.0, 40.0]],
                        "coordinate_space": "pixel",
                    }
                ],
                "semantic_context": {
                    "available": True,
                    "axis_tick_hints": {
                        "left_numeric_ticks": 5 if is_real else 0,
                        "bottom_numeric_ticks": 5 if is_real else 0,
                        "automatic_axis_plausible": is_real,
                    },
                },
                "calibration": {
                    "calibrated": is_real,
                    "x_axis_calibrated": is_real,
                    "y_axis_calibrated": False,
                    "coordinate_space": "pixel",
                },
            },
        }

    def fake_callable(name):
        if name == "extract_curves":
            return fake_extraction
        if name in {
            "count_chart_curves",
            "count_chart_curves_consensus",
            "count_chart_curves_cv",
        }:
            return lambda **kwargs: {
                "status": "ok",
                "result": {"curve_count": 1, "confidence": 0.9},
            }
        raise AssertionError(f"unexpected matcurvs callable: {name}")

    monkeypatch.setattr(document_tool, "_matcurvs_callable", fake_callable)
    output_dir = tmp_path / "out"
    result = document_tool.extract_pdf_figure_curves(
        str(tmp_path / "fake.pdf"),
        figure_payload=figure,
        curve_count=1,
        classifier_model=None,
        prefer_vector_pdf=False,
        output_dir=str(output_dir),
        max_panels=2,
    )
    panels_by_id = {item["panel"]["panel_id"]: item for item in result["panels"]}
    panel = panels_by_id["fake"]
    real_panel = panels_by_id["real"]
    panel_dir = output_dir / "curves" / "f1"
    assert panel["status"] == "not_chart"
    assert panel["n_curves"] == 0
    assert panel["raw_curve_count"] == 1
    assert panel["curves"] == []
    assert panel["csv_file"] is None
    assert panel["excel_file"] is None
    assert panel["overlay_file"] is None
    assert not (panel_dir / "fake.csv").exists()
    assert not (panel_dir / "fake.xlsx").exists()
    assert not (panel_dir / "fake_overlay.png").exists()
    audit = json.loads((panel_dir / "fake.json").read_text(encoding="utf-8"))
    assert audit["extraction"]["status"] == "not_chart"
    assert audit["extraction"]["result"]["curves"] == []
    assert len(audit["extraction"]["result"]["gate_raw_curves"]) == 1
    assert audit["extraction"]["axis_evidence_gate"]["applied"] is True

    assert real_panel["status"] != "not_chart"
    assert real_panel["n_curves"] == 1
    assert len(real_panel["curves"]) == 1
    assert (panel_dir / "real.csv").exists()
    assert (panel_dir / "real.xlsx").exists()
    assert (panel_dir / "real_overlay.png").exists()
