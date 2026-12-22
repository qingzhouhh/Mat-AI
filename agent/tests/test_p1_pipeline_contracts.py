from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from mcp_servers.matcurvs_tool import _axis_mapping_quality
from mcp_servers.materials_calc import analyze_curve_file
from matcurvs_patch.curve_count_cv import _groups
from matcurvs_patch.curve_tracer import mutual_dp_traces


def test_axis_mapping_quality_rewards_exact_linear_ticks() -> None:
    quality = _axis_mapping_quality({
        "kind": "linear",
        "coefficients": [2.0, 0.0],
        "ticks": [
            {"pixel": 0, "value": 0},
            {"pixel": 10, "value": 20},
            {"pixel": 20, "value": 40},
        ],
    })
    assert quality["calibrated"] is True
    assert quality["confidence"] >= 0.85
    assert quality["normalized_residual"] == 0


def test_gaussian_peak_fit_recovers_fwhm(tmp_path: Path) -> None:
    curve = tmp_path / "curve.csv"
    with curve.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y"])
        for index in range(401):
            x = 10 + index * 0.05
            y = 5 + 10 * math.exp(-0.5 * ((x - 20) / 1.0) ** 2)
            writer.writerow([x, y])
    result = analyze_curve_file(
        str(curve),
        task="fit_peaks",
        peak_model="gaussian",
        prominence_fraction=0.05,
    )
    peak = result["result"]["fitted_peaks"][0]
    assert abs(peak["center"] - 20.0) < 0.01
    assert abs(peak["fwhm"] - 2.35482) < 0.01
    assert peak["r2"] > 0.999


def test_curve_count_row_grouping_merges_nearby_legend_keys() -> None:
    assert _groups([10, 11, 19, 20, 30], gap=3) == 3


def test_reasoning_tasks_use_named_real_curves(tmp_path: Path) -> None:
    curve_file = tmp_path / "curves.json"
    curve_file.write_text(
        json.dumps({
            "curves": [
                {
                    "label": "lower",
                    "coordinate_space": "real",
                    "real_points": [
                        [0.0, 10.0],
                        [1.0, 20.0],
                        [2.0, 15.0],
                        [3.0, 12.0],
                    ],
                },
                {
                    "label": "upper",
                    "coordinate_space": "real",
                    "real_points": [
                        [0.0, 30.0],
                        [1.0, 40.0],
                        [2.0, 35.0],
                        [3.0, 32.0],
                    ],
                },
            ],
        }),
        encoding="utf-8",
    )
    y_at_x = analyze_curve_file(
        str(curve_file),
        task="y_at_x",
        curve_label="lower",
        x_query=1.5,
    )["result"]
    argmax = analyze_curve_file(
        str(curve_file),
        task="argmax_in_range",
        curve_label="lower",
        range_a=0.5,
        range_b=2.5,
    )["result"]
    stacked = analyze_curve_file(
        str(curve_file),
        task="stacked_intensity_offset",
        curve_label="lower",
        secondary_curve_label="upper",
    )["result"]
    assert y_at_x["y_at_x"] == 17.5
    assert argmax["argmax_x"] == 1.0
    assert stacked["offset_upper_minus_lower"] == 20.0


def test_x_real_y_pixel_uses_coupled_points_not_pixel_x(tmp_path: Path) -> None:
    curve_file = tmp_path / "coupled.json"
    curve_file.write_text(
        json.dumps({
            "curves": [{
                "label": "Sim",
                "coordinate_space": "x_real_y_pixel",
                "pixel_points": [
                    [176.0, 150.0],
                    [290.0, 130.0],
                    [332.0, 80.0],
                    [375.0, 100.0],
                    [403.0, 120.0],
                ],
                "real_points": [],
                "x_real_y_pixel_points": [
                    [18.23, 150.0],
                    [30.03, 130.0],
                    [35.41, 80.0],
                    [40.00, 100.0],
                    [43.09, 120.0],
                ],
            }],
        }),
        encoding="utf-8",
    )
    result = analyze_curve_file(
        str(curve_file),
        task="peaks",
        curve_label="Sim",
    )["result"]
    assert [peak["x"] for peak in result["peaks"]] == [35.41]
    assert result["x_min"] == 18.23
    assert result["x_max"] == 43.09


def test_l1_annotation_schema_is_queryable(tmp_path: Path) -> None:
    annotation = tmp_path / "annotation.json"
    annotation.write_text(
        json.dumps({
            "lines": {
                "Line_1": {
                    "points": [
                        {"pixel": [0, 3], "real": [0.0, 1.0]},
                        {"pixel": [1, 2], "real": [1.0, 2.0]},
                        {"pixel": [2, 1], "real": [2.0, 3.0]},
                    ],
                },
            },
        }),
        encoding="utf-8",
    )
    result = analyze_curve_file(
        str(annotation),
        task="y_at_x",
        curve_label="Line_1",
        x_query=0.5,
    )["result"]
    assert result["coordinate_space"] == "real"
    assert result["y_at_x"] == 1.5


def test_mutual_tracks_keep_parallel_lines_distinct() -> None:
    import numpy as np

    height, width = 32, 80
    probability = np.zeros((height, width), dtype=np.float32)
    for center in (9, 22):
        ys = np.arange(height)[:, None]
        probability += 0.9 * np.exp(
            -0.5 * ((ys - center) / 1.2) ** 2
        )
    probability = np.clip(probability, 0.0, 1.0)
    traces = mutual_dp_traces(
        probability,
        2,
        threshold=0.25,
        iterations=2,
    )
    assert len(traces) == 2
    means = sorted(
        float(np.mean([point[1] for point in trace]))
        for trace in traces
    )
    assert means[1] - means[0] > 8.0
