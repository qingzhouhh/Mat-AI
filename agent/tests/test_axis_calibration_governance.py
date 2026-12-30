from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from matcurvs_patch.model_optimization.axis_calibration import (
    annotation_axis_geometry,
    audit_axis_ticks,
    box_iou,
    match_ticks,
    parse_axis_ticks,
    summarize_axis_rows,
)


@pytest.fixture(scope="module")
def calibrate_axis_ocr():
    script = Path(__file__).resolve().parents[2] / "scripts" / "calibrate_axis_ocr.py"
    spec = importlib.util.spec_from_file_location("axis_calibration_ocr_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pixel_endpoint_ticks_are_excluded_from_physical_truth() -> None:
    raw = [
        [323.83447265625, [56.519382, 12.439873]],
        [12.439873, [56.519382, 323.834472]],
    ]
    ticks = parse_axis_ticks(raw, "y")
    audit = audit_axis_ticks(ticks, [56.519382, 12.439873, 56.519382, 323.834472])
    assert audit["usable"] is False
    assert "tick_values_match_axis_endpoints" in audit["issues"]


def test_real_numeric_ticks_remain_calibratable() -> None:
    ticks = parse_axis_ticks(
        [[0.0, [56.0, 214.0]], [20.0, [111.0, 214.0]], [40.0, [166.0, 214.0]]],
        "x",
    )
    audit = audit_axis_ticks(ticks, [56.0, 214.0, 329.0, 214.0])
    assert audit["usable"] is True
    assert audit["partial_endpoint_only"] is False


def test_nonmonotonic_tick_outlier_is_removed_without_mutating_dataset() -> None:
    ticks = parse_axis_ticks(
        [
            [200.0, [59.0, 469.0]],
            [20.0, [123.0, 496.0]],
            [30.0, [189.0, 496.0]],
            [40.0, [256.0, 496.0]],
            [50.0, [322.0, 496.0]],
        ],
        "x",
    )
    audit = audit_axis_ticks(ticks, [89.0, 471.0, 723.0, 471.0])
    assert audit["usable"] is True
    assert audit["tick_count"] == 5
    assert audit["usable_tick_count"] == 4
    assert "nonmonotonic_tick_outliers_removed" in audit["issues"]
    assert all(tick["value"] != 200.0 for tick in audit["usable_ticks"])


def test_tick_matching_does_not_treat_unannotated_in_range_ticks_as_false_positives() -> None:
    truth = [{"value": 0.0, "pixel": 56.0}, {"value": 100.0, "pixel": 329.0}]
    predicted = [
        {"value": 0.0, "pixel": 56.5},
        {"value": 20.0, "pixel": 111.0},
        {"value": 40.0, "pixel": 166.0},
        {"value": 100.0, "pixel": 329.5},
    ]
    result = match_ticks(truth, predicted, axis_span=273.0)
    assert result["matched"] == 2
    assert result["annotation_safe_false_positives"] == 0
    assert result["unannotated_in_range"] == 2
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["strict_f1"] < result["f1"]


def test_out_of_range_predicted_tick_is_a_definite_false_positive() -> None:
    truth = [{"value": 0.0, "pixel": 56.0}, {"value": 100.0, "pixel": 329.0}]
    predicted = [
        {"value": 0.0, "pixel": 56.0},
        {"value": 100.0, "pixel": 329.0},
        {"value": 500.0, "pixel": 410.0},
    ]
    result = match_ticks(truth, predicted, axis_span=273.0)
    assert result["matched"] == 2
    assert result["annotation_safe_false_positives"] == 1
    assert result["precision"] == 2 / 3


def test_axis_geometry_and_box_iou_use_pixel_coordinates() -> None:
    annotation = {
        "axis": {
            "x_axis_line": [56.0, 214.0, 329.0, 214.0],
            "y_axis_line": [56.0, 15.0, 56.0, 214.0],
        }
    }
    geometry = annotation_axis_geometry(annotation, (240, 360))
    assert geometry["plot_box"] == [56.0, 15.0, 329.0, 214.0]
    assert box_iou(geometry["plot_box"], geometry["plot_box"]) == 1.0
    assert box_iou(geometry["plot_box"], [56.0, 15.0, 329.0, 114.0]) < 0.6


def test_axis_and_calibration_summary_keep_invalid_tick_truth_out_of_coordinate_error() -> None:
    rows = [
        {
            "truth_plot_box": [56.0, 15.0, 329.0, 214.0],
            "plot_box_iou": 0.95,
            "axes": {
                "x": {
                    "truth_present": True,
                    "prediction_present": True,
                    "matched": True,
                    "span_iou": 1.0,
                    "position_error_norm": 0.001,
                    "tick_audit": {"usable": True},
                    "tick_match": {
                        "truth_count": 6,
                        "predicted_count": 5,
                        "matched": 5,
                        "annotation_safe_false_positives": 0,
                        "unannotated_in_range": 0,
                    },
                    "calibration": {
                        "calibrated": True,
                        "errors": [0.0, 0.0],
                        "normalized_errors": [0.0, 0.0],
                    },
                },
                "y": {
                    "truth_present": True,
                    "prediction_present": True,
                    "matched": True,
                    "span_iou": 1.0,
                    "position_error_norm": 0.001,
                    "tick_audit": {"usable": False},
                    "tick_match": {
                        "truth_count": 0,
                        "predicted_count": 2,
                        "matched": 0,
                        "annotation_safe_false_positives": 0,
                        "unannotated_in_range": 0,
                    },
                    "calibration": {
                        "calibrated": True,
                        "errors": [100.0],
                        "normalized_errors": [1.0],
                    },
                },
            },
        }
    ]
    metrics = summarize_axis_rows(rows)
    assert metrics["axis_detection_f1"] == 1.0
    assert metrics["x_tick_detection_f1"] == 10 / 11
    assert metrics["y_tick_truth_coverage"] == 0.0
    assert metrics["x_axis_calibrated_rate"] == 1.0
    assert metrics["x_tick_error_mean_norm"] == 0.0
    assert metrics["y_axis_calibrated_rate"] == 0.0
    assert metrics["y_tick_error_mean_norm"] == 0.0


def test_axis_summary_counts_usable_ticks_without_axis_geometry_truth() -> None:
    rows = [
        {
            "truth_plot_box": None,
            "plot_box_iou": 0.0,
            "axes": {
                "x": {
                    "truth_present": False,
                    "prediction_present": True,
                    "matched": False,
                    "span_iou": 0.0,
                    "position_error_norm": 1.0,
                    "tick_audit": {"usable": True, "tick_count": 2},
                    "tick_match": {
                        "truth_count": 2,
                        "predicted_count": 2,
                        "matched": 2,
                        "annotation_safe_false_positives": 0,
                        "unannotated_in_range": 0,
                    },
                    "calibration": {
                        "calibrated": True,
                        "errors": [0.0, 0.0],
                        "normalized_errors": [0.0, 0.0],
                    },
                },
                "y": {
                    "truth_present": False,
                    "tick_audit": {"usable": False, "tick_count": 0},
                    "tick_match": {
                        "truth_count": 0,
                        "predicted_count": 0,
                        "matched": 0,
                        "annotation_safe_false_positives": 0,
                        "unannotated_in_range": 0,
                    },
                    "calibration": {
                        "calibrated": False,
                        "errors": [],
                        "normalized_errors": [],
                    },
                },
            },
        }
    ]
    metrics = summarize_axis_rows(rows)
    assert metrics["axis_truth_count"] == 0.0
    assert metrics["tick_axis_evaluated_count"] == 1.0
    assert metrics["tick_truth_coverage"] == 1.0
    assert metrics["x_tick_detection_f1"] == 1.0
    assert metrics["x_axis_calibrated_rate"] == 1.0
    assert metrics["x_mapping_evaluated_axes"] == 1.0


def test_robust_axis_mapping_filters_ticks_outside_axis_bounds(calibrate_axis_ocr) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="linear",
        coefficients=(0.1, 0.0),
        ticks=[
            AxisTick(100.0, 0.0),
            AxisTick(200.0, 10.0),
            AxisTick(300.0, 20.0),
            AxisTick(400.0, 30.0),
            AxisTick(900.0, 50.0),
        ],
        calibrated=True,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(
        mapping,
        config,
        pixel_bounds=(100.0, 400.0),
    )
    assert robust.calibrated is True
    assert robust.kind == "linear"
    assert all(tick.pixel <= 400.0 for tick in robust.ticks)
    assert diagnostics["selected_tick_count"] == 4
    assert diagnostics["rejected_ticks"] == [{"pixel": 900.0, "value": 50.0}]


def test_near_constant_positive_ticks_do_not_select_log_scale(calibrate_axis_ocr) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="linear",
        coefficients=(0.01, 100.0),
        ticks=[
            AxisTick(0.0, 100.0),
            AxisTick(100.0, 101.0),
            AxisTick(200.0, 102.0),
        ],
        calibrated=True,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(mapping, config)
    assert robust.calibrated is True
    assert robust.kind == "linear"
    assert diagnostics["selected_scale"] == "linear"


def test_wide_positive_span_can_select_log_scale(calibrate_axis_ocr) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="linear",
        coefficients=(1.0, 0.0),
        ticks=[
            AxisTick(0.0, 1.0),
            AxisTick(100.0, 10.0),
            AxisTick(200.0, 100.0),
        ],
        calibrated=True,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(mapping, config)
    assert robust.calibrated is True
    assert robust.kind == "log10"
    assert diagnostics["selected_scale"] == "log10"


def test_two_axis_ticks_fit_linear_mapping(calibrate_axis_ocr) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="linear",
        coefficients=(1.0, 0.0),
        ticks=[AxisTick(10.0, 0.0), AxisTick(110.0, 100.0)],
        calibrated=True,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(mapping, config)
    assert robust.calibrated is True
    assert robust.kind == "linear"
    assert robust.coefficients == pytest.approx((1.0, -10.0))
    assert diagnostics["selected_tick_count"] == 2


def test_two_endpoint_ticks_are_certified_only_for_full_linear_span(
    calibrate_axis_ocr,
) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="linear",
        coefficients=(0.02, -1.24),
        ticks=[AxisTick(62.0, 0.0), AxisTick(608.0, 10.0)],
        calibrated=True,
    )

    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(
        mapping,
        config,
        pixel_bounds=(62.0, 608.0),
    )
    assert robust.calibrated is True
    assert robust.kind == "linear"
    assert [(tick.pixel, tick.value) for tick in robust.ticks] == [
        (62.0, 0.0),
        (608.0, 10.0),
    ]
    assert robust.coefficients == pytest.approx((10.0 / 546.0, -620.0 / 546.0))
    assert diagnostics["two_tick_endpoint_certified"] is True
    assert diagnostics["endpoint_positions_snapped_to_axis_bounds"] is True
    assert diagnostics["reason"] == "two_tick_endpoint_linear_certified"

    interior = AxisMapping(
        kind="linear",
        coefficients=(0.02, 0.0),
        ticks=[AxisTick(162.0, 0.0), AxisTick(508.0, 10.0)],
        calibrated=True,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(
        interior,
        config,
        pixel_bounds=(62.0, 608.0),
    )
    assert robust.calibrated is True
    assert diagnostics["two_tick_endpoint_certified"] is False
    assert diagnostics["endpoint_positions_snapped_to_axis_bounds"] is False
    assert diagnostics["reason"] == "fewer_than_three_ticks_after_bounds_filter"


def test_ambiguous_two_tick_low_coverage_extreme_ratio_is_rejected(
    calibrate_axis_ocr,
) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="linear",
        coefficients=(1.0, 0.0),
        ticks=[AxisTick(284.5, 40.0), AxisTick(426.5, 5560.0)],
        calibrated=True,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(
        mapping,
        config,
        pixel_bounds=(32.0, 452.0),
    )
    assert robust.calibrated is False
    assert robust.kind == "unavailable"
    assert diagnostics["selected_tick_count"] == 0
    assert diagnostics["reason"] == "ambiguous_two_tick_span"


def test_missing_usable_ticks_remain_uncalibrated(calibrate_axis_ocr) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="linear",
        coefficients=(1.0, 0.0),
        ticks=[AxisTick(10.0, 0.0)],
        calibrated=True,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(mapping, config)
    assert robust.calibrated is False
    assert robust.kind == "unavailable"
    assert diagnostics["reason"] == "too_few_ticks_within_axis_bounds"


def test_unavailable_source_mapping_never_recalibrates_placeholder_ticks(
    calibrate_axis_ocr,
) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    config = SimpleNamespace(minimum_ticks=2, allow_log_scale=True)
    mapping = AxisMapping(
        kind="unavailable",
        coefficients=(1.0, 0.0),
        ticks=[
            AxisTick(1.0, 247.0),
            AxisTick(50.0, 197.8),
            AxisTick(99.0, 148.6),
            AxisTick(148.0, 99.4),
            AxisTick(197.0, 50.2),
            AxisTick(247.0, 1.0),
        ],
        calibrated=False,
    )
    robust, diagnostics = calibrate_axis_ocr._robust_axis_mapping(
        mapping,
        config,
        pixel_bounds=(1.0, 247.0),
    )
    assert robust.calibrated is False
    assert robust.kind == "unavailable"
    assert robust.ticks == []
    assert diagnostics["selected_tick_count"] == 0
    assert diagnostics["reason"] == "source_mapping_unavailable_or_placeholder"


def test_single_axis_calibration_survives_serialization_and_bridge(calibrate_axis_ocr) -> None:
    AxisMapping = calibrate_axis_ocr.AxisMapping
    AxisTick = calibrate_axis_ocr.AxisTick
    CalibrationResult = calibrate_axis_ocr.CalibrationResult
    payload = calibrate_axis_ocr.serialize_calibration(
        CalibrationResult(
            x_mapping=AxisMapping(
                kind="linear",
                coefficients=(0.1, 2.0),
                ticks=[AxisTick(10.0, 3.0), AxisTick(20.0, 4.0)],
                calibrated=True,
            ),
            y_mapping=AxisMapping(
                kind="unavailable",
                coefficients=(1.0, 0.0),
                ticks=[],
                calibrated=False,
            ),
        )
    )
    assert payload["calibrated"] is False
    assert payload["x"]["calibrated"] is True
    assert payload["y"]["calibrated"] is False

    from matcurvs_patch.official_pipeline import PaddleOCRCalibrationBridge

    recovered = PaddleOCRCalibrationBridge._result_from_payload(payload)
    assert recovered.x_mapping.calibrated is True
    assert recovered.y_mapping.calibrated is False


def test_trajectory_cache_fingerprint_tracks_ocr_calibration_sources(
    monkeypatch,
) -> None:
    from mcp_servers import matcurvs_tool

    root = Path(__file__).resolve().parents[2]
    calibration_script = (
        root / "scripts" / "calibrate_axis_ocr.py"
    ).resolve()
    service_script = (
        root / "scripts" / "ocr_calibration_service.py"
    ).resolve()
    bridge_script = (
        root / "matcurvs_patch" / "official_pipeline.py"
    ).resolve()
    original_read_bytes = Path.read_bytes
    seen: set[Path] = set()

    def tracked_read_bytes(path: Path) -> bytes:
        resolved = path.resolve()
        seen.add(resolved)
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)
    baseline = matcurvs_tool._pipeline_source_fingerprint()
    assert {
        calibration_script,
        service_script,
        bridge_script,
    } <= seen

    def changed_calibration_read_bytes(path: Path) -> bytes:
        content = original_read_bytes(path)
        if path.resolve() == calibration_script:
            return content + b"\n# cache-invalidation-probe\n"
        return content

    monkeypatch.setattr(
        Path,
        "read_bytes",
        changed_calibration_read_bytes,
    )
    changed = matcurvs_tool._pipeline_source_fingerprint()
    assert changed != baseline
