#!/usr/bin/env python3
"""Run official MatCurvs axis calibration in the isolated PaddleOCR env."""
from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime_paths import ensure_matcurvs_import_path  # noqa: E402

MATCURVS_SRC = ensure_matcurvs_import_path()
if MATCURVS_SRC is None:
    raise SystemExit(
        "MatCurvs source checkout not found; set MATCURVS_ROOT or MATCURVS_REPO_DIR"
    )

# Avoid matdeplot/__init__.py importing pipeline/OpenAI dependencies that are
# unrelated to axis calibration. Relative modules still load from __path__.
matdeplot_package = types.ModuleType("matdeplot")
matdeplot_package.__path__ = [str(MATCURVS_SRC / "matdeplot")]
sys.modules.setdefault("matdeplot", matdeplot_package)

from matdeplot.calibration import (  # noqa: E402
    CalibrationResult,
    calibrate_axes,
    fit_axis_mapping,
)
from matdeplot.config import load_paper_config  # noqa: E402
from matdeplot.schema import (  # noqa: E402
    AxisDetection,
    AxisMapping,
    AxisTick,
    Box,
)


def _create_ocr(
    det_model: str | None,
    rec_model: str | None,
    device: str,
):
    from paddleocr import PaddleOCR

    options = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": True,
        "device": device,
    }
    if det_model:
        options["text_detection_model_name"] = det_model
    if rec_model:
        options["text_recognition_model_name"] = rec_model
    return PaddleOCR(**options)


def _robust_axis_mapping(
    mapping: AxisMapping,
    config,
    pixel_bounds: tuple[float, float] | None = None,
) -> tuple[AxisMapping, dict]:
    """Keep the largest monotonic tick consensus and reject chart annotations."""

    original_ticks = list(mapping.ticks)
    if not bool(getattr(mapping, "calibrated", False)):
        unavailable = AxisMapping(
            kind="unavailable",
            coefficients=(1.0, 0.0),
            ticks=[],
            calibrated=False,
        )
        return unavailable, {
            "applied": True,
            "raw_tick_count": len(original_ticks),
            "selected_tick_count": 0,
            "rejected_ticks": [
                {"pixel": float(tick.pixel), "value": float(tick.value)}
                for tick in original_ticks
            ],
            "reason": "source_mapping_unavailable_or_placeholder",
        }
    rejected_out_of_bounds: list[dict[str, float]] = []
    ticks = original_ticks
    if pixel_bounds is not None and len(pixel_bounds) == 2:
        low, high = sorted(float(value) for value in pixel_bounds)
        margin = max(8.0, 0.05 * max(high - low, 1.0))
        ticks = [
            tick
            for tick in original_ticks
            if low - margin <= float(tick.pixel) <= high + margin
        ]
        rejected_out_of_bounds = [
            {"pixel": float(tick.pixel), "value": float(tick.value)}
            for tick in original_ticks
            if tick not in ticks
        ]
    if len(ticks) < int(getattr(config, "minimum_ticks", 2)):
        unavailable = AxisMapping(
            kind="unavailable",
            coefficients=(1.0, 0.0),
            ticks=[],
            calibrated=False,
        )
        return unavailable, {
            "applied": True,
            "raw_tick_count": len(original_ticks),
            "selected_tick_count": 0,
            "rejected_ticks": rejected_out_of_bounds,
            "reason": "too_few_ticks_within_axis_bounds",
        }

    if len(ticks) < 3:
        if _ambiguous_two_tick_span(ticks, pixel_bounds):
            unavailable = AxisMapping(
                kind="unavailable",
                coefficients=(1.0, 0.0),
                ticks=[],
                calibrated=False,
            )
            return unavailable, {
                "applied": True,
                "raw_tick_count": len(original_ticks),
                "selected_tick_count": 0,
                "rejected_ticks": rejected_out_of_bounds
                + [
                    {"pixel": float(tick.pixel), "value": float(tick.value)}
                    for tick in ticks
                ],
                "reason": "ambiguous_two_tick_span",
            }
        stable = _fit_stable_axis_mapping(ticks, config)
        endpoint_certified = bool(
            stable.calibrated
            and stable.kind == "linear"
            and _two_tick_endpoint_linear_certificate(ticks, pixel_bounds)
        )
        if endpoint_certified and pixel_bounds is not None:
            # Endpoint labels are often centered outside the frame (for example,
            # the shared bottom-left 0 belongs to the y axis).  Once the two
            # labels pass the strict endpoint certificate, anchor their values
            # to the detected axis bounds instead of propagating label-center
            # offset into every physical coordinate.
            low_bound, high_bound = sorted(
                float(value) for value in pixel_bounds
            )
            ordered = sorted(ticks, key=lambda tick: float(tick.pixel))
            endpoint_ticks = [
                AxisTick(low_bound, float(ordered[0].value)),
                AxisTick(high_bound, float(ordered[1].value)),
            ]
            stable = _fit_stable_axis_mapping(
                endpoint_ticks,
                config,
                forced_mode="linear",
            )
        return stable, {
            "applied": True,
            "raw_tick_count": len(original_ticks),
            "selected_tick_count": len(stable.ticks) if stable.calibrated else 0,
            "selected_scale": stable.kind,
            "rejected_ticks": rejected_out_of_bounds,
            "two_tick_endpoint_certified": endpoint_certified,
            "endpoint_positions_snapped_to_axis_bounds": endpoint_certified,
            "reason": (
                "two_tick_endpoint_linear_certified"
                if endpoint_certified
                else "fewer_than_three_ticks_after_bounds_filter"
            ),
        }

    if len(ticks) < 3 or not all(np.isfinite(tick.pixel) for tick in ticks):
        return mapping, {
            "applied": False,
            "raw_tick_count": len(original_ticks),
            "selected_tick_count": 0,
            "rejected_ticks": [],
            "reason": "mapping_ticks_invalid",
        }

    pixels = np.asarray([tick.pixel for tick in ticks], dtype=float)
    values = np.asarray([tick.value for tick in ticks], dtype=float)
    best: tuple[tuple[float, ...], str, list[int], np.ndarray] | None = None
    modes = ["linear"]
    value_ratio = (
        float(np.max(values) / np.min(values))
        if np.all(values > 0) and np.min(values) > 1e-12
        else 0.0
    )
    if bool(getattr(config, "allow_log_scale", True)) and value_ratio >= 10.0:
        modes.append("log10")

    for mode in modes:
        transformed = np.log10(values) if mode == "log10" else values
        span = float(np.ptp(transformed))
        if span <= 1e-12:
            continue
        tolerance = max(1e-9, span * 0.01)
        for left in range(len(ticks) - 1):
            for right in range(left + 1, len(ticks)):
                if abs(pixels[right] - pixels[left]) < 1.0:
                    continue
                slope, intercept = np.polyfit(
                    pixels[[left, right]],
                    transformed[[left, right]],
                    1,
                )
                predicted = slope * pixels + intercept
                residual = np.abs(predicted - transformed)
                inliers = np.flatnonzero(residual <= tolerance).tolist()
                if len(inliers) < 3:
                    continue
                ordered = sorted(inliers, key=lambda index: pixels[index])
                ordered_values = transformed[ordered]
                value_steps = np.diff(ordered_values)
                if not (
                    np.all(value_steps > 1e-12)
                    or np.all(value_steps < -1e-12)
                ):
                    continue
                inlier_pixels = pixels[ordered]
                if not (
                    np.all(np.diff(inlier_pixels) > 0)
                    or np.all(np.diff(inlier_pixels) < 0)
                ):
                    continue
                rms = float(
                    np.sqrt(np.mean((predicted[ordered] - ordered_values) ** 2))
                    / span
                )
                pixel_coverage = float(
                    np.ptp(inlier_pixels) / max(1e-12, np.ptp(pixels))
                )
                score = (
                    float(len(inliers)),
                    -rms,
                    pixel_coverage,
                )
                if best is None or score > best[0]:
                    best = (score, mode, ordered, predicted)

    if best is None:
        stable = _fit_stable_axis_mapping(ticks, config)
        return stable, {
            "applied": True,
            "raw_tick_count": len(original_ticks),
            "selected_tick_count": len(stable.ticks) if stable.calibrated else 0,
            "selected_scale": stable.kind,
            "rejected_ticks": rejected_out_of_bounds,
            "reason": "no_robust_three_tick_consensus",
        }

    _, selected_mode, selected_indices, _ = best
    selected_ticks = [ticks[index] for index in selected_indices]
    robust = _fit_stable_axis_mapping(
        selected_ticks,
        config,
        forced_mode=selected_mode,
    )
    # Only accept the consensus when it preserves at least three ticks and
    # matches the scale family inferred from the complete OCR candidate set.
    if (
        len(selected_ticks) < 3
        or not robust.calibrated
        or robust.kind != selected_mode
    ):
        return robust, {
            "applied": True,
            "raw_tick_count": len(original_ticks),
            "selected_tick_count": len(robust.ticks) if robust.calibrated else 0,
            "selected_scale": robust.kind,
            "rejected_ticks": rejected_out_of_bounds,
            "reason": "selected_scale_family_mismatch",
        }

    selected_set = set(selected_indices)
    rejected = rejected_out_of_bounds + [
        {"pixel": float(tick.pixel), "value": float(tick.value)}
        for index, tick in enumerate(ticks)
        if index not in selected_set
    ]
    return robust, {
        "applied": True,
        "raw_tick_count": len(original_ticks),
        "selected_tick_count": len(selected_ticks),
        "selected_scale": selected_mode,
        "rejected_ticks": rejected,
    }


def _ambiguous_two_tick_span(
    ticks: list[AxisTick],
    pixel_bounds: tuple[float, float] | None,
) -> bool:
    """Reject two-tick fits that have too little support and extreme scale."""
    if len(ticks) != 2 or pixel_bounds is None or len(pixel_bounds) != 2:
        return False
    low, high = sorted(float(value) for value in pixel_bounds)
    axis_span = high - low
    if axis_span <= 0:
        return True
    pixel_coverage = abs(float(ticks[1].pixel) - float(ticks[0].pixel)) / axis_span
    first = float(ticks[0].value)
    second = float(ticks[1].value)
    same_sign = (first > 0 and second > 0) or (first < 0 and second < 0)
    if not same_sign:
        return pixel_coverage < 0.5
    magnitudes = sorted((abs(first), abs(second)))
    value_ratio = magnitudes[1] / magnitudes[0]
    return pixel_coverage < 0.5 and value_ratio >= 10.0


def _two_tick_endpoint_linear_certificate(
    ticks: list[AxisTick],
    pixel_bounds: tuple[float, float] | None,
) -> bool:
    """Allow a narrow two-tick linear fit only for both axis endpoints.

    Some legitimate charts label only the two linear-axis endpoints.  Two
    interior OCR labels are still insufficient because arbitrary annotations
    can mimic a two-point fit.  Require finite, distinct ticks that cover at
    least 85% of the detected axis and sit near both physical bounds.
    """
    if len(ticks) != 2 or pixel_bounds is None or len(pixel_bounds) != 2:
        return False
    low, high = sorted(float(value) for value in pixel_bounds)
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return False
    ordered = sorted(ticks, key=lambda tick: float(tick.pixel))
    pixels = [float(tick.pixel) for tick in ordered]
    values = [float(tick.value) for tick in ordered]
    if not all(np.isfinite(item) for item in [*pixels, *values]):
        return False
    if abs(pixels[1] - pixels[0]) <= 0 or abs(values[1] - values[0]) <= 1e-12:
        return False
    coverage = abs(pixels[1] - pixels[0]) / span
    margin = max(8.0, span * 0.08)
    return bool(
        coverage >= 0.85
        and abs(pixels[0] - low) <= margin
        and abs(pixels[1] - high) <= margin
    )


def _mapping_fit_error(mapping: AxisMapping, ticks: list[AxisTick]) -> float:
    values = np.asarray([tick.value for tick in ticks], dtype=float)
    pixels = np.asarray([tick.pixel for tick in ticks], dtype=float)
    transformed = np.log10(values) if mapping.kind == "log10" else values
    predicted = mapping.coefficients[0] * pixels + mapping.coefficients[1]
    span = float(np.ptp(transformed))
    if span <= 1e-12:
        return float("inf")
    return float(np.sqrt(np.mean((predicted - transformed) ** 2)) / span)


def _fit_stable_axis_mapping(
    ticks: list[AxisTick],
    config,
    *,
    forced_mode: str | None = None,
) -> AxisMapping:
    """Fit with a scale prior that does not overfit near-constant values."""
    tick_list = list(ticks)
    minimum = int(getattr(config, "minimum_ticks", 2))
    if len(tick_list) < minimum:
        return AxisMapping("unavailable", (1.0, 0.0), tick_list, False)
    pixels = np.asarray([tick.pixel for tick in tick_list], dtype=float)
    values = np.asarray([tick.value for tick in tick_list], dtype=float)
    if np.unique(pixels).size < 2:
        return AxisMapping("unavailable", (1.0, 0.0), tick_list, False)

    linear = np.polyfit(pixels, values, 1)
    linear_mapping = AxisMapping(
        kind="linear",
        coefficients=(float(linear[0]), float(linear[1])),
        ticks=tick_list,
        calibrated=True,
    )
    positive = bool(np.all(values > 0))
    value_ratio = float(np.max(values) / np.min(values)) if positive else 0.0
    log_allowed = bool(getattr(config, "allow_log_scale", True)) and positive and value_ratio >= 10.0
    if forced_mode == "linear" or not log_allowed:
        return linear_mapping
    log_values = np.log10(values)
    log_fit = np.polyfit(pixels, log_values, 1)
    log_mapping = AxisMapping(
        kind="log10",
        coefficients=(float(log_fit[0]), float(log_fit[1])),
        ticks=tick_list,
        calibrated=True,
    )
    if forced_mode == "log10":
        return log_mapping
    return (
        log_mapping
        if _mapping_fit_error(log_mapping, tick_list)
        < 0.9 * _mapping_fit_error(linear_mapping, tick_list)
        else linear_mapping
    )


def _apply_robust_mapping(
    calibration,
    config,
    axis_bounds: dict[str, tuple[float, float]] | None = None,
) -> CalibrationResult:
    mappings = {}
    bounds = axis_bounds or {}
    diagnostics = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in calibration.diagnostics.items()
    }
    for axis in ("x", "y"):
        original = getattr(calibration, f"{axis}_mapping")
        robust, filter_diagnostics = _robust_axis_mapping(
            original,
            config,
            pixel_bounds=bounds.get(axis),
        )
        mappings[axis] = robust
        axis_diagnostics = diagnostics.setdefault(axis, {})
        axis_diagnostics["robust_tick_filter"] = filter_diagnostics
        axis_diagnostics["post_filter_tick_count"] = (
            len(robust.ticks) if robust.calibrated else 0
        )
        axis_diagnostics["post_filter_scale_type"] = robust.kind
    return CalibrationResult(
        mappings["x"],
        mappings["y"],
        diagnostics,
    )


def serialize_calibration(calibration: CalibrationResult) -> dict:
    return {
        "calibrated": calibration.calibrated,
        "diagnostics": calibration.diagnostics,
        "x": {
            "calibrated": calibration.x_mapping.calibrated,
            "kind": calibration.x_mapping.kind,
            "coefficients": list(calibration.x_mapping.coefficients),
            "ticks": [
                {"pixel": tick.pixel, "value": tick.value}
                for tick in calibration.x_mapping.ticks
            ] if calibration.x_mapping.kind in {"linear", "log10"} else [],
        },
        "y": {
            "calibrated": calibration.y_mapping.calibrated,
            "kind": calibration.y_mapping.kind,
            "coefficients": list(calibration.y_mapping.coefficients),
            "ticks": [
                {"pixel": tick.pixel, "value": tick.value}
                for tick in calibration.y_mapping.ticks
            ] if calibration.y_mapping.kind in {"linear", "log10"} else [],
        },
    }


def calibrate_axis_payload(
    image: np.ndarray,
    axes_payload: dict,
    ocr,
    *,
    disable_robust_filter: bool = False,
) -> dict:
    """Calibrate from an in-memory image and serializable axes payload."""
    plot_box = axes_payload.get("plot_box")
    axes = AxisDetection(
        x_axis=axes_payload.get("x_axis"),
        y_axis=axes_payload.get("y_axis"),
        plot_box=(
            Box(
                x1=float(plot_box[0]),
                y1=float(plot_box[1]),
                x2=float(plot_box[2]),
                y2=float(plot_box[3]),
            )
            if plot_box
            else None
        ),
    )
    config = load_paper_config().calibration
    calibration = calibrate_axes(
        image,
        axes,
        config,
        ocr=ocr,
    )
    if not disable_robust_filter:
        axis_bounds: dict[str, tuple[float, float]] = {}
        x_axis = axes_payload.get("x_axis")
        y_axis = axes_payload.get("y_axis")
        if isinstance(x_axis, list) and len(x_axis) >= 4:
            axis_bounds["x"] = (
                min(float(x_axis[0]), float(x_axis[2])),
                max(float(x_axis[0]), float(x_axis[2])),
            )
        if isinstance(y_axis, list) and len(y_axis) >= 4:
            axis_bounds["y"] = (
                min(float(y_axis[1]), float(y_axis[3])),
                max(float(y_axis[1]), float(y_axis[3])),
            )
        calibration = _apply_robust_mapping(calibration, config, axis_bounds)
    return serialize_calibration(calibration)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image")
    parser.add_argument("--axes")
    parser.add_argument("--output")
    parser.add_argument(
        "--det-model",
        default=os.getenv("MATCURVS_PADDLE_DET_MODEL"),
        help="PaddleOCR text detection model, e.g. PP-OCRv5_server_det.",
    )
    parser.add_argument(
        "--rec-model",
        default=os.getenv("MATCURVS_PADDLE_REC_MODEL"),
        help="PaddleOCR text recognition model, e.g. PP-OCRv5_server_rec.",
    )
    parser.add_argument(
        "--device",
        default=os.getenv("MATCURVS_PADDLE_DEVICE", "cpu"),
        help="PaddleOCR device, normally cpu for this isolated axis runner.",
    )
    parser.add_argument(
        "--disable-robust-filter",
        action="store_true",
        default=os.getenv("MATCURVS_DISABLE_ROBUST_FILTER", "").lower()
        in {"1", "true", "yes"},
        help="Use raw official OCR tick fitting without consensus filtering.",
    )
    parser.add_argument(
        "--model-probe",
        action="store_true",
        help="Report the selected OCR models and exit after initialization.",
    )
    args = parser.parse_args()

    ocr = _create_ocr(args.det_model, args.rec_model, args.device)
    if args.model_probe:
        print(json.dumps({
            "detection_model": args.det_model,
            "recognition_model": args.rec_model,
            "device": args.device,
        }, ensure_ascii=False))
        return
    if not args.image or not args.axes or not args.output:
        parser.error("--image, --axes and --output are required")

    payload = json.loads(Path(args.axes).read_text(encoding="utf-8"))
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)
    result = calibrate_axis_payload(
        image,
        payload,
        ocr=ocr,
        disable_robust_filter=args.disable_robust_filter,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "calibrated": result["calibrated"],
        "x_ticks": len(result["x"]["ticks"]),
        "y_ticks": len(result["y"]["ticks"]),
        "detection_model": args.det_model,
        "recognition_model": args.rec_model,
        "output": str(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
