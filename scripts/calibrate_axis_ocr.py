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
) -> tuple[AxisMapping, dict]:
    """Keep the largest monotonic tick consensus and reject chart annotations."""

    ticks = list(mapping.ticks)
    if len(ticks) < 3 or not mapping.calibrated:
        return mapping, {
            "applied": False,
            "raw_tick_count": len(ticks),
            "selected_tick_count": 0,
            "rejected_ticks": [],
            "reason": "mapping_unavailable_or_synthetic_ticks_blocked",
        }

    pixels = np.asarray([tick.pixel for tick in ticks], dtype=float)
    values = np.asarray([tick.value for tick in ticks], dtype=float)
    best: tuple[tuple[float, ...], str, list[int], np.ndarray] | None = None
    modes = ["linear"]
    if np.all(values > 0):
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
        return mapping, {
            "applied": False,
            "raw_tick_count": len(ticks),
            "selected_tick_count": len(ticks),
            "rejected_ticks": [],
        }

    _, selected_mode, selected_indices, _ = best
    selected_ticks = [ticks[index] for index in selected_indices]
    robust = fit_axis_mapping(selected_ticks, config)
    # Only accept the consensus when it preserves at least three ticks and
    # matches the scale family inferred from the complete OCR candidate set.
    if (
        len(selected_ticks) < 3
        or not robust.calibrated
        or robust.kind != selected_mode
    ):
        return mapping, {
            "applied": False,
            "raw_tick_count": len(ticks),
            "selected_tick_count": len(ticks),
            "rejected_ticks": [],
        }

    selected_set = set(selected_indices)
    rejected = [
        {"pixel": float(tick.pixel), "value": float(tick.value)}
        for index, tick in enumerate(ticks)
        if index not in selected_set
    ]
    return robust, {
        "applied": True,
        "raw_tick_count": len(ticks),
        "selected_tick_count": len(selected_ticks),
        "selected_scale": selected_mode,
        "rejected_ticks": rejected,
    }


def _apply_robust_mapping(calibration, config) -> CalibrationResult:
    mappings = {}
    diagnostics = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in calibration.diagnostics.items()
    }
    for axis in ("x", "y"):
        original = getattr(calibration, f"{axis}_mapping")
        robust, filter_diagnostics = _robust_axis_mapping(original, config)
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
            "kind": calibration.x_mapping.kind,
            "coefficients": list(calibration.x_mapping.coefficients),
            "ticks": [
                {"pixel": tick.pixel, "value": tick.value}
                for tick in calibration.x_mapping.ticks
            ] if calibration.x_mapping.kind in {"linear", "log10"} else [],
        },
        "y": {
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
        calibration = _apply_robust_mapping(calibration, config)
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
