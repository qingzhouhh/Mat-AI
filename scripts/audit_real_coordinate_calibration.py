#!/usr/bin/env python3
"""Audit current OCR calibration against L1 manual real coordinates."""
from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(MATCURVS_SRC))

# Axis calibration does not need matdeplot's OpenAI-backed pipeline imports.
# Keep the package path available while bypassing its eager __init__ imports.
matdeplot_package = types.ModuleType("matdeplot")
matdeplot_package.__path__ = [str(MATCURVS_SRC / "matdeplot")]
sys.modules.setdefault("matdeplot", matdeplot_package)

from mcp_servers.matcurvs_tool import (
    _axis_mapping_quality,
    _axis_reliable,
    _load_cfg,
    _try_real_axis_calibration,
)


def _ids(path: Path, key: str, limit: int) -> list[str]:
    if path.suffix.lower() == ".json":
        values = json.loads(path.read_text(encoding="utf-8"))[key]
    else:
        values = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    ids = [str(value) for value in values]
    return ids[:limit] if limit > 0 else ids


def _normalized_mae(predicted, expected) -> tuple[float, float]:
    predicted = np.asarray(predicted, dtype=float)
    expected = np.asarray(expected, dtype=float)
    count = min(len(predicted), len(expected))
    if count < 2:
        return float("nan"), float("nan")
    predicted = predicted[:count]
    expected = expected[:count]
    absolute = float(np.mean(np.abs(predicted - expected)))
    span = float(np.ptp(expected))
    normalized = absolute / max(1e-12, span)
    return absolute, normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-key", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--backend",
        choices=["rapid", "paddle", "paddle_raw", "hybrid"],
        default="rapid",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = _load_cfg()
    rows = []
    for image_id in _ids(args.ids_file, args.ids_key, args.limit):
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text(
                encoding="utf-8"
            )
        )
        gt_curves = []
        pixel_curves = []
        for line in annotation.get("lines", {}).values():
            pixel = [
                [float(point["pixel"][0]), float(point["pixel"][1])]
                for point in line.get("points", [])
                if "pixel" in point and "real" in point
            ]
            real = [
                [float(point["real"][0]), float(point["real"][1])]
                for point in line.get("points", [])
                if "pixel" in point and "real" in point
            ]
            if len(pixel) >= 2:
                pixel_curves.append({
                    "pixel_points": pixel,
                    "points": pixel,
                })
                gt_curves.append(real)
        image_path = str(args.data_root / "images" / f"{image_id}.jpg")
        if args.backend in {"rapid", "hybrid"}:
            calibration_cfg = cfg
            if args.backend == "rapid":
                calibration_cfg = dict(cfg)
                calibration_cfg["paddle_ocr_python"] = ""
            mapped, calibration = _try_real_axis_calibration(
                image_path,
                pixel_curves,
                calibration_cfg,
            )
        else:
            import cv2
            from matdeplot.calibration import map_polyline
            from matdeplot.detectors import detect_axes
            from matcurvs_patch.official_pipeline import (
                PaddleOCRCalibrationBridge,
            )

            axes = detect_axes(
                Path(image_path),
                Path(str(cfg["axis_checkpoint"])),
                confidence=0.5,
            )
            bridge = PaddleOCRCalibrationBridge(
                str(cfg["paddle_ocr_python"]),
                str(cfg["paddle_ocr_script"]),
                det_model=str(cfg.get("paddle_ocr_det_model", "")),
                rec_model=str(cfg.get("paddle_ocr_rec_model", "")),
                cache_home=str(cfg.get("paddle_ocr_cache_home", "")),
            )
            previous_filter = os.environ.get(
                "MATCURVS_DISABLE_ROBUST_FILTER"
            )
            if args.backend == "paddle_raw":
                os.environ["MATCURVS_DISABLE_ROBUST_FILTER"] = "1"
            try:
                result = bridge.calibrate(
                    cv2.imread(image_path, cv2.IMREAD_COLOR),
                    axes,
                )
            finally:
                if previous_filter is None:
                    os.environ.pop(
                        "MATCURVS_DISABLE_ROBUST_FILTER",
                        None,
                    )
                else:
                    os.environ[
                        "MATCURVS_DISABLE_ROBUST_FILTER"
                    ] = previous_filter
            mappings = {
                "x": {
                    "kind": result.x_mapping.kind,
                    "coefficients": list(result.x_mapping.coefficients),
                    "ticks": [
                        {"pixel": tick.pixel, "value": tick.value}
                        for tick in result.x_mapping.ticks
                    ],
                },
                "y": {
                    "kind": result.y_mapping.kind,
                    "coefficients": list(result.y_mapping.coefficients),
                    "ticks": [
                        {"pixel": tick.pixel, "value": tick.value}
                        for tick in result.y_mapping.ticks
                    ],
                },
            }
            x_quality = _axis_mapping_quality(mappings["x"])
            y_quality = _axis_mapping_quality(mappings["y"])
            x_reliable = _axis_reliable(
                mappings["x"],
                x_quality,
                result.diagnostics.get("x", {}),
            )
            y_reliable = _axis_reliable(
                mappings["y"],
                y_quality,
                result.diagnostics.get("y", {}),
            )
            mapped = []
            if x_reliable:
                for curve in pixel_curves:
                    points = curve["pixel_points"]
                    if y_reliable:
                        real = map_polyline(points, result)
                        space = "real"
                    else:
                        x_mapping = mappings["x"]
                        slope, intercept = x_mapping["coefficients"]
                        real = []
                        for x, y in points:
                            transformed = slope * float(x) + intercept
                            x_value = (
                                10.0 ** transformed
                                if x_mapping["kind"] == "log10"
                                else transformed
                            )
                            real.append([float(x_value), -float(y)])
                        space = "x_real_y_pixel"
                    mapped.append({
                        "pixel_points": points,
                        "real_points": real,
                        "coordinate_space": space,
                    })
            calibration = {
                "calibrated": bool(x_reliable),
                "fully_calibrated": bool(x_reliable and y_reliable),
                "x_axis_calibrated": x_reliable,
                "y_axis_calibrated": y_reliable,
                "coordinate_space": (
                    "real"
                    if y_reliable
                    else "x_real_y_pixel"
                    if x_reliable
                    else "pixel"
                ),
                "calibration_confidence": min(
                    x_quality["confidence"],
                    y_quality["confidence"],
                ) if y_reliable else (
                    x_quality["confidence"] * 0.6
                    if x_reliable else 0.0
                ),
                "x_quality": {**x_quality, "strictly_reliable": x_reliable},
                "y_quality": {**y_quality, "strictly_reliable": y_reliable},
                "x": mappings["x"],
                "y": mappings["y"],
                "diagnostics": result.diagnostics,
            }
        curve_errors = []
        for index, (predicted_curve, expected) in enumerate(
            zip(mapped, gt_curves)
        ):
            predicted = predicted_curve.get("real_points") or []
            x_abs, x_norm = _normalized_mae(
                [point[0] for point in predicted],
                [point[0] for point in expected],
            )
            y_abs, y_norm = _normalized_mae(
                [point[1] for point in predicted],
                [point[1] for point in expected],
            )
            curve_errors.append({
                "curve_index": index,
                "x_mae": x_abs,
                "x_normalized_mae": x_norm,
                "y_mae": y_abs,
                "y_normalized_mae": y_norm,
                "predicted_points": len(predicted),
                "gt_points": len(expected),
            })
        rows.append({
            "image_id": image_id,
            "n_curves": len(gt_curves),
            "calibration": calibration,
            "curve_errors": curve_errors,
        })
    produced = [
        row for row in rows
        if row["calibration"].get("calibrated")
        and row["curve_errors"]
    ]
    x_calibrated_panels = sum(
        bool(row["calibration"].get("x_axis_calibrated"))
        for row in rows
    )
    y_calibrated_panels = sum(
        bool(row["calibration"].get("y_axis_calibrated"))
        for row in rows
    )
    fully_calibrated_panels = sum(
        bool(row["calibration"].get("fully_calibrated"))
        for row in rows
    )
    pixel_only_panels = sum(
        row["calibration"].get("coordinate_space") == "pixel"
        for row in rows
    )
    all_errors = [
        error for row in produced for error in row["curve_errors"]
    ]
    x_values = [
        error["x_normalized_mae"] for error in all_errors
        if np.isfinite(error["x_normalized_mae"])
    ]
    y_values = [
        error["y_normalized_mae"] for error in all_errors
        if np.isfinite(error["y_normalized_mae"])
    ]
    payload = {
        "panels": len(rows),
        "backend": args.backend,
        "x_calibrated_panels": x_calibrated_panels,
        "y_calibrated_panels": y_calibrated_panels,
        "fully_calibrated_panels": fully_calibrated_panels,
        "pixel_only_panels": pixel_only_panels,
        "calibrated_panels": len(produced),
        "calibration_rate": len(produced) / max(1, len(rows)),
        "real_curves_compared": len(all_errors),
        "x_normalized_mae_mean": float(np.mean(x_values)) if x_values else None,
        "x_normalized_mae_median": float(np.median(x_values)) if x_values else None,
        "y_normalized_mae_mean": float(np.mean(y_values)) if y_values else None,
        "y_normalized_mae_median": float(np.median(y_values)) if y_values else None,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in payload.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
