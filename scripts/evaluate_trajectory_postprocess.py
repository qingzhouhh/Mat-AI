#!/usr/bin/env python3
"""Sweep label-free polyline cleanup variants over cached Plottracer traces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from evaluate_crossing_repair import _record


def _array(curve: dict) -> np.ndarray:
    values = np.asarray(curve.get("pixel_points", []), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    values = values[:, :2]
    values = values[np.argsort(values[:, 0], kind="stable")]
    if not len(values):
        return values
    keep = np.r_[True, np.diff(values[:, 0]) > 1e-9]
    return values[keep]


def _median(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values.copy()
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.asarray([
        np.median(padded[index:index + window])
        for index in range(len(values))
    ])


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _hampel(values: np.ndarray, window: int, sigma: float) -> np.ndarray:
    if window <= 2 or len(values) < 3:
        return values.copy()
    radius = window // 2
    output = values.copy()
    padded = np.pad(values, (radius, radius), mode="edge")
    scale = 1.4826
    for index in range(len(values)):
        local = padded[index:index + window]
        median = float(np.median(local))
        mad = float(np.median(np.abs(local - median))) * scale
        if mad > 0 and abs(float(values[index]) - median) > sigma * mad:
            output[index] = median
    return output


def _variant_points(
    points: np.ndarray,
    method: str,
    parameter: int,
    sigma: float = 3.0,
) -> np.ndarray:
    if len(points) < 3:
        return points.copy()
    output = points.copy()
    if method == "median":
        output[:, 1] = _median(output[:, 1], parameter)
    elif method == "moving_average":
        output[:, 1] = _moving_average(output[:, 1], parameter)
    elif method == "savgol":
        window = min(parameter, len(output) if len(output) % 2 else len(output) - 1)
        if window >= 5:
            output[:, 1] = savgol_filter(
                output[:, 1],
                window_length=window,
                polyorder=2,
                mode="interp",
            )
    elif method == "savgol_quartic":
        window = min(parameter, len(output) if len(output) % 2 else len(output) - 1)
        if window >= 7:
            output[:, 1] = savgol_filter(
                output[:, 1],
                window_length=window,
                polyorder=4,
                mode="interp",
            )
    elif method == "hampel":
        output[:, 1] = _hampel(output[:, 1], parameter, sigma)
    elif method == "hampel_median":
        output[:, 1] = _median(_hampel(output[:, 1], parameter, sigma), 3)
    else:
        raise ValueError(method)
    output[:, 0] = points[:, 0]
    return output


def _curves(panel: dict, points_by_curve: list[np.ndarray]) -> list[dict]:
    return [
        {
            "label": str(index + 1),
            "pixel_points": points.tolist(),
            "source": "plottracer_postprocess",
        }
        for index, points in enumerate(points_by_curve)
    ]


def _summary(rows: list[dict]) -> dict:
    return {
        "panels": len(rows),
        "lr05": float(np.mean([row["lr05"] for row in rows])),
        "lr06": float(np.mean([row["lr06"] for row in rows])),
        "lr07": float(np.mean([row["lr07"] for row in rows])),
        "mean_matched_iou": float(np.mean([
            row["mean_matched_iou"] for row in rows
        ])),
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    variants = [("base", "base", 0, 0.0)]
    for parameter in (3, 5, 7, 9, 11):
        variants.append((f"median_{parameter}", "median", parameter, 0.0))
    for parameter in (3, 5, 7):
        variants.append((
            f"moving_average_{parameter}",
            "moving_average",
            parameter,
            0.0,
        ))
    for parameter in (5, 7, 9, 11, 15):
        variants.append((f"savgol_{parameter}", "savgol", parameter, 0.0))
    for parameter in (7, 9, 11, 15):
        variants.append((
            f"savgol_quartic_{parameter}",
            "savgol_quartic",
            parameter,
            0.0,
        ))
    for parameter in (5, 7, 9):
        for sigma in (2.0, 3.0, 4.0):
            variants.append((
                f"hampel_{parameter}_s{sigma:g}",
                "hampel",
                parameter,
                sigma,
            ))
            variants.append((
                f"hampel_median_{parameter}_s{sigma:g}",
                "hampel_median",
                parameter,
                sigma,
            ))

    rows = {name: [] for name, *_ in variants}
    panel_rows = []
    for path in sorted(args.cache_dir.glob("*.json")):
        panel = json.loads(path.read_text(encoding="utf-8"))
        if "error" in panel:
            continue
        base_points = [_array(curve) for curve in panel["curves"]]
        report = {"image_id": panel["image_id"], "variants": {}}
        dummy = np.zeros(tuple(panel["image_shape"]), dtype=np.uint8)
        for name, method, parameter, sigma in variants:
            if method == "base":
                points = base_points
            else:
                points = [
                    _variant_points(value, method, parameter, sigma)
                    for value in base_points
                ]
            record = _record(
                panel["image_id"],
                panel["annotation"],
                dummy,
                _curves(panel, points),
            )
            rows[name].append(record)
            report["variants"][name] = record
        panel_rows.append(report)

    summaries = {
        name: _summary(values)
        for name, values in rows.items()
    }
    best = max(
        summaries,
        key=lambda name: (
            summaries[name]["lr05"],
            summaries[name]["mean_matched_iou"],
        ),
    )
    payload = {
        "cache_dir": str(args.cache_dir),
        "variants": summaries,
        "best_variant": best,
        "panels": panel_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "best_variant": best,
        **{
            key: value
            for key, value in summaries[best].items()
            if key != "results"
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
