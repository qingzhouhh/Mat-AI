#!/usr/bin/env python3
"""Calibrate gated pseudo-label trajectories for MatCurvs-Reasoning QA."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.matcurvs_tool import (  # noqa: E402
    _load_cfg,
    _try_real_axis_calibration,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grades", default="A")
    parser.add_argument("--families", nargs="*")
    parser.add_argument(
        "--l2-curves-metadata",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l2/metadata_curves.jsonl"
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse calibrated curves from an earlier output directory",
    )
    parser.add_argument(
        "--require-full-real",
        action="store_true",
        help="Only register panels with calibrated real x and y",
    )
    args = parser.parse_args()

    curves_by_panel = {}
    if args.l2_curves_metadata.is_file():
        for line in args.l2_curves_metadata.read_text(
            encoding="utf-8"
        ).splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            curves_by_panel.setdefault(
                str(record["panel_id"]),
                [],
            ).append(record)

    allowed_grades = {
        value.strip() for value in args.grades.split(",") if value.strip()
    }
    allowed_families = set(args.families or [])
    label_paths = sorted(args.labels.glob("*.json"))
    selected = []
    for path in label_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if allowed_grades and payload.get("grade") not in allowed_grades:
            continue
        if allowed_families and payload.get("chart_family") not in allowed_families:
            continue
        curves = payload.get("curves") or []
        if not curves:
            continue
        selected.append((path, payload))
    if args.limit:
        selected = selected[: args.limit]

    cfg = _load_cfg()
    output = args.output
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    rows = []
    for index, (path, payload) in enumerate(selected, start=1):
        image_path = payload.get("image_path")
        curves = [
            {
                **curve,
                "pixel_points": curve.get("pixel_points") or [],
                "coordinate_space": curve.get("coordinate_space")
                or "normalized_manual",
            }
            for curve in payload.get("curves", [])
        ]
        output_file = prediction_dir / f"{payload['panel_id']}.json"
        if args.reuse_existing and output_file.is_file():
            previous = json.loads(output_file.read_text(encoding="utf-8"))
            mapped = previous.get("curves", [])
            calibration = previous.get("calibration", {})
        else:
            mapped, calibration = _try_real_axis_calibration(
                str(image_path),
                curves,
                cfg,
            )
        full_real = bool(
            calibration.get("calibrated")
            and calibration.get("fully_calibrated")
            and calibration.get("coordinate_space") == "real"
        )
        expected_curves = curves_by_panel.get(
            str(payload.get("panel_id")),
            [],
        )
        assigned_labels = {
            offset: (
                f"Line_{curve.get('curve_index', offset) + 1}"
            )
            for offset, curve in enumerate(mapped)
        }
        assigned_errors = {}
        if expected_curves and mapped:
            matrix = np.zeros((len(expected_curves), len(mapped)), dtype=float)
            for expected_index, expected in enumerate(expected_curves):
                expected_x_span = max(
                    1e-9,
                    float(expected["x_max"]) - float(expected["x_min"]),
                )
                expected_y_span = max(
                    1e-9,
                    float(expected["y_max"]) - float(expected["y_min"]),
                )
                for curve_index, curve in enumerate(mapped):
                    points = np.asarray(
                        curve.get("real_points") or [],
                        dtype=float,
                    )
                    if len(points) < 2:
                        matrix[expected_index, curve_index] = 1e6
                        continue
                    x_min = float(points[:, 0].min())
                    x_max = float(points[:, 0].max())
                    y_min = float(points[:, 1].min())
                    y_max = float(points[:, 1].max())
                    matrix[expected_index, curve_index] = (
                        abs(x_min - float(expected["x_min"])) / expected_x_span
                        + abs(x_max - float(expected["x_max"])) / expected_x_span
                        + abs(y_min - float(expected["y_min"])) / expected_y_span
                        + abs(y_max - float(expected["y_max"])) / expected_y_span
                    )
            expected_indices, curve_indices = linear_sum_assignment(matrix)
            for expected_index, curve_index in zip(
                expected_indices,
                curve_indices,
            ):
                expected = expected_curves[expected_index]
                assigned_labels[int(curve_index)] = str(expected["label"])
                assigned_errors[int(curve_index)] = float(
                    matrix[expected_index, curve_index]
                )

        curve_payload = {
            "panel_id": payload.get("panel_id"),
            "source_paper_sha": payload.get("source_paper_sha"),
            "chart_family": payload.get("chart_family"),
            "image_path": image_path,
            "grade": payload.get("grade"),
            "coordinate_space": (
                "real" if full_real else
                calibration.get("coordinate_space", "pixel")
            ),
            "calibration": calibration,
            "curves": [
                {
                    "label": (
                        assigned_labels.get(offset)
                        or str(curve.get("label"))
                        or f"Line_{curve.get('curve_index', offset) + 1}"
                    ),
                    "curve_index": curve.get("curve_index", offset),
                    "pixel_points": curve.get("pixel_points", []),
                    "real_points": curve.get("real_points", []),
                    "coordinate_space": curve.get(
                        "coordinate_space",
                        calibration.get("coordinate_space", "pixel"),
                    ),
                    "confidence": curve.get("confidence"),
                    "identity_range_error": round(
                        assigned_errors.get(offset, 0.0),
                        6,
                    ),
                }
                for offset, curve in enumerate(mapped)
            ],
        }
        output_file.write_text(
            json.dumps(curve_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if not args.require_full_real or full_real:
            manifest[str(payload["panel_id"])] = str(output_file)
            image_stem = Path(str(image_path)).stem
            manifest[image_stem] = str(output_file)
        row = {
            "panel_id": payload.get("panel_id"),
            "image_stem": Path(str(image_path)).stem,
            "chart_family": payload.get("chart_family"),
            "grade": payload.get("grade"),
            "calibrated": bool(calibration.get("calibrated")),
            "fully_calibrated": full_real,
            "coordinate_space": curve_payload["coordinate_space"],
            "calibration_confidence": calibration.get(
                "calibration_confidence"
            ),
            "ocr_backend": calibration.get("ocr_backend"),
            "error": calibration.get("reason"),
            "result_file": str(output_file),
        }
        rows.append(row)
        print(json.dumps({
            "index": index,
            "panels": len(selected),
            **row,
        }, ensure_ascii=False), flush=True)

    manifest_path = output / "prediction_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "labels": str(args.labels),
        "selected": len(selected),
        "fully_calibrated": sum(row["fully_calibrated"] for row in rows),
        "x_only": sum(
            row["coordinate_space"] == "x_real_y_pixel" for row in rows
        ),
        "uncalibrated": sum(
            row["coordinate_space"] not in {"real", "x_real_y_pixel"}
            for row in rows
        ),
        "manifest": str(manifest_path),
        "rows": rows,
    }
    summary_path = output / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
