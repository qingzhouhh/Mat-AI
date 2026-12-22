#!/usr/bin/env python3
"""Build blind Plottracer/instance comparison images for VLM judging."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


COLORS = (
    (36, 96, 255),
    (255, 130, 36),
    (50, 190, 70),
    (220, 70, 220),
    (40, 210, 220),
    (160, 90, 50),
)
HEADER_HEIGHT = 42
TARGET_HEIGHT = 620


def _load_rows(path: Path, key: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get(key) or []
    return {
        str(row["image_id"]): row
        for row in rows
        if row.get("image_id")
    }


def _rasterize(polyline, shape, thickness=5):
    mask = np.zeros(shape[:2], np.uint8)
    points = np.asarray(polyline, dtype=float)
    if len(points) >= 2:
        cv2.polylines(
            mask,
            [np.rint(points).astype(np.int32).reshape((-1, 1, 2))],
            False,
            1,
            thickness,
            cv2.LINE_AA,
        )
    return mask.astype(bool)


def _agreement(left, right, shape) -> dict:
    left_masks = [_rasterize(curve, shape) for curve in left]
    right_masks = [_rasterize(curve, shape) for curve in right]
    if not left_masks or not right_masks:
        return {"mean_matched_iou": 0.0, "match_fraction": 0.0}
    matrix = np.asarray([
        [
            float((a & b).sum() / max(1, (a | b).sum()))
            for b in right_masks
        ]
        for a in left_masks
    ])
    rows, columns = linear_sum_assignment(-matrix)
    matched = [float(matrix[row, column]) for row, column in zip(rows, columns)]
    return {
        "mean_matched_iou": float(np.mean(matched)),
        "match_fraction": float(np.mean([
            value >= 0.30 for value in matched
        ])),
    }


def _draw_overlay(
    image: np.ndarray,
    curves,
    prefix: str,
    origin: tuple[float, float],
):
    canvas = image.copy()
    ox, oy = origin
    for index, polyline in enumerate(curves, 1):
        points = np.asarray([
            [float(point[0]) + ox, float(point[1]) + oy]
            for point in polyline
            if len(point) >= 2
        ], dtype=float)
        if len(points) < 2:
            continue
        color = COLORS[(index - 1) % len(COLORS)]
        cv2.polylines(
            canvas,
            [np.rint(points).astype(np.int32).reshape((-1, 1, 2))],
            False,
            color,
            4,
            cv2.LINE_AA,
        )
        anchor = np.rint(points[len(points) // 2]).astype(int)
        cv2.putText(
            canvas,
            f"{prefix}{index}",
            tuple(anchor + np.asarray([5, -5])),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{prefix}{index}",
            tuple(anchor + np.asarray([5, -5])),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _resize_panel(image: np.ndarray, title: str):
    height, width = image.shape[:2]
    scale = TARGET_HEIGHT / max(1, height)
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), TARGET_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    panel = np.full(
        (TARGET_HEIGHT + HEADER_HEIGHT, resized.shape[1], 3),
        255,
        np.uint8,
    )
    panel[HEADER_HEIGHT:] = resized
    cv2.putText(
        panel,
        title,
        (10, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plottracer", type=Path, required=True)
    parser.add_argument("--plottracer-predictions", type=Path)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument(
        "--order",
        choices=["random", "plottracer_first", "instance_first"],
        default="random",
    )
    args = parser.parse_args()

    plottracer = _load_rows(args.plottracer, "results")
    predictions = (
        _load_rows(args.plottracer_predictions, "panels")
        if args.plottracer_predictions else {}
    )
    instance_payload = json.loads(args.instance.read_text(encoding="utf-8"))
    instance = {
        str(row["image_id"]): row
        for row in instance_payload.get("panel_rows", [])
        if row.get("image_id")
    }
    manifest_panels = {
        str(panel["image_id"]): panel
        for panel in json.loads(
            Path(instance_payload["manifest"]).read_text(encoding="utf-8")
        ).get("panels", [])
    }

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id in sorted(set(plottracer) & set(instance)):
        baseline = plottracer[image_id]
        candidate = instance[image_id]
        raw = predictions.get(image_id)
        plottracer_curves = (
            [
                curve.get("pixel_points", [])
                for curve in raw.get("curves", [])
            ]
            if raw is not None
            else [
                curve.get("pixel_points", [])
                for curve in baseline.get("curves", [])
            ]
        )
        instance_curves = candidate.get("predicted_polylines") or []
        panel = manifest_panels.get(image_id)
        if not panel:
            continue
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        x0, y0, x1, y1 = panel["crop_box"]
        source_crop = image[y0:y1, x0:x1]
        overlays = {
            "plottracer": _draw_overlay(
                image,
                plottracer_curves,
                "P",
                (0.0, 0.0),
            ),
            "instance": _draw_overlay(
                image,
                instance_curves,
                "I",
                (float(x0), float(y0)),
            ),
        }
        overlay_paths = {}
        overlay_crop_paths = {}
        for candidate_name, overlay in overlays.items():
            path = image_dir / f"{image_id}_{candidate_name}.jpg"
            cv2.imwrite(
                str(path),
                overlay,
                [cv2.IMWRITE_JPEG_QUALITY, 94],
            )
            overlay_paths[candidate_name] = str(path)
            crop_path = image_dir / f"{image_id}_{candidate_name}_crop.jpg"
            cv2.imwrite(
                str(crop_path),
                overlay[y0:y1, x0:x1],
                [cv2.IMWRITE_JPEG_QUALITY, 94],
            )
            overlay_crop_paths[candidate_name] = str(crop_path)
        source_crop_path = image_dir / f"{image_id}_source_crop.jpg"
        cv2.imwrite(
            str(source_crop_path),
            source_crop,
            [cv2.IMWRITE_JPEG_QUALITY, 94],
        )
        shuffled = ["plottracer", "instance"]
        if args.order == "instance_first":
            shuffled.reverse()
        elif args.order == "random":
            random.Random(f"{args.seed}:{image_id}").shuffle(shuffled)
        blind_map = {"A": shuffled[0], "B": shuffled[1]}
        panels = [
            _resize_panel(image, "SOURCE IMAGE"),
            _resize_panel(overlays[blind_map["A"]], "CANDIDATE A"),
            _resize_panel(overlays[blind_map["B"]], "CANDIDATE B"),
        ]
        comparison = np.hstack(panels)
        comparison_path = image_dir / f"{image_id}.jpg"
        cv2.imwrite(
            str(comparison_path),
            comparison,
            [cv2.IMWRITE_JPEG_QUALITY, 94],
        )
        vertical_comparison = np.vstack([
            np.hstack([
                _resize_panel(image, "SOURCE IMAGE"),
                _resize_panel(overlays[blind_map["A"]], "CANDIDATE A"),
            ]),
            np.hstack([
                _resize_panel(image, "SOURCE IMAGE"),
                _resize_panel(overlays[blind_map["B"]], "CANDIDATE B"),
            ]),
        ])
        vertical_path = image_dir / f"{image_id}_vertical.jpg"
        cv2.imwrite(
            str(vertical_path),
            vertical_comparison,
            [cv2.IMWRITE_JPEG_QUALITY, 94],
        )
        agreement = _agreement(
            plottracer_curves,
            [
                [
                    [point[0] + x0, point[1] + y0]
                    for point in curve
                ]
                for curve in instance_curves
            ],
            image.shape,
        )
        plottracer_score = (
            float(baseline.get("lr05", 0.0)),
            float(baseline.get("mean_matched_iou", 0.0)),
        )
        instance_score = (
            float(candidate.get("lr05", 0.0)),
            float(candidate.get("mean_matched_iou", 0.0)),
        )
        winner = (
            "instance"
            if instance_score[0] > plottracer_score[0]
            else "plottracer"
            if plottracer_score[0] > instance_score[0]
            else "tie"
        )
        rows.append({
            "image_id": image_id,
            "comparison_image": str(comparison_path),
            "comparison_image_vertical": str(vertical_path),
            "source_image": str(image_path),
            "source_crop_image": str(source_crop_path),
            "candidate_overlays": overlay_paths,
            "candidate_overlay_crops": overlay_crop_paths,
            "blind_map": blind_map,
            "plottracer_curve_count": len(plottracer_curves),
            "instance_curve_count": len(instance_curves),
            "plottracer_self_quality": baseline.get("self_quality"),
            "instance_inference_features": candidate.get(
                "inference_features"
            ),
            "candidate_agreement": agreement,
            "evaluation_only": {
                "plottracer_lr05": plottracer_score[0],
                "instance_lr05": instance_score[0],
                "plottracer_mean_iou": plottracer_score[1],
                "instance_mean_iou": instance_score[1],
                "winner": winner,
            },
        })
    manifest = {
        "plottracer": str(args.plottracer),
        "plottracer_predictions": (
            str(args.plottracer_predictions)
            if args.plottracer_predictions else None
        ),
        "instance": str(args.instance),
        "data_root": str(args.data_root),
        "seed": args.seed,
        "order": args.order,
        "panels": len(rows),
        "rows": rows,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "panels": len(rows),
        "images": str(image_dir),
        "labels": {
            winner: sum(
                row["evaluation_only"]["winner"] == winner
                for row in rows
            )
            for winner in ("plottracer", "instance", "tie")
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
