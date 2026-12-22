#!/usr/bin/env python3
"""Build multi-teacher pseudo trajectories from count and pixel-IoU agreement."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _rasterize(points, shape, thickness=5):
    image = np.zeros(shape[:2], np.uint8)
    if len(points) >= 2:
        array = (
            np.rint(np.asarray(points, dtype=float))
            .astype(np.int32)
            .reshape((-1, 1, 2))
        )
        cv2.polylines(
            image,
            [array],
            False,
            1,
            thickness,
            cv2.LINE_AA,
        )
    return image.astype(bool)


def _iou(left, right):
    union = np.logical_or(left, right).sum()
    return (
        float(np.logical_and(left, right).sum() / union)
        if union else 0.0
    )


def _points(curve):
    return curve.get("pixel_points") or curve.get("points") or []


def _average_trajectory(curves):
    arrays = []
    for curve in curves:
        points = np.asarray(_points(curve), dtype=float)
        if len(points) >= 2:
            points = points[np.argsort(points[:, 0], kind="stable")]
            arrays.append(points)
    if not arrays:
        return []
    left = max(float(points[:, 0].min()) for points in arrays)
    right = min(float(points[:, 0].max()) for points in arrays)
    if right <= left:
        return _points(curves[0])
    x = np.linspace(left, right, 128)
    ys = [
        np.interp(x, points[:, 0], points[:, 1])
        for points in arrays
    ]
    return [[float(value_x), float(value_y)] for value_x, value_y in zip(
        x,
        np.mean(ys, axis=0),
    )]


def _panel_curves(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload, payload.get("curves") or []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher",
        action="append",
        required=True,
        help="name=directory containing per-panel teacher JSON files",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-iou", type=float, default=0.45)
    parser.add_argument("--minimum-teachers", type=int, default=2)
    args = parser.parse_args()

    teachers = {}
    for value in args.teacher:
        name, directory = value.split("=", 1)
        root = Path(directory)
        teachers[name] = {
            path.stem: path for path in root.glob("*.json")
        }
    panel_ids = sorted(set.intersection(*[
        set(files) for files in teachers.values()
    ]))
    output_dir = args.output / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for panel_id in panel_ids:
        payloads = {}
        curves = {}
        image_path = None
        for name, files in teachers.items():
            payload, values = _panel_curves(files[panel_id])
            payloads[name] = payload
            curves[name] = values
            image_path = image_path or payload.get("image_path")
        image = cv2.imread(str(image_path))
        if image is None:
            rows.append({
                "panel_id": panel_id,
                "grade": "C",
                "error": "image_unreadable",
            })
            continue
        counts = {name: len(values) for name, values in curves.items()}
        count_consensus = len(set(counts.values())) == 1
        teacher_names = list(curves)
        reference = teacher_names[0]
        assignments = {
            reference: list(range(len(curves[reference])))
        }
        pair_ious = {}
        for other in teacher_names[1:]:
            reference_masks = [
                _rasterize(_points(curve), image.shape)
                for curve in curves[reference]
            ]
            other_masks = [
                _rasterize(_points(curve), image.shape)
                for curve in curves[other]
            ]
            if not reference_masks or not other_masks:
                pair_ious[other] = []
                continue
            matrix = np.asarray([
                [_iou(left, right) for right in other_masks]
                for left in reference_masks
            ])
            left_indices, right_indices = linear_sum_assignment(-matrix)
            matched = [
                float(matrix[left, right])
                for left, right in zip(left_indices, right_indices)
            ]
            pair_ious[other] = matched
            assignments[other] = dict(zip(
                left_indices.tolist(),
                right_indices.tolist(),
            ))
        minimum_pair_iou = min(
            (
                min(values) if values else 0.0
                for values in pair_ious.values()
            ),
            default=0.0,
        )
        all_iou_agree = minimum_pair_iou >= float(args.minimum_iou)
        consensus = count_consensus and all_iou_agree
        if consensus:
            grade = "A_consensus"
        elif count_consensus:
            grade = "B_count_only"
        else:
            grade = "C"
        consensus_curves = []
        if consensus:
            for index in range(len(curves[reference])):
                members = [curves[reference][index]]
                for other in teacher_names[1:]:
                    other_index = assignments[other].get(index)
                    if other_index is not None:
                        members.append(curves[other][other_index])
                points = _average_trajectory(members)
                consensus_curves.append({
                    "curve_index": index,
                    "label": f"Line_{index + 1}",
                    "pixel_points": points,
                    "real_points": [],
                    "coordinate_space": "pixel",
                    "confidence": round(minimum_pair_iou, 6),
                    "source": "teacher_consensus",
                })
        result = {
            "panel_id": panel_id,
            "image_path": image_path,
            "grade": grade,
            "counts": counts,
            "count_consensus": count_consensus,
            "minimum_pair_iou": minimum_pair_iou,
            "pair_ious": pair_ious,
            "curves": consensus_curves,
            "teachers": {
                name: str(files[panel_id])
                for name, files in teachers.items()
            },
        }
        result_file = output_dir / f"{panel_id}.json"
        result_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append({
            "panel_id": panel_id,
            "grade": grade,
            "counts": counts,
            "minimum_pair_iou": minimum_pair_iou,
            "curves": len(consensus_curves),
            "result_file": str(result_file),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    summary = {
        "teachers": {
            name: str(root)
            for name, root in zip(
                teachers,
                [value.split("=", 1)[1] for value in args.teacher],
            )
        },
        "panels": len(rows),
        "grades": {
            grade: sum(row.get("grade") == grade for row in rows)
            for grade in ("A_consensus", "B_count_only", "C")
        },
        "consensus_curves": sum(row.get("curves", 0) for row in rows),
        "manifest": str(args.output / "prediction_manifest.json"),
        "rows": rows,
    }
    (args.output / "prediction_manifest.json").write_text(
        json.dumps({
            row["panel_id"]: row["result_file"]
            for row in rows
            if row.get("result_file")
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
