#!/usr/bin/env python3
"""Rank extraction bad cases and attach geometry/image failure features."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def _records(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text())
    records = payload.get("results")
    if records is None and payload.get("runs"):
        records = payload["runs"][0]["results"]
    return {
        str(record["image_id"]): record
        for record in records or []
        if "lr05" in record
    }


def _segments_intersect(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (
            q[1] - p[1]
        ) * (r[0] - p[0])
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0


def _curve_crossing_pairs(curves: list[list[tuple[float, float]]]) -> int:
    count = 0
    for first, second in itertools.combinations(curves, 2):
        crossed = False
        for a, b in zip(first, first[1:]):
            for c, d in zip(second, second[1:]):
                if _segments_intersect(a, b, c, d):
                    crossed = True
                    break
            if crossed:
                break
        count += int(crossed)
    return count


def _curve_color_distance(
    image: np.ndarray,
    curves: list[list[tuple[float, float]]],
) -> float | None:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    means = []
    for points in curves:
        pixels = []
        for x, y in points:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]:
                patch = lab[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2]
                if patch.size:
                    pixels.append(patch.reshape(-1, 3).mean(axis=0))
        if pixels:
            means.append(np.mean(pixels, axis=0))
    if len(means) < 2:
        return None
    distances = [
        float(np.linalg.norm(first - second))
        for first, second in itertools.combinations(means, 2)
    ]
    return float(np.mean(distances))


def _classification(record: dict, features: dict) -> str:
    if "error" in record or int(record.get("n_pred", 0)) == 0:
        return "empty_or_error"
    if not record.get("exact_count", True):
        if int(record["n_pred"]) < int(record["n_gt"]):
            return "under_segmentation_or_merge"
        return "over_segmentation_or_axis_artifact"
    if float(record.get("lr05", 0.0)) < 0.5:
        if features.get("crossing_pairs", 0) > 0:
            return "crossing_instance_assignment"
        if (features.get("mean_color_distance") or 99) < 12:
            return "same_color_instance_assignment"
        return "wrong_instance_assignment"
    return "partial_trajectory"


def _repair_plan(failure: str, features: dict) -> dict:
    plans = {
        "empty_or_error": {
            "primary": "retry_extraction",
            "fallbacks": ["count_consensus", "axis_yolo_ocr", "review"],
            "automatic": True,
        },
        "under_segmentation_or_merge": {
            "primary": "legend_mask_and_recount",
            "fallbacks": ["joint_multitrack", "llm_sam2_review"],
            "automatic": True,
        },
        "over_segmentation_or_axis_artifact": {
            "primary": "count_consensus_and_axis_validation",
            "fallbacks": ["artifact_filter", "review"],
            "automatic": True,
        },
        "crossing_instance_assignment": {
            "primary": "joint_multitrack",
            "fallbacks": ["marker_hint", "llm_sam2_review"],
            "automatic": False,
        },
        "same_color_instance_assignment": {
            "primary": "embedding_reseparation",
            "fallbacks": ["marker_hint", "llm_sam2_review"],
            "automatic": False,
        },
        "wrong_instance_assignment": {
            "primary": "curve_identity_review",
            "fallbacks": ["embedding_reseparation", "llm_sam2_review"],
            "automatic": False,
        },
        "partial_trajectory": {
            "primary": "gap_spike_repair",
            "fallbacks": ["axis_yolo_ocr", "local_sam2", "review"],
            "automatic": True,
        },
    }
    plan = dict(plans.get(failure, plans["wrong_instance_assignment"]))
    if not features.get("axis_available", True):
        plan["fallbacks"] = [
            "axis_yolo_ocr",
            *plan["fallbacks"],
        ]
    if features.get("crossing_pairs", 0) > 0:
        plan["context"] = "crossing_present"
    elif (features.get("mean_color_distance") or 99) < 12:
        plan["context"] = "same_color_present"
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plottracer", type=Path, required=True)
    parser.add_argument("--rescue", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path)
    args = parser.parse_args()
    plottracer = _records(args.plottracer)
    rescue = _records(args.rescue)
    adaptive = _records(args.adaptive)
    rows = []
    for image_id, adaptive_record in adaptive.items():
        if image_id in plottracer:
            record, source = plottracer[image_id], "plottracer"
        elif image_id in rescue:
            record, source = rescue[image_id], "axis_rescue"
        else:
            record, source = adaptive_record, "adaptive"
        image = cv2.imread(str(args.data_root / "images" / f"{image_id}.jpg"))
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text()
        )
        raw_curves = [
            [tuple(point["pixel"]) for point in line.get("points", [])]
            for line in annotation.get("lines", {}).values()
        ]
        curves = [
            value for value in raw_curves if len(value) >= 2
        ]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        color_distance = _curve_color_distance(image, curves)
        features = {
            "source": source,
            "axis_available": bool(
                annotation.get("axis_detection", {}).get("x_axis_line")
                and annotation.get("axis_detection", {}).get("y_axis_line")
            ),
            "crossing_pairs": _curve_crossing_pairs(curves),
            "mean_color_distance": color_distance,
            "image_std_gray": float(gray.std()),
            "image_laplacian": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        }
        failure = _classification(record, features)
        rows.append({
            "image_id": image_id,
            **record,
            **features,
            "failure_class": failure,
            "repair_plan": _repair_plan(failure, features),
        })
    rows.sort(key=lambda row: (
        float(row.get("lr05", 0.0)),
        row.get("failure_class", ""),
    ))
    groups = {}
    for failure, values in itertools.groupby(
        sorted(rows, key=lambda row: row["failure_class"]),
        key=lambda row: row["failure_class"],
    ):
        group = list(values)
        groups[failure] = {
            "count": len(group),
            "mean_lr05": float(np.mean([row["lr05"] for row in group])),
            "mean_n_gt": float(np.mean([row["n_gt"] for row in group])),
            "axis_missing": sum(not row["axis_available"] for row in group),
            "crossing_panels": sum(row["crossing_pairs"] > 0 for row in group),
            "same_color_panels": sum(
                (row["mean_color_distance"] or 99) < 12 for row in group
            ),
            "repair_routes": dict(Counter(
                row["repair_plan"]["primary"] for row in group
            )),
        }
    repair_routes = Counter(
        row["repair_plan"]["primary"] for row in rows
    )
    payload = {
        "panels": len(rows),
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "failure_counts": dict(Counter(row["failure_class"] for row in rows)),
        "failure_groups": groups,
        "repair_routes": dict(repair_routes),
        "worst_cases": rows[:30],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.csv_output:
        fieldnames = sorted({
            key for row in rows for key in row
        })
        with args.csv_output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({
        "panels": payload["panels"],
        "source_counts": payload["source_counts"],
        "failure_counts": payload["failure_counts"],
        "failure_groups": payload["failure_groups"],
        "repair_routes": payload["repair_routes"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
