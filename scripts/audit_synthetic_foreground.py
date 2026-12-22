#!/usr/bin/env python3
"""Audit synthetic foreground annotations for label and distribution defects."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_l1_foreground import (  # noqa: E402
    _load_annotation,
    _plot_crop,
    _rasterize,
    _split_records,
)


def _hash_points(line: dict) -> str:
    points = [
        [round(float(point["pixel"][0]), 2), round(float(point["pixel"][1]), 2)]
        for point in line.get("points", [])
        if "pixel" in point
    ]
    return hashlib.sha1(
        json.dumps(points, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _ink_near(image: np.ndarray, x: float, y: float, radius: int) -> bool:
    height, width = image.shape[:2]
    xi = int(round(x))
    yi = int(round(y))
    x0, x1 = max(0, xi - radius), min(width, xi + radius + 1)
    y0, y1 = max(0, yi - radius), min(height, yi + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    patch = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 1]
    ink = (gray < 175) | (saturation > 45)
    return bool(ink.any())


def _annotation_support(annotation: dict, image: np.ndarray, radius: int) -> dict:
    vertex_total = vertex_supported = 0
    midpoint_total = midpoint_supported = 0
    for line in annotation.get("lines", {}).values():
        points = [
            tuple(map(float, point["pixel"]))
            for point in line.get("points", [])
            if "pixel" in point
        ]
        for x, y in points:
            vertex_total += 1
            vertex_supported += int(_ink_near(image, x, y, radius))
        for first, second in zip(points, points[1:]):
            x = (first[0] + second[0]) / 2
            y = (first[1] + second[1]) / 2
            midpoint_total += 1
            midpoint_supported += int(_ink_near(image, x, y, radius))
    return {
        "vertex_support": vertex_supported / vertex_total if vertex_total else None,
        "midpoint_support": (
            midpoint_supported / midpoint_total if midpoint_total else None
        ),
        "vertices": vertex_total,
        "midpoints": midpoint_total,
    }


def _real_stats(data_root: Path, sample_size: int, radius: int) -> dict:
    train, val, _ = _split_records(
        data_root,
        data_root / "leakage_clean_hold.txt",
        seed=42,
        val_fraction=0.20,
    )
    records = train + val
    random.Random(42).shuffle(records)
    records = records[:sample_size]
    fractions = []
    supports = []
    sizes = []
    counts = Counter()
    for record in records:
        image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
        annotation = _load_annotation(record["annotation_path"])
        x0, y0, x1, y1 = _plot_crop(image, annotation)
        crop = image[y0:y1, x0:x1]
        mask = np.zeros(crop.shape[:2], np.uint8)
        for line in annotation.get("lines", {}).values():
            points = [
                (point["pixel"][0] - x0, point["pixel"][1] - y0)
                for point in line.get("points", [])
                if "pixel" in point
            ]
            mask = np.maximum(mask, _rasterize(points, crop.shape, thickness=3))
        resized = cv2.resize(mask, (640, 640), interpolation=cv2.INTER_NEAREST)
        fractions.append(float(resized.mean()))
        sizes.append(list(crop.shape[:2]))
        counts[len(annotation.get("lines", {}))] += 1
        supports.append(_annotation_support(annotation, image, radius))
    return {
        "samples": len(records),
        "positive_fraction_mean": float(np.mean(fractions)),
        "positive_fraction_p10_p50_p90": [
            float(value) for value in np.percentile(fractions, [10, 50, 90])
        ],
        "curve_count_distribution": dict(sorted(counts.items())),
        "crop_height_range": [min(x[0] for x in sizes), max(x[0] for x in sizes)],
        "crop_width_range": [min(x[1] for x in sizes), max(x[1] for x in sizes)],
        "vertex_support_mean": float(np.mean([
            item["vertex_support"] for item in supports
            if item["vertex_support"] is not None
        ])),
        "midpoint_support_mean": float(np.mean([
            item["midpoint_support"] for item in supports
            if item["midpoint_support"] is not None
        ])),
    }


def _synthetic_stats(root: Path, sample_size: int, radius: int) -> dict:
    paths = sorted(root.glob("*_annotation.json"))
    random.Random(42).shuffle(paths)
    paths = paths[:sample_size]
    fractions = []
    supports = []
    curve_counts = Counter()
    global_styles = Counter()
    line_style_metadata = 0
    unique_shapes = set()
    image_hashes = set()
    invisible_candidates = 0
    style_values = {}
    exact_mask_support_values = []
    for annotation_path in paths:
        annotation = _load_annotation(annotation_path)
        image_path = annotation_path.parent / annotation["image_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        image_hashes.add(hashlib.sha256(image_path.read_bytes()).hexdigest())
        mask = np.zeros(image.shape[:2], np.uint8)
        for line in annotation.get("lines", {}).values():
            points = [tuple(point["pixel"]) for point in line.get("points", [])]
            mask = np.maximum(mask, _rasterize(points, image.shape, thickness=3))
            unique_shapes.add(_hash_points(line))
            metadata = line.get("render") or {}
            if metadata:
                line_style_metadata += 1
                if metadata.get("linestyle") == "None" and metadata.get("marker") is None:
                    invisible_candidates += 1
            mask_path = line.get("mask_path")
            if mask_path:
                exact_mask = cv2.imread(
                    str(annotation_path.parent / mask_path),
                    cv2.IMREAD_GRAYSCALE,
                )
                if exact_mask is not None:
                    ys, xs = np.where(exact_mask > 0)
                    if len(xs) > 500:
                        selected = np.linspace(0, len(xs) - 1, 500).astype(int)
                        xs, ys = xs[selected], ys[selected]
                    if len(xs):
                        supported = sum(
                            int(_ink_near(image, float(x), float(y), radius))
                            for x, y in zip(xs, ys)
                        )
                        exact_mask_support_values.append(supported / len(xs))
        resized = cv2.resize(mask, (640, 640), interpolation=cv2.INTER_NEAREST)
        fractions.append(float(resized.mean()))
        curve_counts[len(annotation.get("lines", {}))] += 1
        style = (annotation.get("synthetic_metadata") or {}).get("style", "unknown")
        global_styles[style] += 1
        supports.append(_annotation_support(annotation, image, radius))
        support = supports[-1]
        values = style_values.setdefault(
            style, {"fractions": [], "vertices": [], "midpoints": []}
        )
        values["fractions"].append(float(resized.mean()))
        if support["vertex_support"] is not None:
            values["vertices"].append(support["vertex_support"])
        if support["midpoint_support"] is not None:
            values["midpoints"].append(support["midpoint_support"])
    return {
        "samples": len(paths),
        "unique_images": len(image_hashes),
        "unique_curve_shapes": len(unique_shapes),
        "positive_fraction_mean": float(np.mean(fractions)),
        "positive_fraction_p10_p50_p90": [
            float(value) for value in np.percentile(fractions, [10, 50, 90])
        ],
        "curve_count_distribution": dict(sorted(curve_counts.items())),
        "global_style_distribution": dict(global_styles),
        "lines_with_render_metadata": line_style_metadata,
        "invisible_line_candidates": invisible_candidates,
        "exact_mask_ink_support_mean": (
            float(np.mean(exact_mask_support_values))
            if exact_mask_support_values
            else None
        ),
        "style_stats": {
            style: {
                "samples": len(values["fractions"]),
                "positive_fraction_mean": float(np.mean(values["fractions"])),
                "vertex_support_mean": float(np.mean(values["vertices"])),
                "midpoint_support_mean": float(np.mean(values["midpoints"])),
            }
            for style, values in sorted(style_values.items())
        },
        "vertex_support_mean": float(np.mean([
            item["vertex_support"] for item in supports
            if item["vertex_support"] is not None
        ])),
        "midpoint_support_mean": float(np.mean([
            item["midpoint_support"] for item in supports
            if item["midpoint_support"] is not None
        ])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, action="append", required=True)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--real-samples", type=int, default=114)
    parser.add_argument("--synthetic-samples", type=int, default=500)
    parser.add_argument("--ink-radius", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "real_l1": _real_stats(args.data_root, args.real_samples, args.ink_radius),
        "synthetic": [
            {
                "directory": str(path),
                **_synthetic_stats(path, args.synthetic_samples, args.ink_radius),
            }
            for path in args.synthetic_dir
        ],
        "interpretation": {
            "midpoint_support": (
                "For marker-only or dashed curves, low support means the "
                "continuous training polyline labels invisible pixels."
            ),
            "render_metadata": (
                "Without per-line render metadata the loader cannot reproduce "
                "markers, dashes or gaps."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
