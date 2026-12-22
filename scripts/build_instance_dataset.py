#!/usr/bin/env python3
"""Build a persistent per-curve instance/centerline dataset from L1."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "MATCURVS_DATA_ROOT",
        str(ROOT / "data" / "matcurvs_l1"),
    )
)
sys.path.insert(0, str(ROOT))

from scripts.train_l1_foreground import (  # noqa: E402
    _load_annotation,
    _plot_crop,
    _rasterize,
    _split_records,
)


def _centerline(points, shape) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(points) >= 2:
        array = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [array], False, 1, 1, cv2.LINE_8)
    return mask


def _line_color(image: np.ndarray, points) -> list[float] | None:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    samples = []
    for x, y in points:
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]):
            continue
        patch = lab[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2]
        if patch.size:
            samples.append(patch.reshape(-1, 3).mean(axis=0))
    if not samples:
        return None
    return [round(float(value), 2) for value in np.mean(samples, axis=0)]


def _record(path: Path) -> dict:
    return {
        "stem": path.stem,
        "image_path": str(path),
        "annotation_path": str(path.parent.parent / "annotations" / f"{path.stem}.json"),
    }


def _build_panel(
    record: dict,
    split: str,
    output: Path,
) -> tuple[dict | None, list[str]]:
    image = cv2.imread(record["image_path"], cv2.IMREAD_COLOR)
    if image is None:
        return None, ["image_unreadable"]
    annotation = _load_annotation(Path(record["annotation_path"]))
    axis_box = _plot_crop(image, annotation)
    all_points = [
        (float(point["pixel"][0]), float(point["pixel"][1]))
        for line in annotation.get("lines", {}).values()
        for point in line.get("points", [])
        if "pixel" in point
    ]
    if all_points:
        xs = [point[0] for point in all_points]
        ys = [point[1] for point in all_points]
        x0 = max(0, min(axis_box[0], int(np.floor(min(xs))) - 2))
        y0 = max(0, min(axis_box[1], int(np.floor(min(ys))) - 2))
        x1 = min(image.shape[1], max(axis_box[2], int(np.ceil(max(xs))) + 2))
        y1 = min(image.shape[0], max(axis_box[3], int(np.ceil(max(ys))) + 2))
    else:
        x0, y0, x1, y1 = axis_box
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None, ["degenerate_crop"]
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None, ["empty_crop"]
    panel_dir = output / "masks" / split / record["stem"]
    panel_dir.mkdir(parents=True, exist_ok=True)
    instances = []
    raw_lines = list(annotation.get("lines", {}).items())
    for curve_index, (label, line) in enumerate(raw_lines):
        global_points = [
            (float(point["pixel"][0]), float(point["pixel"][1]))
            for point in line.get("points", [])
            if "pixel" in point
        ]
        points = [(x - x0, y - y0) for x, y in global_points]
        if len(points) < 8:
            continue
        span = max((x for x, _ in points), default=0) - min(
            (x for x, _ in points), default=0
        )
        if span < max(5, crop.shape[1] * 0.05):
            continue
        mask = _rasterize(points, crop.shape[:2], thickness=3)
        centerline = _centerline(points, crop.shape[:2])
        if int(mask.sum()) == 0 or int(centerline.sum()) == 0:
            continue
        mask_path = panel_dir / f"curve_{curve_index:03d}_mask.png"
        centerline_path = panel_dir / f"curve_{curve_index:03d}_centerline.png"
        cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
        cv2.imwrite(
            str(centerline_path),
            centerline.astype(np.uint8) * 255,
        )
        instances.append({
            "curve_index": curve_index,
            "label": label,
            "points": len(points),
            "x_span": round(float(span), 3),
            "polyline": [[round(x, 3), round(y, 3)] for x, y in points],
            "mask_path": str(mask_path.relative_to(output)),
            "centerline_path": str(centerline_path.relative_to(output)),
            "color_lab": _line_color(crop, points),
        })
    if not instances:
        return None, ["no_usable_instances"]
    union = np.zeros(crop.shape[:2], dtype=np.uint8)
    overlap_count = np.zeros(crop.shape[:2], dtype=np.uint8)
    for instance in instances:
        mask = cv2.imread(
            str(output / instance["mask_path"]),
            cv2.IMREAD_GRAYSCALE,
        )
        union = np.maximum(union, mask)
        overlap_count += (mask > 0).astype(np.uint8)
    if int(union.sum()) == 0:
        return None, ["empty_union"]
    ignore = (overlap_count > 1).astype(np.uint8) * 255
    ignore_path = panel_dir / "instance_ignore.png"
    cv2.imwrite(str(ignore_path), ignore)
    visible_pixels = int((union > 0).sum())
    overlap_pixels = int((ignore > 0).sum())
    return {
        "image_id": record["stem"],
        "paper_id": record["stem"].rsplit("_", 1)[0],
        "source_image": str(Path(record["image_path"]).resolve()),
        "source_annotation": str(Path(record["annotation_path"]).resolve()),
        "split": split,
        "crop_box": [int(x0), int(y0), int(x1), int(y1)],
        "axis_crop_box": [int(value) for value in axis_box],
        "crop_expanded_for_curve_bounds": [
            int(x0),
            int(y0),
            int(x1),
            int(y1),
        ] != [int(value) for value in axis_box],
        "image_width": int(crop.shape[1]),
        "image_height": int(crop.shape[0]),
        "instance_count": len(instances),
        "instance_ready": True,
        "label_quality": "manual_l1_polyline_overlap_ignore",
        "ignore_path": str(ignore_path.relative_to(output)),
        "visible_pixels": visible_pixels,
        "overlap_pixels": overlap_pixels,
        "unique_instance_pixels": visible_pixels - overlap_pixels,
        "instances": instances,
    }, []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train_records, val_records, _ = _split_records(
        args.data_root,
        args.data_root / "leakage_clean_hold.txt",
        args.seed,
        0.20,
    )
    hold_ids = [
        line.strip()
        for line in (args.data_root / "leakage_clean_hold.txt").read_text().splitlines()
        if line.strip()
    ]
    hold_records = [
        _record(args.data_root / "images" / f"{image_id}.jpg")
        for image_id in hold_ids
    ]
    split_records = {
        "train": train_records,
        "val": val_records,
        "hold": hold_records,
    }
    manifests = {}
    summary = {}
    for split, records in split_records.items():
        rows = []
        rejects = []
        for record in records:
            row, reasons = _build_panel(record, split, args.output)
            if row is None:
                rejects.append({
                    "image_id": record["stem"],
                    "reasons": reasons,
                })
            else:
                rows.append(row)
        manifest_path = args.output / f"{split}_manifest.json"
        manifest_path.write_text(
            json.dumps({
                "schema_version": "instance-v2-overlap-ignore",
                "split": split,
                "panels": rows,
                "rejects": rejects,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifests[split] = str(manifest_path)
        curve_counts = [row["instance_count"] for row in rows]
        summary[split] = {
            "panels": len(rows),
            "rejects": len(rejects),
            "curves": sum(curve_counts),
            "overlap_pixels": sum(
                row.get("overlap_pixels", 0) for row in rows
            ),
            "unique_instance_pixels": sum(
                row.get("unique_instance_pixels", 0) for row in rows
            ),
            "curve_distribution": dict(sorted(Counter(curve_counts).items())),
            "mean_curves": (
                round(sum(curve_counts) / len(curve_counts), 4)
                if curve_counts else 0
            ),
            "papers": len({row["paper_id"] for row in rows}),
            "manifest": str(manifest_path),
        }
    split_audit = {
        split: set(row["paper_id"] for row in rows)
        for split, rows in {
            split: json.loads(Path(path).read_text())["panels"]
            for split, path in manifests.items()
        }.items()
    }
    overlap = {
        "train_val": sorted(split_audit["train"] & split_audit["val"]),
        "train_hold": sorted(split_audit["train"] & split_audit["hold"]),
        "val_hold": sorted(split_audit["val"] & split_audit["hold"]),
    }
    report = {
        "schema_version": "instance-v2-overlap-ignore",
        "data_root": str(args.data_root),
        "output": str(args.output),
        "summary": summary,
        "paper_overlap": overlap,
        "gate": {
            "instance_ready": all(
                info["panels"] > 0 for info in summary.values()
            ),
            "paper_disjoint_train_val": not overlap["train_val"],
            "paper_disjoint_train_hold": not overlap["train_hold"],
        },
        "manifests": manifests,
    }
    report_path = args.output / "dataset_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
