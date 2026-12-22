#!/usr/bin/env python3
"""Convert gated A_union pseudo trajectories into union-only training masks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_l1_foreground import _rasterize


def _centerline(points, shape) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(points) >= 2:
        array = np.rint(np.asarray(points)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [array], False, 1, 1, cv2.LINE_8)
    return mask


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pseudo-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grades", default="A_union")
    args = parser.parse_args()
    accepted_grades = {
        value.strip() for value in args.grades.split(",") if value.strip()
    }
    rows = [
        json.loads(line)
        for line in args.pseudo_manifest.read_text().splitlines()
        if line.strip()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    panels = []
    rejects = []
    accepted_image_hashes = set()
    for row_index, row in enumerate(rows):
        if row.get("grade") not in accepted_grades:
            continue
        image_path = Path(str(row.get("image_path") or ""))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            rejects.append({"row": row_index, "reason": "image_unreadable"})
            continue
        image_hash = _file_sha(image_path)
        if image_hash in accepted_image_hashes:
            rejects.append({"row": row_index, "reason": "duplicate_panel_image"})
            continue
        raw_panel_id = str(row.get("panel_id") or f"panel_{row_index}")
        panel_id = f"{row_index:04d}_{raw_panel_id}"
        panel_dir = args.output / "masks" / panel_id
        panel_dir.mkdir(parents=True, exist_ok=True)
        instances = []
        union = np.zeros(image.shape[:2], dtype=bool)
        centerline = np.zeros(image.shape[:2], dtype=np.uint8)
        for curve_index, curve in enumerate(row.get("curves", [])):
            points = [
                (float(point[0]), float(point[1]))
                for point in curve.get("pixel_points", [])
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
            if len(points) < 8:
                continue
            mask = _rasterize(points, image.shape, thickness=3) > 0
            if not mask.any():
                continue
            center = _centerline(points, image.shape)
            mask_path = panel_dir / f"curve_{curve_index:03d}_mask.png"
            centerline_path = panel_dir / f"curve_{curve_index:03d}_centerline.png"
            cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
            cv2.imwrite(str(centerline_path), center.astype(np.uint8) * 255)
            union |= mask
            centerline = np.maximum(centerline, center)
            instances.append({
                "curve_index": curve_index,
                "label": str(curve.get("label", curve_index + 1)),
                "points": len(points),
                "x_span": float(max(x for x, _ in points) - min(x for x, _ in points)),
                "polyline": [[round(x, 3), round(y, 3)] for x, y in points],
                "mask_path": str(mask_path.relative_to(args.output)),
                "centerline_path": str(centerline_path.relative_to(args.output)),
                "pseudo": True,
            })
        if not instances or not union.any():
            rejects.append({"row": row_index, "reason": "no_usable_curves"})
            continue
        accepted_image_hashes.add(image_hash)
        panels.append({
            "image_id": panel_id,
            "paper_id": str(row.get("paper_sha") or "unknown"),
            "source_image": str(image_path.resolve()),
            "source_annotation": str(args.pseudo_manifest),
            "split": "train",
            "crop_box": [0, 0, int(image.shape[1]), int(image.shape[0])],
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "instance_count": len(instances),
            "instance_ready": False,
            "label_quality": "pseudo_A_union",
            "source_image_sha": image_hash,
            "instances": instances,
        })
    manifest_path = args.output / "train_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": "union-v1",
        "source_manifest": str(args.pseudo_manifest),
        "panels": panels,
        "rejects": rejects,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "schema_version": "union-v1",
        "output": str(args.output),
        "panels": len(panels),
        "curves": sum(panel["instance_count"] for panel in panels),
        "curve_distribution": dict(sorted(Counter(
            panel["instance_count"] for panel in panels
        ).items())),
        "rejects": rejects,
        "manifest": str(manifest_path),
    }
    (args.output / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
