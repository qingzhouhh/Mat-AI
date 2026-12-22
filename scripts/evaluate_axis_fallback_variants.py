#!/usr/bin/env python3
"""Compare deterministic Plottracer fallbacks on forced missing-axis panels."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.plottracer_adapter import (  # noqa: E402
    extract_with_plottracer,
    plot_area_reference,
)
from scripts.evaluate_l1_foreground import _match, _rasterize  # noqa: E402


def _enhance(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _run(record, variant, timeout):
    image_id = record["stem"]
    image = cv2.imread(str(record["image_path"]), cv2.IMREAD_COLOR)
    annotation = json.loads(record["annotation_path"].read_text())
    extra_args = []
    with tempfile.TemporaryDirectory(prefix="axis_variant_") as tmp:
        source = record["image_path"]
        if variant in {"clahe", "clahe_remove_grid"}:
            source = Path(tmp) / "clahe.jpg"
            cv2.imwrite(str(source), _enhance(image), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if variant in {"remove_grid", "clahe_remove_grid"}:
            extra_args.append("--remove-grid")
        reference = plot_area_reference(str(source))
        try:
            extracted = extract_with_plottracer(
                str(source),
                n_curves=len(annotation.get("lines", {})),
                timeout=timeout,
                reference_points=reference["reference_points"],
                locations=reference["locations"],
                extra_args=extra_args,
            )
        except Exception as exc:
            return {
                "image_id": image_id,
                "variant": variant,
                "error": f"{type(exc).__name__}: {exc}",
                "lr05": 0.0,
            }
    gt_points = [
        [tuple(point["pixel"]) for point in line.get("points", [])]
        for line in annotation.get("lines", {}).values()
    ]
    height, width = image.shape[:2]
    gt_masks = [_rasterize(points, (height, width)) for points in gt_points]
    pred_masks = [
        _rasterize(curve.get("pixel_points", []), (height, width))
        for curve in extracted["curves"]
    ]
    matched = _match(gt_masks, pred_masks)
    return {
        "image_id": image_id,
        "variant": variant,
        "n_gt": len(gt_masks),
        "n_pred": len(pred_masks),
        "exact_count": len(gt_masks) == len(pred_masks),
        "lr05": (
            sum(value >= 0.5 for value in matched) / len(gt_masks)
            if gt_masks else 0.0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT / "training_runs/l1_foreground_synth_v2/split.json",
    )
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=75)
    parser.add_argument("--variants", default="base,remove_grid,clahe,clahe_remove_grid")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = json.loads(args.split_file.read_text())[args.split_key][:args.limit]
    records = [
        {
            "stem": image_id,
            "image_path": args.data_root / "images" / f"{image_id}.jpg",
            "annotation_path": args.data_root / "annotations" / f"{image_id}.json",
        }
        for image_id in ids
    ]
    variants = [
        value.strip() for value in args.variants.split(",") if value.strip()
    ]
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(_run, record, variant, args.timeout)
            for variant in variants
            for record in records
        ]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"{index}/{len(futures)} {result['variant']} {result['lr05']:.3f}", flush=True)
    summary = {}
    for variant in variants:
        rows = [row for row in results if row["variant"] == variant]
        summary[variant] = {
            "panels": len(rows),
            "errors": sum("error" in row for row in rows),
            "mean_lr05": float(np.mean([row["lr05"] for row in rows])),
            "exact_count": float(np.mean([
                row.get("exact_count", False) for row in rows
            ])),
        }
    payload = {"variants": summary, "results": results}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
