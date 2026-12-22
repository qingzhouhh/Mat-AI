#!/usr/bin/env python3
"""Audit image files selected by a document batch manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.batch_root.expanduser().resolve()
    manifest = json.loads((root / "batch_manifest.json").read_text())
    output = args.output or root / "image_audit.json"
    records = []
    for entry in manifest.get("records", []):
        if entry.get("route") != "image_inspection":
            continue
        path = Path(entry["path"])
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            records.append({
                **entry,
                "decode_ok": False,
                "quality_flags": ["decode_failed"],
            })
            continue
        gray = image if len(image.shape) == 2 else cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
        height, width = gray.shape[:2]
        laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        standard_deviation = float(gray.std())
        white_ratio = float((gray >= 250).mean())
        flags = []
        if width < 300 or height < 200:
            flags.append("low_resolution")
        if laplacian < 5.0:
            flags.append("low_sharpness")
        if standard_deviation < 5.0:
            flags.append("low_contrast")
        if white_ratio > 0.98:
            flags.append("near_blank")
        if any(reason == "duplicate_content" for reason in entry.get("anomaly_reasons", [])):
            flags.append("duplicate_content")
        records.append({
            "relative_path": entry["relative_path"],
            "sha256": entry["sha256"],
            "decode_ok": True,
            "width": width,
            "height": height,
            "channels": 1 if len(image.shape) == 2 else image.shape[2],
            "mean_gray": round(float(gray.mean()), 4),
            "std_gray": round(standard_deviation, 4),
            "laplacian_variance": round(laplacian, 4),
            "white_ratio": round(white_ratio, 6),
            "quality_flags": flags,
        })
    payload = {
        "batch_root": str(root),
        "images": len(records),
        "decode_failures": sum(not item["decode_ok"] for item in records),
        "flagged_images": sum(bool(item.get("quality_flags")) for item in records),
        "records": records,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps({
        key: value for key, value in payload.items() if key != "records"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
