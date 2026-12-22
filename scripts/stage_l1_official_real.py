#!/usr/bin/env python3
"""Stage released L1 calibration panels into the official flat real-data layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hold = set((args.l1_root / "leakage_clean_hold.txt").read_text().split())
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    for annotation_path in sorted((args.l1_root / "annotations").glob("*.json")):
        stem = annotation_path.stem
        if stem in hold:
            continue
        image_path = args.l1_root / "images" / f"{stem}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image_link = args.output / f"{stem}.jpg"
        annotation_link = args.output / f"{stem}_annotation.json"
        if not image_link.exists():
            image_link.symlink_to(image_path)
        if not annotation_link.exists():
            annotation_link.symlink_to(annotation_path)
        count += 1
    print(json.dumps({"panels": count, "output": str(args.output)}))


if __name__ == "__main__":
    main()
