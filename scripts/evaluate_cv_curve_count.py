#!/usr/bin/env python3
"""Evaluate the independent CV curve-count signal against annotation K."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matcurvs_patch.curve_count_cv import estimate_curve_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-key", default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.ids_file.suffix.lower() == ".json":
        ids = [
            str(value)
            for value in json.loads(
                args.ids_file.read_text(encoding="utf-8")
            )[args.ids_key]
        ]
    else:
        ids = [
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    rows = []
    for image_id in ids:
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text(
                encoding="utf-8"
            )
        )
        gt = len(annotation.get("lines", {}))
        try:
            estimate = estimate_curve_count(
                str(args.data_root / "images" / f"{image_id}.jpg")
            )
        except Exception as exc:
            estimate = {
                "curve_count": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        rows.append({
            "image_id": image_id,
            "n_gt": gt,
            "cv_k": estimate.get("curve_count"),
            "confidence": estimate.get("confidence"),
            "exact": estimate.get("curve_count") == gt,
            **estimate,
        })
    valid = [row for row in rows if row.get("cv_k") is not None]
    payload = {
        "panels": len(rows),
        "valid": len(valid),
        "exact": sum(row["exact"] for row in valid),
        "exact_accuracy": float(np.mean([
            row["exact"] for row in valid
        ])) if valid else 0.0,
        "mae": float(np.mean([
            abs(int(row["cv_k"]) - int(row["n_gt"])) for row in valid
        ])) if valid else 0.0,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in payload.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
