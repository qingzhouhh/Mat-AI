#!/usr/bin/env python3
"""Overlay successful retry rows onto an extraction evaluation result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    primary = json.loads(args.primary.read_text(encoding="utf-8"))
    overlay = json.loads(args.overlay.read_text(encoding="utf-8"))
    replacements = {
        str(row["image_id"]): row
        for row in overlay.get("results", [])
        if row.get("image_id") and "lr05" in row and not row.get("error")
    }
    rows = [
        replacements.pop(str(row["image_id"]), row)
        for row in primary.get("results", [])
    ]
    rows.extend(
        replacements[image_id]
        for image_id in sorted(replacements)
    )
    valid = [row for row in rows if "lr05" in row and not row.get("error")]
    output = dict(primary)
    output.update({
        "panels": len(valid),
        "errors": len(rows) - len(valid),
        "exact_count_accuracy": float(np.mean([
            bool(row.get("exact_count")) for row in valid
        ])) if valid else 0.0,
        "mean_matched_iou": float(np.mean([
            row["mean_matched_iou"] for row in valid
        ])) if valid else 0.0,
        "lr05": float(np.mean([row["lr05"] for row in valid])) if valid else 0.0,
        "lr06": float(np.mean([row["lr06"] for row in valid])) if valid else 0.0,
        "lr07": float(np.mean([row["lr07"] for row in valid])) if valid else 0.0,
        "results": rows,
        "overlay": str(args.overlay),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in output.items()
        if key != "results"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
