#!/usr/bin/env python3
"""Reapply structural quality gates to an existing Mn pseudo-label manifest."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.mine_mn_pseudolabels import (
    _curve_metrics,
    _ink_ratio,
    _paper_sha,
    classify_curve_quality,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    seen = set()
    output_rows = []
    for index, row in enumerate(rows):
        image_path = Path(str(row.get("image_path") or ""))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image_sha = _paper_sha(image_path)
        if image_sha in seen:
            continue
        curves = row.get("curves", [])
        metrics = _curve_metrics(curves, image.shape)
        ink = _ink_ratio(image, curves)
        grade, reasons = classify_curve_quality(curves, metrics, ink)
        output = {
            **row,
            **metrics,
            "image_sha": image_sha,
            "ink_ratio": ink,
            "previous_grade": row.get("grade"),
            "grade": grade,
            "reasons": reasons,
        }
        label_path = (
            args.output / "labels"
            / f"{index:04d}_{Path(image_path).stem[:32]}.json"
        )
        label_path.parent.mkdir(parents=True, exist_ok=True)
        output["label_file"] = str(label_path)
        label_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output_rows.append(output)
        seen.add(image_sha)
    manifest_path = args.output / "manifest.jsonl"
    manifest_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in output_rows
        ),
        encoding="utf-8",
    )
    summary = {
        "input": str(args.manifest),
        "output": str(args.output),
        "panels": len(output_rows),
        "grades": dict(Counter(row["grade"] for row in output_rows)),
        "a_union_curves": sum(
            len(row.get("curves", []))
            for row in output_rows
            if row["grade"] == "A_union"
        ),
        "changed": sum(
            row.get("previous_grade") != row["grade"]
            for row in output_rows
        ),
        "manifest": str(manifest_path),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
