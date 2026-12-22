#!/usr/bin/env python3
"""Measure independent curve-shape diversity in real and gated pseudo sources."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _curve_points(curve: dict) -> list[list[float]]:
    points = (
        curve.get("real_points")
        or curve.get("pixel_points")
        or curve.get("points")
        or []
    )
    output = []
    for point in points:
        if isinstance(point, dict):
            if "pixel" in point:
                point = point["pixel"]
            elif "real" in point:
                point = point["real"]
            else:
                point = [point.get("x"), point.get("y")]
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            output.append([float(point[0]), float(point[1])])
    return output


def _fingerprint(points: list[list[float]], samples: int = 64) -> str | None:
    array = np.asarray(points, dtype=float)
    array = array[np.isfinite(array).all(axis=1)]
    if len(array) < 8:
        return None
    array = array[np.argsort(array[:, 0], kind="stable")]
    x_min, x_max = float(array[:, 0].min()), float(array[:, 0].max())
    y_span = max(1e-9, float(np.ptp(array[:, 1])))
    if x_max - x_min <= 1e-9:
        return None
    x = np.linspace(x_min, x_max, samples)
    y = np.interp(x, array[:, 0], array[:, 1])
    y = (y - y.min()) / y_span
    x = (x - x.min()) / max(1e-9, x.max() - x.min())
    normalized = np.column_stack([x, y]).round(3)
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def _l1_curves(
    directory: Path,
    allowed_ids: set[str] | None = None,
) -> tuple[int, list[str]]:
    count = 0
    fingerprints = []
    for path in directory.glob("*.json"):
        if allowed_ids is not None and path.stem not in allowed_ids:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        lines = payload.get("lines") or {}
        if isinstance(lines, dict):
            lines = lines.values()
        for curve in lines:
            count += 1
            fingerprint = _fingerprint(_curve_points(curve))
            if fingerprint:
                fingerprints.append(fingerprint)
    return count, fingerprints


def _manifest_curves(path: Path, grades: set[str]):
    count = 0
    fingerprints = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if grades and row.get("grade") not in grades:
            continue
        for curve in row.get("curves") or []:
            count += 1
            fingerprint = _fingerprint(_curve_points(curve))
            if fingerprint:
                fingerprints.append(fingerprint)
    return count, fingerprints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1-annotations", type=Path, action="append")
    parser.add_argument("--l1-split-file", type=Path)
    parser.add_argument("--l1-split-key", default="train")
    parser.add_argument("--pseudo-manifest", type=Path, action="append")
    parser.add_argument("--grades", default="A_union")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    grades = {
        value.strip() for value in args.grades.split(",") if value.strip()
    }
    sources = {}
    all_fingerprints = []
    allowed_ids = None
    if args.l1_split_file:
        split = json.loads(
            args.l1_split_file.read_text(encoding="utf-8")
        )
        allowed_ids = {
            str(value) for value in split[args.l1_split_key]
        }
    for directory in args.l1_annotations or []:
        count, fingerprints = _l1_curves(directory, allowed_ids)
        key = f"l1:{directory}"
        sources[key] = {
            "curves": count,
            "unique_shapes": len(set(fingerprints)),
        }
        all_fingerprints.extend(fingerprints)
    for manifest in args.pseudo_manifest or []:
        count, fingerprints = _manifest_curves(manifest, grades)
        key = f"pseudo:{manifest}"
        sources[key] = {
            "curves": count,
            "unique_shapes": len(set(fingerprints)),
        }
        all_fingerprints.extend(fingerprints)
    payload = {
        "sources": sources,
        "combined_curves": len(all_fingerprints),
        "combined_unique_shapes": len(set(all_fingerprints)),
        "duplicate_rate": (
            1.0 - len(set(all_fingerprints)) / len(all_fingerprints)
            if all_fingerprints else 0.0
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
