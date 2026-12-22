#!/usr/bin/env python3
"""Render pseudo-label trajectories over source charts for visual review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


COLORS = [
    (0, 0, 255),
    (0, 170, 0),
    (255, 0, 0),
    (0, 140, 255),
    (180, 0, 180),
    (0, 220, 220),
]


def _load_manifest(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--tile-width", type=int, default=420)
    args = parser.parse_args()
    rows = _load_manifest(args.manifest)
    selected = []
    seen = set()
    # Round-robin families first so one family cannot dominate visual review.
    for family in sorted({row["chart_family"] for row in rows}):
        for grade in ("A", "B"):
            match = next(
                (
                    row for row in rows
                    if row["chart_family"] == family
                    and row["grade"] == grade
                    and row["panel_id"] not in seen
                ),
                None,
            )
            if match:
                selected.append(match)
                seen.add(match["panel_id"])
    for row in rows:
        if len(selected) >= args.limit:
            break
        if row["panel_id"] not in seen:
            selected.append(row)
            seen.add(row["panel_id"])
    selected = selected[: args.limit]
    tiles = []
    args.output.mkdir(parents=True, exist_ok=True)
    for row in selected:
        label = json.loads(
            Path(row["label_file"]).read_text(encoding="utf-8")
        )
        image = cv2.imread(label["image_path"], cv2.IMREAD_COLOR)
        if image is None:
            continue
        for index, curve in enumerate(label.get("curves", [])):
            points = np.asarray(
                curve.get("pixel_points", []),
                dtype=np.int32,
            )
            if len(points) < 2:
                continue
            cv2.polylines(
                image,
                [points.reshape(-1, 1, 2)],
                False,
                COLORS[index % len(COLORS)],
                2,
                cv2.LINE_AA,
            )
        cv2.rectangle(image, (0, 0), (520, 42), (255, 255, 255), -1)
        cv2.putText(
            image,
            (
                f"{row['grade']} {row['chart_family']} "
                f"K={row['count_recovered']}/{row['expected_curves']}"
            ),
            (8, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        preview_path = args.output / f"{row['panel_id']}.png"
        cv2.imwrite(str(preview_path), image)
        scale = args.tile_width / image.shape[1]
        tile = cv2.resize(
            image,
            (
                args.tile_width,
                max(1, int(image.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        tiles.append(tile)

    if not tiles:
        raise RuntimeError("no previews rendered")
    tile_height = max(tile.shape[0] for tile in tiles)
    normalized = []
    for tile in tiles:
        canvas = np.full(
            (tile_height, args.tile_width, 3),
            255,
            dtype=np.uint8,
        )
        canvas[: tile.shape[0], : tile.shape[1]] = tile
        normalized.append(canvas)
    while len(normalized) % args.columns:
        normalized.append(
            np.full(
                (tile_height, args.tile_width, 3),
                255,
                dtype=np.uint8,
            )
        )
    sheets = [
        np.hstack(normalized[index:index + args.columns])
        for index in range(0, len(normalized), args.columns)
    ]
    contact = np.vstack(sheets)
    contact_path = args.output / "contact_sheet.png"
    cv2.imwrite(str(contact_path), contact)
    print(json.dumps({
        "selected": len(selected),
        "contact_sheet": str(contact_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
