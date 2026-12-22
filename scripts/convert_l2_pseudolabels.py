#!/usr/bin/env python3
"""Convert accepted L2 pseudo-labels to MatCurvs annotation manifests."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2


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
    parser.add_argument("--grades", default="A")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    accepted_grades = {
        value.strip() for value in args.grades.split(",") if value.strip()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    image_output = args.output / "images"
    image_output.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in _load_manifest(args.manifest):
        if row.get("grade") not in accepted_grades:
            continue
        if args.split and row.get("split") != args.split:
            continue
        source = json.loads(
            Path(row["label_file"]).read_text(encoding="utf-8")
        )
        source_image = cv2.imread(
            str(source["image_path"]),
            cv2.IMREAD_COLOR,
        )
        if source_image is None:
            continue
        plot_area = source.get("extraction_metadata", {}).get(
            "plot_area"
        )
        if (
            isinstance(plot_area, list)
            and len(plot_area) == 4
        ):
            x0, y0, x1, y1 = [
                int(value) for value in plot_area
            ]
        else:
            x0, y0 = 0, 0
            y1, x1 = source_image.shape[:2]
        x0 = max(0, min(source_image.shape[1] - 1, x0))
        y0 = max(0, min(source_image.shape[0] - 1, y0))
        x1 = max(x0 + 1, min(source_image.shape[1], x1))
        y1 = max(y0 + 1, min(source_image.shape[0], y1))
        crop = source_image[y0:y1, x0:x1]
        crop_path = image_output / f"{row['panel_id']}.png"
        if not cv2.imwrite(str(crop_path), crop):
            continue
        lines = {}
        for index, curve in enumerate(source.get("curves", [])):
            points = [
                {
                    "pixel": [
                        float(point[0]) - x0,
                        float(point[1]) - y0,
                    ]
                }
                for point in curve.get("pixel_points", [])
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
            if len(points) < 8:
                continue
            lines[str(index)] = {
                "label": curve.get("label") or str(index + 1),
                "points": points,
            }
        if not lines:
            continue
        annotation = {
            "image_path": str(crop_path.relative_to(args.output)),
            "image_size": [int(crop.shape[1]), int(crop.shape[0])],
            "lines": lines,
            "source": {
                "panel_id": row["panel_id"],
                "source_paper_sha": row["source_paper_sha"],
                "grade": row["grade"],
                "engine": row.get("extraction_engine"),
                "coordinate_space": source.get("coordinate_space"),
                "source_image_path": source["image_path"],
                "plot_area": [x0, y0, x1, y1],
            },
        }
        path = args.output / f"{row['panel_id']}_annotation.json"
        path.write_text(
            json.dumps(annotation, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append({
            "panel_id": row["panel_id"],
            "chart_family": row["chart_family"],
            "grade": row["grade"],
            "split": row["split"],
            "curves": len(lines),
            "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
            "annotation_file": str(path),
        })
    report = {
        "manifest": str(args.manifest),
        "accepted_grades": sorted(accepted_grades),
        "split": args.split,
        "panels": len(rows),
        "curves": sum(row["curves"] for row in rows),
        "families": dict(Counter(row["chart_family"] for row in rows)),
        "panels_by_grade": dict(Counter(row["grade"] for row in rows)),
        "rows": rows,
    }
    (args.output / "conversion.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in report.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
