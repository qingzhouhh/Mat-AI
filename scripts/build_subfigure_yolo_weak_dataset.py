#!/usr/bin/env python3
"""Bootstrap a subfigure YOLO dataset from PDF pages and axis YOLO boxes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf
from ultralytics import YOLO


def _split(name: str) -> str:
    value = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big") / 2**32
    return "val" if value < 0.2 else "train"


def _expanded(box, width, height):
    x1, y1, x2, y2 = [float(value) for value in box]
    box_width, box_height = x2 - x1, y2 - y1
    x1 = max(0, x1 - 0.20 * box_width)
    y1 = max(0, y1 - 0.08 * box_height)
    x2 = min(width, x2 + 0.06 * box_width)
    y2 = min(height, y2 + 0.24 * box_height)
    return x1, y1, x2, y2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--axis-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--confidence", type=float, default=0.3)
    args = parser.parse_args()
    model = YOLO(str(args.axis_model))
    for split in ("train", "val"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)
    manifest = []
    for pdf_path in sorted(args.pdf_dir.glob("*.pdf")):
        split = _split(pdf_path.name)
        with pymupdf.open(pdf_path) as document:
            for page_index, page in enumerate(document, 1):
                scale = float(args.dpi) / 72.0
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                stem = f"{pdf_path.stem[:48]}_p{page_index:03d}".replace(" ", "_")
                image_path = args.output / "images" / split / f"{stem}.jpg"
                pix.save(str(image_path))
                result = model.predict(
                    source=str(image_path),
                    conf=args.confidence,
                    verbose=False,
                )[0]
                boxes = []
                if result.boxes is not None:
                    for detected in result.boxes:
                        score = float(detected.conf[0])
                        boxes.append((detected.xyxy[0].tolist(), score))
                if not boxes:
                    image_path.unlink(missing_ok=True)
                    continue
                height, width = pix.height, pix.width
                label_path = args.output / "labels" / split / f"{stem}.txt"
                lines = []
                for box, _ in boxes:
                    x1, y1, x2, y2 = _expanded(box, width, height)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    center_x = (x1 + x2) / 2 / width
                    center_y = (y1 + y2) / 2 / height
                    box_width = (x2 - x1) / width
                    box_height = (y2 - y1) / height
                    lines.append(
                        f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
                    )
                label_path.write_text("\n".join(lines) + "\n")
                manifest.append({
                    "image": str(image_path),
                    "label": str(label_path),
                    "source_pdf": str(pdf_path),
                    "page": page_index,
                    "boxes": len(lines),
                    "split": split,
                })
    dataset_yaml = args.output / "subfigure.dataset.yaml"
    dataset_yaml.write_text(
        "\n".join([
            f"path: {args.output.resolve()}",
            "train: images/train",
            "val: images/val",
            "nc: 1",
            "names:",
            "  - subfigure",
            "",
        ])
    )
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(json.dumps({
        "pages": len(manifest),
        "train": sum(row["split"] == "train" for row in manifest),
        "val": sum(row["split"] == "val" for row in manifest),
        "dataset_yaml": str(dataset_yaml),
        "warning": "weak axis-box labels; manually review before production training",
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
