#!/usr/bin/env python3
"""Evaluate zero-shot panel detectors on fixed L1 validation panels.

The L1 validation images are already single panels. This benchmark therefore
measures false splitting first; a good model should normally return one box
covering the plot area, not several nested/partial boxes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=2)
def _load_ultralytics_model(checkpoint: str):
    from ultralytics import YOLO

    return YOLO(checkpoint)


def _deduplicate_boxes(
    boxes: list[list[float]],
    iou_threshold: float = 0.8,
) -> list[list[float]]:
    """Drop near-identical boxes while preserving confidence order."""
    kept: list[list[float]] = []

    def iou(left: list[float], right: list[float]) -> float:
        x1 = max(left[0], right[0])
        y1 = max(left[1], right[1])
        x2 = min(left[2], right[2])
        y2 = min(left[3], right[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        left_area = max(0.0, left[2] - left[0]) * max(
            0.0, left[3] - left[1]
        )
        right_area = max(0.0, right[2] - right[0]) * max(
            0.0, right[3] - right[1]
        )
        union = left_area + right_area - intersection
        return intersection / union if union else 0.0

    for box in boxes:
        if all(iou(box[:4], prior[:4]) < iou_threshold for prior in kept):
            kept.append(box)
    return kept


def _predict_ultralytics(
    checkpoint: Path,
    image_path: Path,
    confidence: float,
    iou: float,
    image_size: int,
    classes: list[int] | None,
    device: str,
) -> tuple[list[list[float]], float]:
    started = time.perf_counter()
    result = _load_ultralytics_model(str(checkpoint)).predict(
        source=str(image_path),
        conf=confidence,
        iou=iou,
        imgsz=image_size,
        verbose=False,
        device=device,
        classes=classes,
    )[0]
    elapsed = time.perf_counter() - started
    boxes = []
    if result.boxes is not None:
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        for corners, score in zip(xyxy, scores):
            boxes.append([
                float(corners[0]),
                float(corners[1]),
                float(corners[2]),
                float(corners[3]),
                float(score),
            ])
    boxes.sort(key=lambda box: box[4], reverse=True)
    return _deduplicate_boxes(boxes), elapsed


def _predict_figpanel(
    checkpoint: Path,
    image_path: Path,
    confidence: float,
) -> tuple[list[list[float]], float]:
    package = importlib.util.find_spec("figpanel")
    if package is None:
        raise RuntimeError("figpanel is not installed")

    # FigPanel exposes its detector through ultralytics-compatible training
    # artifacts. Keep this path explicit so a package API change is visible.
    import figpanel

    started = time.perf_counter()
    raw = figpanel.detect(str(image_path), conf=confidence)["subplots"]
    elapsed = time.perf_counter() - started
    boxes = []
    for item in raw:
        if len(item) != 5:
            continue
        boxes.append([float(value) for value in item])
    boxes.sort(key=lambda box: box[4], reverse=True)
    return _deduplicate_boxes(boxes), elapsed


def _coverage(
    boxes: list[list[float]],
    shape: tuple[int, ...],
) -> tuple[float, float]:
    height, width = shape[:2]
    image_area = float(height * width)
    if not boxes:
        return 0.0, 0.0
    areas = [
        max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        for box in boxes
    ]
    return float(max(areas) / image_area), float(sum(areas) / image_area)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l1/images"
        ),
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT
        / "training_runs/l1_foreground_20261210/split.json",
    )
    parser.add_argument("--split-key", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--detector",
        choices=("ultralytics", "figpanel"),
        default="ultralytics",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/"
            "medpmc_multi_fig_yolov10.pt"
        ),
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--classes",
        type=int,
        nargs="*",
        help="Optional zero-based class IDs, e.g. --classes 1",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    ids = [str(image_id) for image_id in split[args.split_key]]
    if args.limit:
        ids = ids[: args.limit]

    rows = []
    for image_id in ids:
        image_path = args.images / f"{image_id}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        if args.detector == "ultralytics":
            boxes, elapsed = _predict_ultralytics(
                args.checkpoint,
                image_path,
                args.confidence,
                args.nms_iou,
                args.image_size,
                args.classes,
                args.device,
            )
        else:
            boxes, elapsed = _predict_figpanel(
                args.checkpoint,
                image_path,
                args.confidence,
            )
        max_coverage, summed_coverage = _coverage(boxes, image.shape)
        row = {
            "image_id": image_id,
            "box_count": len(boxes),
            "false_split": len(boxes) > 1,
            "miss": len(boxes) == 0,
            "max_area_coverage": max_coverage,
            "summed_area_coverage": summed_coverage,
            "elapsed_seconds": round(elapsed, 4),
            "boxes": boxes,
        }
        rows.append(row)
        print(json.dumps({
            key: row[key]
            for key in (
                "image_id",
                "box_count",
                "false_split",
                "miss",
                "max_area_coverage",
            )
        }, ensure_ascii=False), flush=True)

        if args.preview_dir:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
            preview = image.copy()
            for box in boxes:
                x1, y1, x2, y2, score = box
                cv2.rectangle(
                    preview,
                    (round(x1), round(y1)),
                    (round(x2), round(y2)),
                    (0, 0, 255),
                    3,
                )
                cv2.putText(
                    preview,
                    f"{score:.2f}",
                    (max(2, round(x1)), max(20, round(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imwrite(
                str(args.preview_dir / f"{image_id}.jpg"),
                preview,
            )

    counts = np.asarray([row["box_count"] for row in rows])
    summary = {
        "detector": args.detector,
        "checkpoint": str(args.checkpoint),
        "split": f"{args.split_file}:{args.split_key}",
        "panels": len(rows),
        "confidence": args.confidence,
        "false_split_count": int((counts > 1).sum()),
        "false_split_rate": float((counts > 1).mean()),
        "miss_count": int((counts == 0).sum()),
        "miss_rate": float((counts == 0).mean()),
        "one_box_rate": float((counts == 1).mean()),
        "mean_box_count": float(counts.mean()),
        "mean_max_area_coverage": float(np.mean([
            row["max_area_coverage"] for row in rows
        ])),
        "mean_elapsed_seconds": float(np.mean([
            row["elapsed_seconds"] for row in rows
        ])),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
