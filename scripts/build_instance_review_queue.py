#!/usr/bin/env python3
"""Build an active-learning review queue for per-curve instance correction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


COLORS = [
    (31, 119, 180),
    (214, 39, 40),
    (44, 160, 44),
    (148, 103, 189),
    (255, 127, 14),
    (23, 190, 207),
    (227, 119, 194),
    (188, 189, 34),
]


def _overlay(panel: dict, root: Path, output: Path) -> None:
    image = cv2.imread(panel["source_image"], cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = panel["crop_box"]
    crop = np.array(image[y0:y1, x0:x1], copy=True)
    overlap = np.zeros(crop.shape[:2], np.uint8)
    for index, instance in enumerate(panel["instances"]):
        mask = cv2.imread(
            str(root / instance["mask_path"]),
            cv2.IMREAD_GRAYSCALE,
        )
        if mask is None:
            continue
        color = COLORS[index % len(COLORS)]
        crop[mask > 0] = color
        overlap += (mask > 0).astype(np.uint8)
    crossing = (overlap > 1).astype(np.uint8) * 255
    if crossing.any():
        crop[crossing > 0] = (0, 255, 255)
    cv2.imwrite(str(output), crop)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    root = args.manifest.parent
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    panels = payload["panels"]
    ranked = sorted(
        panels,
        key=lambda panel: (
            float(panel.get("overlap_pixels", 0))
            / max(1, int(panel.get("visible_pixels", 1))),
            int(panel.get("instance_count", 0)),
            float(panel.get("overlap_pixels", 0)),
        ),
        reverse=True,
    )[: max(1, int(args.limit))]
    preview_dir = args.output / "previews"
    task_dir = args.output / "tasks"
    preview_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for rank, panel in enumerate(ranked, 1):
        image_id = panel["image_id"]
        preview_path = preview_dir / f"{image_id}.png"
        _overlay(panel, root, preview_path)
        task = {
            "task_id": f"instance-review-{rank:03d}-{image_id}",
            "image_id": image_id,
            "paper_id": panel["paper_id"],
            "source_image": panel["source_image"],
            "source_annotation": panel["source_annotation"],
            "crop_box": panel["crop_box"],
            "preview": str(preview_path),
            "ignore_mask": str(root / panel["ignore_path"]),
            "instances": [
                {
                    **instance,
                    "curve_id": int(
                        instance.get(
                            "curve_id",
                            instance.get("curve_index", index),
                        )
                    ),
                }
                for index, instance in enumerate(panel["instances"])
            ],
            "metrics": {
                "instance_count": panel["instance_count"],
                "visible_pixels": panel.get("visible_pixels", 0),
                "overlap_pixels": panel.get("overlap_pixels", 0),
                "overlap_ratio": (
                    float(panel.get("overlap_pixels", 0))
                    / max(1, int(panel.get("visible_pixels", 1)))
                ),
            },
            "status": "needs_review",
            "review_goal": (
                "Confirm one visible mask per curve. Keep ambiguous crossing "
                "pixels in the ignore mask; do not assign them to a curve."
            ),
            "correction_protocol": {
                "allowed_edits": [
                    "split",
                    "merge",
                    "delete",
                    "relabel",
                    "crossing_tail_swap",
                ],
                "vlm_output_schema": {
                    "edit": "split|merge|delete|relabel|crossing_tail_swap",
                    "curve_ids": ["integer curve IDs"],
                    "region_bbox_xyxy": [0, 0, 1, 1],
                    "confidence": "0..1",
                    "reason": "short visual evidence",
                },
                "sam2_prompt": (
                    "Use positive points or a box inside the proposed local "
                    "region and negative points on adjacent curves."
                ),
                "validator_gates": [
                    "curve_count_unchanged_unless_edit_changes_count",
                    "mask_ink_support",
                    "trajectory_jump_and_path_ratio",
                    "crossing_overlap_ignore",
                    "axis_range_consistency",
                ],
                "human_review_required": True,
            },
        }
        task_path = task_dir / f"{image_id}.json"
        task_path.write_text(
            json.dumps(task, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tasks.append({
            "task_id": task["task_id"],
            "image_id": image_id,
            "task_file": str(task_path),
            "preview": str(preview_path),
            **task["metrics"],
        })
    queue = {
        "schema_version": "instance-review-v1",
        "source_manifest": str(args.manifest),
        "selection_policy": (
            "overlap ratio desc, instance count desc, overlap pixels desc"
        ),
        "tasks": tasks,
    }
    queue_path = args.output / "queue.json"
    queue_path.write_text(
        json.dumps(queue, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "tasks": len(tasks),
        "queue": str(queue_path),
        "previews": str(preview_dir),
        "top_overlap_ratio": tasks[0]["overlap_ratio"] if tasks else 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
