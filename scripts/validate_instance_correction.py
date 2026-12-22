#!/usr/bin/env python3
"""Validate an LLM/SAM2 instance-correction proposal before training use."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ALLOWED_EDITS = {
    "split",
    "merge",
    "delete",
    "relabel",
    "crossing_tail_swap",
    "refine_mask",
}


def _bbox_valid(bbox, width: int, height: int) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    x0, y0, x1, y1 = [float(value) for value in bbox]
    return 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height


def _resolve_instance_path(task: dict, relative: str) -> Path | None:
    candidate = Path(relative)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    anchor = Path(task.get("ignore_mask") or task["source_image"])
    for ancestor in anchor.parents:
        resolved = ancestor / candidate
        if resolved.is_file():
            return resolved
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-ink-support", type=float, default=0.45)
    parser.add_argument("--minimum-confidence", type=float, default=0.55)
    args = parser.parse_args()

    task = json.loads(args.task.read_text(encoding="utf-8"))
    correction = json.loads(args.correction.read_text(encoding="utf-8"))
    operations = (
        correction.get("operations")
        or (correction.get("proposal") or {}).get("operations")
        or []
    )
    image = cv2.imread(task["source_image"], cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(task["source_image"])
    x0, y0, x1, y1 = [int(value) for value in task["crop_box"]]
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ink = (gray < 245) | (hsv[:, :, 1] > 40)
    valid_curve_ids = {
        int(instance["curve_id"])
        for instance in task.get("instances", [])
        if instance.get("curve_id") is not None
    }
    if not valid_curve_ids:
        valid_curve_ids = {
            int(instance.get("curve_index", index))
            for index, instance in enumerate(task.get("instances", []))
        }
    instance_by_id = {}
    for index, instance in enumerate(task.get("instances", [])):
        curve_id = int(
            instance.get(
                "curve_id",
                instance.get("curve_index", index),
            )
        )
        mask_path = _resolve_instance_path(
            task,
            str(instance.get("mask_path") or ""),
        )
        instance_by_id[curve_id] = {
            "instance": instance,
            "mask_path": mask_path,
        }

    rows = []
    for index, operation in enumerate(operations):
        errors = []
        edit = operation.get("edit")
        if edit not in ALLOWED_EDITS:
            errors.append("unsupported_edit")
        curve_ids = [
            int(value) for value in operation.get("curve_ids") or []
        ]
        if not curve_ids:
            errors.append("curve_ids_required")
        if any(value not in valid_curve_ids for value in curve_ids):
            errors.append("unknown_curve_id")
        confidence = float(operation.get("confidence") or 0.0)
        if confidence < float(args.minimum_confidence):
            errors.append("low_confidence")
        bbox = operation.get("region_bbox_xyxy")
        if not _bbox_valid(bbox, crop.shape[1], crop.shape[0]):
            errors.append("invalid_bbox")
        mask_gates = []
        refined_identity_gate = None
        for mask_value in operation.get("mask_paths") or []:
            mask_path = Path(mask_value)
            if not mask_path.is_absolute():
                mask_path = args.correction.parent / mask_path
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                errors.append("mask_unreadable")
                continue
            if mask.shape[:2] != crop.shape[:2]:
                errors.append("mask_size_mismatch")
                continue
            selected = mask > 0
            if not selected.any():
                errors.append("empty_mask")
                continue
            ink_support = float(ink[selected].mean())
            if ink_support < float(args.minimum_ink_support):
                errors.append("low_ink_support")
            mask_gates.append({
                "mask": str(mask_path),
                "pixels": int(selected.sum()),
                "ink_support": round(ink_support, 6),
            })
            if edit == "refine_mask" and curve_ids:
                original = instance_by_id.get(curve_ids[0], {})
                original_path = original.get("mask_path")
                if original_path is None:
                    errors.append("original_curve_mask_missing")
                else:
                    original_mask = cv2.imread(
                        str(original_path),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    if (
                        original_mask is not None
                        and original_mask.shape[:2] == mask.shape[:2]
                    ):
                        original_selected = original_mask > 0
                        union = np.logical_or(
                            original_selected,
                            selected,
                        ).sum()
                        original_iou = (
                            float(np.logical_and(
                                original_selected,
                                selected,
                            ).sum() / union)
                            if union else 0.0
                        )
                        other_union = np.zeros_like(selected)
                        for other_id, payload in instance_by_id.items():
                            if other_id == curve_ids[0]:
                                continue
                            other_path = payload.get("mask_path")
                            if other_path is None:
                                continue
                            other_mask = cv2.imread(
                                str(other_path),
                                cv2.IMREAD_GRAYSCALE,
                            )
                            if (
                                other_mask is not None
                                and other_mask.shape[:2] == mask.shape[:2]
                            ):
                                other_union |= other_mask > 0
                        other_overlap = (
                            float(np.logical_and(
                                selected,
                                other_union,
                            ).sum() / max(1, selected.sum()))
                        )
                        if original_iou < 0.20:
                            errors.append("refined_mask_low_original_iou")
                        if other_overlap > 0.35:
                            errors.append(
                                "refined_mask_captures_other_curves"
                            )
                        refined_identity_gate = {
                            "original_iou": round(original_iou, 6),
                            "other_curve_overlap": round(
                                other_overlap,
                                6,
                            ),
                        }
        rows.append({
            "index": index,
            "edit": edit,
            "curve_ids": curve_ids,
            "confidence": confidence,
            "bbox": bbox,
            "mask_gates": mask_gates,
            "refined_identity_gate": refined_identity_gate,
            "accepted": not errors,
            "errors": errors,
            "human_review_required": True,
        })
    payload = {
        "task_file": str(args.task),
        "correction_file": str(args.correction),
        "operations": len(rows),
        "accepted": sum(row["accepted"] for row in rows),
        "rejected": sum(not row["accepted"] for row in rows),
        "all_accepted": all(row["accepted"] for row in rows),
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
