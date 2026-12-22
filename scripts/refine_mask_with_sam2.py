#!/usr/bin/env python3
"""Refine one reviewed curve mask with prompted SAM2.1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--curve-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/sam2/"
            "sam2.1_hiera_tiny.pt"
        ),
    )
    parser.add_argument(
        "--model-config",
        default="configs/sam2.1/sam2.1_hiera_t.yaml",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    task = json.loads(args.task.read_text(encoding="utf-8"))
    image = cv2.imread(task["source_image"], cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(task["source_image"])
    x0, y0, x1, y1 = [int(value) for value in task["crop_box"]]
    crop = image[y0:y1, x0:x1]
    selected = next(
        (
            instance for instance in task.get("instances", [])
            if int(instance.get("curve_id", instance.get("curve_index", -1)))
            == int(args.curve_id)
        ),
        None,
    )
    if selected is None:
        raise ValueError(f"curve id not found: {args.curve_id}")
    polyline = np.asarray(selected.get("polyline") or [], dtype=float)
    if len(polyline) < 2:
        raise ValueError("selected curve has no usable polyline")
    points = polyline[np.linspace(
        0,
        len(polyline) - 1,
        min(10, len(polyline)),
    ).astype(int)]
    padding = max(4, int(0.03 * max(crop.shape[:2])))
    bbox = np.asarray([
        max(0.0, float(polyline[:, 0].min()) - padding),
        max(0.0, float(polyline[:, 1].min()) - padding),
        min(float(crop.shape[1] - 1), float(polyline[:, 0].max()) + padding),
        min(float(crop.shape[0] - 1), float(polyline[:, 1].max()) + padding),
    ])
    negative_points = []
    for instance in task.get("instances", []):
        other_id = int(
            instance.get("curve_id", instance.get("curve_index", -1))
        )
        if other_id == int(args.curve_id):
            continue
        other = np.asarray(instance.get("polyline") or [], dtype=float)
        if len(other) >= 3:
            negative_points.append(other[len(other) // 2])
    prompt_points = np.vstack([
        points,
        np.asarray(negative_points[:10], dtype=float).reshape(-1, 2),
    ]) if negative_points else points
    prompt_labels = np.concatenate([
        np.ones(len(points), dtype=np.int32),
        np.zeros(min(10, len(negative_points)), dtype=np.int32),
    ])

    model = build_sam2(
        args.model_config,
        str(args.checkpoint),
        device=args.device,
    )
    predictor = SAM2ImagePredictor(model)
    with torch.inference_mode(), torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=args.device.startswith("cuda"),
    ):
        predictor.set_image(crop)
        masks, scores, _ = predictor.predict(
            point_coords=prompt_points,
            point_labels=prompt_labels,
            box=bbox,
            multimask_output=True,
        )
    best = int(np.argmax(scores))
    mask = (masks[best] > 0).astype(np.uint8) * 255
    args.output.mkdir(parents=True, exist_ok=True)
    mask_path = args.output / f"curve_{args.curve_id}_sam2_mask.png"
    cv2.imwrite(str(mask_path), mask)
    preview = crop.copy()
    preview[mask > 0] = (
        preview[mask > 0] * 0.35 + np.array([0, 0, 255]) * 0.65
    ).astype(np.uint8)
    preview_path = args.output / f"curve_{args.curve_id}_sam2_preview.png"
    cv2.imwrite(str(preview_path), preview)
    correction = {
        "operations": [{
            "edit": "refine_mask",
            "curve_ids": [int(args.curve_id)],
            "region_bbox_xyxy": bbox.tolist(),
            "confidence": float(scores[best]),
            "reason": "prompted SAM2.1 mask refinement",
            "mask_paths": [mask_path.name],
            "model": "sam2.1_hiera_tiny",
        }]
    }
    correction_path = args.output / "correction.json"
    correction_path.write_text(
        json.dumps(correction, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "curve_id": args.curve_id,
        "score": float(scores[best]),
        "mask": str(mask_path),
        "preview": str(preview_path),
        "correction": str(correction_path),
        "mask_pixels": int((mask > 0).sum()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
