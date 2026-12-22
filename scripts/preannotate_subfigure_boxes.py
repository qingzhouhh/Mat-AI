#!/usr/bin/env python3
"""Use Qwen-VL to semantically accept/reject axis-YOLO subfigure proposals."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.matcurvs_tool import classify_chart_panel  # noqa: E402

PANEL_TYPES = {
    "line chart",
    "bar chart",
    "pie chart",
    "scatter plot",
    "heatmap",
}


def _read_boxes(path: Path, width: int, height: int):
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = parts
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        boxes.append([
            max(0, int((cx - bw / 2) * width)),
            max(0, int((cy - bh / 2) * height)),
            min(width, int((cx + bw / 2) * width)),
            min(height, int((cy + bh / 2) * height)),
        ])
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen3-vl-4b")
    parser.add_argument("--limit-pages", type=int, default=20)
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument(
        "--line-only",
        action="store_true",
        help="write labels only for line-chart panels instead of every chart panel",
    )
    args = parser.parse_args()
    if importlib.util.find_spec("qwen_vl_utils") is None:
        raise SystemExit(
            "qwen_vl_utils is unavailable in this interpreter. Run with "
            "/root/autodl-tmp/local-llama/venv/bin/python."
        )
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    processed = 0
    for row in manifest:
        if processed >= args.limit_pages:
            break
        image = cv2.imread(row["image"])
        if image is None:
            continue
        height, width = image.shape[:2]
        boxes = _read_boxes(Path(row["label"]), width, height)
        if not boxes:
            continue
        accepted = []
        review = []
        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_path = args.output / f"_candidates" / f"{Path(row['image']).stem}_{index}.jpg"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(crop_path), crop)
            result = classify_chart_panel(
                str(crop_path), model=args.model, unload_after=False
            )
            payload = result.get("result", {})
            chart_type = str(payload.get("chart_type", "")).lower()
            confidence = float(payload.get("confidence", 0.0) or 0.0)
            item = {
                "page_image": row["image"],
                "bbox_xyxy": box,
                "chart_type": chart_type,
                "confidence": confidence,
                "is_line_chart": chart_type == "line chart",
                "classification": result,
            }
            eligible_type = chart_type in PANEL_TYPES
            if args.line_only:
                eligible_type = chart_type == "line chart"
            if (
                result.get("status") == "ok"
                and eligible_type
                and confidence >= args.min_confidence
            ):
                accepted.append(item)
            else:
                if result.get("status") != "ok":
                    item["review_reason"] = "classifier_error"
                elif chart_type not in PANEL_TYPES:
                    item["review_reason"] = "non_chart_or_unknown_type"
                elif args.line_only and chart_type != "line chart":
                    item["review_reason"] = "not_line_chart"
                else:
                    item["review_reason"] = "low_confidence"
                review.append(item)
        if accepted:
            split = row["split"]
            image_out = args.output / "images" / split / Path(row["image"]).name
            label_out = args.output / "labels" / split / Path(row["label"]).name
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image_out), image)
            with label_out.open("w") as handle:
                for item in accepted:
                    x1, y1, x2, y2 = item["bbox_xyxy"]
                    cx = (x1 + x2) / 2 / width
                    cy = (y1 + y2) / 2 / height
                    bw = (x2 - x1) / width
                    bh = (y2 - y1) / height
                    handle.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        records.append({
            "page_image": row["image"],
            "split": row["split"],
            "accepted": accepted,
            "review": review,
        })
        processed += 1
        print(json.dumps({
            "processed": processed,
            "page": Path(row["image"]).name,
            "accepted": len(accepted),
            "accepted_line_charts": sum(
                int(item["is_line_chart"]) for item in accepted
            ),
            "review": len(review),
        }), flush=True)
    (args.output / "preannotations.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2)
    )
    (args.output / "subfigure.dataset.yaml").write_text(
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
    print(json.dumps({
        "pages": len(records),
        "accepted": sum(len(row["accepted"]) for row in records),
        "accepted_line_charts": sum(
            int(item["is_line_chart"])
            for row in records
            for item in row["accepted"]
        ),
        "review": sum(len(row["review"]) for row in records),
        "line_only": args.line_only,
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
