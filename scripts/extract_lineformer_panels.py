#!/usr/bin/env python3
"""Export LineFormer instance points for a panel candidate manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LINEFORMER = Path("/root/autodl-tmp/mat-ai/tools/LineFormer")


def _mask_points(mask, line_utils, infer):
    binary = np.asarray(mask, dtype=np.uint8) * 255
    x_range = line_utils.get_xrange(binary)
    if x_range is None:
        return []
    points = line_utils.get_kp(
        binary,
        interval=8,
        x_range=x_range,
        get_num_lines=False,
        get_center=True,
    )
    points = infer.interpolate(points, inter_type="linear")
    return [[float(point["x"]), float(point["y"])] for point in points]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--candidate-manifest", type=Path)
    source.add_argument("--labels", type=Path)
    source.add_argument("--pseudo-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lineformer-root", type=Path, default=DEFAULT_LINEFORMER)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/"
            "lineformer_battery_hf/lineformer_battery_iter_5000.pth"
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, str(args.lineformer_root))
    import infer
    import line_utils
    from mmcv import Config
    from mmdet.apis import inference_detector, init_detector

    config = Config.fromfile(
        str(args.lineformer_root / "lineformer_swin_t_config.py")
    )
    config.model.backbone.init_cfg = None
    config.model.pop("pretrained", None)
    model = init_detector(
        config,
        str(args.checkpoint),
        device=args.device,
    )
    if args.candidate_manifest:
        candidates = [
            json.loads(line)
            for line in args.candidate_manifest.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
    elif args.pseudo_manifest:
        candidates = []
        for line in args.pseudo_manifest.read_text(
            encoding="utf-8"
        ).splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if payload.get("grade") != "A_union":
                continue
            candidates.append({
                "panel_id": (
                    f"{payload.get('source_paper_sha') or payload.get('paper_sha') or 'unknown'}__"
                    f"{payload['panel_id']}"
                ),
                "original_panel_id": payload["panel_id"],
                "image_path": payload["image_path"],
                "expected_curves": payload.get("count_recovered")
                or len(payload.get("curves") or []),
            })
    else:
        candidates = []
        for path in sorted(args.labels.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("grade") != "A":
                continue
            candidates.append({
                "panel_id": payload["panel_id"],
                "image_path": payload["image_path"],
                "expected_curves": payload.get("count_recovered")
                or len(payload.get("curves") or []),
            })
    if args.limit:
        candidates = candidates[: args.limit]

    prediction_dir = args.output / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate in candidates:
        panel_id = str(candidate["panel_id"])
        image_path = Path(str(candidate["image_path"]))
        image = cv2.imread(str(image_path))
        if image is None:
            rows.append({
                "panel_id": panel_id,
                "status": "image_unreadable",
                "result_file": None,
            })
            continue
        result = inference_detector(model, image)
        boxes = np.asarray(result[0][0])
        masks = list(result[1][0])
        ranked = sorted(
            zip(masks, boxes[:, 4].tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        ranked = [
            (mask, score)
            for mask, score in ranked
            if score >= float(args.score_threshold)
        ]
        expected = max(
            1,
            int(candidate.get("expected_curves") or candidate.get("n_curves") or 1),
        )
        ranked = ranked[:expected]
        curves = []
        for index, (mask, score) in enumerate(ranked):
            points = _mask_points(mask, line_utils, infer)
            if len(points) < 2:
                continue
            curves.append({
                "curve_index": index,
                "label": f"Line_{index + 1}",
                "pixel_points": points,
                "real_points": [],
                "coordinate_space": "pixel",
                "confidence": round(float(score), 6),
                "source": "lineformer_battery_iter5000",
            })
        result_file = prediction_dir / f"{panel_id}.json"
        payload = {
            "panel_id": panel_id,
            "image_path": str(image_path),
            "expected_curves": expected,
            "recovered_curves": len(curves),
            "curves": curves,
            "teacher": "lineformer_battery_iter5000",
        }
        result_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append({
            "panel_id": panel_id,
            "status": "ok" if curves else "no_curves",
            "expected_curves": expected,
            "recovered_curves": len(curves),
            "result_file": str(result_file),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    manifest_path = args.output / "prediction_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                str(row["panel_id"]): row["result_file"]
                for row in rows
                if row.get("result_file")
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "candidates": len(candidates),
        "ok": sum(row["status"] == "ok" for row in rows),
        "no_curves": sum(row["status"] != "ok" for row in rows),
        "manifest": str(manifest_path),
        "rows": rows,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
