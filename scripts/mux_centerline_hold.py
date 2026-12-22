#!/usr/bin/env python3
"""Mux a centerline candidate into the fixed Plottracer hold fallback route."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_panels(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        row["image_id"]: row
        for row in payload["results"]
        if "lr05" in row
    }


def _centerline_scores(path: Path, threshold: float) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = min(
        payload["results"],
        key=lambda value: abs(
            float(value["centerline_threshold"]) - float(threshold)
        ),
    )
    return {
        value["image_id"]: value
        for value in row["panel_scores"]
    }


def _metrics(rows: list[dict]) -> dict[str, float]:
    curves = sum(int(row["n_gt"]) for row in rows)
    return {
        "panels": float(len(rows)),
        "curves": float(curves),
        "lr05": sum(float(row["lr05"]) for row in rows) / max(1, len(rows)),
        "lr06": sum(float(row["lr06"]) for row in rows) / max(1, len(rows)),
        "lr07": sum(float(row["lr07"]) for row in rows) / max(1, len(rows)),
        "curve_weighted_lr05": sum(
            float(row["lr05"]) * int(row["n_gt"]) for row in rows
        ) / max(1, curves),
        "curve_weighted_lr06": sum(
            float(row["lr06"]) * int(row["n_gt"]) for row in rows
        ) / max(1, curves),
        "curve_weighted_lr07": sum(
            float(row["lr07"]) * int(row["n_gt"]) for row in rows
        ) / max(1, curves),
        "mean_matched_iou": sum(
            float(row.get("mean_matched_iou", 0.0))
            for row in rows
        ) / max(1, len(rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plottracer", type=Path, required=True)
    parser.add_argument("--axis-rescue", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--centerline", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument(
        "--also-replace-adaptive",
        action="store_true",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plottracer = _load_panels(args.plottracer)
    rescue = _load_panels(args.axis_rescue)
    adaptive_payload = json.loads(
        args.adaptive.read_text(encoding="utf-8")
    )
    adaptive = {
        row["image_id"]: row
        for row in adaptive_payload["runs"][0]["results"]
    }
    centerline = _centerline_scores(
        args.centerline,
        args.threshold,
    )
    known_counts = {
        image_id: int(row.get("n_gt", 0))
        for source in (plottracer, rescue, adaptive)
        for image_id, row in source.items()
    }
    routed = []
    sources = {
        "plottracer": 0,
        "axis_rescue": 0,
        "adaptive": 0,
        "centerline": 0,
    }
    selected_ids = set(rescue)
    if args.also_replace_adaptive:
        selected_ids |= {
            image_id for image_id in adaptive
            if image_id not in plottracer and image_id not in rescue
        }
    all_ids = set(plottracer) | set(rescue) | set(adaptive)
    for image_id in sorted(all_ids):
        if image_id in plottracer:
            row = {**plottracer[image_id], "source": "plottracer"}
            sources["plottracer"] += 1
        elif image_id in rescue:
            if image_id in centerline and image_id in selected_ids:
                row = {**centerline[image_id], "source": "centerline"}
                sources["centerline"] += 1
            else:
                row = {**rescue[image_id], "source": "axis_rescue"}
                sources["axis_rescue"] += 1
        else:
            if image_id in centerline and image_id in selected_ids:
                row = {**centerline[image_id], "source": "centerline"}
                sources["centerline"] += 1
            elif image_id in adaptive:
                row = {**adaptive[image_id], "source": "adaptive"}
                sources["adaptive"] += 1
            else:
                continue
        row.setdefault("n_gt", known_counts.get(image_id, 0))
        routed.append(row)
    baseline_rows = []
    for image_id in sorted(all_ids):
        if image_id in plottracer:
            row = dict(plottracer[image_id])
        elif image_id in rescue:
            row = dict(rescue[image_id])
        elif image_id in adaptive:
            row = dict(adaptive[image_id])
        else:
            continue
        row.setdefault("n_gt", known_counts.get(image_id, 0))
        baseline_rows.append(row)
    output = {
        "name": "centerline-mux-on-fixed-failure-route",
        "threshold": float(args.threshold),
        "also_replace_adaptive": bool(args.also_replace_adaptive),
        "sources": sources,
        "baseline": _metrics(baseline_rows),
        "candidate": _metrics(routed),
        "panels": routed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: output[key]
        for key in (
            "threshold",
            "also_replace_adaptive",
            "sources",
            "baseline",
            "candidate",
        )
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
