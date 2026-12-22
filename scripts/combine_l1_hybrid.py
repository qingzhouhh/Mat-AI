#!/usr/bin/env python3
"""Combine Plottracer, normalized-rescue and adaptive fallback hold results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _records(path: Path, runs_index: int | None = None) -> dict[str, dict]:
    payload = json.loads(path.read_text())
    records = payload.get("results")
    if records is None and runs_index is not None:
        records = payload["runs"][runs_index]["results"]
    return {
        str(record["image_id"]): record
        for record in records or []
        if "lr05" in record
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plottracer", type=Path, required=True)
    parser.add_argument("--rescue", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--adaptive-run", type=int, default=0)
    parser.add_argument(
        "--name",
        default="Plottracer-first + normalized rescue + adaptive fallback",
    )
    parser.add_argument(
        "--coordinate-policy",
        default="normalized pixel rescue; real units not claimed",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plottracer = _records(args.plottracer)
    rescue = _records(args.rescue)
    adaptive = _records(args.adaptive, args.adaptive_run)
    all_ids = sorted(adaptive)
    rows = []
    source_counts = {
        "original_plottracer": 0,
        "axis_fallback": 0,
        "adaptive_fallback": 0,
    }
    for image_id in all_ids:
        if image_id in plottracer:
            record, source = plottracer[image_id], "original_plottracer"
        elif image_id in rescue:
            record, source = rescue[image_id], "axis_fallback"
        else:
            record, source = adaptive[image_id], "adaptive_fallback"
        source_counts[source] += 1
        rows.append(record)

    metrics = {
        key: float(np.mean([record[key] for record in rows]))
        for key in ("lr05", "lr06", "lr07")
    }
    n_curves = int(sum(int(record.get("n_gt", 0)) for record in rows))
    metrics["panels"] = len(rows)
    metrics["curves"] = n_curves
    for key in ("lr05", "lr06", "lr07"):
        metrics[f"curve_weighted_{key}"] = float(
            sum(
                float(record[key]) * int(record.get("n_gt", 0))
                for record in rows
            ) / max(1, n_curves)
        )
    metrics["mean_matched_iou"] = float(
        np.mean([record.get("mean_matched_iou", 0.0) for record in rows])
    )
    payload = {
        "name": args.name,
        "panels": len(rows),
        "coordinate_policy": args.coordinate_policy,
        "sources": source_counts,
        "metrics": metrics,
        "inputs": [
            str(args.plottracer),
            str(args.rescue),
            str(args.adaptive),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
