#!/usr/bin/env python3
"""Replay production routing under automatic VLM curve counts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _records(path: Path, run: int | None = None) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["runs"][run]["results"] if run is not None else payload["results"]
    return {
        str(row["image_id"]): row
        for row in rows
        if row.get("image_id") and "lr05" in row and not row.get("error")
    }


def _counts(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = [
            name for name in (reader.fieldnames or [])
            if name in {"curve_count", "k"} or name.endswith("_k")
        ]
        if not columns:
            raise ValueError("count CSV has no curve-count column")
        output = {}
        for row in reader:
            image_id = str(row.get("image_id") or "")
            if not image_id:
                continue
            for column in columns:
                try:
                    value = int(row[column])
                except (TypeError, ValueError):
                    continue
                if value >= 1:
                    output[image_id] = value
                    break
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--hold-file", type=Path, required=True)
    parser.add_argument("--count-csv", type=Path, required=True)
    parser.add_argument("--plottracer", type=Path, required=True)
    parser.add_argument("--axis-rescue", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument(
        "--actual-results",
        type=Path,
        help="optional extraction results at the predicted K for count mismatches",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    hold_ids = [
        line.strip()
        for line in args.hold_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = _counts(args.count_csv)
    plottracer = _records(args.plottracer)
    rescue = _records(args.axis_rescue)
    adaptive = _records(args.adaptive, 0)
    actual = _records(args.actual_results) if args.actual_results else {}
    rows = []
    for image_id in hold_ids:
        annotation = json.loads(
            (args.data_root / "annotations" / f"{image_id}.json").read_text(
                encoding="utf-8"
            )
        )
        n_gt = len(annotation.get("lines", {}))
        pred_k = counts.get(image_id)
        candidate = None
        source = None
        for name, values in (
            ("plottracer", plottracer),
            ("axis_rescue", rescue),
            ("adaptive", adaptive),
        ):
            if image_id in values:
                candidate = values[image_id]
                source = name
                break
        exact = pred_k == n_gt
        lr05 = (
            float(candidate["lr05"])
            if exact and candidate is not None
            else 0.0
        )
        lr06 = (
            float(candidate.get("lr06", 0.0))
            if exact and candidate is not None
            else 0.0
        )
        lr07 = (
            float(candidate.get("lr07", 0.0))
            if exact and candidate is not None
            else 0.0
        )
        actual_row = actual.get(image_id)
        actual_lr05 = (
            float(actual_row["lr05"])
            if not exact and actual_row is not None
            else lr05
        )
        actual_lr06 = (
            float(actual_row.get("lr06", 0.0))
            if not exact and actual_row is not None
            else lr06
        )
        actual_lr07 = (
            float(actual_row.get("lr07", 0.0))
            if not exact and actual_row is not None
            else lr07
        )
        rows.append({
            "image_id": image_id,
            "n_gt": n_gt,
            "predicted_k": pred_k,
            "count_exact": exact,
            "source": source,
            "lr05": lr05,
            "lr06": lr06,
            "lr07": lr07,
            "actual_count_lr05": actual_lr05,
            "actual_count_lr06": actual_lr06,
            "actual_count_lr07": actual_lr07,
        })
    curves = sum(row["n_gt"] for row in rows)
    payload = {
        "method": "count-gated conservative replay",
        "definition": (
            "Use the routed candidate only when predicted K equals GT K; "
            "count mismatch contributes zero rather than assuming a retry succeeds."
        ),
        "panels": len(rows),
        "curves": curves,
        "count_available": sum(row["predicted_k"] is not None for row in rows),
        "count_exact_accuracy": float(np.mean([
            row["count_exact"] for row in rows
        ])),
        "lr05": float(np.mean([row["lr05"] for row in rows])),
        "lr06": float(np.mean([row["lr06"] for row in rows])),
        "lr07": float(np.mean([row["lr07"] for row in rows])),
        "curve_weighted_lr05": float(sum(
            row["lr05"] * row["n_gt"] for row in rows
        ) / max(1, curves)),
        "actual_count_lr05": float(np.mean([
            row["actual_count_lr05"] for row in rows
        ])),
        "actual_count_lr06": float(np.mean([
            row["actual_count_lr06"] for row in rows
        ])),
        "actual_count_lr07": float(np.mean([
            row["actual_count_lr07"] for row in rows
        ])),
        "actual_count_curve_weighted_lr05": float(sum(
            row["actual_count_lr05"] * row["n_gt"] for row in rows
        ) / max(1, curves)),
        "actual_results": str(args.actual_results) if args.actual_results else None,
        "count_mismatch_panels": [
            row for row in rows
            if row["predicted_k"] is not None and not row["count_exact"]
        ],
        "missing_count_panels": [
            row["image_id"] for row in rows if row["predicted_k"] is None
        ],
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in payload.items()
        if key not in {"results", "count_mismatch_panels"}
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
