#!/usr/bin/env python3
"""Merge primary/verifier curve-count caches into a conservative cache."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        column = next(
            (
                name for name in (reader.fieldnames or [])
                if name in {"curve_count", "k"} or name.endswith("_k")
            ),
            None,
        )
        if column is None:
            raise ValueError(f"{path} has no curve-count column")
        output = {}
        for row in reader:
            try:
                value = int(row[column])
            except (TypeError, ValueError):
                continue
            if value >= 1:
                output[row["image_id"]] = value
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policy",
        choices=["min", "max", "primary"],
        default="min",
    )
    args = parser.parse_args()
    primary = _read(args.primary)
    verifier = _read(args.verifier)
    rows = []
    for image_id in sorted(set(primary) | set(verifier)):
        first = primary.get(image_id)
        second = verifier.get(image_id)
        available = [value for value in (first, second) if value is not None]
        if not available:
            selected = None
        elif args.policy == "max":
            selected = max(available)
        elif args.policy == "primary":
            selected = first if first is not None else second
        else:
            selected = min(available)
        rows.append({
            "image_id": image_id,
            "curve_count": "" if selected is None else selected,
            "primary": "" if first is None else first,
            "verifier": "" if second is None else second,
            "models_agree": int(
                first is not None and second is not None and first == second
            ),
            "selection_policy": args.policy,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "curve_count",
                "primary",
                "verifier",
                "models_agree",
                "selection_policy",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
