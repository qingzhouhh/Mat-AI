#!/usr/bin/env python3
"""Generate a resumable image-id -> VLM curve-count CSV cache."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from mcp_servers.matcurvs_tool import count_chart_curves


def _ids(path: Path, key: str) -> list[str]:
    if path.suffix.lower() == ".json":
        return [
            str(value)
            for value in json.loads(path.read_text(encoding="utf-8"))[key]
        ]
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--ids-key", default="val")
    parser.add_argument("--model", default="qwen3-vl-4b")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    ids = _ids(args.ids_file, args.ids_key)
    if args.limit > 0:
        ids = ids[:args.limit]
    existing = {}
    if args.output.is_file():
        with args.output.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("image_id") and row.get("curve_count"):
                    existing[row["image_id"]] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, image_id in enumerate(ids, 1):
        if image_id in existing:
            continue
        image_path = args.data_root / "images" / f"{image_id}.jpg"
        result = count_chart_curves(str(image_path), model=args.model)
        value = result.get("result", {}).get("curve_count")
        existing[image_id] = {
            "image_id": image_id,
            "curve_count": "" if value is None else str(value),
            "status": str(result.get("status")),
            "model": args.model,
            "latency_seconds": str(
                result.get("result", {}).get("latency_seconds", "")
            ),
            "error": str(result.get("result", {}).get("error", "")),
        }
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "image_id",
                    "curve_count",
                    "status",
                    "model",
                    "latency_seconds",
                    "error",
                ],
            )
            writer.writeheader()
            writer.writerows(existing.values())
        if index % 10 == 0:
            print(f"counted {index}/{len(ids)}", flush=True)
    print(json.dumps({
        "model": args.model,
        "requested": len(ids),
        "cached": len(existing),
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
