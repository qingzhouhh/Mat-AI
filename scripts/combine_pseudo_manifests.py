#!/usr/bin/env python3
"""Merge gated pseudo-label manifests with stable panel deduplication."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _key(row: dict) -> str:
    return "|".join((
        str(row.get("paper_sha") or row.get("source_paper_sha") or ""),
        str(row.get("panel_id") or ""),
        str(row.get("image_sha") or row.get("image_path") or ""),
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grades", default="A_union")
    args = parser.parse_args()
    allowed = {
        value.strip() for value in args.grades.split(",") if value.strip()
    }
    rows = {}
    source_counts = {}
    duplicates = 0
    for manifest in args.manifest:
        accepted = 0
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if allowed and row.get("grade") not in allowed:
                continue
            key = _key(row)
            if key in rows:
                duplicates += 1
                continue
            row["source_manifest"] = str(manifest)
            rows[key] = row
            accepted += 1
        source_counts[str(manifest)] = accepted
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for key in sorted(rows):
            handle.write(json.dumps(
                rows[key],
                ensure_ascii=False,
            ) + "\n")
    summary = {
        "manifests": source_counts,
        "accepted_panels": len(rows),
        "duplicates_removed": duplicates,
        "curves": sum(
            len(row.get("curves") or []) for row in rows.values()
        ),
        "grade_counts": dict(Counter(
            row.get("grade") for row in rows.values()
        )),
        "output_manifest": str(manifest_path),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
