#!/usr/bin/env python3
"""Export pseudo-label manifest rows as globally keyed per-panel teacher files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pseudo-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grades", default="A_union")
    args = parser.parse_args()
    allowed = {
        value.strip() for value in args.grades.split(",") if value.strip()
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    rows = []
    for line in args.pseudo_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if allowed and row.get("grade") not in allowed:
            continue
        key = (
            f"{row.get('source_paper_sha') or row.get('paper_sha') or 'unknown'}__"
            f"{row.get('panel_id') or row.get('image_path')}"
        )
        payload = {
            **row,
            "original_panel_id": row.get("panel_id"),
            "panel_id": key,
            "source": "gated_pseudo_teacher",
        }
        path = output / f"{key}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest[key] = str(path)
        rows.append({
            "panel_id": key,
            "original_panel_id": row.get("panel_id"),
            "grade": row.get("grade"),
            "curves": len(row.get("curves") or []),
            "result_file": str(path),
        })
    manifest_path = output / "prediction_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "source": str(args.pseudo_manifest),
        "panels": len(rows),
        "curves": sum(row["curves"] for row in rows),
        "manifest": str(manifest_path),
        "rows": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
