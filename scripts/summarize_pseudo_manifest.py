#!/usr/bin/env python3
"""Summarize a gated pseudo-label manifest and its resume checkpoint."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--planned-pdfs", type=int, default=0)
    parser.add_argument(
        "--completed-pdfs",
        type=int,
        default=0,
        help="Override when some PDFs correctly produce no routed panels",
    )
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    grades = Counter(str(row.get("grade")) for row in rows)
    pdfs = {
        str(row.get("pdf"))
        for row in rows
        if row.get("pdf")
    }
    completed_pdfs = (
        int(args.completed_pdfs) if args.completed_pdfs else len(pdfs)
    )
    summary = {
        "manifest": str(args.manifest),
        "routed_panels": len(rows),
        "completed_pdfs": completed_pdfs,
        "planned_pdfs": int(args.planned_pdfs),
        "resumable": bool(
            args.planned_pdfs
            and completed_pdfs < int(args.planned_pdfs)
        ),
        "pdfs_with_routed_panels": len(pdfs),
        "grades": dict(grades),
        "total_routed_curves": sum(
            len(row.get("curves") or []) for row in rows
        ),
        "a_union_curves": sum(
            len(row.get("curves") or [])
            for row in rows
            if row.get("grade") == "A_union"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
