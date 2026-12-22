#!/usr/bin/env python3
"""Import offline CIF files into the audited pending-review phase library.

This script never approves a phase automatically. Provide the source and
license explicitly so provenance is preserved before human review.
"""
# ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.cif_library import (  # noqa: E402
    CIFLibraryError,
    ingest_cif_bytes,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="包含 .cif 文件的目录")
    parser.add_argument("--source", required=True, help="例如 COD / AFLOW / OQMD / JARVIS-DFT")
    parser.add_argument("--source-id", default=None)
    parser.add_argument("--source-url", default=None)
    parser.add_argument("--license", required=True, help="原始记录许可证或数据集许可")
    parser.add_argument("--user", default="cif-importer")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.directory.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"目录不存在: {root}")
    pattern = "**/*.cif" if args.recursive else "*.cif"
    files = sorted(root.glob(pattern))
    imported = []
    deduplicated = []
    failed = []
    for path in files:
        try:
            result = ingest_cif_bytes(
                path.read_bytes(),
                original_filename=path.name,
                user_id=args.user,
                source=args.source,
                source_id=args.source_id,
                source_url=args.source_url,
                license=args.license,
                notes=f"offline_import:{path}",
            )
            item = {
                "file": str(path),
                "phase_id": result["cif"].get("phase_id"),
                "formula": result["cif"].get("formula"),
                "status": result["cif"].get("status"),
                "deduplicated": result.get("deduplicated", False),
            }
            if result.get("deduplicated"):
                deduplicated.append(item)
            else:
                imported.append(item)
        except (OSError, CIFLibraryError) as exc:
            failed.append({
                "file": str(path),
                "error": (
                    f"{exc.code}: {exc.message}"
                    if isinstance(exc, CIFLibraryError)
                    else f"{type(exc).__name__}: {exc}"
                ),
            })
    summary = {
        "schema_version": "materials-agent/cif-import/v1",
        "directory": str(root),
        "source": args.source,
        "license": args.license,
        "status": "ok" if not failed else "partial" if imported or deduplicated else "error",
        "found": len(files),
        "imported_pending_review": len(imported),
        "deduplicated": len(deduplicated),
        "failed": len(failed),
        "items": imported + deduplicated,
        "errors": failed,
        "review_required": any(item["status"] == "pending_review" for item in imported),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] in {"ok", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
