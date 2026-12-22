#!/usr/bin/env python3
"""Route a mixed document batch into text, OCR and image work queues."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
MAX_CHARS = 120000


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _cut_references(text: str) -> str:
    match = re.search(
        r"\n\s*(References|Bibliography|REFERENCES|参考文献)\s*\n",
        text,
    )
    if match and match.start() > len(text) * 0.25:
        return text[:match.start()]
    return text


def _extract_pdf(path: Path) -> dict:
    with pymupdf.open(path) as document:
        pages = []
        for page_number, page in enumerate(document, 1):
            text = _clean(page.get_text("text"))
            if text:
                pages.append(f"[p.{page_number}]\n{text}")
        full = _cut_references("\n\n".join(pages))
        truncated = len(full) > MAX_CHARS
        return {
            "pages": len(document),
            "text": full[:MAX_CHARS],
            "text_chars": len(full),
            "truncated": truncated,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "literature" / "paper_batches",
    )
    args = parser.parse_args()
    root = args.batch_root.expanduser().resolve()
    manifest = json.loads((root / "batch_manifest.json").read_text())
    batch_name = root.name
    destination = (args.output / batch_name).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    results = []
    for record in manifest.get("records", []):
        route = record.get("route")
        source = Path(record["path"])
        result = {
            "relative_path": record["relative_path"],
            "sha256": record["sha256"],
            "route": route,
            "kind": record["kind"],
        }
        if route not in {"pdf_text_and_layout", "pdf_ocr"}:
            result["status"] = "deferred"
            results.append(result)
            continue
        if not record.get("metadata_ok", False):
            result["status"] = "parse_error"
            results.append(result)
            continue
        try:
            extracted = _extract_pdf(source)
        except Exception as exc:
            result.update({
                "status": "parse_error",
                "error": f"{type(exc).__name__}: {exc}",
            })
            results.append(result)
            continue
        output_name = f"{record['sha256'][:20]}.md"
        output_path = destination / output_name
        header = (
            f"# {source.stem}\n\n"
            f"> source: {source.as_posix()}\n"
            f"> sha256: {record['sha256']}\n"
            f"> pages: {extracted['pages']}\n"
            f"> route: {route}\n"
            f"> extracted_chars: {extracted['text_chars']}\n"
            f"> truncated: {str(extracted['truncated']).lower()}\n\n"
        )
        output_path.write_text(
            header + extracted["text"],
            encoding="utf-8",
        )
        result.update({
            "status": "ocr_required" if route == "pdf_ocr" else "indexed",
            "output": str(output_path),
            "pages": extracted["pages"],
            "text_chars": extracted["text_chars"],
            "truncated": extracted["truncated"],
        })
        results.append(result)

    payload = {
        "batch": batch_name,
        "batch_root": str(root),
        "output_root": str(destination),
        "records": results,
        "counts": {},
    }
    for result in results:
        key = result["status"]
        payload["counts"][key] = payload["counts"].get(key, 0) + 1
    (destination / "ingestion_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )
    print(json.dumps({
        key: value for key, value in payload.items() if key != "records"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
