#!/usr/bin/env python3
"""Benchmark PDF parsers on text, picture and provenance coverage."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from mcp_servers.document_tool import (
    extract_pdf_document,
    extract_pdf_document_docling,
)


CAPTION_RE = re.compile(
    r"\b(?:figure|fig\.?)\s*[A-Za-z]?\d+\b",
    re.IGNORECASE,
)
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MINERU_BIN = Path("/root/autodl-tmp/mineru-venv/bin/mineru")


def _parse(backend: str, pdf: Path, output_dir: Path) -> dict:
    if backend == "pymupdf":
        return extract_pdf_document(
            str(pdf),
            output_dir=str(output_dir),
        )
    if backend == "docling":
        return extract_pdf_document_docling(
            str(pdf),
            output_dir=str(output_dir),
        )
    if backend == "mineru":
        output_dir.mkdir(parents=True, exist_ok=True)
        markdown_path = output_dir / "document.md"
        process = subprocess.run(
            [
                str(MINERU_BIN),
                "parse",
                str(pdf),
                "--tier",
                "basic",
                "--pages",
                "all",
                "--wait",
                "300",
                "--json",
                "--output",
                str(markdown_path),
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        if process.returncode != 0 or not markdown_path.is_file():
            return {
                "status": "error",
                "backend": "mineru",
                "error": "mineru_parse_failed",
                "detail": (
                    process.stderr or process.stdout or ""
                )[-1500:],
            }
        markdown = markdown_path.read_text(encoding="utf-8")
        page_matches = list(re.finditer(
            r"<!--\s*page\s+(\d+)\s+of\s+\d+\s*-->",
            markdown,
        ))
        page_text = []
        for index, match in enumerate(page_matches):
            end = (
                page_matches[index + 1].start()
                if index + 1 < len(page_matches)
                else len(markdown)
            )
            page_text.append({
                "page": int(match.group(1)),
                "text": markdown[match.end():end].strip(),
            })
        images = [
            {"path": match.group(1), "bbox": None}
            for match in MARKDOWN_IMAGE_RE.finditer(markdown)
        ]
        return {
            "status": "ok",
            "backend": "mineru_basic",
            "page_text": page_text or [{"page": 1, "text": markdown}],
            "images": images,
            "manifest_file": str(markdown_path),
            "cli": json.loads(process.stdout)
            if process.stdout.lstrip().startswith("{")
            else None,
        }
    raise ValueError(backend)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path(
            "/root/autodl-tmp/mat-ai/projects/material-agent/data/papers"
        ),
    )
    parser.add_argument(
        "--pdf-name",
        action="append",
        default=[],
        help="exact PDF filename; omit to use --limit",
    )
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--backend",
        action="append",
        choices=["pymupdf", "docling", "mineru"],
        required=True,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/root/autodl-tmp/mat-ai/projects/material-agent/"
            "data/parser_bench"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pdf_name:
        pdfs = [args.pdf_dir / name for name in args.pdf_name]
    else:
        pdfs = sorted(args.pdf_dir.glob("*.pdf"))[: args.limit]
    rows = []
    for backend in args.backend:
        for pdf in pdfs:
            destination = args.output_root / backend / pdf.stem
            started = time.perf_counter()
            try:
                payload = _parse(backend, pdf, destination)
                elapsed = time.perf_counter() - started
                pages = payload.get("page_text", [])
                text = "\n".join(
                    str(page.get("text") or "") for page in pages
                )
                images = payload.get("images", [])
                row = {
                    "backend": backend,
                    "pdf": pdf.name,
                    "status": payload.get("status"),
                    "elapsed_seconds": round(elapsed, 3),
                    "pages": len(pages),
                    "text_chars": len(text),
                    "pages_with_text": sum(
                        bool(str(page.get("text") or "").strip())
                        for page in pages
                    ),
                    "caption_mentions": len(CAPTION_RE.findall(text)),
                    "images": len(images),
                    "images_with_bbox": sum(
                        bool(image.get("bbox")) for image in images
                    ),
                    "manifest": payload.get("manifest_file"),
                    "error": payload.get("error"),
                    "detail": payload.get("detail"),
                }
            except Exception as exc:
                row = {
                    "backend": backend,
                    "pdf": pdf.name,
                    "status": "exception",
                    "elapsed_seconds": round(
                        time.perf_counter() - started,
                        3,
                    ),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {}
    for backend in args.backend:
        selected = [
            row for row in rows
            if row["backend"] == backend and row["status"] == "ok"
        ]
        summary[backend] = {
            "documents": len(selected),
            "failures": sum(
                row["backend"] == backend and row["status"] != "ok"
                for row in rows
            ),
            "mean_seconds": (
                sum(row["elapsed_seconds"] for row in selected)
                / len(selected)
                if selected else None
            ),
            "mean_text_chars_per_page": (
                sum(
                    row["text_chars"] / max(1, row["pages"])
                    for row in selected
                )
                / len(selected)
                if selected else None
            ),
            "mean_images_per_document": (
                sum(row["images"] for row in selected) / len(selected)
                if selected else None
            ),
            "images_with_bbox": sum(
                row["images_with_bbox"] for row in selected
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"summary": summary, "rows": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
