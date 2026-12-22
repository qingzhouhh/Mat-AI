#!/usr/bin/env python3
"""Build a provenance and anomaly manifest for a mixed document batch."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import pymupdf


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
OFFICE_EXTENSIONS = {".doc", ".docx", ".dot", ".dotx"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _heuristic_kind(path: Path) -> str:
    name = path.name.lower()
    suffix = path.suffix.lower()
    if any(token in name for token in (
        "行程单", "receipt", "invoice", "cover letter", "response to reviewers",
        "table of contents", "template",
    )):
        return "non_paper_or_administrative"
    if any(token in name for token in (
        "supp", "supporting", "mmc", "附件", "_si_", "si_001",
    )):
        return "supplementary"
    if suffix in IMAGE_EXTENSIONS or re.search(r"\bfig(?:ure)?\s*\d", name):
        return "figure"
    if any(token in name for token in (
        "manuscript", "draft", "revised", "proof", "cover",
    )):
        return "manuscript"
    if suffix == ".pdf":
        return "paper"
    if suffix in OFFICE_EXTENSIONS:
        return "office_document"
    return "unknown"


def _pdf_metadata(path: Path) -> dict:
    try:
        with pymupdf.open(path) as document:
            text_chars = 0
            image_count = 0
            for page in document:
                text_chars += len(page.get_text("text").strip())
                image_count += len(page.get_images(full=True))
            return {
                "pages": len(document),
                "text_chars": text_chars,
                "image_count": image_count,
                "encrypted": bool(document.is_encrypted),
                "metadata_ok": True,
            }
    except Exception as exc:
        return {
            "metadata_ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _image_metadata(path: Path) -> dict:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return {"metadata_ok": False, "error": "image_decode_failed"}
    height, width = image.shape[:2]
    return {
        "metadata_ok": True,
        "width": width,
        "height": height,
        "channels": 1 if len(image.shape) == 2 else image.shape[2],
    }


def _office_metadata(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix in {".docx", ".dotx"}:
        try:
            with zipfile.ZipFile(path) as archive:
                bad = archive.testzip()
            return {
                "metadata_ok": bad is None,
                "office_format": "ooxml",
                "error": f"bad_zip_member:{bad}" if bad else None,
            }
        except Exception as exc:
            return {
                "metadata_ok": False,
                "office_format": "ooxml",
                "error": f"{type(exc).__name__}: {exc}",
            }
    header = path.read_bytes()[:8]
    return {
        "metadata_ok": header.startswith(b"\xd0\xcf\x11\xe0"),
        "office_format": "ole",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.batch_root.expanduser().resolve()
    output = args.output or root / "batch_manifest.json"
    records = []
    hashes = defaultdict(list)
    for path in sorted(
        item for item in root.rglob("*")
        if item.is_file() and item.resolve() != output.resolve()
    ):
        suffix = path.suffix.lower()
        record = {
            "path": str(path),
            "relative_path": str(path.relative_to(root)),
            "name": path.name,
            "extension": suffix,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "kind": _heuristic_kind(path),
        }
        hashes[record["sha256"]].append(record["relative_path"])
        if suffix == ".pdf":
            record.update(_pdf_metadata(path))
        elif suffix in IMAGE_EXTENSIONS:
            record.update(_image_metadata(path))
        elif suffix in OFFICE_EXTENSIONS:
            record.update(_office_metadata(path))
        records.append(record)

    anomalies = []
    canonical_by_hash = {
        digest: sorted(paths)[0] for digest, paths in hashes.items()
    }
    for record in records:
        reasons = []
        if not record.get("metadata_ok", True):
            reasons.append("decode_or_parse_failed")
        if record["kind"] == "non_paper_or_administrative":
            reasons.append("non_paper_document")
        if record["extension"] == ".pdf":
            if record.get("pages", 0) == 0:
                reasons.append("zero_pages")
            if record.get("text_chars", 0) < 100:
                reasons.append("low_extractable_text")
            if record.get("encrypted"):
                reasons.append("encrypted_pdf")
        if len(hashes[record["sha256"]]) > 1:
            reasons.append("duplicate_content")
        if "duplicate_content" in reasons and (
            record["relative_path"] != canonical_by_hash[record["sha256"]]
        ):
            route = "duplicate_skip"
        elif record["kind"] == "non_paper_or_administrative":
            route = "quarantine"
        elif record["kind"] == "figure" or record["extension"] in IMAGE_EXTENSIONS:
            route = "image_inspection"
        elif record["extension"] in OFFICE_EXTENSIONS:
            route = "office_conversion"
        elif record["extension"] == ".pdf":
            route = (
                "pdf_ocr"
                if record.get("text_chars", 0) < 100
                else "pdf_text_and_layout"
            )
        else:
            route = "manual_review"
        record["route"] = route
        if reasons:
            anomalies.append({
                "relative_path": record["relative_path"],
                "kind": record["kind"],
                "reasons": sorted(set(reasons)),
                "sha256": record["sha256"],
            })
        record["anomaly_reasons"] = sorted(set(reasons))

    payload = {
        "batch_root": str(root),
        "files": len(records),
        "size_bytes": sum(record["size_bytes"] for record in records),
        "kind_counts": dict(Counter(record["kind"] for record in records)),
        "route_counts": dict(Counter(record["route"] for record in records)),
        "extension_counts": dict(Counter(record["extension"] for record in records)),
        "pdf_pages": sum(record.get("pages", 0) for record in records),
        "pdf_text_chars": sum(record.get("text_chars", 0) for record in records),
        "duplicate_groups": [
            paths for paths in hashes.values() if len(paths) > 1
        ],
        "anomalies": anomalies,
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps({
        key: value for key, value in payload.items()
        if key not in {"records", "anomalies", "duplicate_groups"}
    }, ensure_ascii=False, indent=2))
    print(json.dumps({
        "anomalies": len(anomalies),
        "duplicate_groups": len(payload["duplicate_groups"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
